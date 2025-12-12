"""
Evaluation script for Vanilla Graph Transformer on OGBG-Code2.

Evaluates a checkpoint on the test split and computes multiple F1 metrics:
- Micro-F1: Global precision/recall across all predictions
- Macro-F1: Average F1 across all labels
- Example-F1: Average F1 per example

Usage:
    python eval.py \
        --dataset-name ogbg-code2 \
        --root ./data \
        --vocab-json vocabularies/vocab.json \
        --vocab-reverse-json vocabularies/vocab_reverse.json \
        --batch-size 64 \
        --num-workers 2 \
        --hidden-dim 512 \
        --num-layers 4 \
        --num-heads 4 \
        --dropout 0.1 \
        --global-pool mean \
        --ckpt checkpoints/model_final.pt \
        --threshold 0.5 \
        --inference-strategy sample \
        --device cuda
"""

import argparse
import json
import os
from typing import Optional, Tuple, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from ogb.graphproppred import PygGraphPropPredDataset

from graph_transformer import build_graph_transformer_for_code2

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on ogbg-code2 test split (micro-F1).")
    # Data / loader
    parser.add_argument("--dataset-name", type=str, default="ogbg-code2", help="OGB dataset name")
    parser.add_argument("--root", type=str, default="./data", help="Dataset root directory")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    # Vocabulary files
    parser.add_argument(
        "--vocab-json",
        type=str,
        default="vocabularies/vocab.json",
        help="Path to JSON mapping word_to_id (token -> index).",
    )
    parser.add_argument(
        "--vocab-reverse-json",
        type=str,
        default="vocabularies/vocab_reverse.json",
        help="Path to JSON mapping id_to_word, or a list of tokens by index.",
    )
    # Model
    parser.add_argument("--hidden-dim", type=int, default=256, help="Transformer hidden dimension")
    parser.add_argument("--num-layers", type=int, default=4, help="Number of TransformerConv layers")
    parser.add_argument("--num-heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability")
    parser.add_argument("--global-pool", type=str, default="mean", choices=["mean", "add", "max"], help="Global pooling")
    parser.add_argument("--use-path-attention", action="store_true", help="Restrict attention to DAG paths")
    parser.add_argument("--path-direction", type=str, default="ancestors", choices=["ancestors", "descendants"], help="Path attention direction")
    # Eval
    parser.add_argument("--ckpt", type=str, default="checkpoints/model.pt", help="Path to checkpoint .pt (state_dict)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Sigmoid threshold for multi-label prediction")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    parser.add_argument(
        "--inference-strategy",
        type=str,
        default="multihot-encoder",
        choices=["multihot-encoder", "sample"],
        help="How to convert logits to predictions: multihot-encoder (threshold) or sample (top-k).",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="Top-k tokens to select per example when inference-strategy=sample.",
    )
    return parser.parse_args()


def load_vocab(word_to_id_path: str, id_to_word_path: Optional[str]) -> Tuple[Dict[str, int], List[str]]:
    if not os.path.exists(word_to_id_path):
        raise FileNotFoundError(f"word_to_id file not found: {word_to_id_path}")
    with open(word_to_id_path, "r", encoding="utf-8") as f:
        word_to_id_raw = json.load(f)
    if not isinstance(word_to_id_raw, dict):
        raise ValueError("vocab.json must be a JSON object mapping token -> id")
    word_to_id: Dict[str, int] = {}
    for tok, idx in word_to_id_raw.items():
        word_to_id[str(tok)] = int(idx)

    id_to_word: List[str] = []
    id_to_word_loaded = False
    if id_to_word_path and os.path.exists(id_to_word_path):
        with open(id_to_word_path, "r", encoding="utf-8") as f:
            rev = json.load(f)
        if isinstance(rev, list):
            id_to_word = [str(t) if t is not None else "" for t in rev]
            id_to_word_loaded = True
        elif isinstance(rev, dict):
            pairs = []
            for k, v in rev.items():
                try:
                    pairs.append((int(k), str(v)))
                except Exception:
                    continue
            if pairs:
                pairs.sort(key=lambda x: x[0])
                max_id = pairs[-1][0]
                tmp = [""] * (max_id + 1)
                for i, w in pairs:
                    if 0 <= i < len(tmp):
                        tmp[i] = w
                id_to_word = tmp
                id_to_word_loaded = True
    if not id_to_word_loaded:
        max_id = max(word_to_id.values()) if word_to_id else -1
        id_to_word = [""] * (max_id + 1)
        for w, i in word_to_id.items():
            if 0 <= i < len(id_to_word):
                id_to_word[i] = w
    return word_to_id, id_to_word


def to_multi_hot(y_batch, vocab_size: int, device: torch.device, token_to_idx: Optional[Dict[str, int]] = None) -> torch.Tensor:
    if token_to_idx is not None:
        if isinstance(y_batch, torch.Tensor):
            if y_batch.dim() == 1:
                y_batch = [str(int(t)) for t in y_batch.tolist() if int(t) >= 0]
            else:
                y_batch = [[str(int(t)) for t in row.tolist() if int(t) >= 0] for row in y_batch]
        if isinstance(y_batch, (list, tuple)):
            if len(y_batch) > 0 and not isinstance(y_batch[0], (list, tuple, np.ndarray, torch.Tensor)):
                y_batch = [y_batch]
            bsz = len(y_batch)
            target = torch.zeros(bsz, vocab_size, dtype=torch.float32, device=device)
            for i, tokens in enumerate(y_batch):
                if tokens is None:
                    continue
                if isinstance(tokens, torch.Tensor):
                    tok_list = [str(int(t)) for t in tokens.view(-1).tolist() if int(t) >= 0]
                elif isinstance(tokens, (list, tuple, np.ndarray)):
                    tok_list = []
                    for t in list(tokens):
                        if t is None:
                            continue
                        if isinstance(t, str):
                            tok_list.append(t)
                        else:
                            try:
                                ti = int(t)
                                if ti >= 0:
                                    tok_list.append(str(ti))
                            except Exception:
                                tok_list.append(str(t))
                else:
                    tok_list = [str(tokens)]
                for tok in tok_list:
                    j = token_to_idx.get(tok)
                    if j is not None and 0 <= j < vocab_size:
                        target[i, j] = 1.0
            return target
        return torch.zeros(0, vocab_size, dtype=torch.float32, device=device)

    if isinstance(y_batch, torch.Tensor):
        if y_batch.dim() == 1:
            y_batch = y_batch.unsqueeze(0)
        bsz = y_batch.size(0)
        target = torch.zeros(bsz, vocab_size, dtype=torch.float32, device=device)
        mask = y_batch >= 0
        if mask.any():
            rows = torch.arange(bsz, device=device).unsqueeze(1).expand_as(y_batch)
            rows = rows[mask]
            cols = y_batch[mask].long()
            target[rows, cols] = 1.0
        return target

    if isinstance(y_batch, (list, tuple)):
        bsz = len(y_batch)
        target = torch.zeros(bsz, vocab_size, dtype=torch.float32, device=device)
        for i, tokens in enumerate(y_batch):
            if tokens is None:
                continue
            if isinstance(tokens, torch.Tensor):
                toks = tokens.view(-1).tolist()
            elif isinstance(tokens, (list, tuple, np.ndarray)):
                toks = np.asarray(tokens).reshape(-1).tolist()
            else:
                toks = [int(tokens)]
            for t in toks:
                try:
                    ti = int(t)
                except Exception:
                    continue
                if ti >= 0 and ti < vocab_size:
                    target[i, ti] = 1.0
        return target.to(device)

    return torch.zeros(0, vocab_size, dtype=torch.float32, device=device)


@torch.no_grad()
def generate_predictions(model: nn.Module,
                         loader: DataLoader,
                         device: torch.device,
                         vocab_size: int,
                         threshold: float,
                         use_edge_attr: bool,
                         token_to_idx: Optional[Dict[str, int]],
                         inference_strategy: str,
                         topk: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run a single pass to produce predictions and targets (both multi-hot).
    Returns CPU int tensors of shape [num_examples, vocab_size].
    """
    model.eval()
    sigmoid = nn.Sigmoid()
    preds_list: List[torch.Tensor] = []
    targets_list: List[torch.Tensor] = []
    for batch in tqdm(loader, total=len(loader), desc="Generating predictions", unit="batch"):
        raw_y = getattr(batch, "y", None)
        if hasattr(batch, "y"):
            batch.y = None
        batch = batch.to(device)
        if raw_y is not None:
            batch.y = raw_y
        logits = model(
            x=getattr(batch, "x", None),
            edge_index=batch.edge_index,
            batch=batch.batch,
            edge_attr=batch.edge_attr if (use_edge_attr and hasattr(batch, "edge_attr") and isinstance(batch.edge_attr, torch.Tensor)) else None,
        )
        probs = sigmoid(logits)  # [B, V]
        if inference_strategy == "multihot-encoder":
            preds = (probs >= threshold).to(torch.int)
        elif inference_strategy == "sample":
            k = max(1, min(int(topk), int(vocab_size)))
            topk_idx = torch.topk(probs, k, dim=1).indices
            preds = torch.zeros_like(probs, dtype=torch.int)
            preds.scatter_(1, topk_idx, 1)
        else:
            raise ValueError(f"Unknown inference_strategy: {inference_strategy}")
        targets_mh = to_multi_hot(raw_y, vocab_size=vocab_size, device=device, token_to_idx=token_to_idx).to(torch.int)
        preds_list.append(preds.to("cpu"))
        targets_list.append(targets_mh.to("cpu"))
    if len(preds_list) == 0:
        return torch.zeros(0, vocab_size, dtype=torch.int), torch.zeros(0, vocab_size, dtype=torch.int)
    return torch.cat(preds_list, dim=0), torch.cat(targets_list, dim=0)


def compute_micro_f1_from_predictions(preds: torch.Tensor, targets: torch.Tensor) -> float:
    preds = preds.to(torch.int)
    targets = targets.to(torch.int)
    tp = int(((preds == 1) & (targets == 1)).sum().item())
    fp = int(((preds == 1) & (targets == 0)).sum().item())
    fn = int(((preds == 0) & (targets == 1)).sum().item())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def compute_example_f1_from_predictions(preds: torch.Tensor, targets: torch.Tensor) -> float:
    preds = preds.to(torch.int)
    targets = targets.to(torch.int)
    tp = ((preds == 1) & (targets == 1)).sum(dim=1).to(torch.float32)
    fp = ((preds == 1) & (targets == 0)).sum(dim=1).to(torch.float32)
    fn = ((preds == 0) & (targets == 1)).sum(dim=1).to(torch.float32)
    denom = 2 * tp + fp + fn
    f1_vec = torch.where(denom > 0, (2 * tp) / denom, torch.zeros_like(denom))
    return float(f1_vec.mean().item()) if f1_vec.numel() > 0 else 0.0


def compute_macro_f1_from_predictions(preds: torch.Tensor, targets: torch.Tensor) -> float:
    preds = preds.to(torch.int)
    targets = targets.to(torch.int)
    tp_vec = ((preds == 1) & (targets == 1)).sum(dim=0).to(torch.float32)
    fp_vec = ((preds == 1) & (targets == 0)).sum(dim=0).to(torch.float32)
    fn_vec = ((preds == 0) & (targets == 1)).sum(dim=0).to(torch.float32)
    denom = 2 * tp_vec + fp_vec + fn_vec
    f1_per_label = torch.where(denom > 0, (2 * tp_vec) / denom, torch.zeros_like(denom))
    support = denom > 0
    if support.any():
        return float(f1_per_label[support].mean().item())
    return 0.0


def main() -> None:
    args = parse_args()
    print(f"Using inference strategy: {args.inference_strategy}")

    # Data
    dataset = PygGraphPropPredDataset(name=args.dataset_name, root=args.root)
    split_idx = dataset.get_idx_split()
    test_idx = split_idx["test"]

    # Determine model I/O dims
    in_channels: Optional[int] = int(dataset.num_node_features) if getattr(dataset, "num_node_features", 0) > 0 else None
    # Edge features (optional)
    sample0 = dataset[int(test_idx[0])]
    edge_dim: Optional[int] = sample0.edge_attr.size(-1) if hasattr(sample0, "edge_attr") and sample0.edge_attr is not None else None
    use_edge_attr = edge_dim is not None
    # Load vocabulary from files (size must match training)
    token_to_idx, id_to_word = load_vocab(args.vocab_json, args.vocab_reverse_json)
    vocab_size = len(id_to_word)

    # Model
    model = build_graph_transformer_for_code2(
        in_channels=in_channels,
        vocab_size=vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        edge_dim=edge_dim,
        use_node_embedding=False,
        global_pool=args.global_pool,
        use_path_attention=args.use_path_attention,
        path_direction=args.path_direction,
    ).to(args.device)


    total = 0
    for _, p in model.named_parameters():
        total += p.numel()
    print(f"Model parameters: {total:,}")

    # Load checkpoint
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    state = torch.load(args.ckpt, map_location=args.device)
    model.load_state_dict(state, strict=True)

    # Dataloader
    test_set = torch.utils.data.Subset(dataset, test_idx.tolist())
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # Generate predictions once and compute metrics
    preds_all, targets_all = generate_predictions(
        model=model,
        loader=test_loader,
        device=torch.device(args.device),
        vocab_size=vocab_size,
        threshold=args.threshold,
        use_edge_attr=use_edge_attr,
        token_to_idx=token_to_idx,
        inference_strategy=args.inference_strategy,
        topk=args.topk,
    )
    f1_micro = compute_micro_f1_from_predictions(preds_all, targets_all)
    f1_example = compute_example_f1_from_predictions(preds_all, targets_all)
    f1_macro = compute_macro_f1_from_predictions(preds_all, targets_all)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Test micro-F1:   {f1_micro:.4f}")
    print(f"Test example-F1: {f1_example:.4f}")
    print(f"Test macro-F1:   {f1_macro:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
