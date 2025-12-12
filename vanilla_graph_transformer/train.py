"""
Training script for Vanilla Graph Transformer on OGBG-Code2.

This script trains a Graph Transformer model using multi-label sub-token prediction
with BCEWithLogitsLoss.

Usage:
    python train.py \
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
        --epochs 20 \
        --lr 0.001 \
        --weight-decay 1e-4 \
        --grad-clip 1.0 \
        --seed 42 \
        --device cuda \
        --wandb-entity <your-entity> \
        --wandb-project-name cs224w \
        --wandb-run-name experiment-1
"""

import argparse
import json
import os
import random
from typing import Optional, Tuple, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from ogb.graphproppred import PygGraphPropPredDataset

from graph_transformer import build_graph_transformer_for_code2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GraphTransformer on ogbg-code2 with W&B logging")
    # Data / loader
    parser.add_argument("--dataset-name", type=str, default="ogbg-code2", help="OGB dataset name")
    parser.add_argument("--root", type=str, default="./data", help="Dataset root directory")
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
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    # Model
    parser.add_argument("--hidden-dim", type=int, default=256, help="Transformer hidden dimension")
    parser.add_argument("--num-layers", type=int, default=4, help="Number of TransformerConv layers")
    parser.add_argument("--num-heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability")
    parser.add_argument("--global-pool", type=str, default="mean", choices=["mean", "add", "max"], help="Global pooling")
    parser.add_argument("--use-path-attention", action="store_true", help="Restrict attention to DAG paths")
    parser.add_argument("--path-direction", type=str, default="ancestors", choices=["ancestors", "descendants"], help="Path attention direction")
    # Train
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Max grad norm (0 to disable)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    # W&B
    parser.add_argument("--wandb-entity", type=str, default=None, help="Weights & Biases entity")
    parser.add_argument("--wandb-project-name", type=str, default=None, help="Weights & Biases project name")
    parser.add_argument("--wandb-run-name", type=str, default=None, help="Weights & Biases run name")
    # Checkpoint
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    return parser.parse_args()


def load_vocab(word_to_id_path: str, id_to_word_path: Optional[str]) -> Tuple[Dict[str, int], List[str]]:
    """
    Load vocabulary mapping from files. Supports:
      - word_to_id: JSON dict {token: id}
      - id_to_word: JSON dict {id: token} with id as str/int, or a JSON list [token0, token1, ...]
    If id_to_word_path is missing or inconsistent, it is derived from word_to_id.
    """
    if not os.path.exists(word_to_id_path):
        raise FileNotFoundError(f"word_to_id file not found: {word_to_id_path}")
    with open(word_to_id_path, "r", encoding="utf-8") as f:
        word_to_id_raw = json.load(f)
    if not isinstance(word_to_id_raw, dict):
        raise ValueError("vocab.json must be a JSON object mapping token -> id")
    # Normalize ids to int
    word_to_id: Dict[str, int] = {}
    for tok, idx in word_to_id_raw.items():
        try:
            word_to_id[str(tok)] = int(idx)
        except Exception as e:
            raise ValueError(f"Invalid id in vocab for token '{tok}': {idx}") from e

    id_to_word: List[str] = []
    id_to_word_loaded = False
    if id_to_word_path and os.path.exists(id_to_word_path):
        with open(id_to_word_path, "r", encoding="utf-8") as f:
            rev = json.load(f)
        if isinstance(rev, list):
            id_to_word = [str(t) if t is not None else "" for t in rev]
            id_to_word_loaded = True
        elif isinstance(rev, dict):
            # Keys may be str ids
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
    # Derive id_to_word if not loaded or inconsistent
    if not id_to_word_loaded:
        max_id = max(word_to_id.values()) if word_to_id else -1
        id_to_word = [""] * (max_id + 1)
        for w, i in word_to_id.items():
            if 0 <= i < len(id_to_word):
                id_to_word[i] = w
    return word_to_id, id_to_word


def to_multi_hot(y_batch, vocab_size: int, device: torch.device, token_to_idx: Optional[Dict[str, int]] = None) -> torch.Tensor:
    """
    Convert a batch of labels to multi-hot targets [B, V].
    Supports:
      - y_batch as a Python list of lists of token strings (with token_to_idx mapping)
      - y_batch as a padded batch of sub-token indices [B, L] (with -1 padding)
    """
    # If using string tokens (preferred for ogbg-code2)
    if token_to_idx is not None:
        if isinstance(y_batch, torch.Tensor):
            # Convert numeric tensor to list of string tokens via str()
            if y_batch.dim() == 1:
                y_batch = [str(int(t)) for t in y_batch.tolist() if int(t) >= 0]
            else:
                y_batch = [[str(int(t)) for t in row.tolist() if int(t) >= 0] for row in y_batch]
        # Now expect list or list-of-lists of strings
        if isinstance(y_batch, (list, tuple)):
            # Normalize to list-of-lists
            if len(y_batch) > 0 and not isinstance(y_batch[0], (list, tuple, np.ndarray, torch.Tensor)):
                y_batch = [y_batch]  # single example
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

    # Case 1: Tensor input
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

    # Case 2: List input (list of lists)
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

    # Fallback: empty
    return torch.zeros(0, vocab_size, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate(model: nn.Module,
             loader: DataLoader,
             loss_fn: nn.Module,
             device: torch.device,
             vocab_size: int,
             use_edge_attr: bool) -> float:
    model.eval()
    running_loss = 0.0
    num_batches = 0
    for batch in loader:
        batch = batch.to(device)
        logits = model(
            x=getattr(batch, "x", None),
            edge_index=batch.edge_index,
            batch=batch.batch,
            edge_attr=batch.edge_attr if (use_edge_attr and hasattr(batch, "edge_attr")) else None,
        )
        targets = to_multi_hot(batch.y, vocab_size=vocab_size, device=device)
        loss = loss_fn(logits, targets)
        running_loss += float(loss.item())
        num_batches += 1
    return running_loss / max(1, num_batches)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Optional Weights & Biases init
    use_wandb = args.wandb_project_name is not None and args.wandb_project_name != ""
    if use_wandb:
        try:
            import wandb
            wandb.init(
                entity=args.wandb_entity,
                project=args.wandb_project_name,
                name=args.wandb_run_name,
                config={
                    "dataset": args.dataset_name,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "num_heads": args.num_heads,
                    "dropout": args.dropout,
                    "global_pool": args.global_pool,
                    "use_path_attention": args.use_path_attention,
                    "path_direction": args.path_direction,
                    "seed": args.seed,
                },
            )
        except Exception as e:
            print(f"Warning: failed to initialize Weights & Biases: {e}")
            use_wandb = False
            wandb = None
    else:
        wandb = None

    # Data
    dataset = PygGraphPropPredDataset(name=args.dataset_name, root=args.root)
    split_idx = dataset.get_idx_split()
    train_idx = split_idx["train"]
    valid_idx = split_idx["valid"]

    # Determine model I/O dims
    in_channels: Optional[int] = int(dataset.num_node_features) if getattr(dataset, "num_node_features", 0) > 0 else None
    # Edge features (optional)
    sample0 = dataset[int(train_idx[0])]
    edge_dim: Optional[int] = sample0.edge_attr.size(-1) if hasattr(sample0, "edge_attr") and sample0.edge_attr is not None else None
    use_edge_attr = edge_dim is not None
    # Load vocabulary from files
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

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train components
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    # Dataloaders
    train_set = Subset(dataset, train_idx.tolist())
    valid_set = Subset(dataset, valid_idx.tolist())
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        running_loss = 0.0
        num_batches = 0
        for batch in train_loader:
            batch = batch.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                x=getattr(batch, "x", None),
                edge_index=batch.edge_index,
                batch=batch.batch,
                edge_attr=batch.edge_attr if (use_edge_attr and hasattr(batch, "edge_attr")) else None,
            )
            targets = to_multi_hot(batch.y, vocab_size=vocab_size, device=torch.device(args.device), token_to_idx=token_to_idx)
            loss = loss_fn(logits, targets)
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()
            running_loss += float(loss.item())
            num_batches += 1
        train_loss = running_loss / max(1, num_batches)

        # Validate
        val_loss = evaluate(
            model=model,
            loader=valid_loader,
            loss_fn=loss_fn,
            device=torch.device(args.device),
            vocab_size=vocab_size,
            use_edge_attr=use_edge_attr,
        )

        # Track
        if use_wandb:
            wandb.log({"epoch": epoch, "train/loss": train_loss, "val/loss": val_loss})

        # Simple best tracking
        improved = val_loss < best_val
        if improved:
            best_val = val_loss

        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | best_val={best_val:.4f}")

    # Save final model weights
    os.makedirs(args.save_dir, exist_ok=True)
    final_path = os.path.join(args.save_dir, "model_final.pt")
    try:
        torch.save(model.state_dict(), final_path)
        print(f"Saved final weights to {final_path}")
    except Exception as e:
        print(f"Warning: failed to save final weights to {final_path}: {e}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
