"""
Evaluation script for AST-SAT model on OGBG-Code2.

Computes F1 score (micro/macro) and exact-match accuracy on the test set.

Usage:
    python eval.py \
      --hidden-dim 256 \
      --num-layers 6 \
      --num-heads 4 \
      --batch-size 32 \
      --num-vocab 5000 \
      --max-seq-len 5 \
      --use-ast-features \
      --use-directional \
      --use-multiscale \
      --k-values 1 2 3 \
      --path-to-weights checkpoints/experiment-1/ast_sat_step_760000.pt \
      --output-dir eval_outputs \
      --num-predictions-outputted 20

Arguments:
    --dataset-name               Dataset name (default: "ogbg-code2")
    --root                       Data root directory (default: "./data")
    --batch-size                 Batch size for evaluation (default: 32)
    --num-workers                Number of data loader workers (default: 2)
    --num-vocab                  Number of top tokens in vocabulary (default: 5000)
    --max-seq-len                Maximum sequence length for predictions (default: 5)
    --max-nodes                  Filter graphs with more than this many nodes (default: 10000)
    --hidden-dim                 Hidden dimension (default: 512)
    --num-layers                 Number of AST-SAT layers (default: 6)
    --num-heads                  Number of attention heads (default: 8)
    --dropout                    Dropout probability (default: 0.1)
    --global-pool                Global pooling method: mean, add, max (default: "mean")
    --use-ast-features           Use AST positional encodings (flag)
    --use-directional            Use directional GNN layers (flag)
    --use-multiscale             Use multi-scale subgraph extraction (flag)
    --use-type-aware             Use node type-aware attention (flag)
    --k-values                   k values for multi-scale extraction (default: [1, 2, 3])
    --num-node-types             Number of AST node types (default: None)
    --path-to-weights            Path to trained model weights (.pt file) (required)
    --seed                       Random seed (default: 42)
    --device                     Device to use (default: "cuda" if available else "cpu")
    --output-dir                 Directory to save evaluation results (default: "./eval_output")
    --save-predictions           Save all predictions to file (flag)
    --num-predictions-outputted  Number of side-by-side prediction comparisons to save (default: 0)
"""

import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from ogb.graphproppred import PygGraphPropPredDataset
from tqdm import tqdm

from ast_sat import build_ast_sat_for_code2
from ast_utils import compute_ast_features, get_node_type_from_features
from utils import (
    NUM_VOCAB, MAX_SEQ_LEN, MAX_NODES,
    set_seed, get_vocab_mapping, extract_sequences_from_dataset,
    filter_graphs_by_size, encode_batch_targets, decode_arr_to_seq
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate AST-SAT on ogbg-code2")

    # Data
    parser.add_argument("--dataset-name", type=str, default="ogbg-code2")
    parser.add_argument("--root", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)

    # Vocabulary settings (must match training)
    parser.add_argument("--num-vocab", type=int, default=NUM_VOCAB, help="Number of top tokens in vocabulary (must match training)")
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN, help="Maximum sequence length for predictions (must match training)")
    parser.add_argument("--max-nodes", type=int, default=MAX_NODES, help="Filter graphs with more than this many nodes")

    # Model architecture (must match training)
    parser.add_argument("--hidden-dim", type=int, default=512, help="Hidden dimension")
    parser.add_argument("--num-layers", type=int, default=6, help="Number of AST-SAT layers")
    parser.add_argument("--num-heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--global-pool", type=str, default="mean", choices=["mean", "add", "max"])

    # AST-specific features
    parser.add_argument("--use-ast-features", action="store_true", help="Use AST positional encodings")
    parser.add_argument("--use-directional", action="store_true", help="Use directional GNN layers")
    parser.add_argument("--use-multiscale", action="store_true", help="Use multi-scale subgraph extraction")
    parser.add_argument("--use-type-aware", action="store_true", help="Use node type-aware attention")
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 2, 3], help="k values for multi-scale extraction")
    parser.add_argument("--num-node-types", type=int, default=None, help="Number of AST node types (if known)")

    # Evaluation
    parser.add_argument("--path-to-weights", type=str, required=True, help="Path to trained model weights (.pt file)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Output
    parser.add_argument("--output-dir", type=str, default="./eval_output", help="Directory to save evaluation results")
    parser.add_argument("--save-predictions", action="store_true", help="Save predictions to file")
    parser.add_argument("--num-predictions-outputted", type=int, default=0, help="Number of side-by-side prediction comparisons to save (0 to disable)")

    return parser.parse_args()


def build_side_by_side_predictions(
    predictions: List[List[str]],
    targets: List[List[str]],
    num_examples: int
) -> List[Dict]:
    """
    Build side-by-side comparison of predictions vs ground truth.

    Args:
        predictions: List of predicted token sequences
        targets: List of ground truth token sequences
        num_examples: Number of examples to include

    Returns:
        List of dictionaries with prediction comparisons
    """
    num_examples = min(num_examples, len(predictions))
    comparisons = []

    for i in range(num_examples):
        pred_seq = predictions[i]
        target_seq = targets[i]

        # Compute F1 for this example
        f1 = compute_sequence_f1(pred_seq, target_seq)
        exact_match = pred_seq == target_seq

        comparisons.append({
            "example_id": i + 1,
            "ground_truth": target_seq,
            "prediction": pred_seq,
            "f1": f1,
            "exact_match": exact_match
        })

    return comparisons


def compute_sequence_f1(pred_seq: List[str], target_seq: List[str]) -> float:
    """
    Compute F1 score between predicted and target token sequences.
    Following OGB code2 evaluation: F1 = 2 * precision * recall / (precision + recall)
    where precision = |pred ∩ target| / |pred| and recall = |pred ∩ target| / |target|
    """
    pred_set = set(pred_seq)
    target_set = set(target_seq)

    if len(pred_set) == 0 and len(target_set) == 0:
        return 1.0
    if len(pred_set) == 0 or len(target_set) == 0:
        return 0.0

    intersection = pred_set & target_set
    precision = len(intersection) / len(pred_set)
    recall = len(intersection) / len(target_set)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    vocab_size: int,
    vocab2idx: Dict[str, int],
    idx2vocab: List[str],
    max_seq_len: int,
    use_ast_features: bool,
    use_type_aware: bool,
    save_predictions: bool = False
) -> Dict[str, float]:
    """
    Evaluate model on test set using sequence prediction metrics.

    The model outputs [batch, seq_len, vocab_size] logits.
    We take argmax to get predicted token indices, decode to tokens,
    and compute F1/exact-match against target sequences.

    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()

    all_f1_scores = []
    all_exact_matches = []
    all_pred_sequences = []
    all_target_sequences = []

    with torch.no_grad():
        progress_bar = tqdm(loader, desc="Evaluating", ncols=110)

        for batch in progress_bar:
            # Compute AST features if enabled
            if use_ast_features:
                _, depth, child_pos, subtree_size = compute_ast_features(batch, batch_data=True)
            else:
                depth, child_pos, subtree_size = None, None, None

            # Extract node types if using type-aware attention
            if use_type_aware:
                node_types = get_node_type_from_features(batch.x, num_types=10)
            else:
                node_types = None

            # Move batch to device (but keep labels on CPU if they're strings)
            raw_y = batch.y
            batch.y = None
            batch = batch.to(device)
            batch.y = raw_y

            # Move AST features to device
            if depth is not None:
                depth = depth.to(device)
                child_pos = child_pos.to(device)
                subtree_size = subtree_size.to(device)
            if node_types is not None:
                node_types = node_types.to(device)

            # Forward pass - outputs [batch, seq_len, vocab_size]
            logits = model(
                x=batch.x.to(device) if batch.x is not None else None,
                edge_index=batch.edge_index,
                batch=batch.batch,
                edge_attr=batch.edge_attr if hasattr(batch, "edge_attr") else None,
                node_types=node_types,
                depth=depth,
                child_pos=child_pos,
                subtree_size=subtree_size
            )

            # Get predicted token indices: [batch, seq_len]
            pred_indices = logits.argmax(dim=-1).cpu().numpy()

            # Encode targets to same format: [batch, seq_len]
            target_indices = encode_batch_targets(raw_y, vocab2idx, max_seq_len, device).cpu().numpy()

            # Decode and compute metrics for each sample in batch
            batch_size = pred_indices.shape[0]
            for i in range(batch_size):
                # Decode predicted sequence (clips at EOS, filters UNK)
                pred_seq = decode_arr_to_seq(pred_indices[i], idx2vocab)
                target_seq = decode_arr_to_seq(target_indices[i], idx2vocab)

                # Compute F1 score for this sample
                f1 = compute_sequence_f1(pred_seq, target_seq)
                all_f1_scores.append(f1)

                # Check exact match (same tokens in same order)
                exact_match = pred_seq == target_seq
                all_exact_matches.append(exact_match)

                if save_predictions:
                    all_pred_sequences.append(pred_seq)
                    all_target_sequences.append(target_seq)

            # Update progress bar with running metrics
            running_f1 = np.mean(all_f1_scores)
            running_em = np.mean(all_exact_matches)
            progress_bar.set_postfix({"F1": f"{running_f1:.4f}", "EM": f"{running_em:.4f}"})

    # Compute aggregate metrics
    mean_f1 = np.mean(all_f1_scores)
    exact_match_accuracy = np.mean(all_exact_matches)

    metrics = {
        "f1": mean_f1,
        "exact_match_accuracy": exact_match_accuracy,
        "num_samples": len(all_f1_scores)
    }

    results = {
        "metrics": metrics,
    }

    if save_predictions:
        results["predictions"] = all_pred_sequences
        results["targets"] = all_target_sequences

    return results


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)
    print(f"[evaluate] Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load dataset
    print("Loading dataset...")
    dataset = PygGraphPropPredDataset(name=args.dataset_name, root=args.root)
    split_idx = dataset.get_idx_split()
    train_idx = split_idx["train"]
    test_idx = split_idx["test"]

    # Build vocabulary from training data (must match training script exactly)
    print("Building vocabulary from training data...")
    train_sequences = extract_sequences_from_dataset(dataset, train_idx.numpy())
    token_to_idx, id_to_word = get_vocab_mapping(train_sequences, args.num_vocab)
    vocab_size = len(id_to_word)  # num_vocab + 2 (UNK + EOS)

    # Filter test set by graph size (same as training)
    print("Filtering test graphs by size...")
    test_idx_filtered = filter_graphs_by_size(dataset, test_idx.numpy(), args.max_nodes)

    # Determine input dimensions
    sample = dataset[int(test_idx[0])]
    in_channels = int(dataset.num_node_features) if dataset.num_node_features > 0 else None
    edge_dim = sample.edge_attr.size(-1) if hasattr(sample, "edge_attr") and sample.edge_attr is not None else None

    print(f"Input channels: {in_channels}, Edge dim: {edge_dim}")

    # Build model
    print("Building AST-SAT model...")
    model = build_ast_sat_for_code2(
        in_channels=in_channels,
        vocab_size=vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        edge_dim=edge_dim,
        num_node_types=args.num_node_types,
        use_node_embedding=False,
        global_pool=args.global_pool,
        max_seq_len=args.max_seq_len,
        use_ast_positional_encoding=args.use_ast_features,
        use_directional_extraction=args.use_directional,
        use_multiscale=args.use_multiscale,
        use_type_aware_attention=args.use_type_aware,
        k_values=args.k_values if args.use_multiscale else None
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Load weights
    if not os.path.exists(args.path_to_weights):
        raise FileNotFoundError(f"Weights file not found: {args.path_to_weights}")

    print(f"Loading model weights from: {args.path_to_weights}")
    state_dict = torch.load(args.path_to_weights, map_location=device)
    model.load_state_dict(state_dict)
    print("Model weights loaded successfully.")

    # Create test dataloader (using filtered indices)
    test_set = Subset(dataset, test_idx_filtered.tolist())
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    print(f"Test dataset size: {len(test_set)} (after filtering)")

    # Evaluate
    # Enable prediction saving if side-by-side output is requested
    need_predictions = args.save_predictions or args.num_predictions_outputted > 0
    print("Starting evaluation...")
    results = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        vocab_size=vocab_size,
        vocab2idx=token_to_idx,
        idx2vocab=id_to_word,
        max_seq_len=args.max_seq_len,
        use_ast_features=args.use_ast_features,
        use_type_aware=args.use_type_aware,
        save_predictions=need_predictions
    )

    metrics = results["metrics"]

    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Number of samples evaluated: {metrics['num_samples']}")
    print(f"F1 Score:            {metrics['f1']:.4f}")
    print(f"Exact Match Acc:     {metrics['exact_match_accuracy']:.4f}")
    print("=" * 60)

    # Save results to file
    results_path = os.path.join(args.output_dir, "eval_results.json")
    save_data = {
        "metrics": metrics,
        "config": {
            "path_to_weights": args.path_to_weights,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "dropout": args.dropout,
            "num_vocab": args.num_vocab,
            "max_seq_len": args.max_seq_len,
            "max_nodes": args.max_nodes,
            "vocab_size": vocab_size,
            "use_ast_features": args.use_ast_features,
            "use_directional": args.use_directional,
            "use_multiscale": args.use_multiscale,
            "use_type_aware": args.use_type_aware,
            "k_values": args.k_values,
        }
    }

    # Add side-by-side predictions if requested
    if args.num_predictions_outputted > 0 and "predictions" in results:
        save_data["side_by_side_predictions"] = build_side_by_side_predictions(
            results["predictions"],
            results["targets"],
            args.num_predictions_outputted
        )
        print(f"Added {len(save_data['side_by_side_predictions'])} side-by-side prediction comparisons")

    with open(results_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"Results saved to {results_path}")

    # Save predictions if requested
    if args.save_predictions and "predictions" in results:
        predictions_path = os.path.join(args.output_dir, "predictions.json")
        pred_data = {
            "predictions": results["predictions"],
            "targets": results["targets"]
        }
        with open(predictions_path, "w") as f:
            json.dump(pred_data, f, indent=2)
        print(f"Predictions saved to {predictions_path}")


if __name__ == "__main__":
    main()
