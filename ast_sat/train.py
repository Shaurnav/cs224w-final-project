"""
Training script for AST-SAT model on OGBG-Code2.

This script demonstrates how to use the AST-aware SAT model with
computed AST features (depth, child position, subtree size).

Follows the digraph-transformer approach:
- Sequence prediction task (predict up to 5 tokens)
- Vocabulary: top 5000 tokens + UNK + EOS = 5002 classes
- Graph filtering: max 1023 nodes
- Cross-entropy loss per token position

Usage:
    python train.py \
      --hidden-dim 256 \
      --num-layers 6 \
      --num-heads 4 \
      --batch-size 32 \
      --lr 1e-4 \
      --epochs 30 \
      --use-ast-features \
      --use-directional \
      --use-multiscale \
      --k-values 1 2 3 \
      --wandb-entity <your-entity> \
      --wandb-project-name ast-sat \
      --wandb-run-name experiment-1 \
      --steps-to-save-checkpoint 5000
"""

import argparse
import gc
import json
import os
import time
from typing import Optional, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from ogb.graphproppred import PygGraphPropPredDataset

from ast_sat import build_ast_sat_for_code2
from ast_utils import compute_ast_features, get_node_type_from_features
from utils import (
    NUM_VOCAB, MAX_SEQ_LEN, MAX_NODES, UNK_TOKEN, EOS_TOKEN,
    set_seed, get_vocab_mapping, encode_seq_to_arr, decode_arr_to_seq,
    filter_graphs_by_size, extract_sequences_from_dataset, encode_batch_targets
)


def log_memory(tag: str = "") -> None:
    """Log current GPU memory usage for debugging OOM issues."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3
        print(f"[MEM {tag}] Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB, Peak: {max_allocated:.2f}GB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AST-SAT on ogbg-code2")

    # Data
    parser.add_argument("--dataset-name", type=str, default="ogbg-code2")
    parser.add_argument("--root", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)

    # Filtering (following digraph-transformer)
    parser.add_argument("--max-nodes", type=int, default=MAX_NODES, help="Filter graphs with more than this many nodes")
    parser.add_argument("--num-vocab", type=int, default=NUM_VOCAB, help="Number of top tokens to keep in vocabulary")
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN, help="Maximum sequence length for predictions")

    # Model architecture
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

    # Training
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Logging
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-project-name", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)

    # Checkpoint
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--steps-to-save-checkpoint", type=int, default=5000, help="Save checkpoint every N steps")

    return parser.parse_args()


def sequence_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    only_punish_first_eos: bool = False
) -> torch.Tensor:
    """
    Cross-entropy loss for sequence prediction.
    Following digraph-transformer/utils.py softmax_cross_entropy_loss()

    Args:
        logits: [batch, seq_len, num_classes]
        targets: [batch, seq_len] with class indices
        num_classes: vocabulary size
        only_punish_first_eos: if True, mask positions after first EOS

    Returns:
        loss: [batch] per-sample loss
    """
    # logits: [batch, seq_len, num_classes]
    # targets: [batch, seq_len]

    # Compute log softmax
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

    # Gather the log probs for the target classes
    # elem_loss: [batch, seq_len]
    elem_loss = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    if not only_punish_first_eos:
        # Average over sequence positions
        return elem_loss.mean(dim=-1)

    # Mask positions after first EOS token
    eos_idx = num_classes - 1
    eos_mask = (targets == eos_idx).cumsum(dim=-1) < 2
    elem_loss = elem_loss * eos_mask.float()
    return elem_loss.sum(dim=-1) / eos_mask.float().sum(dim=-1).clamp(min=1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    vocab_size: int,
    vocab2idx: Dict[str, int],
    max_seq_len: int,
    use_ast_features: bool,
    use_type_aware: bool,
    grad_clip: float,
    use_wandb: bool,
    wandb_run,
    epoch: int,
    step_offset: int = 0,
    save_dir: str = None,
    run_name: str = None,
    steps_to_save_checkpoint: int = 5000
) -> tuple:
    """Train for one epoch using sequence cross-entropy loss."""
    model.train()
    running_loss = 0.0
    num_batches = 0
    global_step = step_offset

    for batch in loader:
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

        # Forward pass
        optimizer.zero_grad(set_to_none=True)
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

        # Encode targets as sequences [batch, max_seq_len]
        targets = encode_batch_targets(raw_y, vocab2idx, max_seq_len, device)

        # Compute sequence cross-entropy loss
        # logits shape: [batch, max_seq_len, vocab_size]
        loss = sequence_cross_entropy_loss(logits, targets, vocab_size).mean()

        # Backward pass
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        batch_loss = loss.item()
        running_loss += batch_loss
        num_batches += 1
        global_step += 1

        # Cleanup to prevent memory leaks
        del logits, targets, loss
        if depth is not None:
            del depth, child_pos, subtree_size
        if node_types is not None:
            del node_types

        # Periodic CUDA cache clearing
        if num_batches % 100 == 0:
            torch.cuda.empty_cache()

        # Step-level logging (reduced frequency)
        if use_wandb and wandb_run is not None and global_step % 50 == 0:
            wandb_run.log(
                {
                    "epoch": epoch,
                    "train/step": global_step,
                    "train/loss": batch_loss
                },
                step=global_step
            )

        # Log memory and save model every N steps
        if global_step % steps_to_save_checkpoint == 0:
            log_memory(f"step {global_step}")
            if save_dir is not None and run_name is not None:
                os.makedirs(os.path.join(save_dir, run_name), exist_ok=True)
                checkpoint_path = os.path.join(save_dir, run_name, f"ast_sat_step_{global_step}.pt")
                torch.save(model.state_dict(), checkpoint_path)
                print(f"Step {global_step} | loss={batch_loss:.4f} | Checkpoint saved to {checkpoint_path}")

    avg_loss = running_loss / max(1, num_batches)
    return avg_loss, global_step


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Initialize wandb if requested
    use_wandb = args.wandb_project_name is not None
    if use_wandb:
        try:
            import wandb
            wandb.init(
                entity=args.wandb_entity,
                project=args.wandb_project_name,
                name=args.wandb_run_name,
                config=vars(args)
            )
        except Exception as e:
            print(f"Warning: W&B initialization failed: {e}")
            use_wandb = False
            wandb = None
    else:
        wandb = None

    # Load dataset
    print("Loading dataset...")
    t0 = time.time()
    dataset = PygGraphPropPredDataset(name=args.dataset_name, root=args.root)
    split_idx = dataset.get_idx_split()
    train_idx = np.array(split_idx["train"])
    valid_idx = np.array(split_idx["valid"])
    test_idx = np.array(split_idx["test"])
    print(f"Dataset loaded in {time.time() - t0:.2f}s")
    print(f"  Original splits: train={len(train_idx):,}, valid={len(valid_idx):,}, test={len(test_idx):,}")

    # Filter graphs by size (following digraph-transformer)
    print(f"\nFiltering graphs with max {args.max_nodes} nodes...")
    t0 = time.time()
    train_idx = filter_graphs_by_size(dataset, train_idx, args.max_nodes)
    valid_idx = filter_graphs_by_size(dataset, valid_idx, args.max_nodes)
    test_idx = filter_graphs_by_size(dataset, test_idx, args.max_nodes)
    print(f"Filtering completed in {time.time() - t0:.2f}s")

    # Build vocabulary from training data (following digraph-transformer)
    print(f"\nBuilding vocabulary from training data (top {args.num_vocab} tokens)...")
    t0 = time.time()
    train_sequences = extract_sequences_from_dataset(dataset, train_idx)
    vocab2idx, idx2vocab = get_vocab_mapping(train_sequences, args.num_vocab)
    vocab_size = len(vocab2idx)
    print(f"Vocabulary built in {time.time() - t0:.2f}s")

    # Determine input dimensions
    sample = dataset[int(train_idx[0])]
    in_channels = int(dataset.num_node_features) if dataset.num_node_features > 0 else None
    edge_dim = sample.edge_attr.size(-1) if hasattr(sample, "edge_attr") and sample.edge_attr is not None else None

    print(f"\nModel config:")
    print(f"  Input channels: {in_channels}, Edge dim: {edge_dim}")
    print(f"  Vocab size: {vocab_size}, Max seq len: {args.max_seq_len}")
    log_memory("after dataset load")

    # Build model - now outputs [batch, max_seq_len, vocab_size] for sequence prediction
    print("\nBuilding AST-SAT model...")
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
        use_ast_positional_encoding=args.use_ast_features,
        use_directional_extraction=args.use_directional,
        use_multiscale=args.use_multiscale,
        use_type_aware_attention=args.use_type_aware,
        k_values=args.k_values if args.use_multiscale else None,
        max_seq_len=args.max_seq_len  # For sequence prediction output
    ).to(args.device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    log_memory("after model creation")

    # Optimizer (no BCEWithLogitsLoss - using sequence cross-entropy instead)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    log_memory("after optimizer creation")

    # Data loaders
    train_set = Subset(dataset, train_idx.tolist())
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    # Training loop
    print("\nStarting training...")
    print(f"  Using sequence cross-entropy loss (following digraph-transformer)")
    print(f"  Predicting {args.max_seq_len} tokens per graph")
    log_memory("before training")
    train_global_step = 0

    for epoch in range(1, args.epochs + 1):
        log_memory(f"epoch {epoch} start")
        train_loss, train_global_step = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=torch.device(args.device),
            vocab_size=vocab_size,
            vocab2idx=vocab2idx,
            max_seq_len=args.max_seq_len,
            use_ast_features=args.use_ast_features,
            use_type_aware=args.use_type_aware,
            grad_clip=args.grad_clip,
            use_wandb=use_wandb,
            wandb_run=wandb,
            epoch=epoch,
            step_offset=train_global_step,
            save_dir=args.save_dir,
            run_name=args.wandb_run_name,
            steps_to_save_checkpoint=args.steps_to_save_checkpoint
        )

        # Log metrics
        if use_wandb:
            wandb.log({"epoch": epoch, "train/loss": train_loss})

        print(f"Epoch {epoch:03d} | train={train_loss:.4f}")

        # End-of-epoch cleanup
        gc.collect()
        torch.cuda.empty_cache()
        log_memory(f"epoch {epoch} end")

    # Save final model and vocabulary
    save_path = os.path.join(args.save_dir, args.wandb_run_name)
    os.makedirs(save_path, exist_ok=True)

    final_path = os.path.join(save_path, "ast_sat_final.pt")
    torch.save(model.state_dict(), final_path)

    # Save vocabulary for evaluation
    vocab_path = os.path.join(save_path, "vocab.json")
    with open(vocab_path, "w") as f:
        json.dump({"vocab2idx": vocab2idx, "idx2vocab": idx2vocab}, f)

    print(f"\nTraining complete!")
    print(f"Model saved to {final_path}")
    print(f"Vocabulary saved to {vocab_path}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
