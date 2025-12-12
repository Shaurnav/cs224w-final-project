"""
Shared utilities for AST-SAT training and evaluation.

Contains vocabulary building, sequence encoding/decoding, and data filtering
functions following the digraph-transformer approach.
"""

import random
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import torch


# =============================================================================
# Constants (following digraph-transformer approach)
# =============================================================================
NUM_VOCAB = 5000  # Top 5000 tokens
MAX_SEQ_LEN = 5   # Predict up to 5 tokens
MAX_NODES = 1023  # Filter graphs with more nodes
UNK_TOKEN = "__UNK__"
EOS_TOKEN = "__EOS__"


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_vocab_mapping(seq_list: List[List[str]], num_vocab: int) -> Tuple[Dict[str, int], List[str]]:
    """
    Build vocabulary from training sequences.
    Returns vocab2idx and idx2vocab mappings.
    Following digraph-transformer/ogb_utils.py get_vocab_mapping()
    """
    # Count all tokens
    token_counter = Counter()
    for seq in seq_list:
        token_counter.update(seq)

    # Get top num_vocab tokens
    most_common = token_counter.most_common(num_vocab)

    # Build mappings
    vocab2idx = {token: idx for idx, (token, _) in enumerate(most_common)}
    idx2vocab = [token for token, _ in most_common]

    # Add special tokens
    vocab2idx[UNK_TOKEN] = len(vocab2idx)
    vocab2idx[EOS_TOKEN] = len(vocab2idx)
    idx2vocab.append(UNK_TOKEN)
    idx2vocab.append(EOS_TOKEN)

    # Report coverage
    total_count = sum(token_counter.values())
    covered_count = sum(cnt for tok, cnt in most_common)
    coverage = covered_count / total_count if total_count > 0 else 0
    print(f"Vocabulary coverage: {coverage:.2%} ({covered_count:,}/{total_count:,} tokens)")
    print(f"Vocabulary size: {len(vocab2idx)} (top {num_vocab} + UNK + EOS)")

    return vocab2idx, idx2vocab


def encode_seq_to_arr(seq: List[str], vocab2idx: Dict[str, int], max_seq_len: int) -> np.ndarray:
    """
    Encode a sequence of tokens to array of indices.
    Truncates to max_seq_len and pads with EOS.
    Following digraph-transformer/ogb_utils.py encode_seq_to_arr()
    """
    unk_idx = vocab2idx[UNK_TOKEN]
    eos_idx = vocab2idx[EOS_TOKEN]

    # Truncate and encode
    encoded = []
    for token in seq[:max_seq_len]:
        encoded.append(vocab2idx.get(token, unk_idx))

    # Pad with EOS
    while len(encoded) < max_seq_len:
        encoded.append(eos_idx)

    return np.array(encoded, dtype=np.int64)


def decode_arr_to_seq(arr: np.ndarray, idx2vocab: List[str]) -> List[str]:
    """
    Decode array of indices to sequence of tokens.
    Clips at first EOS and filters out UNK tokens.
    Following digraph-transformer/ogb_utils.py decode_arr_to_seq()
    """
    eos_idx = len(idx2vocab) - 1  # EOS is last token
    unk_idx = len(idx2vocab) - 2  # UNK is second to last

    # Find first EOS
    eos_positions = np.where(arr == eos_idx)[0]
    if len(eos_positions) > 0:
        arr = arr[:eos_positions[0]]

    # Filter out UNK tokens (to avoid false positives)
    arr = arr[arr != unk_idx]

    # Decode
    return [idx2vocab[idx] for idx in arr if 0 <= idx < len(idx2vocab)]


def filter_graphs_by_size(dataset, indices: np.ndarray, max_nodes: int, verbose: bool = True) -> np.ndarray:
    """Filter out graphs with more than max_nodes nodes."""
    filtered = []
    for idx in indices:
        if dataset[int(idx)].num_nodes <= max_nodes:
            filtered.append(idx)

    if verbose:
        orig_count = len(indices)
        filtered_count = len(filtered)
        print(f"Graph filtering: {filtered_count:,}/{orig_count:,} graphs kept (max {max_nodes} nodes)")
        if orig_count > 0:
            print(f"  Filtered out: {orig_count - filtered_count:,} graphs ({100*(orig_count-filtered_count)/orig_count:.1f}%)")

    return np.array(filtered)


def extract_sequences_from_dataset(dataset, indices: np.ndarray) -> List[List[str]]:
    """Extract label sequences from dataset for vocabulary building."""
    sequences = []
    for idx in indices:
        data = dataset[int(idx)]
        y = data.y
        if y is None:
            sequences.append([])
            continue

        # Handle different formats
        if isinstance(y, (list, tuple)):
            # Already a list of tokens
            seq = [str(t) for t in y if t is not None]
        elif hasattr(y, 'tolist'):
            # Tensor or numpy array
            flat = y.reshape(-1).tolist()
            seq = [str(t) for t in flat if t is not None and str(t) != '-1']
        else:
            seq = [str(y)]

        sequences.append(seq)

    return sequences


def encode_batch_targets(
    y_batch,
    vocab2idx: Dict[str, int],
    max_seq_len: int,
    device: torch.device
) -> torch.Tensor:
    """
    Encode batch of label sequences to tensor of shape [batch, max_seq_len].
    Following digraph-transformer approach.
    """
    unk_idx = vocab2idx[UNK_TOKEN]
    eos_idx = vocab2idx[EOS_TOKEN]

    batch_encoded = []

    # Handle different input formats
    if isinstance(y_batch, (list, tuple)):
        for y in y_batch:
            if y is None:
                encoded = [eos_idx] * max_seq_len
            elif isinstance(y, (list, tuple)):
                seq = [str(t) for t in y if t is not None]
                encoded = [vocab2idx.get(tok, unk_idx) for tok in seq[:max_seq_len]]
                while len(encoded) < max_seq_len:
                    encoded.append(eos_idx)
            else:
                encoded = [vocab2idx.get(str(y), unk_idx)]
                while len(encoded) < max_seq_len:
                    encoded.append(eos_idx)
            batch_encoded.append(encoded)
    else:
        # Single item or unexpected format
        batch_encoded.append([eos_idx] * max_seq_len)

    return torch.tensor(batch_encoded, dtype=torch.long, device=device)
