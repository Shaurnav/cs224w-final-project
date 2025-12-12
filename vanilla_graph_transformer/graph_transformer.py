"""
Vanilla Graph Transformer.

A graph transformer encoder with:
  - Node encoder (embedding or linear projection)
  - Stacked TransformerConv layers (PyG)
  - PreNorm + Residual + Dropout
  - Global pooling
  - MLP classification head to vocab_size (multi-label)

logits shape: [batch_size, vocab_size]
use this with BCEWithLogitsLoss against multi-hot targets.
"""

from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import TransformerConv, global_mean_pool, global_add_pool, global_max_pool


class NodeEncoder(nn.Module):
    def __init__(
        self,
        in_channels: Optional[int],
        hidden_dim: int,
        num_node_types: Optional[int] = None,
        use_node_embedding: bool = False,
    ) -> None:
        super().__init__()
        self.use_node_embedding = use_node_embedding
        if use_node_embedding:
            if num_node_types is None:
                raise ValueError("num_node_types must be provided when use_node_embedding=True")
            self.embed = nn.Embedding(num_node_types, hidden_dim)
            nn.init.normal_(self.embed.weight, mean=0.0, std=hidden_dim ** -0.5)
            self.proj = None
        else:
            if in_channels is None:
                raise ValueError("in_channels must be provided for linear node encoder")
            self.embed = None
            self.proj = nn.Linear(in_channels, hidden_dim, bias=True)

    def forward(self, x: Optional[Tensor]) -> Tensor:
        if self.use_node_embedding:
            if x is None:
                raise ValueError("x must be provided as LongTensor indices for embedding encoder")
            if x.dtype != torch.long:
                # this is just for
                # cases where x is shape [N, 1]
                #  with dtype long/float containing indices
                x_idx = x.squeeze(-1).long()
            else:
                x_idx = x
            return self.embed(x_idx)
        else:
            if x is None:
                raise ValueError("x must be provided as float features for linear encoder")
            # Some datasets provide integer features; ensure floating dtype for Linear.
            if not torch.is_floating_point(x):
                x = x.float()
            return self.proj(x)


class GraphTransformer(nn.Module):
    """
    Vanilla graph transformer:
      - Node encoder (embedding or linear projection)
      - Stacked TransformerConv layers (PyG)
      - PreNorm + Residual + Dropout
      - Global pooling
      - MLP classification head to vocab_size (multi-label)
    """

    def __init__(
        self,
        in_channels: Optional[int],
        vocab_size: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
        edge_dim: Optional[int] = None,
        num_node_types: Optional[int] = None,
        use_node_embedding: bool = False,
        global_pool: Literal["mean", "add", "max"] = "mean",
    ) -> None:
        super().__init__()

        # Store config values as attributes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout_p = dropout
        self.edge_dim = edge_dim
        self.vocab_size = vocab_size
        self.global_pool_type = global_pool

        if vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.node_encoder = NodeEncoder(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            num_node_types=num_node_types,
            use_node_embedding=use_node_embedding,
        )

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)

        per_head_dim = hidden_dim // num_heads
        for _ in range(num_layers):
            conv = TransformerConv(
                in_channels=hidden_dim,
                out_channels=per_head_dim,
                heads=num_heads,
                dropout=dropout,
                edge_dim=edge_dim,
                beta=False,
                root_weight=True,
            )
            self.layers.append(conv)
            self.norms.append(nn.LayerNorm(hidden_dim))

        if global_pool == "mean":
            self.pool = global_mean_pool
        elif global_pool == "add":
            self.pool = global_add_pool
        elif global_pool == "max":
            self.pool = global_max_pool
        else:
            raise ValueError(f"Unsupported global_pool: {global_pool}")

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, vocab_size),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        x: Optional[Tensor],
        edge_index: Tensor,
        batch: Tensor,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x: Node features. If using embedding encoder, expects LongTensor indices (shape [N] or [N, 1]).
               If using linear encoder, expects FloatTensor (shape [N, in_channels]).
            edge_index: [2, E] COO indices.
            batch: [N] mapping nodes to graph in batch.
            edge_attr: Optional [E, edge_dim] edge features if configured.
        Returns:
            logits: [batch_size, vocab_size]
        """
        h = self.node_encoder(x)

        for conv, norm in zip(self.layers, self.norms):
            h_in = h
            # TransformerConv returns shape [N, heads*out_channels] should be hidden_dim
            if edge_attr is not None and self.edge_dim is not None:
                h = conv(h, edge_index, edge_attr=edge_attr)
            else:
                h = conv(h, edge_index)
            h = self.dropout(F.gelu(h))
            h = norm(h + h_in)

        hg = self.pool(h, batch)  # [B, hidden_dim]
        logits = self.head(hg)     # [B, vocab_size]
        return logits
