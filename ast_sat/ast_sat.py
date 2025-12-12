"""
AST-Aware Structure-Aware Transformer (AST-SAT)

An improved SAT++ variant specifically designed for Abstract Syntax Tree (AST) graphs
without relying on Magnetic Laplacian encodings. Implements several modifications:

1. AST-specific positional encodings (depth, child position, subtree size)
2. Directional subgraph extraction (parent/child aware)
3. Node type-aware attention mechanism
4. Multi-scale subgraph extraction
5. Hierarchical pooling strategies

References:
- Structure-Aware Transformer (Chen et al., ICML 2022)
- Transformers Meet Directed Graphs (Geisler et al., ICML 2023)
"""

import math
from dataclasses import dataclass
from typing import Literal, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import MessagePassing, global_mean_pool, global_add_pool, global_max_pool
from torch_geometric.utils import k_hop_subgraph, degree


def create_batch_attention_mask(batch: Tensor) -> Tensor:
    """
    Since we're training in "full" grpah batches, we have to 
    create these 'block-diagonal' attention masks where nodes only 
    attend within their graph.

    Args:
        batch: [N] tensor; batch[i] indicates which graph node i belongs to

    Returns:
        [N, N] boolean mask where mask[i,j] = True if nodes i,j are in the same graph
    """
    return batch.unsqueeze(0) == batch.unsqueeze(1)


@dataclass
class ASTSATConfig:
    """Configuration for AST-SAT model"""
    in_channels: Optional[int]
    hidden_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    dropout: float = 0.1
    edge_dim: Optional[int] = None
    vocab_size: int = 0  # output dimension for token prediction
    num_node_types: Optional[int] = None  # number of different node types in the AST
    use_node_embedding: bool = False
    global_pool: Literal["mean", "add", "max", "hierarchical"] = "mean"
    
    max_seq_len: int = 5  # predict up to 5 tokens; this pruning was done in SAT
    
    use_ast_positional_encoding: bool = True
    max_depth: int = 50  # maximum AST depth
    max_child_position: int = 20  # maximum child position

    # Directional subgraphs
    use_directional_extraction: bool = True
    subgraph_k: int = 3  # k-hop neighborhood size

    # Multi-scale subgraphs
    # k_values here refer list of k-hop values for 
    use_multiscale: bool = True
    k_values: List[int] = None  # if None, defaults to [1, 2, 3]

    # Node type-aware attention
    use_type_aware_attention: bool = True


class ASTPositionalEncoding(nn.Module):
    """
    Positional encodings meant to capture AST properties:
    - Tree depth (distance from root)
    - Child position (order among siblings)
    - Subtree size (number of descendants)
    """

    def __init__(self, hidden_dim: int, max_depth: int = 50, max_child_pos: int = 20):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Allocate dimensions to different encoding types
        depth_dim = hidden_dim // 3
        child_dim = hidden_dim // 3
        size_dim = hidden_dim - depth_dim - child_dim

        # Learned embeddings for depth and child position
        self.depth_encoder = nn.Embedding(max_depth, depth_dim)
        self.child_pos_encoder = nn.Embedding(max_child_pos, child_dim)

        # MLP for subtree size (continuous value)
        self.subtree_size_mlp = nn.Sequential(
            nn.Linear(1, size_dim),
            nn.ReLU(),
            nn.Linear(size_dim, size_dim)
        )

    def forward(
        self,
        depth: Optional[Tensor] = None,
        child_pos: Optional[Tensor] = None,
        subtree_size: Optional[Tensor] = None
    ) -> Tensor:
        """
        final encoding is the concatenation of these 'sub-encodings'

        Args:
            depth: [N] LongTensor of tree depths (0 for root)
            child_pos: [N] LongTensor of child positions (0 for first child)
            subtree_size: [N] FloatTensor of subtree sizes (log-scaled)

        Returns:
            [N, hidden_dim] positional encoding tensor
        """
        encodings = []

        if depth is not None:
            depth_clamped = torch.clamp(depth, 0, self.depth_encoder.num_embeddings - 1)
            encodings.append(self.depth_encoder(depth_clamped))
        else:
            encodings.append(torch.zeros(1, self.hidden_dim // 3, device=self.depth_encoder.weight.device))

        if child_pos is not None:
            child_clamped = torch.clamp(child_pos, 0, self.child_pos_encoder.num_embeddings - 1)
            encodings.append(self.child_pos_encoder(child_clamped))
        else:
            encodings.append(torch.zeros(1, self.hidden_dim // 3, device=self.depth_encoder.weight.device))

        if subtree_size is not None:
            # Joy note: betteer to use logscale here since few nodes might have MASSIVE subtrees...
            size_scaled = torch.log1p(subtree_size).unsqueeze(-1)
            encodings.append(self.subtree_size_mlp(size_scaled))
        else:
            size_dim = self.hidden_dim - 2 * (self.hidden_dim // 3)
            encodings.append(torch.zeros(1, size_dim, device=self.depth_encoder.weight.device))

        return torch.cat(encodings, dim=-1)


class DirectionalGNNLayer(MessagePassing):
    """
    GNN layer with separate message passing for parent->child and child->parent directions.
    We think this should be useful in ASTs where semantics flow from the 
    bottom-up (evaluation) and 'context/scope' flows top-down.
    """

    def __init__(self, in_channels: int, out_channels: int, edge_dim: Optional[int] = None):
        super().__init__(aggr='add')
        self.in_channels = in_channels
        self.out_channels = out_channels

        # direction based message passing
        self.lin_down = nn.Linear(in_channels, out_channels)  # parent -> child
        self.lin_up = nn.Linear(in_channels, out_channels)    # child -> parent
        self.lin_self = nn.Linear(in_channels, out_channels)  # self-loop

        if edge_dim is not None:
            self.edge_encoder = nn.Linear(edge_dim, out_channels)
        else:
            self.edge_encoder = None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_down.weight)
        nn.init.xavier_uniform_(self.lin_up.weight)
        nn.init.xavier_uniform_(self.lin_self.weight)
        if self.edge_encoder is not None:
            nn.init.xavier_uniform_(self.edge_encoder.weight)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None
    ) -> Tensor:
        """
        Args:
            x: [N, in_channels] node features
            edge_index: [2, E] edge indices
            edge_attr: [E, edge_dim] optional edge features

        Returns:
            [N, out_channels] updated node features
        """
        # self loop
        out = self.lin_self(x)

        # (parent -> child, original direction), downward
        out_down = self.propagate(edge_index, x=self.lin_down(x), edge_attr=edge_attr)

        # (child -> parent, reversed direction), upward
        edge_index_reversed = edge_index.flip(0)
        out_up = self.propagate(edge_index_reversed, x=self.lin_up(x), edge_attr=edge_attr)

        return out + out_down + out_up

    def message(self, x_j: Tensor, edge_attr: Optional[Tensor] = None) -> Tensor:
        """Compute messages from source nodes"""
        if edge_attr is not None and self.edge_encoder is not None:
            return x_j + self.edge_encoder(edge_attr)
        return x_j


class MultiScaleSubgraphExtractor(nn.Module):
    """
    The idea here is that we combine features at multiple scales (k-hop neighborhoods).
    For example witth (k=1) and (k=3,5) this should capture local and global information
    
    Nidhish: Why can't we use LightGCN E^~ method for multiscale diffusion?
    """

    def __init__(
        self,
        hidden_dim: int,
        k_values: List[int] = None,
        use_directional: bool = True,
        edge_dim: Optional[int] = None
    ):
        super().__init__()
        if k_values is None:
            k_values = [1, 2, 3]
        self.k_values = k_values
        self.use_directional = use_directional

        # each scale has its own GNN! Nothing super fancy, 
        # if use_directional isn't here then subgraphs are just 
        # simple lin layers!
        if use_directional:
            self.gnns = nn.ModuleList([
                DirectionalGNNLayer(hidden_dim, hidden_dim, edge_dim)
                for _ in k_values
            ])
        else:
            self.gnns = nn.ModuleList([
                nn.Linear(hidden_dim, hidden_dim)  
                for _ in k_values
            ])

        # v simple scaled module for each scale; concatenated to K [K * hidden_dim, K]
        # should we be using pairwise SDPA here?
        self.scale_attention = nn.Sequential(
            nn.Linear(len(k_values) * hidden_dim, len(k_values)),
            nn.Softmax(dim=-1)
        )

        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in k_values
        ])

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Tensor,
        edge_attr: Optional[Tensor] = None
    ) -> Tensor:
        """
        Args:
            x: [N, hidden_dim] node features
            edge_index: [2, E] edge indices
            batch: [N] batch assignment
            edge_attr: [E, edge_dim] optional edge features

        Returns:
            [N, hidden_dim] multi-scale structural features
        """
        representations = []

        for k, gnn, bn in zip(self.k_values, self.gnns, self.batch_norms):
            h_k = x
            
            # defuses k times for k-hop neighborhood
            for _ in range(k):
                h_k = gnn(h_k, edge_index, edge_attr)
                h_k = F.relu(h_k)
            h_k = bn(h_k)
            representations.append(h_k)

        h_all = torch.stack(representations, dim=1)  # [N, num_scales, D]

        # attn
        h_concat = h_all.view(h_all.size(0), -1)  # [N, num_scales * D]
        scale_weights = self.scale_attention(h_concat)  # [N, num_scales]

        # attn sum at the end (pool/aggr)
        scale_weights = scale_weights.unsqueeze(-1)  # [N, num_scales, 1]
        h_combined = (h_all * scale_weights).sum(dim=1)  # [N, D]

        return h_combined


class TypeAwareAttention(nn.Module):
    """
    Since our AST is a "typed" graph (e.g., FunctionDef, Call, BinOp)
    we can try to attened to leverage attending over these features...
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_node_types: Optional[int] = None,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.num_node_types = num_node_types

        # initialize QKV matrices...
        if num_node_types is not None:
            self.q_proj = nn.ModuleList([
                nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)
            ])
            self.k_proj = nn.ModuleList([
                nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)
            ])
            self.v_proj = nn.ModuleList([
                nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)
            ])

            self.type_bias = nn.Parameter(torch.zeros(num_node_types, num_node_types))
        else:
            self.q_proj_default = nn.Linear(hidden_dim, hidden_dim)
            self.k_proj_default = nn.Linear(hidden_dim, hidden_dim)
            self.v_proj_default = nn.Linear(hidden_dim, hidden_dim)

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self):
        if self.num_node_types is not None:
            for proj in self.q_proj + self.k_proj + self.v_proj:
                nn.init.xavier_uniform_(proj.weight)
                if proj.bias is not None:
                    nn.init.zeros_(proj.bias)
        else:
            nn.init.xavier_uniform_(self.q_proj_default.weight)
            nn.init.xavier_uniform_(self.k_proj_default.weight)
            nn.init.xavier_uniform_(self.v_proj_default.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        node_types: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None
    ) -> Tensor:
        """
        Args:
            query: [N, hidden_dim] query features
            key: [N, hidden_dim] key features
            value: [N, hidden_dim] value features
            node_types: [N] LongTensor of node type indices
            attn_mask: [N, N] optional attention mask

        Returns:
            [N, hidden_dim] attended features
        """
        N = query.size(0)

        # construct qkv based on number of node types
        if node_types is not None and self.num_node_types is not None:
            Q = torch.zeros(N, self.hidden_dim, device=query.device)
            K = torch.zeros(N, self.hidden_dim, device=key.device)
            V = torch.zeros(N, self.hidden_dim, device=value.device)

            for t in range(self.num_node_types):
                mask = (node_types == t)
                if mask.any():
                    Q[mask] = self.q_proj[t](query[mask])
                    K[mask] = self.k_proj[t](key[mask])
                    V[mask] = self.v_proj[t](value[mask])
        else:
            Q = self.q_proj_default(query)
            K = self.k_proj_default(key)
            V = self.v_proj_default(value)

        # multi-head attention reshaping to keep head as "primary"
        Q = Q.view(N, self.num_heads, self.head_dim).transpose(0, 1)  # [H, N, D//H]
        K = K.view(N, self.num_heads, self.head_dim).transpose(0, 1)
        V = V.view(N, self.num_heads, self.head_dim).transpose(0, 1)

        # SDPA pairwise attention
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [H, N, N]

        # add attn_scores and learned type_biases per type
        if node_types is not None and self.num_node_types is not None:
            type_bias_matrix = self.type_bias[node_types][:, node_types]  # [N, N]
            attn_scores = attn_scores + type_bias_matrix.unsqueeze(0)

        # if there's an attention mask batch them tg
        if attn_mask is not None:
            attn_scores = attn_scores.masked_fill(attn_mask == 0, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # attention x V
        attn_output = torch.matmul(attn_weights, V)  # [H, N, D//H]

        # concat pool
        attn_output = attn_output.transpose(0, 1).contiguous().view(N, self.hidden_dim)

        # projection
        output = self.out_proj(attn_output)

        return output


class ASTSATLayer(nn.Module):
    """
    Single layer of AST-SAT combining:
    - Multi-scale subgraph extraction for structure-aware features
    - Type-aware self-attention
    - Residual connections and layer normalization
    """

    def __init__(self, config: ASTSATConfig):
        super().__init__()
        self.config = config

        # Multi-scale subgraph extractor for structure-aware Q/K
        if config.use_multiscale:
            k_values = config.k_values if config.k_values is not None else [1, 2, 3]
            self.structure_extractor = MultiScaleSubgraphExtractor(
                hidden_dim=config.hidden_dim,
                k_values=k_values,
                use_directional=config.use_directional_extraction,
                edge_dim=config.edge_dim
            )
        else:
            # Fallback to simple directional GNN
            self.structure_extractor = DirectionalGNNLayer(
                in_channels=config.hidden_dim,
                out_channels=config.hidden_dim,
                edge_dim=config.edge_dim
            )

        # Type-aware attention
        self.attention = TypeAwareAttention(
            hidden_dim=config.hidden_dim,
            num_heads=config.num_heads,
            num_node_types=config.num_node_types if config.use_type_aware_attention else None,
            dropout=config.dropout
        )

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim * 4, config.hidden_dim),
            nn.Dropout(config.dropout)
        )

        # Layer norms
        self.norm1 = nn.LayerNorm(config.hidden_dim)
        self.norm2 = nn.LayerNorm(config.hidden_dim)

        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Tensor,
        node_types: Optional[Tensor] = None,
        edge_attr: Optional[Tensor] = None
    ) -> Tensor:
        """
        Args:
            x: [N, hidden_dim] node features
            edge_index: [2, E] edge indices
            batch: [N] batch assignment
            node_types: [N] optional node type indices
            edge_attr: [E, edge_dim] optional edge features

        Returns:
            [N, hidden_dim] updated node features
        """
        # Extract structure-aware features for keys
        if self.config.use_multiscale:
            struct_features = self.structure_extractor(x, edge_index, batch, edge_attr)
        else:
            struct_features = self.structure_extractor(x, edge_index, edge_attr)

        # Self-attention with residual connection
        # Create batch mask so nodes only attend within their own graph
        attn_mask = create_batch_attention_mask(batch)

        x_norm = self.norm1(x)
        attn_output = self.attention(
            query=x_norm,
            key=struct_features,
            value=x_norm,
            node_types=node_types,
            attn_mask=attn_mask
        )
        x = x + self.dropout(attn_output)

        # Feed-forward with residual connection
        x = x + self.ffn(self.norm2(x))

        return x


class ASTSAT(nn.Module):
    """
    AST-Aware Structure-Aware Transformer for code understanding tasks.

    Specifically designed for OGBG-Code2 function name prediction from AST graphs.
    Combines multiple improvements over vanilla SAT++:
    - AST-specific positional encodings
    - Directional message passing
    - Multi-scale structural features
    - Node type-aware attention
    """

    def __init__(self, config: ASTSATConfig):
        super().__init__()
        self.config = config

        if config.vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")

        # Node encoder (linear or embedding-based)
        if config.use_node_embedding:
            if config.num_node_types is None:
                raise ValueError("num_node_types required for embedding encoder")
            self.node_encoder = nn.Embedding(config.num_node_types, config.hidden_dim)
            nn.init.normal_(self.node_encoder.weight, mean=0.0, std=config.hidden_dim ** -0.5)
        else:
            if config.in_channels is None:
                raise ValueError("in_channels required for linear encoder")
            self.node_encoder = nn.Linear(config.in_channels, config.hidden_dim)

        # AST positional encoding
        if config.use_ast_positional_encoding:
            self.pos_encoder = ASTPositionalEncoding(
                hidden_dim=config.hidden_dim,
                max_depth=config.max_depth,
                max_child_pos=config.max_child_position
            )
            self.pos_projection = nn.Linear(config.hidden_dim * 2, config.hidden_dim)
        else:
            self.pos_encoder = None

        # Stack of AST-SAT layers
        self.layers = nn.ModuleList([
            ASTSATLayer(config) for _ in range(config.num_layers)
        ])

        # Global pooling
        if config.global_pool == "mean":
            self.pool = global_mean_pool
        elif config.global_pool == "add":
            self.pool = global_add_pool
        elif config.global_pool == "max":
            self.pool = global_max_pool
        else:
            raise ValueError(f"Unsupported pooling: {config.global_pool}")

        # Sequence prediction head (following digraph-transformer)
        # Outputs [batch, max_seq_len, vocab_size] for sequence prediction
        self.max_seq_len = config.max_seq_len

        # Shared feature transformation
        self.head_transform = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

        # Separate output head for each token position (like digraph-transformer)
        self.token_heads = nn.ModuleList([
            nn.Linear(config.hidden_dim, config.vocab_size)
            for _ in range(config.max_seq_len)
        ])

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize parameters"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        x: Optional[Tensor],
        edge_index: Tensor,
        batch: Tensor,
        edge_attr: Optional[Tensor] = None,
        node_types: Optional[Tensor] = None,
        depth: Optional[Tensor] = None,
        child_pos: Optional[Tensor] = None,
        subtree_size: Optional[Tensor] = None
    ) -> Tensor:
        """
        Args:
            x: [N, in_channels] or [N] node features/indices
            edge_index: [2, E] edge indices
            batch: [N] batch assignment
            edge_attr: [E, edge_dim] optional edge features
            node_types: [N] optional AST node type indices
            depth: [N] optional tree depth for each node
            child_pos: [N] optional child position for each node
            subtree_size: [N] optional subtree size for each node

        Returns:
            [batch_size, max_seq_len, vocab_size] logits for sequence prediction
        """
        # Encode nodes
        if self.config.use_node_embedding:
            if x is None or x.dtype != torch.long:
                raise ValueError("x must be LongTensor indices for embedding encoder")
            h = self.node_encoder(x if x.dim() == 1 else x.squeeze(-1))
        else:
            if x is None:
                raise ValueError("x must be provided for linear encoder")
            if not torch.is_floating_point(x):
                x = x.float()
            h = self.node_encoder(x)

        # Add AST positional encodings
        if self.pos_encoder is not None:
            pos_enc = self.pos_encoder(depth, child_pos, subtree_size)
            h_combined = torch.cat([h, pos_enc], dim=-1)
            h = self.pos_projection(h_combined)

        # Apply AST-SAT layers
        for layer in self.layers:
            h = layer(h, edge_index, batch, node_types, edge_attr)

        # Global pooling
        h_graph = self.pool(h, batch)  # [batch_size, hidden_dim]

        # Shared transformation
        h_transformed = self.head_transform(h_graph)  # [batch_size, hidden_dim]

        # Predict each token position separately (following digraph-transformer)
        # Each position has its own linear head
        token_logits = []
        for head in self.token_heads:
            token_logits.append(head(h_transformed))  # [batch_size, vocab_size]

        # Stack to [batch_size, max_seq_len, vocab_size]
        logits = torch.stack(token_logits, dim=1)

        return logits


def build_ast_sat_for_code2(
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
    use_ast_positional_encoding: bool = True,
    use_directional_extraction: bool = True,
    use_multiscale: bool = True,
    use_type_aware_attention: bool = True,
    k_values: List[int] = None,
    max_seq_len: int = 5
) -> ASTSAT:
    """
    Convenience factory for building AST-SAT model for OGBG-Code2.

    Following digraph-transformer approach:
    - Outputs [batch, max_seq_len, vocab_size] for sequence prediction
    - Default max_seq_len=5 (predict up to 5 tokens)
    - Default vocab_size=5002 (top 5000 + UNK + EOS)

    Example usage:
        model = build_ast_sat_for_code2(
            in_channels=dataset.num_node_features,
            vocab_size=5002,
            hidden_dim=512,
            num_layers=6,
            num_heads=8,
            dropout=0.1,
            max_seq_len=5,
            use_ast_positional_encoding=True,
            use_directional_extraction=True,
            use_multiscale=True,
            k_values=[1, 2, 3]
        )
    """
    config = ASTSATConfig(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
        edge_dim=edge_dim,
        vocab_size=vocab_size,
        num_node_types=num_node_types,
        use_node_embedding=use_node_embedding,
        global_pool=global_pool,
        max_seq_len=max_seq_len,
        use_ast_positional_encoding=use_ast_positional_encoding,
        use_directional_extraction=use_directional_extraction,
        use_multiscale=use_multiscale,
        use_type_aware_attention=use_type_aware_attention,
        k_values=k_values
    )
    return ASTSAT(config)
