"""
Utility functions for computing AST-specific features from graph data.

Includes functions to compute:
- Tree depth (distance from root)
- Child position (order among siblings)
- Subtree size (number of descendants)
- Root node identification
"""

from typing import Tuple, Optional
import torch
from torch import Tensor
from torch_geometric.data import Data, Batch
from collections import deque


def find_root_nodes(edge_index: Tensor, num_nodes: int) -> Tensor:
    """
    Find root nodes (nodes with no incoming edges).

    Args:
        edge_index: [2, E] edge indices
        num_nodes: Total number of nodes

    Returns:
        [N] boolean mask where True indicates root node
    """
    # Count in-degrees
    in_degree = torch.zeros(num_nodes, dtype=torch.long, device=edge_index.device)
    if edge_index.size(1) > 0:
        in_degree.scatter_add_(0, edge_index[1], torch.ones_like(edge_index[1]))

    # Roots have in-degree 0
    is_root = (in_degree == 0)
    return is_root


def compute_tree_depths_bfs(edge_index: Tensor, num_nodes: int, root_mask: Tensor) -> Tensor:
    """
    Compute tree depth for each node using BFS from roots.

    Args:
        edge_index: [2, E] edge indices (directed, parent -> child)
        num_nodes: Total number of nodes
        root_mask: [N] boolean mask indicating root nodes

    Returns:
        [N] LongTensor of depths (0 for roots)
    """
    device = edge_index.device
    depths = torch.full((num_nodes,), -1, dtype=torch.long, device=device)

    # Build adjacency list for efficient traversal
    adj_list = [[] for _ in range(num_nodes)]
    if edge_index.size(1) > 0:
        src, dst = edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()
        for s, d in zip(src, dst):
            adj_list[s].append(d)

    # BFS from each root
    roots = torch.nonzero(root_mask, as_tuple=False).view(-1).cpu().numpy()
    for root in roots:
        queue = deque([(int(root), 0)])
        depths[root] = 0

        while queue:
            node, depth = queue.popleft()

            for child in adj_list[node]:
                if depths[child] == -1:  # Not visited
                    depths[child] = depth + 1
                    queue.append((child, depth + 1))

    # Handle disconnected nodes (shouldn't happen in valid trees)
    depths = torch.clamp(depths, min=0)

    return depths


def compute_child_positions(edge_index: Tensor, num_nodes: int) -> Tensor:
    """
    Compute child position (order among siblings) for each node.

    Args:
        edge_index: [2, E] edge indices (directed, parent -> child)
        num_nodes: Total number of nodes

    Returns:
        [N] LongTensor of child positions (0 for first child, -1 for roots)
    """
    device = edge_index.device
    child_pos = torch.full((num_nodes,), -1, dtype=torch.long, device=device)

    if edge_index.size(1) == 0:
        return child_pos

    # Build parent -> children mapping
    parent_to_children = {}
    src, dst = edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()

    for s, d in zip(src, dst):
        s, d = int(s), int(d)
        if s not in parent_to_children:
            parent_to_children[s] = []
        parent_to_children[s].append(d)

    # Assign positions based on order in edge_index
    for parent, children in parent_to_children.items():
        for pos, child in enumerate(children):
            child_pos[child] = pos

    # Roots keep -1, convert to 0 for embedding compatibility
    child_pos = torch.clamp(child_pos, min=0)

    return child_pos


def compute_subtree_sizes(edge_index: Tensor, num_nodes: int, root_mask: Tensor) -> Tensor:
    """
    Compute subtree size (number of descendants + self) for each node.

    Args:
        edge_index: [2, E] edge indices (directed, parent -> child)
        num_nodes: Total number of nodes
        root_mask: [N] boolean mask indicating root nodes

    Returns:
        [N] FloatTensor of subtree sizes
    """
    device = edge_index.device
    subtree_sizes = torch.ones(num_nodes, dtype=torch.float32, device=device)

    if edge_index.size(1) == 0:
        return subtree_sizes

    # Build adjacency list
    adj_list = [[] for _ in range(num_nodes)]
    src, dst = edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()
    for s, d in zip(src, dst):
        adj_list[s].append(d)

    # Iterative post-order DFS to avoid stack overflow on deep trees
    visited = [False] * num_nodes
    roots = torch.nonzero(root_mask, as_tuple=False).view(-1).cpu().tolist()

    for root in roots:
        # Stack entries: (node, phase) where phase=0 means first visit, phase=1 means post-visit
        stack = [(root, 0)]

        while stack:
            node, phase = stack.pop()

            if phase == 0:
                if visited[node]:
                    continue
                visited[node] = True
                # Push post-visit marker
                stack.append((node, 1))
                # Push children (reverse order so they're processed in original order)
                for child in reversed(adj_list[node]):
                    if not visited[child]:
                        stack.append((child, 0))
            else:
                # Post-visit: accumulate children sizes
                size = 1.0
                for child in adj_list[node]:
                    size += subtree_sizes[child].item()
                subtree_sizes[node] = size

    return subtree_sizes


def compute_ast_features(
    data: Data,
    batch_data: bool = False
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Compute all AST-specific features for a graph or batch of graphs.

    Args:
        data: PyG Data object with at minimum edge_index and num_nodes
        batch_data: Whether data is a batched graph

    Returns:
        Tuple of (root_mask, depths, child_positions, subtree_sizes)
        - root_mask: [N] boolean tensor
        - depths: [N] LongTensor
        - child_positions: [N] LongTensor
        - subtree_sizes: [N] FloatTensor
    """
    if batch_data:
        # Handle batched graphs
        assert hasattr(data, 'batch'), "Batched data must have 'batch' attribute"
        batch = data.batch
        edge_index = data.edge_index
        num_nodes = data.num_nodes

        # Process each graph in the batch separately
        batch_size = int(batch.max().item()) + 1
        all_roots = []
        all_depths = []
        all_child_pos = []
        all_subtree_sizes = []

        for i in range(batch_size):
            # Extract subgraph for this batch element
            node_mask = (batch == i)
            nodes = torch.nonzero(node_mask, as_tuple=False).view(-1)

            # Filter edges for this graph
            edge_mask = node_mask[edge_index[0]] & node_mask[edge_index[1]]
            sub_edge_index = edge_index[:, edge_mask]

            # Remap to local indices
            global_to_local = torch.zeros(num_nodes, dtype=torch.long, device=batch.device)
            global_to_local[nodes] = torch.arange(len(nodes), device=batch.device)
            sub_edge_index = global_to_local[sub_edge_index]

            # Compute features for this subgraph
            roots = find_root_nodes(sub_edge_index, len(nodes))
            depths = compute_tree_depths_bfs(sub_edge_index, len(nodes), roots)
            child_pos = compute_child_positions(sub_edge_index, len(nodes))
            subtree_sizes = compute_subtree_sizes(sub_edge_index, len(nodes), roots)

            all_roots.append(roots)
            all_depths.append(depths)
            all_child_pos.append(child_pos)
            all_subtree_sizes.append(subtree_sizes)

        # Concatenate all results
        root_mask = torch.cat(all_roots, dim=0)
        depths = torch.cat(all_depths, dim=0)
        child_positions = torch.cat(all_child_pos, dim=0)
        subtree_sizes = torch.cat(all_subtree_sizes, dim=0)

    else:
        # Single graph
        edge_index = data.edge_index
        num_nodes = data.num_nodes

        root_mask = find_root_nodes(edge_index, num_nodes)
        depths = compute_tree_depths_bfs(edge_index, num_nodes, root_mask)
        child_positions = compute_child_positions(edge_index, num_nodes)
        subtree_sizes = compute_subtree_sizes(edge_index, num_nodes, root_mask)

    return root_mask, depths, child_positions, subtree_sizes


def augment_data_with_ast_features(data: Data, batch_data: bool = False) -> Data:
    """
    Augment a PyG Data object with computed AST features as attributes.

    Args:
        data: PyG Data object
        batch_data: Whether data is batched

    Returns:
        Same Data object with added attributes:
        - data.root_mask
        - data.depth
        - data.child_pos
        - data.subtree_size
    """
    root_mask, depths, child_pos, subtree_sizes = compute_ast_features(data, batch_data)

    data.root_mask = root_mask
    data.depth = depths
    data.child_pos = child_pos
    data.subtree_size = subtree_sizes

    return data


def get_node_type_from_features(x: Tensor, num_types: int = 10) -> Tensor:
    """
    Extract or infer node types from node features.

    For OGBG-Code2, node features might encode AST node types.
    This is a placeholder - adjust based on your actual data.

    Args:
        x: [N, in_channels] node features
        num_types: Number of node types to discretize into

    Returns:
        [N] LongTensor of node type indices
    """
    if x is None:
        return None

    # If features are already type indices (single column with integers)
    if x.size(-1) == 1 and not torch.is_floating_point(x):
        return x.squeeze(-1).long()

    # If features are one-hot or categorical
    if x.size(-1) <= num_types:
        # Take argmax
        return x.argmax(dim=-1)

    # Otherwise, cluster into types based on first feature
    # This is a simple heuristic - replace with actual type extraction logic
    if torch.is_floating_point(x):
        # Discretize first feature dimension
        type_indices = (x[:, 0] * num_types).long()
        type_indices = torch.clamp(type_indices, 0, num_types - 1)
        return type_indices
    else:
        # Already discrete, modulo to fit num_types
        return (x[:, 0].long() % num_types)


def add_virtual_root(data: Data) -> Data:
    """
    Add a virtual root node if the graph has multiple roots.
    Useful for graphs that represent multiple disconnected functions.

    Args:
        data: PyG Data object

    Returns:
        Modified Data object with virtual root if needed
    """
    edge_index = data.edge_index
    num_nodes = data.num_nodes

    root_mask = find_root_nodes(edge_index, num_nodes)
    num_roots = root_mask.sum().item()

    if num_roots <= 1:
        # Single root, no need for virtual root
        return data

    # Add virtual root node
    virtual_root_idx = num_nodes
    roots = torch.nonzero(root_mask, as_tuple=False).view(-1)

    # Create edges from virtual root to all current roots
    new_edges = torch.stack([
        torch.full((num_roots,), virtual_root_idx, dtype=torch.long, device=edge_index.device),
        roots
    ], dim=0)

    # Concatenate with existing edges
    data.edge_index = torch.cat([edge_index, new_edges], dim=1)
    data.num_nodes = num_nodes + 1

    # Extend node features with zero features for virtual root
    if hasattr(data, 'x') and data.x is not None:
        virtual_features = torch.zeros(1, data.x.size(-1), dtype=data.x.dtype, device=data.x.device)
        data.x = torch.cat([data.x, virtual_features], dim=0)

    return data
