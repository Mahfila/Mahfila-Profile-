"""
Graph Neural Network (GNN) encoder for molecular graphs.
Uses GIN (Graph Isomorphism Network) layers — strong inductive bias
for molecular property prediction tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool, global_add_pool, global_max_pool
from torch_geometric.nn import BatchNorm


class GINLayer(nn.Module):
    """Single GIN layer with edge feature support (GINE variant)."""

    def __init__(self, in_dim: int, out_dim: int, edge_dim: int, dropout: float = 0.3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, out_dim),
        )
        self.conv = GINEConv(self.mlp, edge_dim=edge_dim)
        self.norm = BatchNorm(out_dim)

    def forward(self, x, edge_index, edge_attr):
        x = self.conv(x, edge_index, edge_attr)
        x = self.norm(x)
        return F.relu(x)


class MolGNN(nn.Module):
    """
    Stacked GIN encoder that maps a molecular graph to a fixed-size embedding.

    Architecture:
        input projection → N × GINLayer → multi-scale pooling → output MLP

    The multi-scale pooling concatenates mean, sum, and max pooling,
    giving the model access to both structural (sum/max) and global
    composition (mean) information.
    """

    def __init__(
        self,
        node_in_dim: int = 19,    # atom feature size
        edge_in_dim: int = 6,     # bond feature size
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.3,
        out_dim: int = 256,
    ):
        super().__init__()
        self.input_proj = nn.Linear(node_in_dim, hidden_dim)

        self.layers = nn.ModuleList([
            GINLayer(hidden_dim, hidden_dim, edge_dim=edge_in_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

        # Multi-scale pooling triples the hidden dim
        pooled_dim = hidden_dim * 3

        self.output_mlp = nn.Sequential(
            nn.Linear(pooled_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x, edge_index, edge_attr, batch):
        """
        Args:
            x:          node features [N, node_in_dim]
            edge_index: [2, E]
            edge_attr:  edge features [E, edge_in_dim]
            batch:      batch vector [N]

        Returns:
            graph-level embedding [B, out_dim]
        """
        x = F.relu(self.input_proj(x))

        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)

        # Multi-scale pooling
        h_mean = global_mean_pool(x, batch)
        h_sum  = global_add_pool(x, batch)
        h_max  = global_max_pool(x, batch)
        h = torch.cat([h_mean, h_sum, h_max], dim=-1)

        return self.output_mlp(h)
