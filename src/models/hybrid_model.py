"""
MolDockNet: Hybrid GNN + Fingerprint model for docking score prediction.

Architecture overview:
                   SMILES
                     │
          ┌──────────┴──────────┐
          │                     │
     Mol Graph              Morgan FP
          │                     │
       MolGNN              FingerprintMLP
          │                     │
     [B, gnn_out]          [B, fp_out]
          │                     │
          └──────────┬──────────┘
                     │
               Fusion Layer
             (concat + MLP)
                     │
               [B, 1] score
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gnn import MolGNN
from .fingerprint_mlp import FingerprintMLP


class MolDockNet(nn.Module):
    """
    Hybrid deep learning model for predicting molecular docking scores.

    Combines:
      - A GNN that captures local chemical environment (bonds, rings, aromaticity)
      - An MLP that encodes global molecular fingerprints (substructure presence)

    Both representations are fused and passed through a regression head.
    """

    def __init__(
        self,
        # GNN hyperparameters
        node_in_dim: int = 19,
        edge_in_dim: int = 6,
        gnn_hidden: int = 128,
        gnn_layers: int = 3,
        gnn_out: int = 256,
        # Fingerprint MLP hyperparameters
        fp_in_dim: int = 2048,
        fp_hidden: list = None,
        fp_out: int = 256,
        # Fusion
        fusion_hidden: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        if fp_hidden is None:
            fp_hidden = [512, 256, 128]

        self.gnn = MolGNN(
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
            hidden_dim=gnn_hidden,
            num_layers=gnn_layers,
            out_dim=gnn_out,
            dropout=dropout,
        )

        self.fp_mlp = FingerprintMLP(
            in_dim=fp_in_dim,
            hidden_dims=fp_hidden,
            out_dim=fp_out,
            dropout=dropout,
        )

        fused_dim = gnn_out + fp_out

        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, fusion_hidden),
            nn.LayerNorm(fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, fusion_hidden // 2),
            nn.ReLU(),
            nn.Linear(fusion_hidden // 2, 1),
        )

    def forward(self, graph_batch, fp: torch.Tensor) -> torch.Tensor:
        """
        Args:
            graph_batch: PyG Batch object (x, edge_index, edge_attr, batch)
            fp:          Morgan fingerprint tensor [B, fp_in_dim]

        Returns:
            predicted docking scores [B, 1]
        """
        gnn_emb = self.gnn(
            graph_batch.x,
            graph_batch.edge_index,
            graph_batch.edge_attr,
            graph_batch.batch,
        )
        fp_emb = self.fp_mlp(fp)

        fused = torch.cat([gnn_emb, fp_emb], dim=-1)
        return self.fusion(fused).squeeze(-1)

    def count_parameters(self) -> int:
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
