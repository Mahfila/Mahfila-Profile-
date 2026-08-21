"""
MLP encoder for Morgan (ECFP) fingerprints.
Provides a complementary "global" view of the molecule to the GNN's
local neighbourhood view.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class FingerprintMLP(nn.Module):
    """
    A residual MLP that encodes a Morgan fingerprint bit-vector into
    a dense embedding.

    Each hidden block applies:
        Linear → LayerNorm → ReLU → Dropout
    with a skip connection when input/output dims match.
    """

    def __init__(
        self,
        in_dim: int = 2048,
        hidden_dims: List[int] = [512, 256, 128],
        out_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        dims = [in_dim] + hidden_dims

        self.blocks = nn.ModuleList()
        for i in range(len(dims) - 1):
            block = nn.Sequential(
                nn.Linear(dims[i], dims[i + 1]),
                nn.LayerNorm(dims[i + 1]),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.blocks.append(block)

        # Optional skip connections where dims match
        self.skips = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1]) if dims[i] != dims[i + 1] else nn.Identity()
            for i in range(len(dims) - 1)
        ])

        self.output_proj = nn.Linear(hidden_dims[-1], out_dim)

    def forward(self, fp: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fp: fingerprint tensor [B, in_dim]

        Returns:
            embedding [B, out_dim]
        """
        x = fp
        for block, skip in zip(self.blocks, self.skips):
            x = block(x) + skip(x)
        return F.relu(self.output_proj(x))
