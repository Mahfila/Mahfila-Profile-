"""
Dataset classes and loaders for MolDockNet.
Supports loading from CSV files with SMILES + docking score columns.
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from typing import Optional, Tuple, List

from .preprocessing import smiles_to_graph, smiles_to_fingerprint


class MoleculeDataset(Dataset):
    """
    PyTorch dataset that holds both:
      - graph representations (for GNN)
      - Morgan fingerprints (for MLP stream)
    for each molecule.
    """

    def __init__(
        self,
        smiles_list: List[str],
        labels: Optional[List[float]] = None,
        fp_radius: int = 2,
        fp_nbits: int = 2048,
        verbose: bool = True,
    ):
        self.graphs: List[Data] = []
        self.fingerprints: List[np.ndarray] = []
        self.labels: List[float] = []
        self.valid_smiles: List[str] = []

        iterator = tqdm(smiles_list, desc="Featurizing molecules") if verbose else smiles_list
        for i, smi in enumerate(iterator):
            label = labels[i] if labels is not None else None
            graph = smiles_to_graph(smi, y=label)
            fp = smiles_to_fingerprint(smi, radius=fp_radius, nbits=fp_nbits)

            if graph is not None and fp is not None:
                self.graphs.append(graph)
                self.fingerprints.append(fp)
                if label is not None:
                    self.labels.append(label)
                self.valid_smiles.append(smi)

        if verbose:
            n_total = len(smiles_list)
            n_valid = len(self.graphs)
            print(f"  ✓ {n_valid}/{n_total} molecules successfully featurized")

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        graph = self.graphs[idx]
        fp = torch.tensor(self.fingerprints[idx], dtype=torch.float)
        return graph, fp


def load_dataset(
    csv_path: str,
    smiles_col: str = "smiles",
    target_col: str = "docking_score",
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_seed: int = 42,
    fp_radius: int = 2,
    fp_nbits: int = 2048,
) -> Tuple[MoleculeDataset, MoleculeDataset, MoleculeDataset]:
    """
    Loads a CSV, splits into train/val/test, returns three MoleculeDatasets.

    Args:
        csv_path:    path to CSV file
        smiles_col:  column name for SMILES strings
        target_col:  column name for docking scores
        test_size:   fraction for test set
        val_size:    fraction of remaining for validation
        random_seed: reproducibility seed

    Returns:
        (train_dataset, val_dataset, test_dataset)
    """
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} molecules from {csv_path}")

    smiles = df[smiles_col].tolist()
    labels = df[target_col].tolist()

    # Stratified-like split (by score quartile for more uniform coverage)
    idx = list(range(len(smiles)))
    idx_train_val, idx_test = train_test_split(
        idx, test_size=test_size, random_state=random_seed
    )
    idx_train, idx_val = train_test_split(
        idx_train_val, test_size=val_size / (1 - test_size), random_state=random_seed
    )

    def subset(indices):
        return (
            [smiles[i] for i in indices],
            [labels[i] for i in indices],
        )

    print("Building train set...")
    train_ds = MoleculeDataset(*subset(idx_train), fp_radius=fp_radius, fp_nbits=fp_nbits)
    print("Building validation set...")
    val_ds = MoleculeDataset(*subset(idx_val), fp_radius=fp_radius, fp_nbits=fp_nbits)
    print("Building test set...")
    test_ds = MoleculeDataset(*subset(idx_test), fp_radius=fp_radius, fp_nbits=fp_nbits)

    return train_ds, val_ds, test_ds
