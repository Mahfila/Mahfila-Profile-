"""
Molecular featurization utilities.
Converts SMILES strings into:
  - Graph representations (node/edge feature tensors) for the GNN stream
  - Morgan fingerprints for the MLP stream
"""

import numpy as np
import torch
from torch_geometric.data import Data

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    from rdkit.Chem.rdchem import BondType, HybridizationType
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("Warning: RDKit not found. Install with: pip install rdkit")


# ──────────────────────────────────────────────
# Atom (node) featurizer
# ──────────────────────────────────────────────

ATOM_TYPES = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'P', 'I', 'other']
HYBRIDIZATIONS = [
    HybridizationType.SP, HybridizationType.SP2,
    HybridizationType.SP3, HybridizationType.other
] if RDKIT_AVAILABLE else []


def featurize_atom(atom) -> list:
    """
    Returns a fixed-length feature vector for a single RDKit atom.
    Feature set (9 dims total):
      [0-9]  atom type one-hot (10)
      [10-13] hybridization one-hot (4)
      [14]   degree (normalized)
      [15]   formal charge
      [16]   number of Hs
      [17]   is in ring
      [18]   is aromatic
    """
    symbol = atom.GetSymbol()
    atom_type = [int(symbol == t) for t in ATOM_TYPES[:-1]]
    atom_type.append(int(symbol not in ATOM_TYPES[:-1]))  # 'other'

    hyb = atom.GetHybridization()
    hybridization = [int(hyb == h) for h in HYBRIDIZATIONS]

    features = (
        atom_type +
        hybridization +
        [
            atom.GetDegree() / 6.0,
            atom.GetFormalCharge(),
            atom.GetTotalNumHs() / 4.0,
            int(atom.IsInRing()),
            int(atom.GetIsAromatic()),
        ]
    )
    return features


# ──────────────────────────────────────────────
# Bond (edge) featurizer
# ──────────────────────────────────────────────

BOND_TYPES = [BondType.SINGLE, BondType.DOUBLE, BondType.TRIPLE, BondType.AROMATIC] \
    if RDKIT_AVAILABLE else []


def featurize_bond(bond) -> list:
    """
    Returns a fixed-length feature vector for a single RDKit bond (3 dims).
      [0-3] bond type one-hot
      [4]   is in ring
      [5]   is conjugated
    """
    bt = bond.GetBondType()
    bond_type = [int(bt == b) for b in BOND_TYPES]
    features = bond_type + [
        int(bond.IsInRing()),
        int(bond.GetIsConjugated()),
    ]
    return features


# ──────────────────────────────────────────────
# SMILES → Graph (for GNN)
# ──────────────────────────────────────────────

def smiles_to_graph(smiles: str, y: float = None) -> Data | None:
    """
    Converts a SMILES string to a PyG Data object.

    Args:
        smiles: SMILES representation of the molecule
        y: docking score label (optional)

    Returns:
        torch_geometric.data.Data or None if parsing fails
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Node features
    node_feats = [featurize_atom(a) for a in mol.GetAtoms()]
    x = torch.tensor(node_feats, dtype=torch.float)

    # Edge features (bidirectional)
    edge_index, edge_attr = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = featurize_bond(bond)
        edge_index += [[i, j], [j, i]]
        edge_attr += [feat, feat]

    if len(edge_index) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, len(featurize_bond(None)) if False else 6), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if y is not None:
        data.y = torch.tensor([y], dtype=torch.float)
    data.smiles = smiles
    return data


# ──────────────────────────────────────────────
# SMILES → Morgan Fingerprint (for MLP stream)
# ──────────────────────────────────────────────

def smiles_to_fingerprint(smiles: str, radius: int = 2, nbits: int = 2048) -> np.ndarray | None:
    """
    Converts a SMILES string to a Morgan (ECFP) fingerprint vector.

    Args:
        smiles: SMILES string
        radius: Morgan radius (2 = ECFP4, 3 = ECFP6)
        nbits: fingerprint bit vector length

    Returns:
        numpy array of shape (nbits,) or None if parsing fails
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
    return np.array(fp, dtype=np.float32)
