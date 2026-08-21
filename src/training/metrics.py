"""
Evaluation metrics for docking score regression.
"""

import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr, pearsonr
from typing import Dict


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes a comprehensive set of regression metrics.

    Args:
        y_true: ground-truth docking scores
        y_pred: predicted docking scores

    Returns:
        dict with keys: rmse, mae, r2, pearson_r, spearman_r
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    pearson, _  = pearsonr(y_true, y_pred)
    spearman, _ = spearmanr(y_true, y_pred)

    return {
        "rmse":      round(float(rmse), 4),
        "mae":       round(float(mae), 4),
        "r2":        round(float(r2), 4),
        "pearson_r": round(float(pearson), 4),
        "spearman_r": round(float(spearman), 4),
    }


def enrichment_factor(y_true: np.ndarray, y_pred: np.ndarray, top_fraction: float = 0.01) -> float:
    """
    Virtual screening enrichment factor (EF) at a given fraction.
    Measures how many true actives are recovered in the top-ranked predictions.

    A score > 1 means the model is better than random.

    Args:
        y_true:       ground-truth scores (lower = better for docking)
        y_pred:       predicted scores
        top_fraction: fraction of compounds to consider as 'top'

    Returns:
        enrichment factor (float)
    """
    n = len(y_true)
    n_top = max(1, int(n * top_fraction))

    # Define "active" as bottom 10% of true docking scores (most negative)
    threshold = np.percentile(y_true, 10)
    actives = (y_true <= threshold).astype(int)
    n_actives = actives.sum()

    if n_actives == 0:
        return 0.0

    # Rank by predicted score (ascending: lower predicted = higher rank)
    ranked_idx = np.argsort(y_pred)
    top_idx = ranked_idx[:n_top]
    n_actives_top = actives[top_idx].sum()

    ef = (n_actives_top / n_top) / (n_actives / n)
    return round(float(ef), 4)
