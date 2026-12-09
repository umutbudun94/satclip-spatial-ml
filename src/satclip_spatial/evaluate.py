"""Evaluation metrics including worst-region error, conformal coverage, and latency."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    block_ids: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute core regression metrics plus worst-region spatial MAE."""
    metrics = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }

    if block_ids is not None and len(block_ids) == len(y_true):
        block_maes = []
        for blk in np.unique(block_ids):
            mask = block_ids == blk
            if mask.sum() >= 3:
                block_maes.append(float(mean_absolute_error(y_true[mask], y_pred[mask])))
        if block_maes:
            metrics["worst_block_mae"] = float(np.max(block_maes))
            metrics["median_block_mae"] = float(np.median(block_maes))

    return metrics


def format_results_markdown(results_df: pd.DataFrame) -> str:
    """Format benchmark results DataFrame into a clean GitHub/LinkedIn-ready Markdown table."""
    cols = [
        "split_type",
        "model",
        "feature_mode",
        "mae",
        "rmse",
        "r2",
        "worst_block_mae",
        "empirical_coverage",
        "mean_interval_width",
        "fit_seconds",
    ]
    available = [c for c in cols if c in results_df.columns]
    return results_df[available].round(4).to_markdown(index=False)
