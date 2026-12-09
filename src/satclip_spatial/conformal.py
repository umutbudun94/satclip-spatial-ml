"""Split Conformal Prediction for distribution-free spatial uncertainty intervals."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ConformalPredictionResult:
    y_pred: np.ndarray
    y_lower: np.ndarray
    y_upper: np.ndarray
    q_hat: float
    alpha: float

    @property
    def widths(self) -> np.ndarray:
        return self.y_upper - self.y_lower


def calibrate_split_conformal(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Compute exact finite-sample split conformal quantile q_hat.

    Guarantees marginal coverage >= 1 - alpha under exchangeability using the
    order statistic k = ceil((n_cal + 1) * (1 - alpha)) (returning +inf when k > n_cal).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    n_cal = len(y_cal_true)
    if n_cal == 0:
        raise ValueError("Calibration set cannot be empty.")
    residuals = np.sort(np.abs(np.asarray(y_cal_true) - np.asarray(y_cal_pred)))
    k = math.ceil((n_cal + 1) * (1.0 - alpha))
    if k > n_cal:
        return float("inf")
    return float(residuals[k - 1])


def predict_conformal_intervals(
    y_test_pred: np.ndarray,
    q_hat: float,
    alpha: float = 0.10,
) -> ConformalPredictionResult:
    """Construct symmetric split conformal prediction intervals [y_hat - q, y_hat + q]."""
    return ConformalPredictionResult(
        y_pred=y_test_pred,
        y_lower=y_test_pred - q_hat,
        y_upper=y_test_pred + q_hat,
        q_hat=q_hat,
        alpha=alpha,
    )


def evaluate_conformal_coverage(
    y_true: np.ndarray, result: ConformalPredictionResult
) -> dict[str, float]:
    """Measure empirical marginal coverage and mean interval width."""
    covered = (y_true >= result.y_lower) & (y_true <= result.y_upper)
    return {
        "target_coverage": 1.0 - result.alpha,
        "empirical_coverage": float(np.mean(covered)),
        "mean_interval_width": float(np.mean(result.widths)),
        "q_hat": float(result.q_hat),
    }
