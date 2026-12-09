"""4-way spatial feature ablation and unified model wrappers (Ridge, HistGBDT, CatBoost, TabPFN v2)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FeatureMode = Literal["no_coords", "raw_coords", "satclip_only", "satclip_plus_features"]
ModelName = Literal["ridge", "hist_gbdt", "catboost", "tabpfn_v2"]


def fit_leakfree_pca(
    emb_train: np.ndarray,
    emb_eval: np.ndarray,
    n_components: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, PCA]:
    """Fit PCA strictly on training embeddings to prevent spatial leakage."""
    emb_train = np.asarray(emb_train)
    emb_eval = np.asarray(emb_eval)
    if emb_train.ndim != 2 or emb_eval.ndim != 2:
        raise ValueError("emb_train and emb_eval must be 2D arrays.")
    if emb_train.shape[1] == 0 or emb_train.shape[1] != emb_eval.shape[1]:
        raise ValueError("emb_train and emb_eval must share a positive number of features.")
    if emb_train.shape[0] < 2:
        raise ValueError(f"PCA requires at least 2 training samples, got {emb_train.shape[0]}.")
    if not isinstance(n_components, int) or isinstance(n_components, bool) or n_components < 1:
        raise ValueError(f"n_components must be a positive integer, got {n_components!r}.")

    k = min(n_components, emb_train.shape[0] - 1, emb_train.shape[1])
    pca = PCA(n_components=k, random_state=seed)
    return pca.fit_transform(emb_train), pca.transform(emb_eval), pca


@dataclass
class FitResult:
    model: object
    fit_seconds: float
    train_rows_used: int


def build_feature_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    satclip_embeddings: np.ndarray | None,
    mode: FeatureMode,
) -> np.ndarray:
    """Assemble feature matrix according to the exact 4-way ablation protocol."""
    tab = df[feature_cols].to_numpy(dtype=np.float32) if feature_cols else np.empty((len(df), 0), dtype=np.float32)
    coords = df[["Latitude", "Longitude"]].to_numpy(dtype=np.float32)

    if mode == "no_coords":
        if tab.shape[1] == 0:
            raise ValueError("Dataset has no non-coordinate tabular features for 'no_coords' mode.")
        return tab
    if mode == "raw_coords":
        return np.hstack([tab, coords])
    if mode == "satclip_only":
        if satclip_embeddings is None:
            raise ValueError("SatCLIP embeddings are required for 'satclip_only' mode.")
        return satclip_embeddings.astype(np.float32)
    if mode == "satclip_plus_features":
        if satclip_embeddings is None:
            raise ValueError("SatCLIP embeddings are required for 'satclip_plus_features' mode.")
        return np.hstack([tab, satclip_embeddings.astype(np.float32)])
    raise ValueError(f"Unknown feature mode: {mode}")


def create_regressor(model_name: ModelName, seed: int = 42) -> object:
    """Instantiate a fair, reproducible regressor."""
    if model_name == "ridge":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-3, 4, 25))),
        ])
    if model_name == "hist_gbdt":
        return HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=seed,
        )
    if model_name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=600,
            learning_rate=0.05,
            depth=6,
            random_seed=seed,
            verbose=0,
        )
    if model_name == "tabpfn_v2":
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion

        return TabPFNRegressor.create_default_for_version(
            ModelVersion.V2, device="auto", random_state=seed
        )
    raise ValueError(f"Unknown model name: {model_name}")


def fit_regressor(
    model_name: ModelName,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    max_tabpfn_train: int = 2048,
) -> FitResult:
    """Fit a regressor on training data only, honoring TabPFN's small-data context budget."""
    X_fit, y_fit = X_train, y_train
    if model_name == "tabpfn_v2" and len(X_train) > max_tabpfn_train:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_train), size=max_tabpfn_train, replace=False)
        X_fit = X_train[idx]
        y_fit = y_train[idx]

    model = create_regressor(model_name, seed=seed)
    t0 = time.perf_counter()
    model.fit(X_fit, y_fit)
    elapsed = time.perf_counter() - t0
    return FitResult(model=model, fit_seconds=elapsed, train_rows_used=len(X_fit))
