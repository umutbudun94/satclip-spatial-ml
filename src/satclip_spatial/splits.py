"""Spatial Block Cross-Validation, Buffer Exclusion, and Random Split comparison.

Explicitly prevents spatial autocorrelation leakage by holding out entire geographic
blocks and optionally excluding training samples within `buffer_km` of any calibration
or test point (nearest-neighbour search via a haversine BallTree, O(n) memory).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

__all__ = [
    "EARTH_RADIUS_KM",
    "SplitBundle",
    "haversine_km",
    "assign_spatial_blocks",
    "min_distance_to_set_km",
    "make_random_split",
    "make_spatial_block_split",
    "save_split_manifest",
]

EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class SplitBundle:
    train_idx: np.ndarray
    cal_idx: np.ndarray
    test_idx: np.ndarray
    block_ids: np.ndarray
    dropped_buffer_count: int
    split_type: str


def haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Dense pairwise Haversine distance matrix in kilometers, shape (len(lat1), len(lat2)).

    O(n*m) memory: intended for small inputs and as an independent reference in
    unit tests. The split logic itself uses :func:`min_distance_to_set_km`.
    """
    lat1_r = np.radians(lat1)[:, None]
    lon1_r = np.radians(lon1)[:, None]
    lat2_r = np.radians(lat2)[None, :]
    lon2_r = np.radians(lon2)[None, :]

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def assign_spatial_blocks(
    lats: np.ndarray, lons: np.ndarray, grid_shape: Tuple[int, int] = (5, 5)
) -> np.ndarray:
    """Assign each coordinate to a deterministic geographic grid block ID."""
    n_lat, n_lon = grid_shape
    lat_edges = np.linspace(lats.min() - 1e-6, lats.max() + 1e-6, n_lat + 1)
    lon_edges = np.linspace(lons.min() - 1e-6, lons.max() + 1e-6, n_lon + 1)

    lat_bin = np.clip(np.digitize(lats, lat_edges) - 1, 0, n_lat - 1)
    lon_bin = np.clip(np.digitize(lons, lon_edges) - 1, 0, n_lon - 1)
    return lat_bin * n_lon + lon_bin


def min_distance_to_set_km(
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    ref_lats: np.ndarray,
    ref_lons: np.ndarray,
) -> np.ndarray:
    """Great-circle distance (km) from each source point to its nearest reference point.

    Uses a haversine ``BallTree`` built on the reference set, so memory stays
    O(n_src + n_ref) instead of materialising an O(n_src * n_ref) distance matrix.
    """
    if len(ref_lats) == 0:
        return np.full(len(src_lats), np.inf, dtype=np.float64)
    if len(src_lats) == 0:
        return np.empty(0, dtype=np.float64)

    # BallTree's haversine metric expects [lat, lon] in radians and returns radians.
    ref_rad = np.radians(np.column_stack([ref_lats, ref_lons]).astype(np.float64))
    src_rad = np.radians(np.column_stack([src_lats, src_lons]).astype(np.float64))
    tree = BallTree(ref_rad, metric="haversine")
    dist_rad, _ = tree.query(src_rad, k=1)
    return dist_rad[:, 0] * EARTH_RADIUS_KM


def make_random_split(
    df: pd.DataFrame,
    test_fraction: float = 0.20,
    cal_fraction: float = 0.20,
    seed: int = 42,
    grid_shape: Tuple[int, int] = (5, 5),
) -> SplitBundle:
    """Standard random train/cal/test split (used as the leaky baseline for comparison)."""
    n = len(df)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)

    n_test = int(round(n * test_fraction))
    n_cal = int(round((n - n_test) * cal_fraction))

    test_idx = np.sort(perm[:n_test])
    cal_idx = np.sort(perm[n_test : n_test + n_cal])
    train_idx = np.sort(perm[n_test + n_cal :])
    blocks = assign_spatial_blocks(df["Latitude"].to_numpy(), df["Longitude"].to_numpy(), grid_shape)

    return SplitBundle(
        train_idx=train_idx,
        cal_idx=cal_idx,
        test_idx=test_idx,
        block_ids=blocks,
        dropped_buffer_count=0,
        split_type="random",
    )


def make_spatial_block_split(
    df: pd.DataFrame,
    grid_shape: Tuple[int, int] = (5, 5),
    test_block_fraction: float = 0.20,
    cal_block_fraction: float = 0.20,
    buffer_km: float = 25.0,
    seed: int = 42,
) -> SplitBundle:
    """Strict spatial block train/cal/test split with optional geographic buffer exclusion.

    Whole grid blocks are held out for test and calibration. If ``buffer_km > 0``,
    any training point closer than ``buffer_km`` to *either* a calibration or a test
    point is dropped, so neither conformal calibration nor evaluation benefits from
    spatial autocorrelation with the training set.
    """
    if grid_shape[0] < 1 or grid_shape[1] < 1:
        raise ValueError(f"grid_shape dimensions must be >= 1, got {grid_shape}.")
    if not (0.0 < test_block_fraction < 1.0) or not (0.0 < cal_block_fraction < 1.0):
        raise ValueError("test_block_fraction and cal_block_fraction must lie in (0, 1).")
    if not np.isfinite(buffer_km) or buffer_km < 0.0:
        raise ValueError(f"buffer_km must be finite and >= 0, got {buffer_km}.")

    lats = df["Latitude"].to_numpy()
    lons = df["Longitude"].to_numpy()
    blocks = assign_spatial_blocks(lats, lons, grid_shape=grid_shape)

    unique_blocks = np.unique(blocks)
    if len(unique_blocks) < 3:
        raise ValueError(f"Need at least 3 occupied spatial blocks for train/cal/test, got {len(unique_blocks)}.")
    rng = np.random.default_rng(seed)
    shuffled_blocks = rng.permutation(unique_blocks)

    n_test_blocks = max(1, int(round(len(unique_blocks) * test_block_fraction)))
    n_cal_blocks = max(1, int(round((len(unique_blocks) - n_test_blocks) * cal_block_fraction)))
    if n_test_blocks + n_cal_blocks >= len(unique_blocks):
        raise ValueError("Not enough occupied spatial blocks left for training after cal/test allocation.")

    test_blocks = set(shuffled_blocks[:n_test_blocks].tolist())
    cal_blocks = set(shuffled_blocks[n_test_blocks : n_test_blocks + n_cal_blocks].tolist())

    test_mask = np.isin(blocks, list(test_blocks))
    cal_mask = np.isin(blocks, list(cal_blocks))
    train_mask = ~(test_mask | cal_mask)

    test_idx = np.where(test_mask)[0]
    cal_idx = np.where(cal_mask)[0]
    train_idx = np.where(train_mask)[0]

    dropped_count = 0
    eval_idx = np.concatenate([test_idx, cal_idx])
    if buffer_km > 0 and len(eval_idx) > 0 and len(train_idx) > 0:
        dists = min_distance_to_set_km(
            lats[train_idx], lons[train_idx], lats[eval_idx], lons[eval_idx]
        )
        keep_mask = dists >= buffer_km
        dropped_count = int((~keep_mask).sum())
        train_idx = train_idx[keep_mask]

    if len(train_idx) == 0 or len(cal_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            f"Spatial split produced an empty partition (train={len(train_idx)}, "
            f"cal={len(cal_idx)}, test={len(test_idx)}). Reduce buffer_km or adjust grid_shape."
        )

    return SplitBundle(
        train_idx=train_idx,
        cal_idx=cal_idx,
        test_idx=test_idx,
        block_ids=blocks,
        dropped_buffer_count=dropped_count,
        # Same label as the Colab notebook and README tables (e.g. "spatial_buf35km").
        split_type=f"spatial_buf{int(buffer_km)}km",
    )


def save_split_manifest(bundle: SplitBundle, path: Path) -> None:
    """Persist locked split indices to JSON for full reproducibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split_type": bundle.split_type,
        "dropped_buffer_count": bundle.dropped_buffer_count,
        "train_idx": bundle.train_idx.tolist(),
        "cal_idx": bundle.cal_idx.tolist(),
        "test_idx": bundle.test_idx.tolist(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
