"""Unit tests verifying zero train/cal/test leakage, spatial buffer guarantees, and conformal math."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from satclip_spatial.conformal import (
    calibrate_split_conformal,
    evaluate_conformal_coverage,
    predict_conformal_intervals,
)
from satclip_spatial.models import fit_leakfree_pca
from satclip_spatial.splits import (
    haversine_km,
    make_spatial_block_split,
    min_distance_to_set_km,
)


def _synthetic_geo_df(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Latitude": rng.uniform(36.0, 42.0, size=n),
        "Longitude": rng.uniform(26.0, 44.0, size=n),
        "x1": rng.normal(size=n),
        "target": rng.normal(loc=10.0, scale=2.0, size=n),
    })


def test_spatial_block_split_has_no_index_overlap() -> None:
    df = _synthetic_geo_df(500)
    sp = make_spatial_block_split(df, grid_shape=(4, 5), buffer_km=30.0, seed=42)

    train_set = set(sp.train_idx.tolist())
    cal_set = set(sp.cal_idx.tolist())
    test_set = set(sp.test_idx.tolist())

    assert train_set.isdisjoint(cal_set)
    assert train_set.isdisjoint(test_set)
    assert cal_set.isdisjoint(test_set)


def _min_pairwise_km(df: pd.DataFrame, a_idx: np.ndarray, b_idx: np.ndarray) -> float:
    lat = df["Latitude"].to_numpy()
    lon = df["Longitude"].to_numpy()
    return float(haversine_km(lat[a_idx], lon[a_idx], lat[b_idx], lon[b_idx]).min())


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_spatial_buffer_excludes_train_near_both_cal_and_test(seed: int) -> None:
    df = _synthetic_geo_df(500)
    buffer_km = 40.0
    sp = make_spatial_block_split(df, grid_shape=(4, 5), buffer_km=buffer_km, seed=seed)

    assert len(sp.train_idx) > 0 and len(sp.cal_idx) > 0 and len(sp.test_idx) > 0
    assert sp.dropped_buffer_count > 0
    assert sp.split_type == "spatial_buf40km"
    # Checked with the dense reference haversine, independent of the BallTree path.
    assert _min_pairwise_km(df, sp.train_idx, sp.test_idx) >= buffer_km - 1e-6
    assert _min_pairwise_km(df, sp.train_idx, sp.cal_idx) >= buffer_km - 1e-6


def test_zero_buffer_drops_nothing() -> None:
    df = _synthetic_geo_df(300)
    sp = make_spatial_block_split(df, grid_shape=(4, 5), buffer_km=0.0, seed=1)

    assert sp.dropped_buffer_count == 0
    assert len(sp.train_idx) + len(sp.cal_idx) + len(sp.test_idx) == len(df)


def test_balltree_min_distance_matches_dense_haversine() -> None:
    rng = np.random.default_rng(3)
    src_lat, src_lon = rng.uniform(-60, 60, 200), rng.uniform(-180, 180, 200)
    ref_lat, ref_lon = rng.uniform(-60, 60, 150), rng.uniform(-180, 180, 150)

    tree_d = min_distance_to_set_km(src_lat, src_lon, ref_lat, ref_lon)
    dense_d = haversine_km(src_lat, src_lon, ref_lat, ref_lon).min(axis=1)

    np.testing.assert_allclose(tree_d, dense_d, rtol=1e-9, atol=1e-6)


def test_haversine_known_distance_istanbul_ankara() -> None:
    d = haversine_km(np.array([41.0082]), np.array([28.9784]), np.array([39.9334]), np.array([32.8597]))
    assert d.shape == (1, 1)
    assert 345.0 < float(d[0, 0]) < 355.0  # great-circle distance is ~350 km


def test_fit_leakfree_pca_fits_on_train_only() -> None:
    rng = np.random.default_rng(0)
    emb_train = rng.normal(size=(60, 32))
    # Eval set lives in a shifted, rescaled region: if it leaked into the fit,
    # the learned mean and components would change.
    emb_eval = rng.normal(loc=5.0, scale=3.0, size=(25, 32))

    z_train, z_eval, pca = fit_leakfree_pca(emb_train, emb_eval, n_components=8, seed=0)

    assert z_train.shape == (60, 8)
    assert z_eval.shape == (25, 8)
    np.testing.assert_allclose(pca.mean_, emb_train.mean(axis=0), atol=1e-10)
    np.testing.assert_allclose(z_train.mean(axis=0), 0.0, atol=1e-10)

    train_only = PCA(n_components=8, random_state=0).fit(emb_train)
    np.testing.assert_allclose(z_eval, train_only.transform(emb_eval), atol=1e-8)

    pooled = PCA(n_components=8, random_state=0).fit(np.vstack([emb_train, emb_eval]))
    assert not np.allclose(pca.mean_, pooled.mean_)


def test_fit_leakfree_pca_caps_components_when_p_exceeds_n() -> None:
    rng = np.random.default_rng(1)
    emb_train = rng.normal(size=(10, 256))  # p > n regime, as in the Turkey experiment
    emb_eval = rng.normal(size=(4, 256))

    z_train, z_eval, pca = fit_leakfree_pca(emb_train, emb_eval, n_components=16)

    assert pca.n_components_ == 9  # min(16, n_train - 1, p)
    assert z_train.shape == (10, 9)
    assert z_eval.shape == (4, 9)


def test_split_conformal_exact_order_statistic_and_small_n_inf() -> None:
    residuals = np.arange(1.0, 11.0)  # 1..10, n_cal = 10
    # k = ceil((10 + 1) * 0.8) = ceil(8.8) = 9 -> 9th order statistic = 9.0
    assert calibrate_split_conformal(residuals, np.zeros_like(residuals), alpha=0.20) == 9.0
    # k = ceil((5 + 1) * 0.9) = ceil(5.4) = 6 > n_cal=5 -> +inf guarantees finite-sample validity
    small = np.arange(1.0, 6.0)
    assert np.isinf(calibrate_split_conformal(small, np.zeros_like(small), alpha=0.10))


def test_fit_leakfree_pca_rejects_invalid_inputs() -> None:
    import pytest

    with pytest.raises(ValueError):
        fit_leakfree_pca(np.zeros((1, 10)), np.zeros((2, 10)), n_components=4)
    with pytest.raises(ValueError):
        fit_leakfree_pca(np.zeros((10, 10)), np.zeros((2, 10)), n_components=0)


def test_split_conformal_hits_nominal_coverage_on_exchangeable_data() -> None:
    rng = np.random.default_rng(42)
    y_cal = rng.normal(0.0, 1.0, size=500)
    y_cal_pred = np.zeros_like(y_cal)
    q_hat = calibrate_split_conformal(y_cal, y_cal_pred, alpha=0.10)

    y_test = rng.normal(0.0, 1.0, size=1000)
    y_test_pred = np.zeros_like(y_test)
    res = predict_conformal_intervals(y_test_pred, q_hat=q_hat, alpha=0.10)
    metrics = evaluate_conformal_coverage(y_test, res)

    assert 0.85 <= metrics["empirical_coverage"] <= 0.95
    assert metrics["mean_interval_width"] > 0.0
