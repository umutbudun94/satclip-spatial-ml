"""Reproducible end-to-end benchmark: Random CV vs Spatial Block CV + 4-way SatCLIP Ablation + Conformal."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from satclip_spatial.conformal import (
    calibrate_split_conformal,
    evaluate_conformal_coverage,
    predict_conformal_intervals,
)
from satclip_spatial.data import load_dataset
from satclip_spatial.embeddings import extract_satclip_embeddings
from satclip_spatial.evaluate import compute_regression_metrics, format_results_markdown
from satclip_spatial.models import build_feature_matrix, fit_regressor
from satclip_spatial.splits import (
    make_random_split,
    make_spatial_block_split,
    save_split_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SatCLIP spatial generalization benchmark.")
    parser.add_argument("--dataset", choices=["california_housing", "turkey_climate"], default="california_housing")
    parser.add_argument("--resolution", choices=["L40", "L10"], default="L40")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", default=["ridge", "hist_gbdt", "catboost"])
    parser.add_argument("--skip-satclip", action="store_true", help="Run only non-SatCLIP baselines.")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    ds_cfg = cfg["datasets"][args.dataset]

    print(f"Loading dataset '{args.dataset}'...")
    df, feature_cols, target_col = load_dataset(args.dataset)
    y = df[target_col].to_numpy(dtype=np.float64)

    satclip_emb = None
    if not args.skip_satclip:
        print(f"Extracting/loading SatCLIP ({args.resolution}) embeddings on CPU...")
        satclip_emb = extract_satclip_embeddings(
            lats=df["Latitude"].to_numpy(),
            lons=df["Longitude"].to_numpy(),
            resolution=args.resolution,
            cache_name=args.dataset,
            device="cpu",
        )
        print(f"SatCLIP embeddings shape: {satclip_emb.shape}")

    grid_shape = tuple(ds_cfg["spatial_grid"])
    buffer_km = float(ds_cfg["buffer_km"])
    alpha = float(cfg["conformal"]["alpha"])
    cal_frac = float(cfg["conformal"]["calibration_fraction"])

    splits = [
        make_random_split(df, test_fraction=0.20, cal_fraction=cal_frac, seed=args.seed, grid_shape=grid_shape),
        make_spatial_block_split(
            df,
            grid_shape=grid_shape,
            test_block_fraction=0.20,
            cal_block_fraction=cal_frac,
            buffer_km=buffer_km,
            seed=args.seed,
        ),
    ]

    for sp in splits:
        save_split_manifest(sp, ROOT / "data" / "splits" / f"{args.dataset}_{sp.split_type}_seed{args.seed}.json")

    feature_modes = ["no_coords", "raw_coords"]
    if satclip_emb is not None:
        feature_modes += ["satclip_only", "satclip_plus_features"]

    rows = []
    pred_records = []

    for sp in splits:
        print(f"\n=== Split: {sp.split_type} (train={len(sp.train_idx)}, cal={len(sp.cal_idx)}, test={len(sp.test_idx)}, buffer_dropped={sp.dropped_buffer_count}) ===")
        for mode in feature_modes:
            X = build_feature_matrix(df, feature_cols, satclip_emb, mode=mode)
            X_tr, y_tr = X[sp.train_idx], y[sp.train_idx]
            X_cal, y_cal = X[sp.cal_idx], y[sp.cal_idx]
            X_te, y_te = X[sp.test_idx], y[sp.test_idx]

            for model_name in args.models:
                try:
                    fit_res = fit_regressor(
                        model_name=model_name,
                        X_train=X_tr,
                        y_train=y_tr,
                        seed=args.seed,
                        max_tabpfn_train=int(ds_cfg["max_tabpfn_train"]),
                    )
                    t0 = time.perf_counter()
                    y_cal_pred = fit_res.model.predict(X_cal)
                    y_te_pred = fit_res.model.predict(X_te)
                    pred_ms = (time.perf_counter() - t0) * 1000.0

                    q_hat = calibrate_split_conformal(y_cal, y_cal_pred, alpha=alpha)
                    conf_res = predict_conformal_intervals(y_te_pred, q_hat=q_hat, alpha=alpha)

                    reg_metrics = compute_regression_metrics(
                        y_te, y_te_pred, block_ids=sp.block_ids[sp.test_idx]
                    )
                    conf_metrics = evaluate_conformal_coverage(y_te, conf_res)

                    row = {
                        "dataset": args.dataset,
                        "resolution": args.resolution if "satclip" in mode else "-",
                        "seed": args.seed,
                        "split_type": sp.split_type,
                        "model": model_name,
                        "feature_mode": mode,
                        "train_rows": fit_res.train_rows_used,
                        "fit_seconds": fit_res.fit_seconds,
                        "predict_ms": pred_ms,
                        **reg_metrics,
                        **conf_metrics,
                    }
                    rows.append(row)
                    print(
                        f"  [{model_name:10s} | {mode:21s}] "
                        f"MAE={row['mae']:.4f}  R2={row['r2']:.4f}  "
                        f"Cov={row['empirical_coverage']:.3f}  Width={row['mean_interval_width']:.4f}"
                    )

                    # Save test predictions for the interactive Streamlit map
                    if sp.split_type.startswith("spatial_buf") and mode in ("raw_coords", "satclip_plus_features"):
                        sub = df.iloc[sp.test_idx][["Latitude", "Longitude", target_col]].copy()
                        sub["model"] = model_name
                        sub["feature_mode"] = mode
                        sub["y_pred"] = y_te_pred
                        sub["abs_error"] = np.abs(y_te - y_te_pred)
                        sub["y_lower"] = conf_res.y_lower
                        sub["y_upper"] = conf_res.y_upper
                        sub["interval_width"] = conf_res.widths
                        pred_records.append(sub)
                except Exception as exc:
                    print(f"  [SKIP {model_name} | {mode}] {exc}")

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(rows)
    csv_path = reports_dir / f"benchmark_{args.dataset}_{args.resolution}_seed{args.seed}.csv"
    md_path = reports_dir / f"benchmark_{args.dataset}_{args.resolution}_seed{args.seed}.md"
    results_df.to_csv(csv_path, index=False)
    md_path.write_text(format_results_markdown(results_df), encoding="utf-8")

    if pred_records:
        preds_df = pd.concat(pred_records, ignore_index=True)
        preds_df.to_parquet(reports_dir / f"map_predictions_{args.dataset}.parquet", index=False)

    print(f"\nSaved benchmark results to: {csv_path}")
    print(f"Saved Markdown summary to:  {md_path}")


if __name__ == "__main__":
    main()
