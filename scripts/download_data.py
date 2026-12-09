"""Download and cache all project datasets and SatCLIP pretrained checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from satclip_spatial.data import load_california_housing, load_turkey_climate
from satclip_spatial.embeddings import download_satclip_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Download datasets & SatCLIP checkpoints.")
    parser.add_argument("--skip-turkey", action="store_true", help="Skip Open-Meteo Turkey download.")
    parser.add_argument("--skip-satclip", action="store_true", help="Skip HuggingFace SatCLIP download.")
    args = parser.parse_args()

    print("[1/3] Caching California Housing dataset...")
    cal_df, cal_feats, cal_target = load_california_housing(cache=True)
    print(f"      -> Ready: {len(cal_df):,} rows, {len(cal_feats)} features, target='{cal_target}'")

    if not args.skip_turkey:
        print("[2/3] Downloading Turkey Climate/Solar dataset from Open-Meteo (free, no API key)...")
        tr_df, tr_feats, tr_target = load_turkey_climate(year=2024)
        print(f"      -> Ready: {len(tr_df):,} Turkish points, {len(tr_feats)} features, target='{tr_target}'")
    else:
        print("[2/3] Skipped Turkey dataset.")

    if not args.skip_satclip:
        print("[3/3] Downloading SatCLIP pretrained checkpoints (L40 & L10) from Hugging Face...")
        p40 = download_satclip_checkpoint("L40")
        p10 = download_satclip_checkpoint("L10")
        print(f"      -> L40 cached at: {p40}")
        print(f"      -> L10 cached at: {p10}")
    else:
        print("[3/3] Skipped SatCLIP checkpoints.")

    print("\nAll requested assets downloaded and cached successfully!")


if __name__ == "__main__":
    main()
