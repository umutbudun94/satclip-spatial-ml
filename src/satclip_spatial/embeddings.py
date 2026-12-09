"""SatCLIP Location Encoder wrapper with disk caching (CPU-friendly, zero imagery download)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from huggingface_hub import hf_hub_download

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

CHECKPOINT_FILES = {
    "L40": ("microsoft/SatCLIP-ViT16-L40", "satclip-vit16-l40.ckpt"),
    "L10": ("microsoft/SatCLIP-ViT16-L10", "satclip-vit16-l10.ckpt"),
}


def download_satclip_checkpoint(resolution: Literal["L40", "L10"] = "L40") -> Path:
    """Download the official SatCLIP pretrained checkpoint from Hugging Face."""
    if resolution not in CHECKPOINT_FILES:
        raise ValueError(f"Unsupported SatCLIP resolution: {resolution}. Choose 'L40' or 'L10'.")
    repo_id, filename = CHECKPOINT_FILES[resolution]
    local_path = hf_hub_download(repo_id=repo_id, filename=filename)
    return Path(local_path)


def extract_satclip_embeddings(
    lats: np.ndarray,
    lons: np.ndarray,
    resolution: Literal["L40", "L10"] = "L40",
    batch_size: int = 512,
    cache_name: str | None = None,
    device: str = "cpu",
) -> np.ndarray:
    """Encode (lat, lon) coordinates into 256-dim SatCLIP embeddings on CPU/GPU.

    Note: SatCLIP expects input coordinates ordered as [longitude, latitude] in degrees.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{cache_name}_satclip_{resolution}.npy" if cache_name else None

    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape[0] == len(lats):
            return cached

    import importlib.util
    import sys
    import types

    spec = importlib.util.find_spec("satclip")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(
            "Official SatCLIP package not found. Install via:\n"
            "  pip install --no-deps git+https://github.com/microsoft/satclip.git\n"
            "(or run .\\scripts\\setup_and_download.ps1)"
        )
    # Bypass satclip/__init__.py which eagerly imports lightning/torchgeo/rasterio
    if "satclip" not in sys.modules:
        pkg = types.ModuleType("satclip")
        pkg.__path__ = list(spec.submodule_search_locations)
        sys.modules["satclip"] = pkg
    from satclip.location_encoder import LocationEncoder, get_neural_network, get_positional_encoding

    ckpt_path = download_satclip_checkpoint(resolution=resolution)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    hp = ckpt["hyper_parameters"]
    posenc = get_positional_encoding(
        hp["le_type"],
        hp["legendre_polys"],
        hp.get("harmonics_calculation", "analytic"),
        hp["min_radius"],
        hp["max_radius"],
        hp["frequency_num"],
    )
    nnet = get_neural_network(
        hp["pe_type"],
        posenc.embedding_dim,
        hp["embed_dim"],
        hp["capacity"],
        hp["num_hidden_layers"],
    )
    state_dict = {
        k[k.index("nnet") :]: v
        for k, v in ckpt["state_dict"].items()
        if "nnet" in k
    }
    model = LocationEncoder(posenc, nnet).double().to(device)
    model.load_state_dict(state_dict)
    model.eval()

    # SatCLIP convention: (lon, lat) in float64/float32
    coords = np.column_stack([lons, lats]).astype(np.float64)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(coords), batch_size):
            batch = torch.from_numpy(coords[start : start + batch_size]).to(device)
            emb = model(batch).detach().cpu().numpy().astype(np.float32)
            chunks.append(emb)

    embeddings = np.vstack(chunks)
    if cache_path is not None:
        np.save(cache_path, embeddings)
    return embeddings


def find_similar_locations(
    embeddings: np.ndarray, query_idx: int, top_k: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Find the most visually/environmentally similar locations via cosine similarity."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    normed = embeddings / norms
    sims = normed @ normed[query_idx]
    sims[query_idx] = -np.inf
    top_indices = np.argsort(sims)[::-1][:top_k]
    return top_indices, sims[top_indices]
