"""Load a saved PLIP index."""

from __future__ import annotations

import json
from pathlib import Path

from pathwise.embedder import PLIPEmbedder, default_device
from pathwise.vector_store import FaissVectorStore


def default_index_dir() -> Path:
    full = Path("indexes/pathvqa/manifest.json")
    train = Path("indexes/train/manifest.json")
    if full.exists():
        return Path("indexes/pathvqa")
    if train.exists():
        return Path("indexes/train")
    return Path("indexes/pathvqa")


def load_manifest(index_dir: Path) -> dict:
    path = Path(index_dir) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No index at {index_dir}. Build one with "
            "`pathwise build --split all --limit 0 --index-dir indexes/pathvqa`."
        )
    return json.loads(path.read_text())


def load_stack(index_dir: Path, device: str = "auto", batch_size: int = 8):
    index_dir = Path(index_dir)
    manifest = load_manifest(index_dir)
    if manifest.get("embedder") != "plip":
        raise ValueError(
            f"Index at {index_dir} was not built with PLIP. Rebuild it with `pathwise build`."
        )
    resolved = default_device() if device == "auto" else device
    embedder = PLIPEmbedder(
        model_name=manifest.get("model", "vinid/plip"),
        device=resolved,
        batch_size=batch_size,
    )
    image_store = FaissVectorStore.load(index_dir / "images")
    qa_store = FaissVectorStore.load(index_dir / "questions")
    if embedder.dim != image_store.dim:
        raise ValueError(
            f"Encoder dimension {embedder.dim} does not match the image index ({image_store.dim})."
        )
    return manifest, embedder, image_store, qa_store
