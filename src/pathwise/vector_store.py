"""FAISS indexes with metadata.

Vectors are stored L2-normalized. IndexFlatIP then ranks by cosine similarity.
IndexIVFFlat is the approximate index: it searches a few partitions instead of
every vector. Both indexes use the inner-product metric.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

# PyTorch and FAISS both ship OpenMP. On macOS the second import can abort
# the process unless this is set before either native library loads.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss
import numpy as np

MIN_IVF_VECTORS = 32


@dataclass
class Hit:
    score: float
    metadata: dict


class FaissVectorStore:
    def __init__(self, dim: int):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.flat = faiss.IndexFlatIP(dim)
        self.ivf = None
        self.vectors: np.ndarray | None = None
        self.meta: list[dict] = []
        self.nlist: int | None = None
        self.nprobe: int | None = None

    def add(self, vectors: np.ndarray, records: list[dict]) -> None:
        vectors = l2_normalize(vectors)
        if vectors.shape[0] != len(records):
            raise ValueError("Each vector needs one metadata record.")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"Expected dimension {self.dim}, got {vectors.shape[1]}.")
        self.flat.add(vectors)
        stacked = vectors.copy()
        self.vectors = stacked if self.vectors is None else np.vstack([self.vectors, stacked])
        self.meta.extend(records)
        self.ivf = None
        self.nlist = None
        self.nprobe = None

    def build_ivf(self, nlist: int | None = None, nprobe: int = 8) -> str:
        """Train an approximate index on the vectors already added."""
        count = 0 if self.vectors is None else int(self.vectors.shape[0])
        if count < MIN_IVF_VECTORS:
            self.ivf = None
            message = (
                f"Skipped IVF because the index has {count} vectors "
                f"(minimum is {MIN_IVF_VECTORS}). Exact search is still available."
            )
            print(message, flush=True)
            return message

        chosen_nlist = nlist or min(64, max(4, int(math.sqrt(count))))
        chosen_nlist = max(1, min(chosen_nlist, count))
        quantizer = faiss.IndexFlatIP(self.dim)
        ivf = faiss.IndexIVFFlat(quantizer, self.dim, chosen_nlist, faiss.METRIC_INNER_PRODUCT)
        training = np.ascontiguousarray(self.vectors, dtype=np.float32)
        ivf.train(training)
        ivf.add(training)
        ivf.nprobe = max(1, min(nprobe, chosen_nlist))
        self.ivf = ivf
        self.nlist = chosen_nlist
        self.nprobe = int(ivf.nprobe)
        message = f"Built IVF index with nlist={self.nlist} and nprobe={self.nprobe}."
        print(message, flush=True)
        return message

    def resolve_mode(self, mode: str) -> str:
        if mode == "ivf" and self.ivf is not None:
            return "ivf"
        return "flat"

    def search(
        self,
        query: np.ndarray,
        k: int = 5,
        mode: str = "flat",
        exclude_image_ids: set[str] | None = None,
    ) -> list[Hit]:
        query = l2_normalize(query)
        exclude = set(exclude_image_ids or [])
        if k <= 0 or self.flat.ntotal == 0:
            return []
        mode = self.resolve_mode(mode)
        index = self.ivf if mode == "ivf" else self.flat
        window = _window(index.ntotal, k, bool(exclude))
        hits = self._take(index, query, window, k, exclude)
        # Hold-out can consume the top of an approximate list. Fill the rest
        # from the exact index so a removed image does not leave the page short.
        if exclude and len(hits) < k:
            hits = self._take(self.flat, query, self.flat.ntotal, k, exclude)
        return hits

    def search_subset(self, query: np.ndarray, image_ids, k: int = 5) -> list[Hit]:
        """Exact cosine search restricted to records for the given images."""
        if self.vectors is None or k <= 0:
            return []
        allowed = set(image_ids)
        indices = [i for i, record in enumerate(self.meta) if record.get("image_id") in allowed]
        if not indices:
            return []
        query_row = l2_normalize(query)[0]
        scores = self.vectors[indices] @ query_row
        order = np.argsort(-scores)[:k]
        hits = []
        for position in order:
            row = indices[int(position)]
            hits.append(Hit(float(scores[int(position)]), dict(self.meta[row])))
        return hits

    def known_image_ids(self) -> set[str]:
        return {record["image_id"] for record in self.meta if record.get("image_id")}

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.vectors is None or len(self.meta) != self.flat.ntotal:
            raise ValueError("Refusing to save an empty or out-of-sync index.")
        faiss.write_index(self.flat, str(directory / "flat.faiss"))
        ivf_path = directory / "ivf.faiss"
        if self.ivf is None:
            if ivf_path.exists():
                ivf_path.unlink()
        else:
            faiss.write_index(self.ivf, str(ivf_path))
        np.save(directory / "vectors.npy", self.vectors)
        payload = {
            "dim": self.dim,
            "metric": "inner_product_on_l2_normalized_vectors",
            "nlist": self.nlist,
            "nprobe": self.nprobe,
            "records": self.meta,
        }
        (directory / "meta.json").write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def load(cls, directory: Path) -> "FaissVectorStore":
        directory = Path(directory)
        payload = json.loads((directory / "meta.json").read_text())
        store = cls(int(payload["dim"]))
        store.flat = faiss.read_index(str(directory / "flat.faiss"))
        store.vectors = np.load(directory / "vectors.npy")
        store.meta = list(payload["records"])
        store.nlist = payload.get("nlist")
        store.nprobe = payload.get("nprobe")
        if len(store.meta) != store.flat.ntotal:
            raise ValueError(f"Metadata and FAISS index are out of sync in {directory}.")
        ivf_path = directory / "ivf.faiss"
        if ivf_path.exists():
            store.ivf = faiss.read_index(str(ivf_path))
            if store.nprobe:
                store.ivf.nprobe = int(store.nprobe)
        return store

    def _take(self, index, query: np.ndarray, window: int, k: int, exclude: set[str]) -> list[Hit]:
        if window <= 0:
            return []
        scores, ids = index.search(query, window)
        hits: list[Hit] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            record = self.meta[int(idx)]
            if record.get("image_id") in exclude:
                continue
            hits.append(Hit(float(score), dict(record)))
            if len(hits) >= k:
                break
        return hits


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(vectors, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.clip(norms, 1e-12, None)


def _window(ntotal: int, k: int, excluding: bool) -> int:
    if not excluding:
        return min(ntotal, k)
    return min(ntotal, k + 100)
