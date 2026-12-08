import json
from pathlib import Path

import numpy as np

from pathwise.vector_store import MIN_IVF_VECTORS, FaissVectorStore


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def test_exact_search_orders_by_cosine():
    vectors = np.eye(4, dtype=np.float32)
    records = [{"image_id": f"img-{i}", "answer": str(i)} for i in range(4)]
    store = FaissVectorStore(4)
    store.add(vectors, records)
    hits = store.search(np.array([0, 1, 0, 0], dtype=np.float32), k=2)
    assert hits[0].metadata["image_id"] == "img-1"
    assert hits[0].score == 1
    assert len(hits) == 2


def test_exclude_removes_nearest_image():
    vectors = np.eye(4, dtype=np.float32)
    records = [{"image_id": f"img-{i}"} for i in range(4)]
    store = FaissVectorStore(4)
    store.add(vectors, records)
    hits = store.search(vectors[1], k=2, exclude_image_ids={"img-1"})
    assert "img-1" not in {hit.metadata["image_id"] for hit in hits}
    assert hits[0].metadata["image_id"] == "img-0" or hits[0].score < 1


def test_ivf_finds_duplicate_and_roundtrips(tmp_path: Path):
    rng = np.random.default_rng(0)
    count = MIN_IVF_VECTORS + 8
    vectors = rng.normal(size=(count, 16)).astype(np.float32)
    vectors = _unit_rows(vectors)
    vectors[1] = vectors[0]
    records = [{"image_id": f"img-{i}", "question": f"q{i}", "answer": f"a{i}"} for i in range(count)]
    store = FaissVectorStore(16)
    store.add(vectors, records)
    message = store.build_ivf(nprobe=8)
    assert "Built IVF" in message
    hits = store.search(vectors[0], k=1, mode="ivf", exclude_image_ids={"img-0"})
    assert hits[0].metadata["image_id"] == "img-1"
    assert hits[0].score > 0.99

    store.save(tmp_path)
    loaded = FaissVectorStore.load(tmp_path)
    loaded_hits = loaded.search(vectors[0], k=1, mode="ivf", exclude_image_ids={"img-0"})
    assert loaded_hits[0].metadata["image_id"] == "img-1"
    subset = loaded.search_subset(vectors[0], ["img-1", "img-3"], k=1)
    assert subset[0].metadata["image_id"] == "img-1"


def test_small_index_skips_ivf(tmp_path: Path):
    store = FaissVectorStore(4)
    store.add(np.eye(4, dtype=np.float32), [{"image_id": f"img-{i}"} for i in range(4)])
    message = store.build_ivf()
    assert store.ivf is None
    assert "Skipped IVF" in message
    store.save(tmp_path)
    payload = json.loads((tmp_path / "meta.json").read_text())
    assert payload["nlist"] is None
    assert not (tmp_path / "ivf.faiss").exists()
