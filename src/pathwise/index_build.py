"""Build the image index and the question index from QA examples."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from pathwise.data import QAExample
from pathwise.embedder import encode_image_paths
from pathwise.vector_store import FaissVectorStore


def group_examples(examples: list[QAExample]) -> tuple[list[str], dict]:
    grouped: dict = {}
    image_ids: list[str] = []
    for example in examples:
        if example.image_id not in grouped:
            grouped[example.image_id] = {
                "image_id": example.image_id,
                "image_path": example.image_path,
                "split": example.split,
                "descriptions": [],
            }
            image_ids.append(example.image_id)
        grouped[example.image_id]["descriptions"].append(
            {"question": example.question, "answer": example.answer}
        )
    return image_ids, grouped


def build_indexes(
    examples: list[QAExample],
    embedder,
    index_dir: Path,
    manifest: dict,
    batch_size: int = 8,
    nprobe: int = 8,
) -> dict:
    if not examples:
        raise ValueError("No examples to index.")
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    image_ids, grouped = group_examples(examples)
    paths = [grouped[image_id]["image_path"] for image_id in image_ids]
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(missing[0])

    image_vectors = encode_image_paths(embedder, paths, batch_size=batch_size)
    image_records = [
        {
            "record_type": "image",
            "image_id": image_id,
            "image_path": grouped[image_id]["image_path"],
            "split": grouped[image_id]["split"],
            "descriptions": grouped[image_id]["descriptions"],
        }
        for image_id in image_ids
    ]
    image_store = FaissVectorStore(embedder.dim)
    image_store.add(image_vectors, image_records)
    image_store.build_ivf(nprobe=nprobe)
    image_store.save(index_dir / "images")

    question_vectors = embedder.encode_texts([example.question for example in examples])
    question_records = [
        {
            "record_type": "question",
            "image_id": example.image_id,
            "image_path": example.image_path,
            "split": example.split,
            "question": example.question,
            "answer": example.answer,
        }
        for example in examples
    ]
    question_store = FaissVectorStore(embedder.dim)
    question_store.add(question_vectors, question_records)
    question_store.build_ivf(nprobe=nprobe)
    question_store.save(index_dir / "questions")

    info = dict(manifest)
    info.update(
        {
            "num_qa": len(examples),
            "num_images": len(image_ids),
            "dim": int(embedder.dim),
            "embedder": embedder.name,
            "model": embedder.model_name,
            "ivf_images": image_store.ivf is not None,
            "ivf_questions": question_store.ivf is not None,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    (index_dir / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        f"Indexed {info['num_images']} images and {info['num_qa']} questions in {index_dir}.",
        flush=True,
    )
    return info
