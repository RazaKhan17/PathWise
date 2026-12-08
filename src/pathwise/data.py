"""PathVQA loading. Images are cached as RGB PNGs under data/cache/images."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

DATASET_NAME = "flaviagiammarino/path-vqa"


@dataclass(frozen=True)
class QAExample:
    image_id: str
    image_path: str
    question: str
    answer: str
    split: str


def make_image_id(image: Image.Image) -> str:
    """Stable id from RGB pixels and size. PNG round-trips keep the same id."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    digest = hashlib.sha1()
    digest.update(f"{width}x{height}".encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()[:16]


def to_pil(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, dict):
        if image.get("bytes"):
            return Image.open(io.BytesIO(image["bytes"]))
        if image.get("path"):
            return Image.open(image["path"])
    raise TypeError(f"Unsupported image value: {type(image)}")


def dedup_examples(examples: list[QAExample]) -> list[QAExample]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[QAExample] = []
    for example in examples:
        key = (
            example.image_id,
            example.question.strip().lower(),
            example.answer.strip().lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(example)
    return unique


def load_images(paths: list[str]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB").copy())
    return images


def iterate_pathvqa(split: str, limit: int | None):
    """Yield raw PathVQA rows.

    A limit stops after that many raw rows. Streaming is tried first so a small
    build can start without waiting for every shard. If streaming is unavailable,
    the full split is downloaded and then truncated.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            'Loading PathVQA needs the datasets package. Install it with: pip install -e ".[models]"'
        ) from exc

    if limit is not None:
        try:
            streamed = load_dataset(DATASET_NAME, split=split, streaming=True)
            iterator = iter(streamed)
            first = next(iterator)
        except StopIteration:
            return
        except Exception as exc:
            print(
                f"Streaming load failed ({exc}). Downloading the full {split} split instead.",
                flush=True,
            )
        else:
            yield first
            count = 1
            for row in iterator:
                if count >= limit:
                    break
                yield row
                count += 1
            return

    print(
        f"No row limit set. The full {split} split will be downloaded and indexed.",
        flush=True,
    )
    dataset = load_dataset(DATASET_NAME, split=split)
    yield from dataset


def load_pathvqa(split: str, limit: int | None, cache_dir: Path) -> list[QAExample]:
    """Cache RGB PNG copies and return de-duplicated question-answer rows."""
    cache_dir = Path(cache_dir)
    image_dir = cache_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    examples: list[QAExample] = []
    for row in iterate_pathvqa(split, limit):
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()
        if not question or not answer:
            continue
        image = to_pil(row["image"]).convert("RGB")
        image_id = make_image_id(image)
        path = image_dir / f"{image_id}.png"
        if not path.exists():
            image.save(path, format="PNG")
        image.close()
        examples.append(
            QAExample(
                image_id=image_id,
                image_path=str(path),
                question=question,
                answer=answer,
                split=split,
            )
        )
    unique = dedup_examples(examples)
    removed = len(examples) - len(unique)
    print(
        f"Kept {len(unique)} question-answer pairs from {split} ({removed} duplicates removed).",
        flush=True,
    )
    return unique


PATHVQA_SPLITS = ("train", "validation", "test")


def load_pathvqa_splits(split: str, limit: int | None, cache_dir: Path) -> list[QAExample]:
    """Load one split, or every split when split is 'all'."""
    names = PATHVQA_SPLITS if split == "all" else (split,)
    examples: list[QAExample] = []
    for name in names:
        examples.extend(load_pathvqa(name, limit, cache_dir))
    if split == "all":
        examples = dedup_examples(examples)
        print(f"Combined corpus: {len(examples)} question-answer pairs.", flush=True)
    return examples
