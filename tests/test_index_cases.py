"""Checks against the built PathVQA index.

Skipped when indexes/pathvqa is absent. These load PLIP from the local cache.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pathwise.rag import NearestAnswerGenerator, PathologyRAG
from pathwise.system import load_stack

INDEX = Path("indexes/pathvqa")
pytestmark = pytest.mark.skipif(
    not (INDEX / "manifest.json").exists(),
    reason="Build indexes/pathvqa before running these cases.",
)


@pytest.fixture(scope="module")
def stack():
    manifest, embedder, image_store, qa_store = load_stack(INDEX, device="cpu", batch_size=8)
    rag = PathologyRAG(embedder, image_store, qa_store, NearestAnswerGenerator())
    return rag, image_store, qa_store


def _open(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _image_for_question(image_store, prefix: str) -> dict:
    for record in image_store.meta:
        question = record["descriptions"][0]["question"].lower()
        if question.startswith(prefix):
            return record
    raise AssertionError(f"No indexed slide starts with {prefix!r}")


def _question(qa_store, prefix: str) -> dict:
    for record in qa_store.meta:
        if record["question"].lower().startswith(prefix):
            return record
    raise AssertionError(f"No indexed question starts with {prefix!r}")


def _unrelated_images() -> list[tuple[str, Image.Image]]:
    landscape = Image.new("RGB", (320, 240), (30, 120, 220))
    draw = ImageDraw.Draw(landscape)
    draw.rectangle((0, 140, 320, 240), fill=(40, 160, 60))
    draw.ellipse((230, 30, 290, 90), fill=(240, 210, 40))

    rng = np.random.default_rng(0)
    noise = Image.fromarray(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), "RGB")

    text = Image.new("RGB", (320, 240), "white")
    draw = ImageDraw.Draw(text)
    draw.rectangle((20, 20, 300, 220), outline="black", width=4)
    draw.text((70, 110), "NOT A SLIDE", fill="black")
    return [("landscape", landscape), ("noise", noise), ("text", text)]


def test_indexed_slide_retrieves_itself(stack):
    rag, image_store, _ = stack
    record = _image_for_question(image_store, "where are liver stem cells")
    hits = rag.search_images_by_image(_open(record["image_path"]), k=3)
    assert hits[0].metadata["image_id"] == record["image_id"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_hold_out_does_not_return_the_query_slide(stack):
    rag, image_store, _ = stack
    record = _image_for_question(image_store, "where are liver stem cells")
    question = record["descriptions"][0]["question"]
    result = rag.answer(question=question, image=_open(record["image_path"]), k=5, use_vote=True)
    assert result.held_out
    assert result.outside_collection is False
    assert record["image_id"] not in {hit.metadata["image_id"] for hit in result.image_hits}
    assert "canals of hering" not in result.answer.lower()


def test_yes_no_vote_on_a_known_slide(stack):
    rag, _, qa_store = stack
    record = _question(qa_store, "is embolus derived")
    result = rag.answer(
        question=record["question"],
        image=_open(record["image_path"]),
        k=5,
        use_vote=True,
    )
    assert result.held_out
    assert result.outside_collection is False
    assert record["image_id"] not in {hit.metadata["image_id"] for hit in result.image_hits}
    assert result.vote is not None
    assert result.vote["winner"] == "yes"
    assert result.answer == "yes"


def test_unrelated_image_is_rejected_as_out_of_domain(stack):
    rag, image_store, _ = stack
    known = image_store.known_image_ids()
    cutoff = rag.domain_cutoff
    assert cutoff is not None and 0.5 < cutoff < 1.0
    for name, image in _unrelated_images():
        if name == "text":
            continue  # mostly white; see test_mostly_white_image_is_a_known_miss
        result = rag.answer(question="what is shown?", image=image, k=3, use_vote=True)
        assert result.held_out is False, name
        assert result.query_image_id not in known, name
        assert result.out_of_domain is True, name
        assert result.domain_score < result.domain_cutoff, name
        assert result.answer.lower().startswith("this does not look like a pathology slide"), name
        assert f"{result.domain_score:.2f}" in result.answer, name
        # The nearest slides are still returned, so the demo can show why it refused.
        assert result.image_hits and result.image_hits[0].metadata["image_id"] in known, name

    landscape = _unrelated_images()[0][1]
    yes_no = rag.answer(question="is there necrosis?", image=landscape, k=5, use_vote=True)
    assert yes_no.out_of_domain is True
    assert yes_no.vote is None
    assert yes_no.answer.strip().lower() not in {"yes", "no"}


@pytest.mark.xfail(
    reason="Known limitation: a mostly white picture is close to PathVQA images with white "
    "backgrounds (gross specimens, textbook figures), so the similarity cutoff accepts it.",
    strict=True,
)
def test_mostly_white_image_is_a_known_miss(stack):
    rag, _, _ = stack
    text = dict(_unrelated_images())["text"]
    result = rag.answer(question="what is shown?", image=text, k=3)
    assert result.out_of_domain is True


def test_indexed_slide_is_not_out_of_domain(stack):
    rag, image_store, _ = stack
    record = _image_for_question(image_store, "where are liver stem cells")
    result = rag.answer(question="what is present?", image=_open(record["image_path"]), k=5)
    assert result.held_out
    assert result.out_of_domain is False
    assert result.domain_score >= result.domain_cutoff


def test_domain_check_can_be_turned_off(stack):
    rag, _, _ = stack
    plain = PathologyRAG(rag.embedder, rag.image_store, rag.qa_store, NearestAnswerGenerator(), domain_percentile=None)
    landscape = _unrelated_images()[0][1]
    result = plain.answer(question="what is shown?", image=landscape, k=3)
    assert result.out_of_domain is False
    assert result.domain_cutoff is None
    assert result.outside_collection is True
    assert result.answer.lower().startswith("this picture is not in the collection")
