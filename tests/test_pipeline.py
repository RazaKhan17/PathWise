from pathlib import Path

from PIL import Image

from pathwise.data import QAExample, dedup_examples, make_image_id
from pathwise.evaluate import exact_match, summarize_ranks, token_f1
from pathwise.index_build import group_examples
from pathwise.rag import format_context, blend_vectors, neighborhood_vote, _outside_collection
from pathwise.vector_store import Hit


def test_image_id_stable_after_png_roundtrip(tmp_path: Path):
    image = Image.new("RGB", (20, 10), (1, 2, 3))
    first = make_image_id(image)
    path = tmp_path / "x.png"
    image.save(path)
    with Image.open(path) as reloaded:
        second = make_image_id(reloaded.convert("RGB"))
    assert first == second


def test_dedup_and_grouping():
    examples = [
        QAExample("a", "a.png", "What is shown?", "liver", "train"),
        QAExample("a", "a.png", "what is shown?", "Liver", "train"),
        QAExample("a", "a.png", "Is it benign?", "yes", "train"),
    ]
    unique = dedup_examples(examples)
    assert len(unique) == 2
    image_ids, grouped = group_examples(unique)
    assert image_ids == ["a"]
    assert len(grouped["a"]["descriptions"]) == 2


def test_metrics():
    assert exact_match("Yes!", "yes")
    assert token_f1("fat necrosis", "foci of fat necrosis") > 0.5
    summary = summarize_ranks([1, 2, None], ks=(1, 5))
    assert summary["recall@1"] == 1 / 3
    assert summary["recall@5"] == 2 / 3
    assert abs(summary["mrr"] - (1 + 0.5) / 3) < 1e-9


def test_context_includes_retrieved_answer():
    hits = [Hit(0.8, {"question": "where is it", "answer": "tubules"})]
    text = "\n".join(format_context(hits, []))
    assert "tubules" in text
    assert "where is it" in text


def test_blend_sits_between_image_and_question():
    import numpy as np

    image = np.array([1.0, 0.0], dtype=np.float32)
    text = np.array([0.0, 1.0], dtype=np.float32)
    mid = blend_vectors(image, text, 0.5)
    assert abs(float(mid @ image) - float(mid @ text)) < 1e-6
    assert abs(float(np.linalg.norm(mid)) - 1.0) < 1e-5
    assert np.allclose(blend_vectors(image, text, 1.0), image)
    assert np.allclose(blend_vectors(image, text, 0.0), text)


def test_similarity_weighted_vote():
    hits = [
        Hit(0.9, {"answer": "Yes."}),
        Hit(0.2, {"answer": "no"}),
        Hit(0.2, {"answer": "no"}),
    ]
    vote = neighborhood_vote(hits)
    assert vote["yes"] == 1
    assert vote["no"] == 2
    assert vote["winner"] == "yes"


def test_exact_match_is_inside_the_collection():
    assert _outside_collection(True, False, [Hit(1.0, {})]) is False
    assert _outside_collection(True, False, [Hit(0.81, {})]) is True
    assert _outside_collection(True, True, [Hit(0.81, {})]) is False




def test_domain_cutoff_is_a_low_percentile_of_nearest_other_similarity():
    import numpy as np
    from pathwise.rag import domain_cutoff_from_vectors
    from pathwise.vector_store import l2_normalize

    # Three tight pairs: each vector's closest other vector is its pair partner.
    base = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    vectors = l2_normalize(np.vstack([base, base + 0.1 * np.roll(base, 1, axis=1)]))
    nearest = (vectors @ vectors.T - 2 * np.eye(6)).max(axis=1)
    assert domain_cutoff_from_vectors(vectors, 0.0) == np.float32(nearest.min())
    assert domain_cutoff_from_vectors(vectors, 100.0) == np.float32(nearest.max())
    # Self-similarity (1.0) must never count as the nearest neighbor.
    assert domain_cutoff_from_vectors(vectors, 100.0) < 1.0
    assert domain_cutoff_from_vectors(vectors[:1], 1.0) is None


def test_image_only_answer_keeps_questions_and_leaves_bare_yes_no_out():
    from pathwise.rag import neighbor_descriptions, summarize_neighbors

    hits = [
        Hit(score=0.9, metadata={"image_id": "a", "descriptions": [
            {"question": "is necrosis present?", "answer": "yes"},
            {"question": "what organ is this?", "answer": "kidney"},
            {"question": "what is the contour?", "answer": "reniform"},
        ]}),
        Hit(score=0.8, metadata={"image_id": "b", "descriptions": [
            {"question": "is this benign?", "answer": "no"},
        ]}),
    ]
    pairs = neighbor_descriptions(hits, per_slide=2)
    # Open-ended answers come first within a slide, at most two per slide.
    assert [(p["image_id"], p["answer"]) for p in pairs] == [("a", "kidney"), ("a", "reniform"), ("b", "no")]
    # A yes/no answer is never separated from its question.
    assert pairs[2]["question"] == "is this benign?" and pairs[2]["yes_no"]

    line = summarize_neighbors(pairs)
    assert "kidney; reniform" in line
    assert "no" not in line.split(":", 1)[1].replace("reniform", "").split()
    assert "0.80 to 0.90" in line


def test_image_only_answer_with_only_yes_no_points_to_the_questions():
    from pathwise.rag import neighbor_descriptions, summarize_neighbors

    hits = [Hit(score=0.7, metadata={"image_id": "a", "descriptions": [{"question": "is it red?", "answer": "yes"}]})]
    line = summarize_neighbors(neighbor_descriptions(hits))
    assert "only have yes/no descriptions" in line
    assert summarize_neighbors([]) == "No similar images were found in the index."
