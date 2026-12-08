"""Retrieval and answer composition.

Asking a question about an image does three things:

1. Embed the image and retrieve similar indexed images.
2. Hold out the query image when it is already indexed, so its own
   descriptions cannot be copied back as the answer.
3. Among questions attached to the neighbor images, pick the question
   whose embedding is closest to the user question.

The answer is the stored description of the closest neighbor question. For a yes/no question, similar cases vote with their similarity. No language model is called.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

from pathwise.data import make_image_id
from pathwise.vector_store import FaissVectorStore, Hit, l2_normalize

DISCLAIMER = (
    "Coursework demo only. Retrieved text is not a diagnosis and must not be used for clinical decisions."
)

# Percentile of real slides' nearest-other-slide similarity used as the
# out-of-domain cutoff. 0.5 means about 0.5% of real indexed slides would be rejected.
# On the full PathVQA index this is a cosine similarity of about 0.84.
DOMAIN_PERCENTILE = 0.5


@dataclass
class RAGResult:
    answer: str
    question: str | None
    query_image_id: str | None
    held_out: bool
    index_mode: str
    note: str
    image_hits: list[Hit]
    question_hits: list[Hit]
    generator: str
    context_lines: list[str]
    image_weight: float = 1.0
    vote: dict | None = None
    outside_collection: bool = False
    out_of_domain: bool = False
    domain_score: float | None = None
    domain_cutoff: float | None = None
    # Image-only queries: question -> answer pairs from the neighbor slides,
    # in order of slide similarity. Each item: question, answer, score, image_id.
    descriptions: list[dict] | None = None


class NearestAnswerGenerator:
    name = "nearest"

    def generate(self, question: str | None, question_hits: list[Hit], image_hits: list[Hit]) -> str:
        if question and question_hits:
            return str(question_hits[0].metadata["answer"])
        if not question:
            return summarize_neighbors(neighbor_descriptions(image_hits))
        descriptions = _unique_descriptions(image_hits)
        if descriptions:
            return descriptions[0][1]
        if question:
            return "No similar descriptions were found in the index."
        return "No similar images were found in the index."


class PathologyRAG:
    def __init__(
        self,
        embedder,
        image_store: FaissVectorStore,
        qa_store: FaissVectorStore,
        generator,
        domain_percentile: float | None = DOMAIN_PERCENTILE,
    ):
        self.embedder = embedder
        self.image_store = image_store
        self.qa_store = qa_store
        self.generator = generator
        self.domain_percentile = domain_percentile
        self._domain_cutoff: float | None = None

    @property
    def domain_cutoff(self) -> float | None:
        """Similarity below which an uploaded picture is treated as not a pathology slide.

        Computed once from the index: for every indexed slide, the cosine similarity
        to its closest *other* slide. The cutoff is a low percentile of those scores,
        so it says how close a real slide usually is to the collection.
        """
        if self.domain_percentile is None:
            return None
        if self._domain_cutoff is None:
            self._domain_cutoff = domain_cutoff_from_vectors(
                self.image_store.vectors, self.domain_percentile
            )
        return self._domain_cutoff

    def search_images_by_text(self, text: str, k: int = 5, mode: str = "flat") -> list[Hit]:
        vector = self.embedder.encode_texts([text])[0]
        return self.image_store.search(vector, k=k, mode=mode)

    def search_images_by_image(
        self,
        image: Image.Image,
        k: int = 5,
        mode: str = "flat",
        exclude_image_ids: set[str] | None = None,
    ) -> list[Hit]:
        vector = self.embedder.encode_images([image.convert("RGB")])[0]
        return self.image_store.search(vector, k=k, mode=mode, exclude_image_ids=exclude_image_ids)

    def search_questions(
        self,
        text: str,
        k: int = 5,
        mode: str = "flat",
        exclude_image_ids: set[str] | None = None,
    ) -> list[Hit]:
        vector = self.embedder.encode_texts([text])[0]
        return self.qa_store.search(vector, k=k, mode=mode, exclude_image_ids=exclude_image_ids)

    def answer(
        self,
        question: str | None = None,
        image: Image.Image | None = None,
        k: int = 5,
        mode: str = "flat",
        hold_out_self: bool = True,
        image_weight: float = 1.0,
        use_vote: bool = False,
    ) -> RAGResult:
        if question is None and image is None:
            raise ValueError("Provide a question, an image, or both.")

        query_image_id = make_image_id(image) if image is not None else None
        held_out = bool(
            hold_out_self
            and query_image_id
            and query_image_id in self.image_store.known_image_ids()
        )
        exclude = {query_image_id} if held_out and query_image_id else set()
        index_mode = self.image_store.resolve_mode(mode)

        image_vector = (
            self.embedder.encode_images([image.convert("RGB")])[0] if image is not None else None
        )
        question_vector = self.embedder.encode_texts([question])[0] if question else None
        query_vector = blend_vectors(image_vector, question_vector, image_weight)

        # Out-of-domain check uses the picture alone, whatever the slider says, and
        # always exact search, so the score is comparable with the cutoff.
        domain_score: float | None = None
        cutoff = self.domain_cutoff if image_vector is not None else None
        if cutoff is not None:
            nearest = self.image_store.search(image_vector, k=1, mode="flat", exclude_image_ids=exclude)
            domain_score = float(nearest[0].score) if nearest else None
        out_of_domain = domain_score is not None and cutoff is not None and domain_score < cutoff

        image_hits: list[Hit] = []
        if query_vector is not None and (image is not None or question):
            image_hits = self.image_store.search(
                query_vector, k=k, mode=mode, exclude_image_ids=exclude
            )

        question_hits: list[Hit] = []
        if question and question_vector is not None:
            if image_hits:
                neighbor_ids = [hit.metadata["image_id"] for hit in image_hits]
                question_hits = self.qa_store.search_subset(question_vector, neighbor_ids, k=k)
                image_scores = {hit.metadata["image_id"]: hit.score for hit in image_hits}
                for hit in question_hits:
                    hit.metadata["image_similarity"] = image_scores.get(hit.metadata["image_id"])
            else:
                question_hits = self.qa_store.search(
                    question_vector,
                    k=k,
                    mode=mode,
                    exclude_image_ids=exclude,
                )

        vote = neighborhood_vote(question_hits) if use_vote and question and looks_like_yes_no(question) else None
        outside = _outside_collection(image is not None, held_out, image_hits)
        answer = self.generator.generate(question, question_hits, image_hits)
        descriptions = (
            neighbor_descriptions(image_hits) if not question and image_hits and not out_of_domain else None
        )
        if out_of_domain:
            vote = None
            answer = _out_of_domain_answer(domain_score, cutoff, float(self.domain_percentile))
        elif outside and self.generator.name == "nearest":
            answer = _outside_answer(image_hits[0], answer)
        elif vote and vote["winner"] and self.generator.name == "nearest":
            answer = vote["winner"]
        return RAGResult(
            answer=answer,
            question=question,
            query_image_id=query_image_id,
            held_out=held_out,
            index_mode=index_mode,
            note=_note(
                question,
                image is not None,
                held_out,
                mode,
                index_mode,
                self.generator.name,
                image_weight,
                vote,
                bool(image_hits),
                outside,
                out_of_domain,
            ),
            image_hits=image_hits,
            question_hits=question_hits,
            generator=self.generator.name,
            context_lines=format_context(question_hits, image_hits),
            image_weight=float(image_weight),
            vote=vote,
            outside_collection=outside,
            out_of_domain=out_of_domain,
            domain_score=domain_score,
            domain_cutoff=cutoff,
            descriptions=descriptions,
        )


def format_context(question_hits: list[Hit], image_hits: list[Hit]) -> list[str]:
    lines = []
    for index, hit in enumerate(question_hits, start=1):
        lines.append(
            f"[similar question {index}] score={hit.score:.3f} "
            f"Q: {hit.metadata.get('question', '')} A: {hit.metadata.get('answer', '')}"
        )
    for index, hit in enumerate(image_hits, start=1):
        descriptions = hit.metadata.get("descriptions") or []
        if not descriptions and hit.metadata.get("question"):
            descriptions = [
                {"question": hit.metadata.get("question", ""), "answer": hit.metadata.get("answer", "")}
            ]
        preview = "; ".join(
            f"{item['question']} -> {item['answer']}" for item in descriptions[:3]
        )
        lines.append(f"[similar image {index}] score={hit.score:.3f} {preview}")
    return lines


def _unique_descriptions(image_hits: list[Hit]) -> list[tuple[str, str]]:
    seen: set[str] = set()
    pairs: list[tuple[str, str]] = []
    for hit in image_hits:
        descriptions = hit.metadata.get("descriptions") or []
        if not descriptions and hit.metadata.get("answer"):
            descriptions = [{"question": hit.metadata.get("question", ""), "answer": hit.metadata["answer"]}]
        for item in descriptions:
            answer = str(item.get("answer", "")).strip()
            if not answer or answer in seen:
                continue
            seen.add(answer)
            pairs.append((str(item.get("question", "")), answer))
    return pairs


def neighbor_descriptions(image_hits: list[Hit], per_slide: int = 2, limit: int = 8) -> list[dict]:
    """Question -> answer pairs from the neighbor slides, closest slide first.

    A bare answer such as "yes" means nothing without its question, so pairs are
    kept whole. Within a slide, open-ended answers come before yes/no ones, and at
    most per_slide pairs are taken from each slide so one slide cannot fill the list.
    """
    pairs: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for hit in image_hits:
        items = hit.metadata.get("descriptions") or []
        if not items and hit.metadata.get("answer"):
            items = [{"question": hit.metadata.get("question", ""), "answer": hit.metadata["answer"]}]
        ordered = sorted(items, key=lambda item: yes_no_label(str(item.get("answer", ""))) is not None)
        taken = 0
        for item in ordered:
            question = str(item.get("question", "")).strip()
            answer = str(item.get("answer", "")).strip()
            key = (question.lower(), answer.lower())
            if not answer or key in seen:
                continue
            seen.add(key)
            pairs.append(
                {
                    "question": question,
                    "answer": answer,
                    "score": float(hit.score),
                    "image_id": hit.metadata.get("image_id"),
                    "yes_no": yes_no_label(answer) is not None,
                }
            )
            taken += 1
            if taken >= per_slide or len(pairs) >= limit:
                break
        if len(pairs) >= limit:
            break
    return pairs


def summarize_neighbors(pairs: list[dict], max_terms: int = 5) -> str:
    """One line for an image-only query, built only from open-ended answers.

    Yes/no answers are left out of the line because they need their question;
    they still appear in the pair list.
    """
    if not pairs:
        return "No similar images were found in the index."
    terms: list[str] = []
    for pair in pairs:
        if pair["yes_no"] or pair["answer"].lower() in {term.lower() for term in terms}:
            continue
        terms.append(pair["answer"])
        if len(terms) >= max_terms:
            break
    top, low = pairs[0]["score"], min(pair["score"] for pair in pairs)
    if not terms:
        return (
            f"The closest slides (similarity {low:.2f} to {top:.2f}) only have yes/no descriptions. "
            "See the questions below for what they describe."
        )
    return f"The closest slides (similarity {low:.2f} to {top:.2f}) are described as: " + "; ".join(terms) + "."


def blend_vectors(image_vector, text_vector, image_weight: float = 1.0) -> np.ndarray | None:
    """Mix a unit image vector and a unit text vector, then normalize again.

    image_weight 1 searches with the picture alone. 0 searches with the
    question alone. A value in between is one query in the shared space.
    """
    weight = float(image_weight)
    if weight < 0.0 or weight > 1.0:
        raise ValueError("image_weight must be between 0 and 1.")
    if image_vector is None and text_vector is None:
        return None
    if image_vector is None or weight == 0.0:
        if text_vector is None:
            return None
        return l2_normalize(np.asarray(text_vector, dtype=np.float32))[0]
    if text_vector is None or weight == 1.0:
        return l2_normalize(np.asarray(image_vector, dtype=np.float32))[0]
    mixed = weight * np.asarray(image_vector, dtype=np.float32) + (1.0 - weight) * np.asarray(
        text_vector, dtype=np.float32
    )
    return l2_normalize(mixed)[0]


def yes_no_label(answer: str) -> str | None:
    text = re.sub(r"[^a-z]", "", answer.lower())
    if text in {"yes", "y"}:
        return "yes"
    if text in {"no", "n"}:
        return "no"
    return None


def _outside_collection(has_image: bool, held_out: bool, image_hits: list[Hit]) -> bool:
    """True when the picture is not a copy of an indexed slide.

    An indexed slide retrieves itself at similarity 1. A picture from outside
    the collection still has nearest neighbors, but their similarity stays below that.
    """
    if not has_image or held_out or not image_hits:
        return False
    return float(image_hits[0].score) < 0.99


def domain_cutoff_from_vectors(vectors, percentile: float, max_queries: int = 5000) -> float | None:
    """Low percentile of each slide's similarity to its closest other slide.

    Vectors are unit length, so the inner product is cosine similarity. With
    more than max_queries slides, a fixed random sample is used as queries.
    """
    if vectors is None or len(vectors) < 2:
        return None
    matrix = np.asarray(vectors, dtype=np.float32)
    rows = np.arange(len(matrix))
    if len(rows) > max_queries:
        rows = np.random.default_rng(0).choice(rows, size=max_queries, replace=False)
    scores = matrix[rows] @ matrix.T
    scores[np.arange(len(rows)), rows] = -np.inf
    nearest_other = scores.max(axis=1)
    return float(np.percentile(nearest_other, percentile))


def _out_of_domain_answer(score: float, cutoff: float, percentile: float) -> str:
    return (
        "This does not look like a pathology slide, so no answer is given. "
        f"Its closest slide has similarity {score:.2f}, and about {100 - percentile:.0f}% of real slides "
        f"in the collection have a neighbor at {cutoff:.2f} or higher."
    )


def _outside_answer(top: Hit, borrowed: str) -> str:
    # `borrowed` is either the nearest stored answer (question asked) or the
    # summary of all neighbor slides (no question), so the wording covers both.
    return (
        f"This picture is not in the collection. Its closest slide has similarity {top.score:.2f}. "
        f"Borrowed from the similar slides: {borrowed}"
    )


def looks_like_yes_no(question: str) -> bool:
    words = re.sub(r"[^a-z\s]", "", question.lower()).split()
    return bool(words) and words[0] in {"is", "are", "does", "do", "can", "has", "have", "was", "were", "did"}


def neighborhood_vote(hits: list[Hit]) -> dict | None:
    """Yes/no answers among neighbors, weighted by similarity.

    A close case adds more than a distant one. Open-ended answers are ignored.
    """
    grouped: dict[str, list[Hit]] = {"yes": [], "no": []}
    weight = {"yes": 0.0, "no": 0.0}
    for hit in hits:
        label = yes_no_label(str(hit.metadata.get("answer", "")))
        if label is None:
            continue
        grouped[label].append(hit)
        weight[label] += max(float(hit.score), 0.0)
    if not grouped["yes"] and not grouped["no"]:
        return None
    if abs(weight["yes"] - weight["no"]) < 1e-8:
        winner = None
    else:
        winner = "yes" if weight["yes"] > weight["no"] else "no"
    return {
        "winner": winner,
        "yes": len(grouped["yes"]),
        "no": len(grouped["no"]),
        "weight_yes": weight["yes"],
        "weight_no": weight["no"],
        "yes_hits": grouped["yes"],
        "no_hits": grouped["no"],
    }


def _note(
    question,
    has_image: bool,
    held_out: bool,
    requested_mode: str,
    index_mode: str,
    generator: str,
    image_weight: float = 1.0,
    vote: dict | None = None,
    found_slides: bool = False,
    outside_collection: bool = False,
    out_of_domain: bool = False,
) -> str:
    if out_of_domain:
        return (
            "Nearest-neighbor search always returns the closest slides, even for an unrelated picture. "
            "This picture's best match is weaker than almost every real slide's, so the stored "
            "descriptions were not used. The slides below are only the least distant ones."
        )
    parts = []
    if has_image and question and 0.0 < image_weight < 1.0:
        parts.append(
            f"The search followed the image {image_weight:.0%} and the question {1 - image_weight:.0%}."
        )
    elif has_image and image_weight >= 1.0:
        parts.append("The search followed the image.")
    elif question and image_weight <= 0.0:
        parts.append("The search followed the question.")
    if outside_collection:
        parts.append(
            "This picture is not an indexed slide. The sentence is the closest slide's stored description, "
            "and the similarity is below an exact match."
        )
    elif held_out:
        parts.append("This slide is already indexed, so its own descriptions were left out.")
    if question and found_slides:
        parts.append("The answer comes from descriptions on the similar slides.")
    elif question:
        parts.append("No similar slide was found.")
    else:
        parts.append(
            "No question was asked, so the result describes the similar slides. The line above uses only "
            "open-ended answers; yes/no answers are listed below with the question they answer."
        )
    if vote and vote.get("winner") and generator == "nearest":
        parts.append("Yes and no votes are weighted by similarity, so a closer slide counts for more.")
    elif generator == "nearest" and question:
        parts.append("The answer is the nearest stored description, not a newly written sentence.")
    if requested_mode == "ivf" and index_mode != "ivf":
        parts.append("Approximate search is not built for this index, so every slide was compared.")
    elif index_mode == "ivf":
        parts.append("Approximate search compared the query with part of the index.")
    return " ".join(parts)
