"""Retrieval and answer-quality evaluation.

Retrieval asks whether a PathVQA question embedding finds the image it was
written about. That protocol needs those images to be in the index. Answers
are not used as the query.

RAG evaluation asks a held-out question about its image. The index should be
a different split (train index, test questions). If the image is already
indexed, its own descriptions are held out. The reproducible answerer is the
nearest stored answer, compared with a majority-answer baseline.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pathwise.data import QAExample, load_images, load_pathvqa
from pathwise.rag import NearestAnswerGenerator, PathologyRAG


def normalize_answer(text: str) -> str:
    cleaned = "".join(character.lower() if character.isalnum() else " " for character in text)
    return " ".join(cleaned.split())


def exact_match(prediction: str, gold: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(gold)


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def summarize_ranks(ranks: list[int | None], ks: tuple[int, ...] = (1, 5, 10)) -> dict:
    if not ranks:
        return {"count": 0, "mrr": None, **{f"recall@{k}": None for k in ks}}
    summary = {"count": len(ranks)}
    for k in ks:
        hits = sum(rank is not None and rank <= k for rank in ranks)
        summary[f"recall@{k}"] = hits / len(ranks)
    summary["mrr"] = sum((1.0 / rank) if rank else 0.0 for rank in ranks) / len(ranks)
    return summary


def evaluate_retrieval(rag: PathologyRAG, examples: list[QAExample], limit: int | None, batch_size: int, ks=(1, 5, 10)) -> dict:
    indexed = rag.image_store.known_image_ids()
    usable = [example for example in examples if example.image_id in indexed]
    skipped = len(examples) - len(usable)
    if limit is not None:
        usable = usable[:limit]

    cross = _cross_modal(rag, usable, batch_size, ks)
    # A full run checks every indexed image. A limited run checks that many images.
    self_limit = len(rag.image_store.meta) if limit is None else limit
    self_hits = _self_retrieval(rag, self_limit, batch_size, ks)
    return {
        "task": "retrieval",
        "queries": len(usable),
        "skipped_not_in_index": skipped,
        "cross_modal": cross,
        "self_retrieval": self_hits,
    }


def evaluate_rag(rag: PathologyRAG, examples: list[QAExample], k: int, mode: str) -> dict:
    if not examples:
        raise ValueError("No evaluation examples.")
    image_vectors, text_vectors = _encode_eval_pairs(rag, examples)
    known = rag.image_store.known_image_ids()
    rows = []
    held_out = 0
    for index, example in enumerate(examples):
        query_held_out = example.image_id in known
        held_out += int(query_held_out)
        exclude = {example.image_id} if query_held_out else set()
        image_hits = rag.image_store.search(
            image_vectors[index], k=k, mode=mode, exclude_image_ids=exclude
        )
        if image_hits:
            neighbor_ids = [hit.metadata["image_id"] for hit in image_hits]
            question_hits = rag.qa_store.search_subset(text_vectors[index], neighbor_ids, k=k)
        else:
            question_hits = rag.qa_store.search(
                text_vectors[index], k=k, mode=mode, exclude_image_ids=exclude
            )
        prediction = rag.generator.generate(example.question, question_hits, image_hits)
        rows.append(
            {
                "question": example.question,
                "gold": example.answer,
                "prediction": prediction,
                "exact_match": exact_match(prediction, example.answer),
                "token_f1": token_f1(prediction, example.answer),
                "yes_no": normalize_answer(example.answer) in {"yes", "no"},
                "top_question_score": question_hits[0].score if question_hits else None,
                "top_image_score": image_hits[0].score if image_hits else None,
                "held_out": query_held_out,
            }
        )

    index_answers = [record.get("answer", "") for record in rag.qa_store.meta]
    majority = _majority(index_answers)
    yes_no_pool = [normalize_answer(answer) for answer in index_answers if normalize_answer(answer) in {"yes", "no"}]
    majority_yes_no = Counter(yes_no_pool).most_common(1)[0][0] if yes_no_pool else "yes"

    def rate(subset, prediction_of):
        if not subset:
            return None
        return sum(exact_match(prediction_of(row), row["gold"]) for row in subset) / len(subset)

    yes_no_rows = [row for row in rows if row["yes_no"]]
    open_rows = [row for row in rows if not row["yes_no"]]
    successes = [row for row in rows if row["exact_match"]][:5]
    errors = [row for row in rows if not row["exact_match"]][:8]
    return {
        "task": "rag",
        "generator": "nearest",
        "k": k,
        "mode": mode,
        "queries": len(rows),
        "held_out_queries": held_out,
        "exact_match": _mean([row["exact_match"] for row in rows]),
        "token_f1": _mean([row["token_f1"] for row in rows]),
        "yes_no_accuracy": rate(yes_no_rows, lambda row: row["prediction"]),
        "yes_no_majority_baseline": rate(yes_no_rows, lambda row: majority_yes_no),
        "open_exact_match": rate(open_rows, lambda row: row["prediction"]),
        "open_majority_baseline": rate(open_rows, lambda row: majority),
        "open_token_f1": _mean([row["token_f1"] for row in open_rows]),
        "yes_no_count": len(yes_no_rows),
        "open_count": len(open_rows),
        "majority_answer": majority,
        "majority_yes_no": majority_yes_no,
        "successes": successes,
        "errors": errors,
    }


def _encode_eval_pairs(rag: PathologyRAG, examples: list[QAExample]) -> tuple[np.ndarray, np.ndarray]:
    """Encode each distinct image once, then align those vectors with the questions.

    The scored answer is the nearest stored description. Each query image that
    is already indexed is held out, matching the demo on a slide from the collection.
    """
    order: dict[str, int] = {}
    paths: list[str] = []
    for example in examples:
        if example.image_path not in order:
            order[example.image_path] = len(paths)
            paths.append(example.image_path)
    batch_size = getattr(rag.embedder, "batch_size", 8)
    chunks = []
    for start in range(0, len(paths), batch_size):
        chunks.append(rag.embedder.encode_images(load_images(paths[start : start + batch_size])))
    encoded = np.vstack(chunks)
    image_vectors = np.vstack([encoded[order[example.image_path]] for example in examples])
    text_vectors = rag.embedder.encode_texts([example.question for example in examples])
    return image_vectors, text_vectors


def save_report(report: dict, output: Path) -> tuple[Path, Path]:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    json_path = output if output.suffix == ".json" else output.with_suffix(".json")
    md_path = json_path.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    md_path.write_text(render_markdown(report))
    return json_path, md_path


def render_markdown(report: dict) -> str:
    lines = ["# Evaluation report", ""]
    lines.append(f"Task: {report.get('task')}")
    lines.append("")
    if report.get("task") == "retrieval":
        lines.extend(_metric_block("Cross-modal retrieval (question text to paired image)", report["cross_modal"]))
        lines.extend(_metric_block("Self-retrieval (image to itself)", report["self_retrieval"]))
        lines.append(f"Queries whose image was not in the index and were skipped: {report['skipped_not_in_index']}")
        if report["cross_modal"]["count"] == 0:
            lines.append("")
            lines.append(
                "No cross-modal queries were scored. Build the index from the same split you evaluate, "
                "or point `--split` at the split that was indexed. RAG evaluation is the protocol that "
                "uses a train index and test questions."
            )
    else:
        lines.append(f"Queries: {report['queries']}")
        lines.append(f"Queries whose own image was held out: {report['held_out_queries']}")
        lines.append(f"Nearest-answer exact match: {_fmt(report['exact_match'])}")
        lines.append(f"Mean token F1: {_fmt(report['token_f1'])}")
        lines.append(
            f"Yes/no accuracy: {_fmt(report['yes_no_accuracy'])} "
            f"on {report['yes_no_count']} questions "
            f"(majority baseline {_fmt(report['yes_no_majority_baseline'])}, label `{report['majority_yes_no']}`)"
        )
        lines.append(
            f"Open-ended exact match: {_fmt(report['open_exact_match'])} "
            f"on {report['open_count']} questions "
            f"(majority baseline {_fmt(report['open_majority_baseline'])}, label `{report['majority_answer']}`; "
            "the overall majority answer is compared with open-ended answers, so a yes/no label scores 0)"
        )
        lines.append(f"Open-ended mean token F1: {_fmt(report['open_token_f1'])}")
        lines.extend(_example_block("Exact matches", report["successes"]))
        lines.extend(_example_block("Errors", report["errors"]))
    lines.extend(
        [
            "",
            "## Discussion",
            "",
            "What worked, what did not, and the limitations of this run are discussed in docs/evaluation.md.",
            "",
        ]
    )
    return "\n".join(lines)


def _cross_modal(rag: PathologyRAG, examples: list[QAExample], batch_size: int, ks) -> dict:
    max_k = max(ks)
    per_mode = {}
    if not examples:
        empty = {"count": 0, "mean_latency_ms": None, **summarize_ranks([])}
        return {"flat": empty, "ivf": empty, "count": 0}
    vectors = rag.embedder.encode_texts([example.question for example in examples])
    for mode in ("flat", "ivf"):
        ranks = []
        started = time.perf_counter()
        resolved = rag.image_store.resolve_mode(mode)
        for vector, example in zip(vectors, examples):
            hits = rag.image_store.search(vector, k=max_k, mode=mode)
            ranks.append(_rank(hits, example.image_id))
        elapsed_ms = (time.perf_counter() - started) * 1000 / len(examples)
        summary = summarize_ranks(ranks, ks)
        summary["requested_mode"] = mode
        summary["resolved_mode"] = resolved
        summary["mean_latency_ms"] = elapsed_ms
        per_mode[mode] = summary
    per_mode["count"] = len(examples)
    return per_mode


def _self_retrieval(rag: PathologyRAG, limit: int, batch_size: int, ks) -> dict:
    records = rag.image_store.meta[:limit]
    if not records:
        return {"count": 0, "flat": summarize_ranks([])}
    paths = [record["image_path"] for record in records]
    vectors = []
    for start in range(0, len(paths), batch_size):
        vectors.append(rag.embedder.encode_images(load_images(paths[start : start + batch_size])))
    matrix = np.vstack(vectors)
    max_k = max(ks)
    ranks = []
    for vector, record in zip(matrix, records):
        hits = rag.image_store.search(vector, k=max_k, mode="flat")
        ranks.append(_rank(hits, record["image_id"]))
    summary = summarize_ranks(ranks, ks)
    summary["count"] = len(records)
    return summary


def _rank(hits, image_id: str) -> int | None:
    for index, hit in enumerate(hits, start=1):
        if hit.metadata.get("image_id") == image_id:
            return index
    return None


def _majority(answers: list[str]) -> str:
    counts = Counter(normalize_answer(answer) for answer in answers if normalize_answer(answer))
    if not counts:
        return ""
    return counts.most_common(1)[0][0]


def _mean(values) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _metric_block(title: str, payload: dict) -> list[str]:
    lines = ["", f"## {title}", ""]
    if "flat" in payload:
        for mode in ("flat", "ivf"):
            block = payload[mode]
            lines.append(
                f"- {mode}: count={block['count']}, "
                + ", ".join(f"{key}={_fmt(block[key])}" for key in block if key.startswith("recall"))
                + f", mrr={_fmt(block.get('mrr'))}, mean lookup={_fmt(block.get('mean_latency_ms'))} ms"
            )
            if block.get("resolved_mode") and block["resolved_mode"] != mode:
                lines.append(f"  - requested {mode}, used {block['resolved_mode']}")
        return lines
    lines.append(
        ", ".join(f"{key}={_fmt(payload[key])}" for key in payload if key.startswith("recall") or key in {"count", "mrr"})
    )
    return lines


def _example_block(title: str, rows: list[dict]) -> list[str]:
    lines = ["", f"## {title}", ""]
    if not rows:
        lines.append("None.")
        return lines
    for row in rows:
        lines.append(f"- Q: {row['question']}")
        lines.append(f"  - gold: {row['gold']}")
        lines.append(f"  - prediction: {row['prediction']}")
    return lines


def assert_real_index(manifest: dict) -> None:
    if manifest.get("embedder") == "hashing" or manifest.get("dataset") == "synthetic-self-check":
        raise SystemExit(
            "This index was built with the hashing embedder for an interface check. "
            "Rebuild it with PLIP on PathVQA before evaluating."
        )


def make_eval_rag(embedder, image_store, qa_store) -> PathologyRAG:
    # The out-of-domain check is off: every evaluation image is a real PathVQA slide,
    # and the reported numbers measure answer quality, not rejection.
    return PathologyRAG(embedder, image_store, qa_store, NearestAnswerGenerator(), domain_percentile=None)
