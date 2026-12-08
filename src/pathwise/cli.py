"""Command line for indexing, querying, and evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from pathwise.data import load_pathvqa, load_pathvqa_splits
from pathwise.embedder import default_device, open_embedder
from pathwise.evaluate import (
    assert_real_index,
    evaluate_rag,
    evaluate_retrieval,
    make_eval_rag,
    save_report,
)
from pathwise.index_build import build_indexes
from pathwise.rag import DISCLAIMER, NearestAnswerGenerator, PathologyRAG
from pathwise.system import default_index_dir, load_stack


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PathWise: vector database and retrieval for pathology images."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Embed PathVQA and write FAISS indexes.")
    build.add_argument("--split", default="all", choices=["all", "train", "validation", "test"])
    build.add_argument("--limit", type=int, default=0, help="Max QA rows per split. Use 0 for every row.")
    build.add_argument("--index-dir", type=Path, default=None)
    build.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    build.add_argument("--model", default="vinid/plip")
    build.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    build.add_argument("--batch-size", type=int, default=8)
    build.add_argument("--nprobe", type=int, default=8)
    build.set_defaults(func=cmd_build)

    query = sub.add_parser("query", help="Retrieve similar images or answer a question.")
    query.add_argument("--question", default=None)
    query.add_argument("--image", type=Path, default=None)
    query.add_argument("--index-dir", type=Path, default=None)
    query.add_argument("--k", type=int, default=5)
    query.add_argument("--mode", default="flat", choices=["flat", "ivf"])
    query.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    query.add_argument("--batch-size", type=int, default=8)
    query.add_argument("--no-hold-out", action="store_true")
    query.add_argument(
        "--image-weight",
        type=float,
        default=1.0,
        help="1 follows the image, 0 follows the question, and values in between mix the two.",
    )
    query.add_argument("--vote", action="store_true", help="Let similar yes/no cases vote, weighted by similarity.")
    query.set_defaults(func=cmd_query)

    evaluate = sub.add_parser("evaluate", help="Measure retrieval or nearest-answer quality.")
    evaluate.add_argument("task", choices=["retrieval", "rag"])
    evaluate.add_argument("--split", default=None, help="Defaults to test for rag and train for retrieval.")
    evaluate.add_argument("--limit", type=int, default=200, help="Max QA rows to score. Use 0 for the full split.")
    evaluate.add_argument("--index-dir", type=Path, default=None)
    evaluate.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    evaluate.add_argument("--k", type=int, default=5)
    evaluate.add_argument("--mode", default="flat", choices=["flat", "ivf"])
    evaluate.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    evaluate.add_argument("--batch-size", type=int, default=8)
    evaluate.add_argument(
        "--output", type=Path, default=None, help="Defaults to results/<task>.json (and .md)."
    )
    evaluate.set_defaults(func=cmd_evaluate)
    return parser


def cmd_build(args) -> None:
    index_dir = args.index_dir or (Path("indexes/pathvqa") if args.split == "all" else Path("indexes") / args.split)
    limit = None if args.limit == 0 else args.limit
    device = default_device() if args.device == "auto" else args.device
    examples = load_pathvqa_splits(args.split, limit, args.cache_dir)
    embedder = open_embedder("plip", args.model, device, args.batch_size)
    manifest = build_indexes(
        examples,
        embedder,
        index_dir,
        manifest={
            "dataset": "flaviagiammarino/path-vqa",
            "split": args.split,
            "limit": args.limit,
            "for_evaluation": True,
        },
        batch_size=args.batch_size,
        nprobe=args.nprobe,
    )
    print(json.dumps({key: manifest[key] for key in ("num_images", "num_qa", "dim", "embedder", "model")}, indent=2))


def cmd_query(args) -> None:
    if args.question is None and args.image is None:
        raise SystemExit("Provide --question, --image, or both.")
    args.index_dir = args.index_dir or default_index_dir()
    manifest, embedder, image_store, qa_store = load_stack(args.index_dir, args.device, args.batch_size)
    rag = PathologyRAG(embedder, image_store, qa_store, NearestAnswerGenerator())
    image = None
    if args.image is not None:
        with Image.open(args.image) as opened:
            image = opened.convert("RGB")
    result = rag.answer(
        question=args.question,
        image=image,
        k=args.k,
        mode=args.mode,
        hold_out_self=not args.no_hold_out,
        image_weight=args.image_weight,
        use_vote=args.vote,
    )
    print(DISCLAIMER)
    print()
    if result.image_hits:
        print("Similar images:")
        for hit in result.image_hits:
            print(f"  {hit.score:.3f}  {hit.metadata['image_id']}  {hit.metadata['image_path']}")
    if result.question_hits:
        print("Similar descriptions:")
        for hit in result.question_hits:
            print(f"  {hit.score:.3f}  Q: {hit.metadata['question']}  A: {hit.metadata['answer']}")
    print()
    print("Answer:")
    print(result.answer)
    print()
    print(result.note)


def cmd_evaluate(args) -> None:
    args.index_dir = args.index_dir or default_index_dir()
    manifest, embedder, image_store, qa_store = load_stack(args.index_dir, args.device, args.batch_size)
    assert_real_index(manifest)
    rag = make_eval_rag(embedder, image_store, qa_store)
    index_split = manifest.get("split", "train")
    if args.split:
        split = args.split
    elif args.task == "rag" or index_split == "all":
        split = "test"
    else:
        split = index_split
    limit = None if args.limit == 0 else args.limit
    if split == "all":
        examples = load_pathvqa_splits(split, limit, args.cache_dir)
    else:
        examples = load_pathvqa(split, limit, args.cache_dir)
    if args.task == "retrieval":
        report = evaluate_retrieval(rag, examples, limit=limit, batch_size=args.batch_size)
    else:
        if manifest.get("split") == split or manifest.get("split") == "all":
            print(
                "Warning: these questions come from images that are already in the index. "
                "Each query image's own pairs are held out, so this is leave-one-image-out. "
                "A train-only index with test questions is the other protocol.",
                flush=True,
            )
        report = evaluate_rag(rag, examples, k=args.k, mode=args.mode)
    report["index_dir"] = str(args.index_dir)
    report["index_split"] = manifest.get("split")
    report["eval_split"] = split
    report["model"] = manifest.get("model")
    output = args.output or Path("results") / f"{args.task}.json"
    json_path, md_path = save_report(report, output)
    print(md_path.read_text())
    print(f"Wrote {json_path} and {md_path}.", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
