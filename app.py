"""One-screen demo: mix an image and a question, then show the cases behind the answer."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoids a torch + faiss OpenMP segfault on macOS

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pathwise.evaluate import exact_match  # noqa: E402
from pathwise.rag import DISCLAIMER, NearestAnswerGenerator, PathologyRAG  # noqa: E402
from pathwise.system import default_index_dir, load_stack  # noqa: E402


st.set_page_config(page_title="PathWise", layout="wide")
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; max-width: 1180px; }
    /* Body text: larger everywhere. */
    .stMarkdown p, .stMarkdown li, .stText, label p,
    div[data-testid="stWidgetLabel"] p, .stRadio label p, .stAlert p {
        font-size: 1.08rem !important;
        line-height: 1.55;
    }
    /* Secondary text follows the theme's own text color (light on dark, dark on light)
       and is only slightly dimmed, so it stays readable in both themes. */
    div[data-testid="stCaptionContainer"],
    div[data-testid="stCaptionContainer"] p {
        color: inherit !important;
        opacity: 0.82;
        font-size: 0.98rem !important;
        line-height: 1.5;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] label p { font-size: 1.02rem !important; }
    h3 { font-size: 1.6rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_cached(index_dir: str):
    manifest, embedder, image_store, qa_store = load_stack(Path(index_dir), device="cpu", batch_size=8)
    rag = PathologyRAG(embedder, image_store, qa_store, NearestAnswerGenerator())
    _ = rag.domain_cutoff  # compute the out-of-domain cutoff once per index
    return manifest, rag


def main() -> None:
    st.title("PathWise")
    st.subheader("Find a similar case")
    st.caption(DISCLAIMER)

    with st.sidebar:
        st.header("Collection")
        index_dir = st.text_input("Index", value=str(default_index_dir()))
        k = st.slider("How many similar cases", min_value=1, max_value=8, value=5)
        mode_label = st.radio("Compare against", ["Every case", "Part of the index"], horizontal=False)

    manifest_path = Path(index_dir) / "manifest.json"
    if not manifest_path.exists():
        st.warning("This folder has no index yet. The full PathVQA index is written to indexes/pathvqa when the build finishes.")
        st.stop()

    try:
        manifest, rag = load_cached(index_dir)
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    st.caption(
        f"{manifest.get('num_images')} slides · {manifest.get('num_qa')} descriptions · {manifest.get('model')}"
    )

    mode = "ivf" if mode_label.startswith("Part") else "flat"
    cases = _indexed_cases(index_dir)

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        image, question, gold = _query_form(cases)
        image_weight = st.slider(
            "What should the search follow?",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="The image and the question are vectors in one space. The slider is the mix of those two vectors.",
        )
        st.caption(f"{image_weight:.0%} picture · {1 - image_weight:.0%} question")
        search = st.button("Search", type="primary", use_container_width=True)

    if search:
        if image is None and not question:
            st.session_state["search_error"] = "Add a slide, a question, or both."
            st.session_state.pop("search_result", None)
        else:
            try:
                result = rag.answer(
                    question=question or None,
                    image=image,
                    k=int(k),
                    mode=mode,
                    hold_out_self=True,
                    image_weight=float(image_weight),
                    use_vote=True,
                )
            except RuntimeError as exc:
                st.session_state["search_error"] = str(exc)
                st.session_state.pop("search_result", None)
            else:
                st.session_state.pop("search_error", None)
                st.session_state["search_result"] = result
                st.session_state["search_gold"] = gold

    with right:
        error = st.session_state.get("search_error")
        result = st.session_state.get("search_result")
        if error:
            st.error(error)
        elif result is None:
            st.info("Add a slide or a question, move the slider, then search. The cases on the right are why the answer was chosen.")
        else:
            _show_result(result, st.session_state.get("search_gold"))


def _query_form(cases: list[dict]):
    source = st.radio("Slide", ["Already indexed", "Upload"], horizontal=True)
    gold = None
    image = None
    suggested = ""
    if source == "Upload":
        upload = st.file_uploader("Pathology image", type=["png", "jpg", "jpeg"], label_visibility="collapsed")
        if upload is not None:
            image = Image.open(upload).convert("RGB")
            st.image(image, width=360)
    elif cases:
        case_index = st.selectbox(
            f"Indexed slide ({len(cases):,} slides, type to filter)",
            options=range(len(cases)),
            format_func=lambda index: _case_label(cases[index], index),
        )
        case = cases[case_index]
        image = Image.open(case["image_path"]).convert("RGB")
        st.image(image, width=360)
        descriptions = case["descriptions"]
        pair_index = st.selectbox(
            f"Stored question for this slide ({len(descriptions)} available)",
            options=range(len(descriptions)),
            format_func=lambda index: f"{index + 1}. {descriptions[index]['question']}",
            key=f"pair-{case['image_id']}",
        )
        chosen = descriptions[pair_index]
        suggested = chosen["question"]
        gold = chosen["answer"]
        question_key = f"question-{case['image_id']}-{pair_index}"
    else:
        st.write("The index has no slides yet.")
        question_key = "question-empty"
    if source == "Upload":
        question_key = "question-upload"
    question = st.text_input(
        "Question",
        value=suggested,
        placeholder="Is there necrosis?",
        key=question_key,
    )
    typed = question.strip()
    if gold and typed.lower() != suggested.strip().lower():
        gold = None
    return image, typed, gold


def _show_result(result, gold: str | None) -> None:
    if result.out_of_domain:
        st.error(result.answer)
        st.caption(result.note)
        st.markdown("**Least distant slides (not used for an answer)**")
        _hit_row(result.image_hits)
        return
    if result.outside_collection:
        st.warning(result.answer)
    else:
        st.subheader(result.answer[:1].upper() + result.answer[1:] if result.answer else "No answer")
    st.caption(result.note)
    if gold:
        matched = exact_match(result.answer, gold)
        st.write(f"Recorded answer for this slide: {gold}")
        st.caption("Matches the recorded answer." if matched else "Does not match the recorded answer. This slide was left out of the search.")

    vote = result.vote
    if vote and (vote["yes_hits"] or vote["no_hits"]):
        yes_col, no_col = st.columns(2)
        with yes_col:
            st.markdown(f"**Yes · {vote['yes']}**")
            _hit_column(vote["yes_hits"])
        with no_col:
            st.markdown(f"**No · {vote['no']}**")
            _hit_column(vote["no_hits"])
        return

    if result.descriptions:
        st.markdown("**What the similar slides are described as**")
        for pair in result.descriptions:
            st.write(f"{pair['score']:.2f} · {pair['question']} → **{pair['answer']}**")

    st.markdown("**Similar slides**")
    _hit_row(result.image_hits)
    if result.question_hits:
        st.markdown("**Descriptions used**")
        for hit in result.question_hits:
            st.write(f"{hit.score:.2f} · {hit.metadata.get('question', '')}")
            st.caption(hit.metadata.get("answer", ""))


def _hit_row(hits) -> None:
    if not hits:
        st.write("No similar slides.")
        return
    per_row = 3  # wide enough for readable text next to each thumbnail
    for start in range(0, len(hits), per_row):
        columns = st.columns(per_row)
        for column, hit in zip(columns, hits[start : start + per_row]):
            with column:
                _hit_body(hit)


def _hit_column(hits) -> None:
    if not hits:
        st.caption("None of the closest cases say this.")
        return
    for hit in hits:
        _hit_body(hit)
        st.write("")


def _hit_body(hit) -> None:
    path = hit.metadata.get("image_path")
    if path and Path(path).exists():
        st.image(path, width=180)
    st.caption(f"similarity {hit.score:.2f}")
    question = hit.metadata.get("question")
    answer = hit.metadata.get("answer")
    if not question:
        descriptions = hit.metadata.get("descriptions") or []
        if descriptions:
            question = descriptions[0].get("question")
            answer = descriptions[0].get("answer")
    if question:
        st.write(question)
    if answer:
        st.caption(answer)


@st.cache_resource
def _indexed_cases(index_dir: str) -> list[dict]:
    """Every indexed slide that has descriptions and a cached image file.

    Cached per index so the 4,288 file checks run once, not on every rerun.
    """
    _, rag = load_cached(index_dir)
    return [
        record
        for record in rag.image_store.meta
        if record.get("descriptions") and Path(record.get("image_path", "")).exists()
    ]


def _case_label(case: dict, index: int) -> str:
    descriptions = case["descriptions"]
    question = descriptions[0]["question"]
    if len(question) > 72:
        question = question[:69] + "..."
    count = len(descriptions)
    suffix = f"  ({count} questions)" if count > 1 else ""
    return f"{index + 1}. {question}{suffix}"


main()
