# AI Usage Disclosure

Project: PathWise, a vector database and retrieval system for PathVQA pathology images (CS 594, Fall 2026).
Author: Raza. I worked on this project alone, so every decision below was mine to accept or reject.

This file lists each way I used AI tools, what I asked for, which files were affected, and how I checked the result.

## Tools

| Tool | Model | Where I used it |
| --- | --- | --- |
| Claude Code (Claude desktop app) | Claude Opus 5.5 (`claude-opus-5-5`) | Explanations, review of my approach, project setup, debugging, and the code changes listed below |

No other AI tools were used.

## How I scoped the project

My goal was one idea done well rather than several ideas done halfway: **can descriptions of visually similar slides say something useful about a new pathology image?** I kept the system to that one question. PLIP embeddings, a FAISS index, nearest-neighbor retrieval, and a stored answer copied from a neighbor. I chose not to add a language model, fine-tuning, or extra datasets, so that every result could be traced back to a retrieved slide and the evaluation could be re-run exactly.

I used the AI assistant to test that scope against alternatives and to understand the trade-offs. The choice to keep it small was mine.

## 1. Explanations and decision making

**What I asked for:** explanations of concepts and help comparing options.

- Why L2-normalizing vectors lets FAISS inner-product search act as cosine similarity.
- The difference between exact search (`IndexFlatIP`) and IVF approximate search, and what `nlist` and `nprobe` trade off.
- Why holding out a query slide's own descriptions is needed for an honest evaluation, and how leave-one-image-out differs from a train-only index.
- How to read my results: why question-to-image recall is low for PLIP, how a majority-answer baseline should be used, and what token F1 measures.
- Whether to add a language model for generation. I decided not to, to keep answers deterministic and traceable.

**Affected files:** none directly. These conversations shaped my design decisions, which are written up in `docs/architecture.md`.

**How I checked:** I compared the explanations with the FAISS and PLIP documentation and with my own measured results, for example that self-retrieval Recall@1 was 1.0 on all 4,288 slides.

## 2. Reviewing and correcting my approach

**What I asked for:** a check of the project against the assignment's required documentation.

- The assistant compared my README and `docs/` with the eight required sections and pointed out what was missing (team information, this file, the video link) and inconsistencies (the docs referred to `results/eval_report.md`, while the files written were `results/retrieval.md` and `results/rag.md`).
- When I uploaded a photo of a flower and still got "similar slides", it explained why: k-nearest-neighbor search always returns k results, and PLIP places almost any image near pathology slides. That led to the out-of-domain change in section 5.
- When an image-only search returned "yes; no; lung; …", it explained that PathVQA answers lose their meaning without their questions. That led to the change in section 6.

**Affected files:** the review itself changed nothing. The fixes that followed are listed below.

## 3. Project setup and dependencies

**What I asked for:** a starting project structure and the dependency list.

- The skeleton: the `src/pathwise/` package layout, the `pathwise` command-line entry point, and the `tests/` folder.
- `pyproject.toml` and `requirements.txt`, with optional groups for the models (`torch`, `transformers`, `datasets`), the app (`streamlit`), and tests (`pytest`).
- Help setting up the virtual environment and running the app in VS Code.

**Affected files:** `pyproject.toml`, `requirements.txt`, `.gitignore`, `.env.example`, and the package skeleton.

**How I checked:** a clean `pip install -e ".[models,app,dev]"` into a new virtual environment, then building the index and running the tests.

## 4. Fixing a crash on macOS

**Problem:** on my Apple Silicon Mac, Python quit with a segmentation fault as soon as I ran a search.

**What the assistant did:** it reproduced the crash outside Streamlit and identified the cause: PyTorch and `faiss-cpu` each load their own OpenMP library. It then wrote the fix, which sets `OMP_NUM_THREADS=1` (and `KMP_DUPLICATE_LIB_OK=TRUE`) before either library is imported.

**Affected files:** `src/pathwise/__init__.py`, `app.py`, and the macOS note in `README.md`.

**How I checked:** the same search ran successfully afterwards, for both an indexed slide and an outside image, and the test suite passed.

## 5. Out-of-domain check for non-pathology pictures

**Problem:** a flower photo got five "similar slides" and a kidney description (best similarity 0.78).

**What the assistant did:** it measured, for every indexed slide, its similarity to the closest other slide (median 0.938) and compared that with several non-pathology images. It proposed a cutoff at a low percentile of those scores, then wrote the code and tests. The first cutoff (1st percentile, 0.861) wrongly rejected my first demo slide (0.849), so it was lowered to the 0.5th percentile (about 0.84). I agreed to this trade-off, and it is documented in `docs/architecture.md`.

**Affected files:** `src/pathwise/rag.py` (`domain_cutoff_from_vectors`, the out-of-domain fields, the refusal message), `src/pathwise/evaluate.py` (turns the check off, so the reported numbers are unchanged), `app.py` (how a refusal is displayed), `tests/test_index_cases.py`, `tests/test_pipeline.py`, `README.md`, `docs/architecture.md`, `docs/evaluation.md`.

**How I checked:** the flower, random noise, a cartoon, and a text page were rejected. A blank white image (0.88) was still accepted; I kept this as a documented limitation, and the tests mark it as an expected failure. In a spot check, 4 of 300 real slides were wrongly rejected. I re-ran the flower in the app myself.

## 6. Meaningful results for picture-only searches

**Problem I found:** while testing image-only searches in my demo, I saw that the result was a list of bare answers, such as "yes; no; immunoperoxidase stain; lung; …". A "yes" without its question tells the user nothing, so I decided this had to be fixed before the demo and written up as a limitation.

**My decisions:**

- Every answer must stay attached to the question it answers.
- The one-line summary should use only open-ended answers. Yes/no answers appear only with their question.
- No single slide should fill the whole list, so each neighbor contributes at most two pairs.
- The wording must not claim the text came from one slide when it comes from all the neighbors.
- The change must not affect the evaluation numbers. It doesn't, because every evaluation query has a question.

**AI assistance:** after I set these rules, the assistant implemented them. It wrote `neighbor_descriptions` and `summarize_neighbors` in `src/pathwise/rag.py`, the question → answer list in `app.py`, and unit tests in `tests/test_pipeline.py`. It also drafted the before/after write-up in `README.md` (the "Limitations I found and fixed" section) and `docs/architecture.md`.

**How I checked:** I ran the same slide before and after the change (both outputs are quoted in the README), ran the test suite (20 passed, plus 1 expected failure), and checked the result in the app myself. I reviewed the summary for this slide and noted that it still mixes organs (a kidney stain, lung, a glomerulus), and I kept that as a remaining limitation instead of hiding it.

## 7. Demo interface changes

**What the assistant did:**

- Replaced the fixed list of 8 example slides with a searchable list of all 4,288 slides, plus a second dropdown for every stored question on the chosen slide.
- Fixed unreadable grey caption text on the dark theme, increased font sizes, and showed similar slides three per row.

**Affected files:** `app.py`.

**How I checked:** I used the app myself: filtered by "necrosis", picked slide 4110 and its third question, and confirmed the answer and the recorded-answer comparison.

## 8. Documentation and the demo script

**What the assistant did:** helped write and edit parts of `README.md`, `docs/architecture.md`, and `docs/evaluation.md` (the limitations, the improvements, and the out-of-domain results), and helped draft the script for my video, using numbers measured in this project.

**How I checked:** I compared every number in the docs with `results/retrieval.md`, `results/rag.md`, or a measurement I re-ran, and I rewrote the script in my own voice.

## What I did not use AI for

- Choosing the project scope, the PathVQA dataset, and the PLIP embedding model.
- The core pipeline outside the changes listed in sections 4 to 7: data loading, embedding, the FAISS indexes, retrieval with hold-out, the answer layer, and the evaluation protocol.
- Building the full index, running the evaluation, and interpreting the results.
- Recording and narrating the video demonstration.

## Course policy note

The course allows AI help for understanding concepts and syntax, and does not allow LLM-generated algorithm design or vibe coding. Sections 4 to 7 describe code that the assistant wrote, including the out-of-domain cutoff and the picture-only summaries. I am disclosing them here in full so the instructor can judge them under that policy.
