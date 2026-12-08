# PathWise

PathWise is a vector database and retrieval system for pathology images.

CS 594: Vector Databases, University of Illinois Chicago, Fall 2026.
Instructor: A. Asudeh.

PathWise builds a local vector database over pathology images and uses retrieval-augmented generation (RAG) to describe a new image from descriptions of similar images. It is a coursework demo, not a diagnostic system.

## Documentation map

| Required section | Where |
| --- | --- |
| 1. Team information | [Team](#team) |
| 2. Project description | [Project description](#project-description) |
| 3. Datasets and functionality | [Datasets and functionality](#datasets-and-functionality) |
| 4. System architecture | [System architecture](#system-architecture), [docs/architecture.md](docs/architecture.md) |
| 5. Implementation details | [Implementation details](#implementation-details), [docs/architecture.md](docs/architecture.md) |
| 6. Installation and execution | [Installation and execution](#installation-and-execution) |
| 7. Evaluation | [Evaluation](#evaluation), [docs/evaluation.md](docs/evaluation.md), [Limitations](#limitations), [Limitations I found and fixed](#limitations-i-found-and-fixed), [Possible improvements](#possible-improvements) |
| 8. AI usage disclosure | [AI_USAGE.md](AI_USAGE.md) |

## Team

| Name                   | Contribution                                                                                                                                                                                                                                                                          |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| _Mohammed Raza Pathan_ | **Raza:** Sole team member. Project scope, PathVQA data pipeline and RGB image cache, PLIP embedding layer, FAISS exact and IVF indexes, image and question retrieval with hold-out, answer layer (nearest stored answer and yes/no vote), evaluation, Streamlit demo, documentation. |

## Project description

Pathology images carry visual detail that is often missing from their metadata. PathVQA already pairs many of those images with short questions and answers. This system tests whether those existing descriptions, retrieved by vector similarity, are enough to say something useful about a pathology image.

The system embeds images and questions, stores the vectors in a searchable index, and answers a question about a query image from the descriptions of similar indexed images. The query image's own descriptions are held out when they are already in the index, so the answer cannot be a copy of its label.

## Datasets and functionality

**Dataset.** [PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa) (`flaviagiammarino/path-vqa`). Each row is an image, a question, and an answer. The Hugging Face release has training, validation, and test splits (about 19,654 / 6,259 / 6,719 question-answer pairs). Questions are either yes/no or short free-form answers. Some source images are CMYK; they are converted to RGB before embedding.

**Assumptions.**

- One image can have several question-answer pairs. The image index stores one vector per distinct image and keeps every pair as metadata. The question index stores one vector per pair.
- Duplicate triples (same image, question, and answer, ignoring case) are dropped.
- `--limit` is the number of raw rows read from each split, not a claim that a smaller sample is the full dataset. `--limit 0` reads every row. The manifest records the limit that was used.
- PLIP is used frozen. Nothing in this project fine-tunes it.
- Textbook and PEIR images in PathVQA stay in the local cache (`data/cache/`) and are not part of the source tree. Cached files are gitignored.

**What the system can do.**

- Embed a PathVQA split with PLIP and save two FAISS indexes.
- Search images by text or by image, with exact search or approximate IVF search.
- Answer a yes/no question by letting similar cases vote with their similarity, or copy the nearest stored description for an open question.
- Move one slider between the picture and the question. Both are vectors in the same space, and the search uses the mix.
- Compare retrieval quality and answer quality with a repeatable evaluation command.
- Refuse to answer for an uploaded picture that does not look like a pathology slide, using a similarity cutoff learned from the index.
- Browse the index in a local Streamlit app.

## System architecture

```mermaid
flowchart LR
  subgraph inputs [Query]
    Image[Pathology image]
    Question[Question text]
  end
  subgraph encoders [PLIP]
    Vision[Image encoder]
    Text[Text encoder]
  end
  subgraph indexes [FAISS]
    Images[Image index]
    Questions[Question index]
  end
  Image --> Vision --> Images
  Question --> Text --> Questions
  Images --> Neighbors[Similar images and their descriptions]
  Neighbors --> Rank[Rank neighbor questions by text similarity]
  Questions --> Rank
  Rank --> Answer[Nearest stored answer]
```

Details and the reasons for these choices are in [docs/architecture.md](docs/architecture.md).

## Implementation details

| Piece | Choice |
| --- | --- |
| Embeddings | PLIP, `vinid/plip`, via Hugging Face `CLIPModel` / `CLIPProcessor`. Output dimension 512. |
| Similarity | L2-normalize every vector, then inner product. That inner product is cosine similarity. |
| Exact index | FAISS `IndexFlatIP`. |
| Approximate index | FAISS `IndexIVFFlat` with an inner-product quantizer, built when an index has at least 32 vectors. |
| Metadata | JSON records next to the FAISS files: image path, question, answer, split. |
| Re-ranking | After image retrieval, questions that belong to those neighbor images are scored exactly against the query question. |
| Answer | The stored answer of the closest neighbor question. A yes/no question is a similarity-weighted vote. |
| Interface | `pathwise` CLI and `streamlit run app.py`. |

PLIP's text encoder truncates at 77 tokens, so long PathVQA questions are cut off before embedding.

## Installation and execution

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[models,app,dev]"
```

Build the full PathVQA index. `--split all` reads train, validation, and test. `--limit 0` keeps every row. The first run downloads PathVQA and the PLIP weights, converts images to RGB PNGs under `data/cache/images/`, and writes `indexes/pathvqa`.

```bash
pathwise build --split all --limit 0 --index-dir indexes/pathvqa --device cpu
streamlit run app.py
```

The app uses `indexes/pathvqa` when that manifest exists, and otherwise `indexes/train`.

Query the index:

```bash
pathwise query --question "where are liver stem cells located?"
pathwise query --image path/to/image.png --question "what is present?"
```

`--mode ivf` uses the approximate index when it exists. The answer is copied from the nearest stored description. A yes/no question is a vote among the similar cases. No language model is called.

Evaluation commands are in [docs/evaluation.md](docs/evaluation.md).

Run the unit tests:

```bash
pytest
```

Without an editable install, prefix commands with `PYTHONPATH=src` and call `python -m pathwise` instead of `pathwise`. On macOS, PyTorch and FAISS each ship their own OpenMP library, and a search after PLIP has run can crash Python with a segmentation fault. The package sets `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` when it is imported, which avoids the crash. If you import `torch` or `faiss` yourself before `pathwise`, set both variables in the shell first.

## Evaluation

Two protocols are implemented. The December 7, 2026 run on the full test split is written up in [docs/evaluation.md](docs/evaluation.md). The command also writes `results/retrieval.md` and `results/rag.md`.

1. **Cross-modal retrieval.** Questions are embedded with PLIP's text encoder and searched against the image index. Recall@1, Recall@5, Recall@10, and mean reciprocal rank measure whether the paired image is retrieved. The same questions are scored with exact search and with IVF. A self-retrieval check embeds indexed images and expects each image to rank itself first.
2. **RAG answers.** Test images and test questions are answered from retrieved descriptions. On `indexes/pathvqa` the query image is already indexed, so its own pairs are held out. A train-only index keeps test images out entirely. The nearest stored answer is compared with the gold answer by exact match and token F1, separately for yes/no and open-ended questions. A majority-answer baseline from the index is reported beside it.

The method, the commands, the measured numbers, and the discussion of that run are in [docs/evaluation.md](docs/evaluation.md).

## Limitations

- PLIP was trained on pathology image-caption pairs, not on PathVQA questions. A short question such as "is this benign?" is a weak description of the picture, so text-to-image recall can be modest even when image-to-image search looks sensible.
- The nearest stored answer can only repeat a neighbor's description. If those cases are about a different finding, the answer is wrong. That failure is informative: it means similar appearance was not enough.
- IVF with a small `nprobe` can miss the true neighbor. On a few hundred or a few thousand vectors it also may not be faster than exact search. The comparison is still worth reporting.
- `--limit` samples the front of each split when it is greater than zero. Say which limit you used. Do not present a partial run as an evaluation of all of PathVQA.
- **Nearest-neighbor search always returns something.** Before the out-of-domain check was added, a photo of a flower returned five "similar slides" (best cosine 0.78) and a kidney description. PLIP only knows pathology, so it maps any picture near the collection, and purple flowers resemble H&E staining. The check now refuses pictures whose best similarity is below the 0.5th percentile of real slides' nearest-neighbor similarity (about 0.84). It rejects the flower, noise, a cartoon, and a page of text, but it still **accepts mostly white pictures** (0.88 to 0.89), because PathVQA contains gross specimens and textbook figures on white backgrounds. It also wrongly rejects a small share of real slides: about 0.5% across the index, and 4 of the first 300 slides in a spot check. Details: [docs/architecture.md](docs/architecture.md).

## Limitations I found and fixed

**1. Image-only results were a list of bare answers.** When a user gave a picture and no question, the system joined the stored *answers* of the neighbor slides and dropped their *questions*. PathVQA is a question-answering dataset, so many answers only mean something next to their question. A real result for the liver stem cell slide was:

> Similar indexed cases describe: yes; no; immunoperoxidase stain; lung; respiratory; not prominent in this case; vasculitis; rocky mountain

"yes" and "no" say nothing on their own, and "not prominent in this case" does not say *what* is not prominent. For a picture outside the collection, the text also claimed "That slide's stored description says", although the list came from all *k* neighbors.

**What I changed** (`neighbor_descriptions` and `summarize_neighbors` in `src/pathwise/rag.py`):

- Every description is kept as a *question → answer* pair, ordered by slide similarity, and the app lists those pairs with their similarity.
- The one-line summary uses only open-ended answers. Yes/no answers appear only with the question they answer.
- Within a slide, open-ended pairs come first, and at most two pairs are taken from each slide, so one slide cannot fill the list.
- The summary states the similarity range of the slides it came from, and the outside-collection wording now says the text is borrowed from the similar slides.

The same slide now gives:

> The closest slides (similarity 0.84 to 0.85) are described as: immunoperoxidase stain; lung; respiratory; not prominent in this case.
>
> 0.85 · what stain shows c4d deposition in peritubular capillaries and a glomerulus? → **immunoperoxidase stain**
> 0.85 · does the immunoperoxidase stain show c4d deposition in peritubular capillaries and a glomerulus? → **yes**
> 0.84 · what does this image show? → **lung**
> 0.84 · how is extracapillary proliferation? → **not prominent in this case** …

**What it still cannot do.** The summary is still borrowed text from other slides, not a description written for the query picture. Neighbors that look alike can be about different organs (here a kidney stain, lung, and a glomerulus), and the list shows that disagreement rather than resolving it. A generation step that reads the pairs and writes one sentence, with a note when the neighbors disagree, is listed under improvements. This change does not affect the evaluation numbers, because every evaluation query has a question.

**2. Non-pathology pictures received an answer.** See the out-of-domain check under Limitations and in [docs/architecture.md](docs/architecture.md).

## Possible improvements

- **Better out-of-domain detection.** Add a PLIP zero-shot check that compares the picture with prompts such as "an H&E-stained histology slide" and "a photograph of a flower, object, or person", and combine it with the similarity cutoff. Reject near-blank images with a simple pixel-variance test. Measure both on a labeled set of non-pathology images instead of a handful of examples.
- **Use the top-k mean instead of the single best similarity** for the out-of-domain score, so one coincidental neighbor cannot let a picture through.
- **A stricter evaluation**: score the train-only index against the test split, which keeps every test image out of the index.
- **A generation step**: pass the retrieved descriptions to a language model to write an answer, and compare it with the nearest stored answer. For image-only queries, it could turn the question → answer pairs into one sentence and say when the neighbors disagree about the organ or finding.
- **Text-to-image retrieval**: fine-tune or adapt PLIP on PathVQA question-image pairs, since raw questions rarely find their own image (Recall@10 of 0.014).

## Video demonstration

Video link: [PathWise demo on Google Drive](https://drive.google.com/file/d/1amFPrsreyfQFlbG3b5O6aEgor-HrCaqf/view?usp=sharing)

The video covers:

1. The project and what PathWise does.
2. The architecture: PLIP, the two indexes, exact vs IVF search, and hold-out.
3. The retrieval and RAG numbers from `results/retrieval.md` and `results/rag.md`.
4. The two limitations I found and fixed, the limitations that remain, and future work.
5. A live demo of the app: an indexed slide answered correctly, an image with no question, and a non-pathology picture that is refused.

## AI usage

See [AI_USAGE.md](AI_USAGE.md) for which AI tool was used, for what, and what I did without it.

## Course repository

This repository was created from [the course project template](https://github.com/UIC-CS594-Fall2026/project-template). `data/` (about 2.5 GB of cached images), `indexes/` (about 212 MB), `.venv/`, and the assignment PDF are not committed. `pathwise build` recreates `data/` and `indexes/` from the public PathVQA dataset and the PLIP weights (see [Installation and execution](#installation-and-execution)), and the evaluation results measured on the full index are kept in `results/`.

## Layout

```text
README.md               Overview, setup, results summary, limitations
AI_USAGE.md             AI usage disclosure
app.py                  Streamlit demo
src/pathwise/           Indexing, search, RAG, evaluation, CLI
docs/architecture.md    Components, design choices, out-of-domain check
docs/evaluation.md      Protocols, commands, results, and discussion
results/                Evaluation reports (retrieval.md/.json, rag.md/.json)
tests/                  Unit tests; tests/test_index_cases.py also needs indexes/pathvqa
```

