# PathWise: system architecture

## Components

**Loader.** `load_pathvqa` reads `flaviagiammarino/path-vqa`, converts each image to RGB, and writes a PNG under `data/cache/images/`. The image id is a hash of the width, height, and RGB bytes. PNG is lossless, so opening that file later produces the same id and the same pixels that were embedded.

**Encoder.** PLIP (`vinid/plip`) is a CLIP model. `get_image_features` and `get_text_features` produce one vector per image or question. Every vector is L2-normalized. The model is not fine-tuned. Text is truncated to CLIP's 77-token limit.

**Image index.** One normalized PLIP image vector per distinct image. The metadata lists every question-answer pair for that image. This is the index used for "find similar pathology images."

**Question index.** One normalized PLIP text vector per question. The metadata stores that question, its answer, and the image it belongs to. This is the index used when the user asks a question without supplying an image, and it is the pool that gets re-ranked after image retrieval.

**Vector store.** FAISS keeps the vectors. `IndexFlatIP` computes the inner product against every vector. Because the vectors are normalized, that score is cosine similarity, and a larger score is more similar. `IndexIVFFlat` is trained on the same vectors when there are at least 32 of them. It partitions the space and, at query time, searches `nprobe` partitions. The default `nprobe` is 8, capped by the number of partitions. Both indexes use the inner-product metric. Metadata and a `vectors.npy` copy are stored beside the FAISS files so a subset of the index can be re-scored exactly.

**Answerer.** Given an image and a question, the system:

1. Embeds the image and retrieves the top-k images. If that image is already indexed, it is removed before the neighbors are kept. This hold-out stops the system from reading the query image's own caption.
2. Takes the questions attached to those neighbor images and scores them exactly against the query question.
3. Returns the stored answer of the highest-scoring neighbor question. A yes/no question uses a similarity-weighted vote of those neighbors.

If the user provides only a question, step 1 is skipped and the question index is searched directly.

If the user provides only an image, there is no question to re-rank with and no vote, and the slider has no effect, because the blended vector is the image vector alone. The system takes up to two *question → answer* pairs from each neighbor slide, open-ended pairs first, eight in total, in order of slide similarity. The summary line joins only the open-ended answers. Yes/no answers are shown only beside their question, because "yes" alone carries no information. An earlier version joined bare answers ("yes; no; lung; …"); the README records that limitation and the change.

**Demo.** The CLI prints neighbors and the answer. The Streamlit app in `app.py` shows the same three interactions: ask, search, and a held-out indexed case. The indexed-case tab is there so a demo can show the gold answer next to the prediction.

## Design choices

**Two indexes instead of one.** Image similarity and question similarity are different queries. Putting both in one index would mix vectors that would have to be filtered by type anyway. Separate indexes make the image search and the question search explicit.

**Cosine through inner product.** Cosine similarity is the usual comparison for CLIP and PLIP embeddings. Normalizing once at insert time lets FAISS's inner-product indexes serve that comparison without a separate distance conversion.

**Exact and approximate search.** Exact search is the reference result. IVF is included so the evaluation can show what the approximation changes: recall, and lookup time. If IVF was not built, a request for IVF falls back to exact search and the answer note says so. Hold-out can delete the top approximate hits; when that leaves fewer than k neighbors, the store fills the list from the exact index.

**Re-rank only the visual neighbors when an image is present.** The project question is whether descriptions of *similar images* help. A global question search could return a similar sentence about an unrelated picture. Restricting the answer to questions from the retrieved images ties the text to the visual neighborhood. The candidate set is small, so that second step is exact even when the first step used IVF.

**Hold-out.** Indexing an image and then "answering" with its own stored answer does not test retrieval. Hold-out is on by default for answers. Image search in the app leaves it off by default, so a sanity check can still show that an indexed image retrieves itself at cosine 1.

**Stored answer.** The displayed sentence is copied from the index. It is deterministic and does not call a language model, so the evaluation can be re-run.

**Frozen PLIP.** The experiment is about retrieval over existing descriptions, not about training a new vision-language model.

**One query in the shared space.** PLIP embeds an image and a question as vectors of the same length. The demo slider builds a single search vector, `normalize(w * image + (1 - w) * question)`. At 1 the neighbors are slides that look like the picture. At 0 they are slides that match the wording. In between, one cosine search has to satisfy both. Evaluation keeps `w = 1`, so the reported numbers stay image-first retrieval plus a text re-rank.

**A yes/no vote.** When the question is yes/no, each retrieved description adds its cosine similarity to yes or to no. A close slide outweighs two distant ones. The answer is that total. Open questions return the nearest stored description.

**A picture that is not in the collection.** An indexed slide matches itself at cosine 1. Any other picture still receives nearest neighbors, because the index always returns k slides. If the best similarity is below 0.99, the answer says the picture is not in the collection and quotes the closest stored description with that score.

**A picture that is not a pathology slide (out-of-domain check).** k-nearest-neighbor search has no notion of "no match": a photo of a flower still gets five "similar slides" and a borrowed description. PLIP was trained only on pathology images, so it places almost any picture fairly close to the collection, and cosine similarities between unrelated images rarely drop much below 0.75. A raw similarity such as 0.78 therefore looks high but is weak for this model.

The check compares an uploaded picture with how close real slides usually are to the collection. When the index is loaded, each indexed slide is compared with every other slide, and its similarity to its closest *other* slide is recorded. The cutoff is the 0.5th percentile of those scores (`DOMAIN_PERCENTILE` in `rag.py`), about 0.84 on the full PathVQA index. At query time the uploaded picture alone (not the slider mix) is searched exactly against the image index. If its best similarity is below the cutoff, the system refuses to answer, does not vote, and shows the closest slides only as an explanation.

Measured on the full index (4,288 slides):

| Picture | Best similarity | Rejected |
| --- | --- | --- |
| Real slides, closest other slide | median 0.938, 0.5th percentile 0.842 | about 0.5% by construction |
| Photo of a purple flower | 0.776 | yes |
| Random noise | 0.801 | yes |
| Solid purple square | 0.808 | yes |
| Synthetic page of text | 0.834 | yes |
| Simple cartoon | 0.838 | yes |
| Blank white square | 0.882 | **no** |
| Black frame with text on white | 0.889 | **no** |

The cutoff is data-driven, so it moves with the index instead of being a guessed constant. The rejection rule is a trade-off: a higher percentile rejects more unrelated pictures and more real slides. At the 1st percentile (0.861) the first demo slide (liver stem cells, closest other slide 0.849) was itself rejected, so 0.5 was chosen. Evaluation turns the check off (`domain_percentile=None`), because every evaluation image is a real slide and the reported numbers measure answer quality.

## Files on disk

```text
indexes/pathvqa/manifest.json          # train + validation + test
indexes/<split>/manifest.json          # one split, when built that way
indexes/<split>/images/flat.faiss
indexes/<split>/images/ivf.faiss      # absent when the index is smaller than 32 vectors
indexes/<split>/images/vectors.npy
indexes/<split>/images/meta.json
indexes/<split>/questions/...
data/cache/images/<image_id>.png
```

## Libraries

- PyTorch and Transformers load PLIP.
- Datasets loads PathVQA.
- FAISS is the vector index (`faiss-cpu`).
- Pillow handles RGB conversion and the PNG cache.
- Streamlit is the local demo UI.
