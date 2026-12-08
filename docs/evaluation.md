# PathWise: evaluation

Run these commands after `pathwise build`. Replace the limits with the ones you actually used, and write those limits in the results section below.

The reproducible answerer is the nearest stored answer. It does not call a language model. Evaluation refuses an index that was not built with PLIP on PathVQA.

## Setup used for the reported run

Ran on December 7, 2026, on CPU, against `indexes/pathvqa`.

| Item | Value |
| --- | --- |
| Index split | all (train, validation, and test) |
| Index `--limit` | 0 (4,288 images, 29,832 question-answer pairs) |
| Evaluation split | test |
| Evaluation `--limit` | 0 (6,111 questions after 608 duplicate triples were removed) |
| Encoder | vinid/plip |
| Device | cpu |
| k | 5 for answers; retrieval also reports 1 and 10 |
| Search for answers | exact (`flat`) |
| Date | December 7, 2026 |

## Protocol 1: cross-modal retrieval

**Question.** Does a PathVQA question land near the image it was written about in PLIP's shared embedding space?

**Index.** The image index must contain the evaluation images. The full index does:

```bash
pathwise build --split all --limit 0 --index-dir indexes/pathvqa --device cpu
pathwise evaluate retrieval --split test --limit 0 --index-dir indexes/pathvqa
```

`--limit 0` scores every row of the chosen split. A smaller limit scores only the front of that split; record the limit you used.

Questions whose image is not in the index are skipped and counted. Answers are not part of the query. An image is a hit at k if its id appears in the top k. The report includes:

- Recall@1, Recall@5, Recall@10
- Mean reciprocal rank
- The same figures for exact search (`flat`) and approximate search (`ivf`)
- Mean lookup time per query, excluding embedding time
- Self-retrieval: each indexed image embedded again and searched. This should be 1.0 at rank 1 for the exact index. A lower value means the cache and the index disagree, not that PLIP failed.

PLIP was not trained on these questions. Yes/no questions in particular often fail to describe the picture. Treat a modest recall as a result, not as a broken index, if self-retrieval is 1.0.

## Protocol 2: RAG on held-out questions

**Question.** Can descriptions retrieved from other images answer a question about a new pathology image?

**Index.** `indexes/pathvqa` contains train, validation, and test, so a test question's own image is usually already indexed. Hold-out drops that image's pairs, and the answer has to come from a different image. That is leave-one-image-out on the full corpus.

A stricter setup keeps test images out of the index. Build only the training split, then query the test split:

```bash
pathwise build --split train --limit 0 --index-dir indexes/train --device cpu
pathwise evaluate rag --split test --limit 0 --index-dir indexes/train --k 5
```

For the full index:

```bash
pathwise evaluate rag --split test --limit 0 --index-dir indexes/pathvqa --k 5
```

For each test row the system embeds the image, retrieves other images, holds out the query image when it is indexed, ranks the neighbor questions, and returns the closest stored answer.

**Metrics.**

- Exact match after lowercasing and stripping punctuation
- Token F1, the overlap of the predicted and gold word sets
- Those figures split into yes/no questions and open-ended questions
- A majority baseline: the most common normalized answer in the index, and the most common yes/no label

If the query split is the same as the index split, the command warns you. That run is leave-one-image-out, not a held-out split. The intended comparison is train against test.

The report lists a few exact matches and a few errors (question, gold answer, prediction).

## Results

These figures are copied from `results/retrieval.md` and `results/rag.md` for the December 7, 2026 run. Every test image was already in the index, so none of the 6,111 retrieval queries were skipped. Every RAG query held out that image's own descriptions. The scored sentence is the nearest stored answer. The demo's yes/no vote is not part of this score.

### Retrieval

Question text searched against the image index. 6,111 test questions.

| Search | Recall@1 | Recall@5 | Recall@10 | MRR | Lookup ms |
| --- | --- | --- | --- | --- | --- |
| Exact | 0.0018 | 0.0070 | 0.0142 | 0.0044 | 0.226 |
| IVF | 0.0018 | 0.0064 | 0.0128 | 0.0041 | 0.044 |

Exact search placed the paired image first for 11 questions, in the top 5 for 43, and in the top 10 for 87. IVF matched exact search at rank 1 (11) and missed a few of the later neighbors (39 in the top 5, 78 in the top 10).

Self-retrieval Recall@1: **1.0000** on all 4,288 indexed images. Recall@5, Recall@10, and MRR were also 1.0.

### RAG

Nearest stored answer, k=5, exact search. 6,111 test questions, and all 6,111 held out their own image. 3,360 questions have a yes/no gold answer. 2,751 are open-ended. Overall exact match was 0.4410 and mean token F1 was 0.4544.

| | Nearest answer | Majority baseline |
| --- | --- | --- |
| Yes/no accuracy | 0.5747 | 0.5399 |
| Open-ended exact match | 0.2777 | 0.0000 |
| Open-ended token F1 | 0.3074 | |

The majority answer stored in the index is `yes`. Always answering `yes` is right on 1,814 of 3,360 yes/no questions (0.5399). The nearest stored answer is right on 1,931 of them (0.5747). That same `yes` never matches an open-ended gold answer, so the open-ended majority exact match is 0. The nearest description matches 764 of 2,751 open answers exactly.

Queries scored: 6,111.

Queries held out because the image was already indexed: 6,111.

## Discussion

- What worked: Re-embedding every indexed slide and searching for it returned that slide first all 4,288 times. The saved image vectors, the RGB cache, and exact FAISS search agree. IVF searched about five times faster per query (0.044 ms against 0.226 ms) and kept the same 11 rank-1 hits. On yes/no questions, copying a neighbor's answer beat always saying `yes` by about 3.5 points. On open questions, where a constant guess scores 0, the borrowed description still matched the gold text exactly about 28% of the time, and the overlapping words gave a token F1 of 0.3074.
- What did not: A PathVQA question rarely finds the image it was written about. Rank 1 succeeded on 11 of 6,111 questions. With 4,288 slides, a random guess would succeed about once in 4,288 queries, so 11 hits is better than chance and still not a useful lookup. PLIP was trained on pathology captions, and many of these questions are yes/no rather than a description of the picture. The answer errors are the same kind of miss. A question about histone charge was answered with a cell-membrane description. A question about early ischemic injury was answered with fatty-liver wording. Two questions about the same papillary pattern produced `no` for a `yes` gold answer and `yes` for a `no` gold answer. A close slide is not the same finding.
- Limitations observed on this run: The index contains the test images, so this is leave-one-image-out. A train-only index with test questions would be stricter, and that index was not the one scored here. The reported answer is the nearest stored description, not the similarity-weighted yes/no vote the demo uses. Retrieval uses the question alone. The demo slider, which mixes the picture and the question, was left at image weight 1.0 for the answer task and was not used for the question-to-image task. IVF opened 8 of 64 groups, which was enough to lose 9 of the 87 exact top-10 hits. One truncated TIFF warning appeared while loading the test split. The pairs from that split were still scored.
- Out-of-domain pictures: these runs use only real PathVQA slides, so the out-of-domain check is turned off during evaluation and does not change the numbers above. It was measured separately on a small set of non-pathology pictures (a flower photo, noise, a cartoon, a text page, blank white). Five were rejected, and the two mostly white pictures were accepted. The cutoff rejects about 0.5% of real slides by construction. That set is too small to report precision and recall; see [architecture.md](architecture.md).

## Files

`pathwise evaluate retrieval` writes `results/retrieval.json` and `results/retrieval.md`. `pathwise evaluate rag` writes `results/rag.json` and `results/rag.md`. Use `--output` to write somewhere else.
