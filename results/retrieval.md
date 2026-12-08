# Evaluation report

Task: retrieval


## Cross-modal retrieval (question text to paired image)

- flat: count=6111, recall@1=0.0018, recall@5=0.0070, recall@10=0.0142, mrr=0.0044, mean lookup=0.2256 ms
- ivf: count=6111, recall@1=0.0018, recall@5=0.0064, recall@10=0.0128, mrr=0.0041, mean lookup=0.0443 ms

## Self-retrieval (image to itself)

count=4288, recall@1=1.0000, recall@5=1.0000, recall@10=1.0000, mrr=1.0000
Queries whose image was not in the index and were skipped: 0

## Discussion

What worked, what did not, and the limitations of this run are discussed in docs/evaluation.md.
