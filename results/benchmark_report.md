# Tesla financial retrieval benchmark

Completed 2026-12-13T22:04:11.419299+00:00 (UTC timestamp).
The corpus contains 11 reports, 351 PDF pages, 358 text chunks, 101 table chunks, and 0 graph chunks. The benchmark used 22 reviewed questions.
The dense index uses BAAI/bge-small-en-v1.5 (384 dimensions).
The reranker is cross-encoder/ms-marco-MiniLM-L-6-v2. The candidate budget is 30.

| Experiment | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Mean retrieval ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A (baseline) | 0.045 | 0.182 | 0.182 | 0.273 | 0.103 | 2.681 |
| B (multimodal) | 0.045 | 0.182 | 0.182 | 0.273 | 0.103 | 2.706 |
| C (fusion) | 0.182 | 0.227 | 0.273 | 0.500 | 0.244 | 4.886 |
| D (hybrid) | 0.182 | 0.273 | 0.364 | 0.409 | 0.258 | 1105.757 |

Recall and precision use annotated chunk IDs. MRR is truncated at rank 10. The denominator includes all annotated chunks, including graph evidence excluded from experiment A. Annotations are finite and other relevant passages can appear in overlapping reports.
Timed retrieval uses a warmed model, warmed index, and cached query vectors. End-to-end, when enabled, adds generation and validation to that same warm start.
Numeric scoring checks normalized target-value and unit presence. Gold-page citation precision measures citation alignment with annotated report pages. Faithfulness requires independent manual judgments tied to exact answer hashes. These checks measure partial signals of financial reasoning.

This run was retrieval-only. Generation, numerical correctness, citation correctness, and answer faithfulness were unmeasured.

The reviewed question set contains no graph questions.
This index contains no chart captions, so A and B have the same available evidence. These results cannot measure a multimodal uplift.
