# Open-record benchmark v2 post-run audit

## Sequence and protocol integrity

1. V1 was calibrated on 15 training streams. Before any held-out stream was scored, calibration showed that adapting sentence and fixed-grid baselines to the open cut-penalty objective caused severe over-segmentation (roughly 12--13 predicted chunks for 3--6 hidden records).
2. V1 evaluation was abandoned. V2 replaced only those two baselines with natural fixed-192 and greedy sentence-192 chunkers. The V1 calibration artifacts remain in `results/open_record_calibration`.
3. V2 was recalibrated on the same 15 training streams. One global penalty per adaptive method was frozen in `results/open_record_calibration_v2/calibration.json`.
4. The 60 held-out streams were then constructed from test qrels, excluding all calibration record IDs. No method received record count, record lengths, queries, qrels, titles, IDs, or separator labels.
5. A later audit corrected only the direction used to summarize `count_abs_error` comparisons. Selections and every reported metric value were unchanged.

## Data and construction

- Domains: SciFact, NFCorpus, and FiQA.
- 60 streams, 276 real corpus records, and 216 real retrieval queries.
- Each stream contains 3--6 semantically neighboring records joined by one ordinary space.
- Mean adjacent BGE cosine similarity: 0.7910.
- The shared label-blind candidate set contains 95.67% of gold joins.
- Archives match the MD5 values published by BEIR; extracted file SHA-256 hashes and selected IDs are pinned in the preregistration.

## Confirmatory structural results

- RR exact boundary F1: 0.478 [0.403, 0.553].
- Strongest conventional exact F1: embedding boundary, 0.209 [0.157, 0.263].
- Selection-adjusted RR difference: +0.2683 [0.1652, 0.3474].
- RR is positive relative to the strongest conventional method in every domain: +0.2004 SciFact, +0.3141 NFCorpus, +0.2178 FiQA.
- RR mean absolute chunk-count error: 0.617 chunks; sentence-192 is slightly lower at 0.517. Their paired difference is inconclusive.
- Record reconstruction F1: RR 0.839, observed-token LR 0.860, embedding boundary 0.794.
- Selection-adjusted counterfactual reconstruction difference: +0.0668 [0.0405, 0.0897].
- RR-specific reconstruction difference: +0.0458 [0.0147, 0.0715].

## Frozen-penalty robustness (post-run diagnostic)

The table is descriptive and was not used to change the frozen penalty of 0.975.

| RR cut penalty | Exact F1 | Count error | Reconstruction F1 |
|---:|---:|---:|---:|
| 0.875 | 0.441 | 1.917 | 0.844 |
| 0.900 | 0.459 | 1.367 | 0.856 |
| 0.925 | 0.459 | 0.883 | 0.862 |
| 0.950 | 0.480 | 0.667 | 0.855 |
| **0.975 frozen** | **0.478** | **0.617** | **0.839** |
| 1.000 | 0.444 | 1.067 | 0.805 |

The structural conclusion is not a single-threshold spike, although reconstruction and count accuracy vary with the penalty.

## Retrieval result and frozen gates

- BGE retrieval F1: RR 0.594 versus fixed-192 0.575; selection-adjusted difference +0.0188 [-0.0100, 0.0507].
- BM25 retrieval F1: observed-token LR 0.541 versus fixed-192 0.552; selection-adjusted difference -0.0115 [-0.0349, 0.0153].
- The framework and RR structural gates passed.
- The operational retrieval gate failed, so the preregistered paper gate failed.

The benchmark establishes recovery of missing record structure in these three domains, but not a general RAG improvement.

## Implementation checks

- Unit tests cover unknown-count dynamic programming, natural fixed and sentence chunkers, one-to-one tolerant matching, reconstruction, BM25, token-budget packing, and lower-is-better count summaries.
- The saved score traces reproduce every segmentation without re-running the language model.
- Dense and BM25 retrieval use identical chunks, queries, qrels, and 384-token packing rules across methods.
