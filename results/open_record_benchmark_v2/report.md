# Open-count multi-domain record benchmark

- Streams: `60`; records: `276`; queries: `216`
- Records per stream: `3--6` (never supplied to methods)
- Mean adjacent BGE similarity: `0.7910`
- Gold joins in candidate set: `0.9567`

## Boundary and reconstruction

| Method | Exact F1 | F1 within 8 | Count error | Reconstruction F1 |
|---|---:|---:|---:|---:|
| `right_reset` | 0.478 [0.403, 0.553] | 0.614 | 0.617 | 0.839 |
| `observed_token_lr` | 0.372 [0.310, 0.434] | 0.526 | 1.000 | 0.860 |
| `embedding_boundary` | 0.209 [0.156, 0.266] | 0.360 | 0.650 | 0.794 |
| `passive_surprisal` | 0.105 [0.067, 0.146] | 0.184 | 3.150 | 0.738 |
| `sentence_192` | 0.200 [0.143, 0.261] | 0.208 | 0.517 | 0.784 |
| `fixed_192` | 0.000 [0.000, 0.000] | 0.117 | 0.517 | 0.776 |
| `random_seeded` | 0.042 [0.026, 0.061] | 0.162 | 8.783 | 0.582 |
| `oracle_records` | 1.000 [1.000, 1.000] | 1.000 | 0.000 | 1.000 |

## BGE retrieval at 384 tokens

| Method | Recall | Precision | F1 | Hit |
|---|---:|---:|---:|---:|
| `right_reset` | 0.680 | 0.590 | 0.594 [0.549, 0.640] | 0.853 |
| `observed_token_lr` | 0.710 | 0.550 | 0.584 [0.545, 0.624] | 0.902 |
| `embedding_boundary` | 0.665 | 0.532 | 0.553 [0.514, 0.593] | 0.882 |
| `passive_surprisal` | 0.712 | 0.522 | 0.569 [0.535, 0.604] | 0.918 |
| `sentence_192` | 0.661 | 0.518 | 0.546 [0.507, 0.588] | 0.884 |
| `fixed_192` | 0.722 | 0.535 | 0.575 [0.536, 0.616] | 0.904 |
| `random_seeded` | 0.717 | 0.514 | 0.564 [0.533, 0.597] | 0.961 |
| `oracle_records` | 0.728 | 0.602 | 0.621 [0.578, 0.664] | 0.859 |

## BM25 retrieval at 384 tokens

| Method | Recall | Precision | F1 | Hit |
|---|---:|---:|---:|---:|
| `right_reset` | 0.618 | 0.531 | 0.536 [0.500, 0.574] | 0.816 |
| `observed_token_lr` | 0.664 | 0.508 | 0.541 [0.503, 0.579] | 0.896 |
| `embedding_boundary` | 0.648 | 0.520 | 0.540 [0.502, 0.578] | 0.864 |
| `passive_surprisal` | 0.644 | 0.467 | 0.510 [0.478, 0.543] | 0.904 |
| `sentence_192` | 0.634 | 0.499 | 0.525 [0.489, 0.562] | 0.861 |
| `fixed_192` | 0.694 | 0.510 | 0.552 [0.514, 0.592] | 0.902 |
| `random_seeded` | 0.642 | 0.466 | 0.508 [0.477, 0.540] | 0.960 |
| `oracle_records` | 0.697 | 0.573 | 0.589 [0.547, 0.633] | 0.825 |

## Frozen gates

- Exact-F1 framework delta: `0.2683` [`0.1668`, `0.3474`]
- Exact-F1 domain deltas: `{"fiqa": 0.21781746031746035, "nfcorpus": 0.3141161616161616, "scifact": 0.20037878787878788}`
- BGE retrieval-F1 framework delta: `0.0188` [`-0.0100`, `0.0507`]
- BM25 retrieval-F1 framework delta: `-0.0115` [`-0.0349`, `0.0153`]
- `framework_gate`: **True**
- `rr_gate`: **True**
- `operational_gate`: **False**
- `paper_gate`: **False**

The benchmark uses controlled separator loss over real records and real qrels. It does not establish prevalence of this corruption pattern in production corpora.
