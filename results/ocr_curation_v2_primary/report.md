# OCR-flattened data-curation benchmark

- Condition: `primary_180dpi`
- Streams: `60`; records: `276`
- Mean OCR character-sequence ratio: `0.9926`
- Gold joins in candidate set: `0.8939`

| Method | Clean yield 90 | Partition F1 | Purity | Completeness | Reconstruction F1 |
|---|---:|---:|---:|---:|---:|
| `right_reset` | 0.487 [0.418, 0.556] | 0.898 | 0.877 | 0.928 | 0.858 |
| `observed_token_lr` | 0.404 [0.335, 0.474] | 0.867 | 0.857 | 0.886 | 0.833 |
| `embedding_boundary` | 0.269 [0.210, 0.332] | 0.829 | 0.789 | 0.882 | 0.780 |
| `passive_surprisal` | 0.149 [0.105, 0.198] | 0.798 | 0.807 | 0.799 | 0.758 |
| `sentence_192` | 0.144 [0.087, 0.209] | 0.799 | 0.804 | 0.799 | 0.780 |
| `fixed_192` | 0.176 [0.123, 0.232] | 0.788 | 0.794 | 0.788 | 0.770 |
| `random_seeded` | 0.066 [0.036, 0.099] | 0.763 | 0.793 | 0.743 | 0.734 |
| `oracle_records` | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 1.000 | 1.000 |

## Frozen comparisons

- RR clean-yield delta: `0.2175` [`0.1292`, `0.3045`]
- RR clean-yield domain deltas: `{"fiqa": 0.15333333333333335, "nfcorpus": 0.25916666666666666, "scifact": 0.13999999999999996}`
- Framework partition-F1 delta: `0.0687` [`0.0504`, `0.0860`]
- Framework partition-F1 domain deltas: `{"fiqa": 0.05719735847068341, "nfcorpus": 0.08318000408051374, "scifact": 0.035361521285378394}`

- Gates: `{"framework": true, "paper_primary": true, "primary_rr": true}`
