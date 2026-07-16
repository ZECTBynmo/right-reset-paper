# OCR-flattened data-curation benchmark

- Condition: `degraded_110dpi`
- Streams: `60`; records: `276`
- Mean OCR character-sequence ratio: `0.9881`
- Gold joins in candidate set: `0.8519`

| Method | Clean yield 90 | Partition F1 | Purity | Completeness | Reconstruction F1 |
|---|---:|---:|---:|---:|---:|
| `right_reset` | 0.375 [0.310, 0.441] | 0.870 | 0.913 | 0.836 | 0.844 |
| `observed_token_lr` | 0.379 [0.315, 0.443] | 0.864 | 0.894 | 0.844 | 0.843 |
| `embedding_boundary` | 0.264 [0.205, 0.326] | 0.821 | 0.774 | 0.883 | 0.768 |
| `passive_surprisal` | 0.124 [0.079, 0.173] | 0.794 | 0.760 | 0.840 | 0.740 |
| `sentence_192` | 0.141 [0.088, 0.201] | 0.798 | 0.803 | 0.798 | 0.778 |
| `fixed_192` | 0.172 [0.110, 0.240] | 0.794 | 0.796 | 0.797 | 0.775 |
| `random_seeded` | 0.044 [0.020, 0.073] | 0.752 | 0.776 | 0.737 | 0.716 |
| `oracle_records` | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 1.000 | 1.000 |

## Frozen comparisons

- RR clean-yield delta: `0.1114` [`0.0258`, `0.1928`]
- RR clean-yield domain deltas: `{"fiqa": 0.11166666666666666, "nfcorpus": 0.1141666666666667, "scifact": -0.0016666666666666496}`
- Framework partition-F1 delta: `0.0489` [`0.0312`, `0.0695`]
- Framework partition-F1 domain deltas: `{"fiqa": 0.053633723949322865, "nfcorpus": 0.059610542074613804, "scifact": 0.012470421096445472}`

- Gates: `{"framework": true, "paper_primary": false, "primary_rr": false}`
