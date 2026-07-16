# OCR curation extension

- Condition: `primary_180dpi`
- Streams: `60`; records: `276`
- Exact gold joins in candidate set: `0.8939`

| Method | Clean yield 90 | Partition F1 | Predicted chunks | Count MAE | Count bias |
|---|---:|---:|---:|---:|---:|
| `right_reset` | 0.487 [0.419, 0.556] | 0.898 [0.883, 0.913] | 4.45 | 0.68 | -0.15 |
| `observed_token_lr` | 0.404 [0.336, 0.475] | 0.867 [0.847, 0.887] | 4.62 | 0.78 | +0.02 |
| `residual_jump` | 0.155 [0.110, 0.201] | 0.792 [0.772, 0.811] | 3.55 | 1.05 | -1.05 |
| `local_hidden_distance` | 0.168 [0.115, 0.229] | 0.785 [0.764, 0.806] | 3.28 | 1.32 | -1.32 |
| `attention_isolation` | 0.101 [0.062, 0.147] | 0.778 [0.763, 0.795] | 3.37 | 1.23 | -1.23 |
| `embedding_boundary` | 0.269 [0.210, 0.333] | 0.829 [0.812, 0.846] | 4.17 | 0.70 | -0.43 |
| `passive_surprisal` | 0.149 [0.104, 0.198] | 0.798 [0.779, 0.816] | 5.02 | 0.92 | +0.42 |
| `sentence_192` | 0.144 [0.088, 0.209] | 0.799 [0.778, 0.821] | 4.65 | 0.52 | +0.05 |
| `fixed_192` | 0.176 [0.124, 0.233] | 0.788 [0.765, 0.811] | 4.63 | 0.57 | +0.03 |
| `random_seeded` | 0.066 [0.036, 0.099] | 0.763 [0.746, 0.781] | 5.62 | 1.15 | +1.02 |
| `candidate_gold_oracle` | 1.000 [1.000, 1.000] | 0.999 [0.998, 0.999] | 4.60 | 0.00 | +0.00 |

## Paired RR comparisons

- `clean_unit_yield_90`
  - `right_reset_minus_observed_token_lr`: 0.0825 [0.0039, 0.1647]
  - `right_reset_minus_residual_jump`: 0.3314 [0.2519, 0.4097]
  - `right_reset_minus_local_hidden_distance`: 0.3186 [0.2347, 0.4036]
  - `right_reset_minus_attention_isolation`: 0.3856 [0.3133, 0.4581]
  - `right_reset_minus_embedding_boundary`: 0.2175 [0.1281, 0.3047]
- `partition_f1`
  - `right_reset_minus_observed_token_lr`: 0.0309 [0.0093, 0.0526]
  - `right_reset_minus_residual_jump`: 0.1063 [0.0829, 0.1304]
  - `right_reset_minus_local_hidden_distance`: 0.1133 [0.0899, 0.1360]
  - `right_reset_minus_attention_isolation`: 0.1196 [0.1007, 0.1384]
  - `right_reset_minus_embedding_boundary`: 0.0687 [0.0507, 0.0873]
