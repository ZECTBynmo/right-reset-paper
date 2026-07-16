# OCR curation extension

- Condition: `flattened_original`
- Streams: `60`; records: `276`
- Exact gold joins in candidate set: `0.9717`

| Method | Clean yield 90 | Partition F1 | Predicted chunks | Count MAE | Count bias |
|---|---:|---:|---:|---:|---:|
| `right_reset` | 0.490 [0.421, 0.560] | 0.894 [0.876, 0.912] | 4.48 | 0.72 | -0.12 |
| `observed_token_lr` | 0.417 [0.362, 0.476] | 0.865 [0.848, 0.881] | 5.25 | 1.05 | +0.65 |
| `residual_jump` | 0.202 [0.143, 0.266] | 0.804 [0.786, 0.822] | 4.13 | 0.77 | -0.47 |
| `local_hidden_distance` | 0.237 [0.178, 0.299] | 0.806 [0.789, 0.824] | 6.47 | 1.93 | +1.87 |
| `attention_isolation` | 0.175 [0.125, 0.230] | 0.790 [0.772, 0.809] | 5.73 | 1.33 | +1.13 |
| `embedding_boundary` | 0.306 [0.247, 0.369] | 0.819 [0.801, 0.837] | 4.03 | 0.90 | -0.57 |
| `passive_surprisal` | 0.107 [0.068, 0.150] | 0.781 [0.764, 0.798] | 5.80 | 1.40 | +1.20 |
| `sentence_192` | 0.099 [0.065, 0.134] | 0.783 [0.761, 0.803] | 4.50 | 0.63 | -0.10 |
| `fixed_192` | 0.108 [0.065, 0.159] | 0.778 [0.759, 0.797] | 4.53 | 0.63 | -0.07 |
| `random_seeded` | 0.109 [0.070, 0.149] | 0.773 [0.755, 0.790] | 4.15 | 0.65 | -0.45 |
| `candidate_gold_oracle` | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4.60 | 0.00 | +0.00 |

## Paired RR comparisons

- `clean_unit_yield_90`
  - `right_reset_minus_observed_token_lr`: 0.0728 [-0.0097, 0.1544]
  - `right_reset_minus_residual_jump`: 0.2881 [0.1933, 0.3811]
  - `right_reset_minus_local_hidden_distance`: 0.2528 [0.1711, 0.3372]
  - `right_reset_minus_attention_isolation`: 0.3144 [0.2300, 0.3978]
  - `right_reset_minus_embedding_boundary`: 0.1833 [0.0981, 0.2658]
- `partition_f1`
  - `right_reset_minus_observed_token_lr`: 0.0294 [0.0054, 0.0528]
  - `right_reset_minus_residual_jump`: 0.0897 [0.0658, 0.1139]
  - `right_reset_minus_local_hidden_distance`: 0.0878 [0.0661, 0.1087]
  - `right_reset_minus_attention_isolation`: 0.1037 [0.0807, 0.1262]
  - `right_reset_minus_embedding_boundary`: 0.0751 [0.0528, 0.0966]
