# OCR curation extension

- Condition: `flattened_original`
- Streams: `60`; records: `276`
- Exact gold joins in candidate set: `0.9567`

| Method | Clean yield 90 | Partition F1 | Predicted chunks | Count MAE | Count bias |
|---|---:|---:|---:|---:|---:|
| `right_reset` | 0.477 [0.406, 0.550] | 0.893 [0.877, 0.910] | 4.53 | 0.67 | -0.07 |
| `observed_token_lr` | 0.426 [0.358, 0.495] | 0.878 [0.862, 0.895] | 5.40 | 1.00 | +0.80 |
| `residual_jump` | 0.141 [0.098, 0.184] | 0.792 [0.776, 0.809] | 3.48 | 1.12 | -1.12 |
| `local_hidden_distance` | 0.190 [0.133, 0.253] | 0.797 [0.776, 0.818] | 3.67 | 1.00 | -0.93 |
| `attention_isolation` | 0.062 [0.032, 0.094] | 0.735 [0.720, 0.751] | 8.18 | 3.58 | +3.58 |
| `embedding_boundary` | 0.259 [0.191, 0.330] | 0.823 [0.803, 0.841] | 4.23 | 0.67 | -0.37 |
| `passive_surprisal` | 0.158 [0.104, 0.218] | 0.799 [0.779, 0.818] | 4.12 | 0.68 | -0.48 |
| `sentence_192` | 0.180 [0.114, 0.253] | 0.801 [0.777, 0.824] | 4.75 | 0.52 | +0.15 |
| `fixed_192` | 0.171 [0.115, 0.230] | 0.792 [0.769, 0.814] | 4.68 | 0.52 | +0.08 |
| `random_seeded` | 0.064 [0.033, 0.100] | 0.771 [0.754, 0.788] | 4.42 | 0.65 | -0.18 |
| `candidate_gold_oracle` | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] | 4.60 | 0.00 | +0.00 |

## Paired RR comparisons

- `clean_unit_yield_90`
  - `right_reset_minus_observed_token_lr`: 0.0508 [-0.0406, 0.1406]
  - `right_reset_minus_residual_jump`: 0.3364 [0.2528, 0.4200]
  - `right_reset_minus_local_hidden_distance`: 0.2875 [0.1930, 0.3781]
  - `right_reset_minus_attention_isolation`: 0.4156 [0.3403, 0.4917]
  - `right_reset_minus_embedding_boundary`: 0.2186 [0.1250, 0.3108]
- `partition_f1`
  - `right_reset_minus_observed_token_lr`: 0.0148 [-0.0056, 0.0348]
  - `right_reset_minus_residual_jump`: 0.1009 [0.0775, 0.1249]
  - `right_reset_minus_local_hidden_distance`: 0.0964 [0.0716, 0.1207]
  - `right_reset_minus_attention_isolation`: 0.1580 [0.1363, 0.1792]
  - `right_reset_minus_embedding_boundary`: 0.0705 [0.0493, 0.0925]
