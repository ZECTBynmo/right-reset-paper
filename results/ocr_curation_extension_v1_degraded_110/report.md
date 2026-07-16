# OCR curation extension

- Condition: `degraded_110dpi`
- Streams: `60`; records: `276`
- Exact gold joins in candidate set: `0.8519`

| Method | Clean yield 90 | Partition F1 | Predicted chunks | Count MAE | Count bias |
|---|---:|---:|---:|---:|---:|
| `right_reset` | 0.375 [0.310, 0.441] | 0.870 [0.854, 0.885] | 5.83 | 1.33 | +1.23 |
| `observed_token_lr` | 0.379 [0.317, 0.444] | 0.864 [0.847, 0.881] | 5.38 | 1.08 | +0.78 |
| `residual_jump` | 0.102 [0.068, 0.137] | 0.775 [0.760, 0.790] | 3.30 | 1.30 | -1.30 |
| `local_hidden_distance` | 0.154 [0.108, 0.206] | 0.792 [0.773, 0.812] | 3.65 | 1.02 | -0.95 |
| `attention_isolation` | 0.041 [0.018, 0.069] | 0.719 [0.703, 0.734] | 8.58 | 3.98 | +3.98 |
| `embedding_boundary` | 0.264 [0.204, 0.327] | 0.821 [0.804, 0.837] | 4.07 | 0.77 | -0.53 |
| `passive_surprisal` | 0.124 [0.079, 0.173] | 0.794 [0.774, 0.814] | 4.17 | 0.70 | -0.43 |
| `sentence_192` | 0.141 [0.089, 0.201] | 0.798 [0.778, 0.819] | 4.63 | 0.47 | +0.03 |
| `fixed_192` | 0.172 [0.110, 0.242] | 0.794 [0.773, 0.815] | 4.57 | 0.50 | -0.03 |
| `random_seeded` | 0.044 [0.019, 0.072] | 0.752 [0.736, 0.769] | 5.50 | 1.10 | +0.90 |
| `candidate_gold_oracle` | 1.000 [1.000, 1.000] | 0.999 [0.998, 0.999] | 4.60 | 0.00 | +0.00 |

## Paired RR comparisons

- `clean_unit_yield_90`
  - `right_reset_minus_observed_token_lr`: -0.0033 [-0.0825, 0.0764]
  - `right_reset_minus_residual_jump`: 0.2733 [0.1978, 0.3489]
  - `right_reset_minus_local_hidden_distance`: 0.2211 [0.1394, 0.3025]
  - `right_reset_minus_attention_isolation`: 0.3342 [0.2661, 0.3989]
  - `right_reset_minus_embedding_boundary`: 0.1114 [0.0228, 0.1939]
- `partition_f1`
  - `right_reset_minus_observed_token_lr`: 0.0055 [-0.0144, 0.0252]
  - `right_reset_minus_residual_jump`: 0.0944 [0.0723, 0.1165]
  - `right_reset_minus_local_hidden_distance`: 0.0774 [0.0560, 0.0991]
  - `right_reset_minus_attention_isolation`: 0.1505 [0.1314, 0.1690]
  - `right_reset_minus_embedding_boundary`: 0.0489 [0.0290, 0.0689]
