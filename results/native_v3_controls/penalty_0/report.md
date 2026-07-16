# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.48453 | [0.41691, 0.57803] | 0.68452 | 0.40827 |
| `right_reset` | 0.41272 | [0.33801, 0.51185] | 0.75392 | 0.38718 |
| `output_nll_invariance` | 0.35424 | [0.26143, 0.47597] | 0.81035 | 0.58722 |
| `ppl_minimum` | 0.19230 | [0.13537, 0.24872] | 0.96685 | 0.18386 |
| `sentence` | 0.18387 | [0.10137, 0.26192] | 0.97501 | 0.16774 |
| `embedding_jump` | 0.13329 | [0.08004, 0.18726] | 1.02392 | 0.15258 |
| `attention_isolation` | 0.12836 | [0.07154, 0.17793] | 1.02870 | 0.18670 |
| `residual_jump` | 0.02197 | [-0.05400, 0.09088] | 1.13132 | -0.00671 |
| `punctuation` | 0.01745 | [-0.02491, 0.06477] | 1.13591 | 0.03157 |
| `fixed_grid` | 0.01343 | [-0.04311, 0.06930] | 1.13971 | 0.00645 |
| `random_seeded` | 0.00341 | [-0.07124, 0.08778] | 1.14942 | -0.04429 |
| `boundary_surprisal` | -0.00267 | [-0.05769, 0.04772] | 1.15524 | -0.05647 |
| `window_surprisal` | -0.01182 | [-0.08472, 0.06604] | 1.16398 | 0.12833 |

## Frozen assessment

- RR KL margin: `0.41272`; CI `[0.33800968918757796, 0.5118512259588338]`
- Strongest non-target comparator: `output_nll_invariance` at `0.35424`
- RR gain: `0.05848`; adjusted CI `[0.0060790824784698345, 0.11229502802941814]`
- Output-KL oracle upper bound: `0.48453`
- RR fraction of oracle margin: `0.8518040393231275`
- Positive-margin sources: `10/10`
