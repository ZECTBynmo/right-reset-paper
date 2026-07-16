# Same-model causal atom benchmark

- Model: `gpt2` at layer `9`
- Documents: `20` from `10` sources
- Frozen criteria passed: `False`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 1.71257 | [1.59246, 1.84615] | 3.88994 | 1.64919 |
| `output_nll_invariance` | 1.47519 | [1.32549, 1.62573] | 4.11943 | 1.77315 |
| `right_reset` | 1.00969 | [0.87298, 1.14972] | 4.56940 | 0.94678 |
| `attention_isolation` | 0.47523 | [0.23252, 0.72632] | 5.08610 | 0.54534 |
| `boundary_surprisal` | 0.31378 | [0.16013, 0.47077] | 5.24190 | 0.24272 |
| `ppl_minimum` | 0.27670 | [0.09938, 0.43276] | 5.27777 | 0.20911 |
| `residual_jump` | 0.26097 | [0.10244, 0.42679] | 5.29328 | 0.22191 |
| `sentence` | 0.24446 | [0.05491, 0.40175] | 5.30891 | 0.22670 |
| `random_seeded` | 0.20279 | [0.07223, 0.33576] | 5.34907 | 0.17464 |
| `window_surprisal` | 0.11100 | [0.03141, 0.19740] | 5.43807 | 0.20694 |
| `embedding_jump` | 0.03312 | [-0.12532, 0.18485] | 5.51327 | 0.11536 |
| `punctuation` | -0.08075 | [-0.22625, 0.06676] | 5.62348 | -0.11247 |
| `fixed_grid` | -0.09848 | [-0.35080, 0.10378] | 5.64072 | -0.10193 |

## Frozen assessment

- RR KL margin: `1.00969`; CI `[0.8729773389372667, 1.1497182875217375]`
- Strongest non-target comparator: `output_nll_invariance` at `1.47519`
- RR gain: `-0.46549`; adjusted CI `[-0.6297668052919759, -0.3042933353772801]`
- Output-KL oracle upper bound: `1.71257`
- RR fraction of oracle margin: `0.5895770739469777`
- Positive-margin sources: `10/10`
