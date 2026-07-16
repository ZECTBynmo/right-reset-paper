# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.54739 | [0.46604, 0.63650] | 0.59785 | 0.46974 |
| `right_reset` | 0.44531 | [0.34303, 0.54896] | 0.69840 | 0.43504 |
| `output_nll_invariance` | 0.33831 | [0.24383, 0.43863] | 0.80381 | 0.67649 |
| `attention_isolation` | 0.24213 | [0.16559, 0.32133] | 0.89855 | 0.23777 |
| `ppl_minimum` | 0.13939 | [0.05645, 0.20739] | 0.99962 | 0.13304 |
| `sentence` | 0.13894 | [0.05085, 0.21513] | 1.00006 | 0.12012 |
| `punctuation` | 0.09829 | [0.02180, 0.16852] | 1.04013 | 0.06160 |
| `embedding_jump` | 0.08843 | [-0.05240, 0.20582] | 1.04993 | 0.12824 |
| `fixed_grid` | 0.05281 | [-0.05367, 0.14903] | 1.08495 | 0.00890 |
| `residual_jump` | 0.04216 | [-0.07868, 0.15312] | 1.09532 | -0.01897 |
| `window_surprisal` | -0.04637 | [-0.15039, 0.05638] | 1.18258 | 0.14001 |
| `random_seeded` | -0.05649 | [-0.13873, 0.00965] | 1.19263 | -0.10349 |
| `boundary_surprisal` | -0.11821 | [-0.24903, -0.00664] | 1.25326 | -0.14893 |

## Frozen assessment

- RR KL margin: `0.44531`; CI `[0.3430329183913719, 0.5489550556325338]`
- Strongest non-target comparator: `output_nll_invariance` at `0.33831`
- RR gain: `0.10700`; adjusted CI `[0.014130570630931018, 0.19043281526453484]`
- Output-KL oracle upper bound: `0.54739`
- RR fraction of oracle margin: `0.8135201569767585`
- Positive-margin sources: `10/10`
