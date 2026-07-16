# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.56729 | [0.48305, 0.68466] | 0.61194 | 0.46989 |
| `right_reset` | 0.47399 | [0.37183, 0.61061] | 0.70349 | 0.47425 |
| `output_nll_invariance` | 0.34039 | [0.25152, 0.47190] | 0.83461 | 0.67150 |
| `attention_isolation` | 0.19765 | [0.08418, 0.30874] | 0.97475 | 0.21037 |
| `embedding_jump` | 0.16396 | [0.07439, 0.24890] | 1.00775 | 0.15998 |
| `sentence` | 0.14914 | [0.06206, 0.24065] | 1.02224 | 0.17533 |
| `ppl_minimum` | 0.13627 | [0.03965, 0.23346] | 1.03488 | 0.16350 |
| `punctuation` | 0.04939 | [-0.08183, 0.18884] | 1.12018 | 0.09339 |
| `random_seeded` | 0.00780 | [-0.08853, 0.13047] | 1.16101 | 0.00673 |
| `window_surprisal` | -0.01692 | [-0.16354, 0.08945] | 1.18539 | 0.11872 |
| `fixed_grid` | -0.02628 | [-0.15986, 0.11319] | 1.19441 | -0.00806 |
| `boundary_surprisal` | -0.03152 | [-0.15557, 0.07445] | 1.19964 | -0.11221 |
| `residual_jump` | -0.04319 | [-0.21052, 0.11651] | 1.21110 | 0.01198 |

## Frozen assessment

- RR KL margin: `0.47399`; CI `[0.3718313200803397, 0.6106052874626618]`
- Strongest non-target comparator: `output_nll_invariance` at `0.34039`
- RR gain: `0.13360`; adjusted CI `[0.06922457121564045, 0.19278238885495674]`
- Output-KL oracle upper bound: `0.56729`
- RR fraction of oracle margin: `0.8355266389723194`
- Positive-margin sources: `10/10`
