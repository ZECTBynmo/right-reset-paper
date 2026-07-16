# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.48453 | [0.41691, 0.57803] | 0.68452 | 0.40827 |
| `right_reset` | 0.39455 | [0.32301, 0.48636] | 0.77150 | 0.37742 |
| `output_nll_invariance` | 0.32044 | [0.24259, 0.41700] | 0.84301 | 0.55776 |
| `attention_isolation` | 0.12032 | [0.05802, 0.17357] | 1.03648 | 0.17920 |
| `embedding_jump` | 0.08688 | [0.02907, 0.13851] | 1.06866 | 0.06989 |
| `sentence` | 0.07672 | [0.00769, 0.14431] | 1.07854 | 0.06940 |
| `ppl_minimum` | 0.07441 | [0.00742, 0.14025] | 1.08078 | 0.06768 |
| `punctuation` | 0.05851 | [0.00163, 0.11406] | 1.09615 | 0.00015 |
| `random_seeded` | 0.04364 | [-0.02170, 0.12146] | 1.11057 | 0.00392 |
| `window_surprisal` | 0.01847 | [-0.03780, 0.08212] | 1.13465 | 0.14311 |
| `fixed_grid` | 0.01343 | [-0.04311, 0.06930] | 1.13971 | 0.00645 |
| `residual_jump` | -0.01751 | [-0.09424, 0.05350] | 1.16950 | -0.05263 |
| `boundary_surprisal` | -0.02259 | [-0.07297, 0.03105] | 1.17448 | -0.10395 |

## Frozen assessment

- RR KL margin: `0.39455`; CI `[0.3230070473018774, 0.48636431944040937]`
- Strongest non-target comparator: `output_nll_invariance` at `0.32044`
- RR gain: `0.07412`; adjusted CI `[0.016310957139330583, 0.12832415110847203]`
- Output-KL oracle upper bound: `0.48453`
- RR fraction of oracle margin: `0.8143032218787313`
- Positive-margin sources: `10/10`
