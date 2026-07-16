# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `False`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.48453 | [0.41691, 0.57803] | 0.68452 | 0.40827 |
| `right_reset` | 0.31927 | [0.25999, 0.39661] | 0.84420 | 0.29634 |
| `output_nll_invariance` | 0.27665 | [0.21658, 0.33932] | 0.88533 | 0.48458 |
| `attention_isolation` | 0.09574 | [0.04545, 0.14457] | 1.06002 | 0.10193 |
| `ppl_minimum` | 0.05505 | [-0.01890, 0.12513] | 1.09951 | 0.03111 |
| `sentence` | 0.05505 | [-0.01777, 0.12421] | 1.09951 | 0.03111 |
| `random_seeded` | 0.04306 | [-0.03195, 0.12893] | 1.11109 | 0.01166 |
| `embedding_jump` | 0.04215 | [-0.00750, 0.09420] | 1.11190 | 0.01009 |
| `punctuation` | 0.03979 | [-0.01825, 0.09959] | 1.11425 | -0.00939 |
| `fixed_grid` | 0.01343 | [-0.04311, 0.06930] | 1.13971 | 0.00645 |
| `window_surprisal` | 0.00308 | [-0.04428, 0.04767] | 1.14960 | 0.07990 |
| `residual_jump` | -0.00338 | [-0.09845, 0.08246] | 1.15580 | -0.01982 |
| `boundary_surprisal` | -0.04288 | [-0.12745, 0.03886] | 1.19400 | -0.10911 |

## Frozen assessment

- RR KL margin: `0.31927`; CI `[0.25999455286747347, 0.396609000510945]`
- Strongest non-target comparator: `output_nll_invariance` at `0.27665`
- RR gain: `0.04262`; adjusted CI `[-0.022251483975701866, 0.11036404040547454]`
- Output-KL oracle upper bound: `0.48453`
- RR fraction of oracle margin: `0.6589249299333316`
- Positive-margin sources: `10/10`
