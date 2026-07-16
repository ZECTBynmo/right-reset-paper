# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `12`
- Documents: `20` from `10` sources
- Frozen criteria passed: `False`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.48453 | [0.41691, 0.57803] | 0.68452 | 0.40827 |
| `right_reset` | 0.37101 | [0.29993, 0.45011] | 0.79420 | 0.36953 |
| `output_nll_invariance` | 0.35223 | [0.25792, 0.47467] | 0.81228 | 0.58781 |
| `attention_isolation` | 0.10667 | [0.05101, 0.16567] | 1.04957 | 0.16065 |
| `embedding_jump` | 0.09490 | [0.04333, 0.14946] | 1.06092 | 0.11054 |
| `sentence` | 0.07672 | [0.00769, 0.14431] | 1.07854 | 0.06940 |
| `ppl_minimum` | 0.06499 | [-0.00435, 0.13612] | 1.08985 | 0.05892 |
| `punctuation` | 0.05851 | [0.00163, 0.11406] | 1.09615 | 0.00015 |
| `residual_jump` | 0.02566 | [-0.06236, 0.10933] | 1.12778 | 0.05915 |
| `random_seeded` | 0.01459 | [-0.04108, 0.07235] | 1.13863 | -0.03304 |
| `fixed_grid` | 0.01343 | [-0.04311, 0.06930] | 1.13971 | 0.00645 |
| `window_surprisal` | 0.00027 | [-0.07104, 0.07465] | 1.15230 | 0.14219 |
| `boundary_surprisal` | -0.02250 | [-0.08358, 0.03620] | 1.17443 | -0.05375 |

## Frozen assessment

- RR KL margin: `0.37101`; CI `[0.29992600673277225, 0.45010642012966706]`
- Strongest non-target comparator: `output_nll_invariance` at `0.35223`
- RR gain: `0.01877`; adjusted CI `[-0.05168778336824874, 0.0891628776687829]`
- Output-KL oracle upper bound: `0.48453`
- RR fraction of oracle margin: `0.7657035227546332`
- Positive-margin sources: `10/10`
