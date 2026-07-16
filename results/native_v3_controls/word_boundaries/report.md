# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.47309 | [0.40661, 0.56251] | 0.68856 | 0.39436 |
| `right_reset` | 0.40426 | [0.32612, 0.50808] | 0.75482 | 0.37747 |
| `output_nll_invariance` | 0.33695 | [0.25453, 0.43646] | 0.81956 | 0.57359 |
| `attention_isolation` | 0.12565 | [0.05898, 0.17502] | 1.02305 | 0.16669 |
| `embedding_jump` | 0.09490 | [0.04027, 0.15029] | 1.05213 | 0.11205 |
| `sentence` | 0.06523 | [-0.00522, 0.13508] | 1.08092 | 0.05492 |
| `ppl_minimum` | 0.05616 | [-0.01432, 0.12722] | 1.08965 | 0.04975 |
| `residual_jump` | 0.04953 | [-0.00789, 0.10438] | 1.09578 | -0.00626 |
| `punctuation` | 0.04737 | [-0.01021, 0.10442] | 1.09810 | -0.01367 |
| `random_seeded` | 0.01257 | [-0.04453, 0.07075] | 1.13169 | -0.04581 |
| `fixed_grid` | 0.01007 | [-0.04573, 0.06611] | 1.13407 | -0.00854 |
| `window_surprisal` | -0.00765 | [-0.08128, 0.07170] | 1.15085 | 0.11469 |
| `boundary_surprisal` | -0.06896 | [-0.12849, -0.01590] | 1.20988 | -0.09360 |

## Frozen assessment

- RR KL margin: `0.40426`; CI `[0.3261209065889749, 0.5080842191430209]`
- Strongest non-target comparator: `output_nll_invariance` at `0.33695`
- RR gain: `0.06731`; adjusted CI `[0.015311136447952619, 0.11756367097894554]`
- Output-KL oracle upper bound: `0.47309`
- RR fraction of oracle margin: `0.8545082726858931`
- Positive-margin sources: `10/10`
