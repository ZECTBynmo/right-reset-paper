# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.48396 | [0.42118, 0.56761] | 0.79436 | 0.38537 |
| `right_reset` | 0.38541 | [0.31915, 0.46904] | 0.88960 | 0.34252 |
| `output_nll_invariance` | 0.33174 | [0.25093, 0.43507] | 0.94138 | 0.55913 |
| `attention_isolation` | 0.16046 | [0.08542, 0.22275] | 1.10697 | 0.21503 |
| `sentence` | 0.09798 | [0.03647, 0.15210] | 1.16731 | 0.09420 |
| `embedding_jump` | 0.09769 | [0.04944, 0.14621] | 1.16750 | 0.10684 |
| `ppl_minimum` | 0.08288 | [0.02317, 0.13854] | 1.18188 | 0.08264 |
| `punctuation` | 0.07613 | [0.02065, 0.13174] | 1.18842 | 0.02453 |
| `window_surprisal` | 0.05818 | [-0.01033, 0.13218] | 1.20569 | 0.16489 |
| `fixed_grid` | 0.01018 | [-0.05140, 0.07167] | 1.25210 | 0.00952 |
| `random_seeded` | 0.01017 | [-0.04724, 0.06344] | 1.25214 | -0.03702 |
| `boundary_surprisal` | -0.03739 | [-0.10921, 0.03411] | 1.29809 | -0.07671 |
| `residual_jump` | -0.05130 | [-0.10006, -0.00397] | 1.31142 | -0.09620 |

## Frozen assessment

- RR KL margin: `0.38541`; CI `[0.31915177557588703, 0.4690393253031079]`
- Strongest non-target comparator: `output_nll_invariance` at `0.33174`
- RR gain: `0.05367`; adjusted CI `[0.011883526132126484, 0.09198070017993941]`
- Output-KL oracle upper bound: `0.48396`
- RR fraction of oracle margin: `0.7963714136677121`
- Positive-margin sources: `10/10`
