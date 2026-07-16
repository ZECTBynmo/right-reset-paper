# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.30878 | [0.26499, 0.36469] | 0.58481 | 0.26512 |
| `right_reset` | 0.26195 | [0.20919, 0.32514] | 0.62985 | 0.23732 |
| `output_nll_invariance` | 0.21637 | [0.16942, 0.26512] | 0.67371 | 0.37453 |
| `attention_isolation` | 0.09008 | [0.05895, 0.12643] | 0.79522 | 0.12775 |
| `sentence` | 0.05149 | [0.03302, 0.07440] | 0.83240 | 0.03359 |
| `ppl_minimum` | 0.04420 | [0.02145, 0.06982] | 0.83939 | 0.02377 |
| `embedding_jump` | 0.04406 | [0.01264, 0.07481] | 0.83954 | 0.05794 |
| `residual_jump` | 0.01156 | [-0.02897, 0.04866] | 0.87075 | -0.00633 |
| `window_surprisal` | 0.00979 | [-0.05737, 0.07635] | 0.87245 | 0.07744 |
| `punctuation` | 0.00945 | [-0.03467, 0.05258] | 0.87281 | 0.02715 |
| `random_seeded` | 0.00099 | [-0.04028, 0.05489] | 0.88108 | -0.01645 |
| `boundary_surprisal` | -0.02572 | [-0.05538, 0.00405] | 0.90667 | -0.04187 |
| `fixed_grid` | -0.02612 | [-0.06942, 0.01560] | 0.90702 | -0.03806 |

## Frozen assessment

- RR KL margin: `0.26195`; CI `[0.2091924814466646, 0.3251415114338961]`
- Strongest non-target comparator: `output_nll_invariance` at `0.21637`
- RR gain: `0.04558`; adjusted CI `[0.014423453221277688, 0.08120963318805426]`
- Output-KL oracle upper bound: `0.30878`
- RR fraction of oracle margin: `0.8483574488886377`
- Positive-margin sources: `10/10`
