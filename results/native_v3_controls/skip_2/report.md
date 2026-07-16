# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.47497 | [0.40069, 0.57878] | 0.61901 | 0.43292 |
| `right_reset` | 0.40328 | [0.31331, 0.51660] | 0.68831 | 0.39236 |
| `output_nll_invariance` | 0.32527 | [0.23150, 0.44934] | 0.76357 | 0.59186 |
| `attention_isolation` | 0.12072 | [0.04805, 0.17542] | 0.96134 | 0.13881 |
| `embedding_jump` | 0.09788 | [0.05199, 0.14432] | 0.98330 | 0.12108 |
| `sentence` | 0.06411 | [-0.00225, 0.12657] | 1.01598 | 0.05411 |
| `ppl_minimum` | 0.05437 | [-0.01256, 0.12033] | 1.02538 | 0.04814 |
| `punctuation` | 0.05223 | [-0.01712, 0.12080] | 1.02747 | -0.01457 |
| `random_seeded` | 0.03268 | [-0.02128, 0.08846] | 1.04641 | -0.02513 |
| `window_surprisal` | 0.02755 | [-0.04449, 0.09718] | 1.05118 | 0.15404 |
| `fixed_grid` | 0.01373 | [-0.03575, 0.06131] | 1.06467 | -0.00652 |
| `residual_jump` | 0.00752 | [-0.03221, 0.04745] | 1.07056 | -0.04859 |
| `boundary_surprisal` | -0.02545 | [-0.08735, 0.03831] | 1.10256 | -0.07963 |

## Frozen assessment

- RR KL margin: `0.40328`; CI `[0.3133099458655859, 0.5165988788859638]`
- Strongest non-target comparator: `output_nll_invariance` at `0.32527`
- RR gain: `0.07802`; adjusted CI `[0.02341205228050126, 0.13472792394766414]`
- Output-KL oracle upper bound: `0.47497`
- RR fraction of oracle margin: `0.849062775681899`
- Positive-margin sources: `10/10`
