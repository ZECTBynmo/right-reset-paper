# Same-model causal atom benchmark

- Model: `Qwen/Qwen3-4B-Base` at layer `27`
- Documents: `20` from `10` sources
- Frozen criteria passed: `False`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.51448 | [0.44519, 0.61747] | 0.82104 | 0.45123 |
| `right_reset` | 0.40434 | [0.33965, 0.48219] | 0.92749 | 0.37122 |
| `output_nll_invariance` | 0.37595 | [0.28177, 0.50369] | 0.95493 | 0.57381 |
| `attention_isolation` | 0.09434 | [0.04514, 0.13938] | 1.22703 | 0.09824 |
| `embedding_jump` | 0.07257 | [0.03018, 0.11688] | 1.24800 | 0.03245 |
| `boundary_surprisal` | 0.04780 | [-0.01844, 0.12069] | 1.27198 | 0.01085 |
| `sentence` | 0.04531 | [-0.04177, 0.12152] | 1.27441 | 0.01281 |
| `ppl_minimum` | 0.03371 | [-0.05108, 0.11135] | 1.28560 | 0.01221 |
| `punctuation` | 0.02170 | [-0.05703, 0.09787] | 1.29722 | -0.01451 |
| `window_surprisal` | 0.00879 | [-0.07776, 0.11377] | 1.30974 | 0.11394 |
| `random_seeded` | 0.00728 | [-0.04090, 0.05552] | 1.31119 | -0.04953 |
| `fixed_grid` | -0.01067 | [-0.07616, 0.05077] | 1.32842 | -0.04614 |
| `residual_jump` | -0.01435 | [-0.08550, 0.06753] | 1.33193 | -0.03526 |

## Frozen assessment

- RR KL margin: `0.40434`; CI `[0.33965098421677903, 0.4821902911367407]`
- Strongest non-target comparator: `output_nll_invariance` at `0.37595`
- RR gain: `0.02839`; adjusted CI `[-0.0386599509030524, 0.08999327128657328]`
- Output-KL oracle upper bound: `0.51448`
- RR fraction of oracle margin: `0.7859217881886309`
- Positive-margin sources: `10/10`
