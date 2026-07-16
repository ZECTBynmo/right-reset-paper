# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.43640 | [0.37857, 0.51324] | 0.72680 | 0.35205 |
| `right_reset` | 0.37043 | [0.31318, 0.45184] | 0.78981 | 0.33964 |
| `output_nll_invariance` | 0.28385 | [0.21763, 0.37246] | 0.87233 | 0.51768 |
| `attention_isolation` | 0.13899 | [0.08171, 0.19794] | 1.01064 | 0.14641 |
| `ppl_minimum` | 0.09249 | [0.04131, 0.14574] | 1.05489 | 0.04357 |
| `sentence` | 0.08863 | [0.03998, 0.13939] | 1.05858 | 0.03240 |
| `embedding_jump` | 0.05012 | [-0.00331, 0.10408] | 1.09533 | 0.05702 |
| `random_seeded` | 0.03068 | [-0.02864, 0.10770] | 1.11389 | 0.00589 |
| `residual_jump` | 0.02820 | [-0.03809, 0.07876] | 1.11632 | 0.00843 |
| `punctuation` | 0.01519 | [-0.03147, 0.06609] | 1.12882 | 0.01715 |
| `window_surprisal` | 0.01044 | [-0.06993, 0.09052] | 1.13334 | 0.10082 |
| `fixed_grid` | -0.00730 | [-0.04792, 0.03571] | 1.15016 | -0.01708 |
| `boundary_surprisal` | -0.02023 | [-0.05128, 0.01431] | 1.16249 | -0.04343 |

## Frozen assessment

- RR KL margin: `0.37043`; CI `[0.3131846093590936, 0.4518448267196903]`
- Strongest non-target comparator: `output_nll_invariance` at `0.28385`
- RR gain: `0.08658`; adjusted CI `[0.047424729232573674, 0.1221996237518616]`
- Output-KL oracle upper bound: `0.43640`
- RR fraction of oracle margin: `0.8488235608765337`
- Positive-margin sources: `10/10`
