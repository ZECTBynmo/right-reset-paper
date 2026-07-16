# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `18` from `9` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.51775 | [0.46549, 0.57175] | 0.59571 | 0.47522 |
| `right_reset` | 0.41463 | [0.38176, 0.45044] | 0.69786 | 0.40107 |
| `output_nll_invariance` | 0.32499 | [0.25994, 0.39530] | 0.78665 | 0.74473 |
| `ppl_minimum` | 0.22741 | [0.17218, 0.28850] | 0.88334 | 0.30387 |
| `sentence` | 0.19573 | [0.14174, 0.25092] | 0.91473 | 0.30316 |
| `fixed_grid` | 0.12433 | [0.04199, 0.20363] | 0.98546 | 0.08922 |
| `window_surprisal` | 0.11170 | [0.01338, 0.19328] | 0.99797 | 0.24537 |
| `attention_isolation` | 0.09801 | [0.01823, 0.17417] | 1.01153 | 0.18717 |
| `residual_jump` | 0.07737 | [-0.04007, 0.18847] | 1.03198 | 0.04284 |
| `embedding_jump` | 0.03462 | [-0.06587, 0.12614] | 1.07434 | 0.03559 |
| `punctuation` | 0.02978 | [-0.03004, 0.09153] | 1.07912 | 0.02940 |
| `boundary_surprisal` | 0.01265 | [-0.06467, 0.07307] | 1.09609 | -0.01850 |
| `random_seeded` | -0.05545 | [-0.11387, 0.00600] | 1.16356 | -0.09262 |

## Frozen assessment

- RR KL margin: `0.41463`; CI `[0.3817649131823342, 0.450437258545469]`
- Strongest non-target comparator: `output_nll_invariance` at `0.32499`
- RR gain: `0.08964`; adjusted CI `[0.025921807530596308, 0.1428553086674848]`
- Output-KL oracle upper bound: `0.51775`
- RR fraction of oracle margin: `0.8008298837596955`
- Positive-margin sources: `9/9`
