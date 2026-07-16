# Same-model causal atom benchmark

- Model: `EleutherAI/pythia-410m` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.37999 | [0.31882, 0.45563] | 0.61386 | 0.39338 |
| `right_reset` | 0.33072 | [0.28047, 0.39569] | 0.66148 | 0.33964 |
| `output_nll_invariance` | 0.27195 | [0.21008, 0.34529] | 0.71830 | 0.50957 |
| `window_surprisal` | 0.08165 | [0.00690, 0.14513] | 0.90232 | 0.15797 |
| `sentence` | 0.05969 | [0.00623, 0.10283] | 0.92344 | 0.06818 |
| `ppl_minimum` | 0.05572 | [0.00054, 0.10257] | 0.92731 | 0.06351 |
| `embedding_jump` | 0.03510 | [-0.00387, 0.06792] | 0.94731 | 0.03555 |
| `punctuation` | 0.00995 | [-0.01981, 0.04118] | 0.97163 | 0.02769 |
| `boundary_surprisal` | 0.00426 | [-0.04750, 0.05714] | 0.97712 | -0.03882 |
| `residual_jump` | -0.02714 | [-0.08717, 0.02050] | 1.00750 | 0.00897 |
| `fixed_grid` | -0.02949 | [-0.07501, 0.01819] | 1.00972 | -0.02638 |
| `random_seeded` | -0.04961 | [-0.10754, 0.01050] | 1.02910 | -0.01287 |
| `attention_isolation` | -0.06837 | [-0.10550, -0.03197] | 1.04724 | -0.05414 |

## Frozen assessment

- RR KL margin: `0.33072`; CI `[0.2804690154846753, 0.3956918200163516]`
- Strongest non-target comparator: `output_nll_invariance` at `0.27195`
- RR gain: `0.05878`; adjusted CI `[0.030164195800948517, 0.08950123074504931]`
- Output-KL oracle upper bound: `0.37999`
- RR fraction of oracle margin: `0.8703290079020736`
- Positive-margin sources: `10/10`
