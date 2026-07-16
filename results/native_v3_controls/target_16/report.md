# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.36109 | [0.31084, 0.43734] | 0.79258 | 0.28301 |
| `right_reset` | 0.30723 | [0.25732, 0.38300] | 0.84264 | 0.26584 |
| `output_nll_invariance` | 0.23691 | [0.17097, 0.32795] | 0.90801 | 0.42341 |
| `attention_isolation` | 0.14020 | [0.10699, 0.16930] | 0.99795 | 0.15218 |
| `random_seeded` | 0.03863 | [0.00715, 0.07258] | 1.09236 | 0.00365 |
| `sentence` | 0.03712 | [0.01258, 0.06167] | 1.09378 | 0.03569 |
| `ppl_minimum` | 0.03446 | [0.01050, 0.05787] | 1.09625 | 0.03301 |
| `fixed_grid` | 0.03237 | [0.00384, 0.06611] | 1.09825 | 0.01118 |
| `embedding_jump` | 0.02324 | [-0.00719, 0.05108] | 1.10670 | 0.02394 |
| `residual_jump` | 0.02181 | [-0.00838, 0.04940] | 1.10811 | 0.00962 |
| `punctuation` | 0.01711 | [-0.00702, 0.04023] | 1.11235 | 0.01013 |
| `window_surprisal` | 0.01617 | [-0.03569, 0.07625] | 1.11325 | 0.09837 |
| `boundary_surprisal` | -0.00970 | [-0.03413, 0.01650] | 1.13730 | -0.04652 |

## Frozen assessment

- RR KL margin: `0.30723`; CI `[0.25731643916672936, 0.3830045725900361]`
- Strongest non-target comparator: `output_nll_invariance` at `0.23691`
- RR gain: `0.07031`; adjusted CI `[0.038638975180521465, 0.10463333516894312]`
- Output-KL oracle upper bound: `0.36109`
- RR fraction of oracle margin: `0.8508298704585895`
- Positive-margin sources: `10/10`
