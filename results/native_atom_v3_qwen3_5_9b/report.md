# Same-model causal atom benchmark

- Model: `Qwen/Qwen3.5-9B-Base` at layer `24`
- Documents: `20` from `10` sources
- Frozen criteria passed: `False`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.52503 | [0.45255, 0.61679] | 0.82724 | 0.49210 |
| `right_reset` | 0.44249 | [0.36995, 0.53520] | 0.90705 | 0.44520 |
| `output_nll_invariance` | 0.40124 | [0.30909, 0.51211] | 0.94697 | 0.62450 |
| `attention_isolation` | 0.23337 | [0.14318, 0.34479] | 1.10924 | 0.28407 |
| `sentence` | 0.08592 | [0.00398, 0.15773] | 1.25171 | 0.09638 |
| `punctuation` | 0.07273 | [0.01398, 0.12501] | 1.26438 | 0.10642 |
| `ppl_minimum` | 0.06688 | [-0.01286, 0.13414] | 1.27007 | 0.07308 |
| `embedding_jump` | 0.06527 | [-0.02783, 0.15632] | 1.27163 | 0.11972 |
| `window_surprisal` | 0.04911 | [-0.02592, 0.12155] | 1.28708 | 0.20922 |
| `residual_jump` | 0.04312 | [-0.02639, 0.10843] | 1.29302 | 0.06844 |
| `fixed_grid` | 0.02012 | [-0.06023, 0.09431] | 1.31524 | 0.04322 |
| `boundary_surprisal` | -0.01935 | [-0.10775, 0.06198] | 1.35349 | -0.01421 |
| `random_seeded` | -0.07398 | [-0.14529, -0.00066] | 1.40620 | -0.04044 |

## Frozen assessment

- RR KL margin: `0.44249`; CI `[0.3699520548275852, 0.5351968240443309]`
- Strongest non-target comparator: `output_nll_invariance` at `0.40124`
- RR gain: `0.04125`; adjusted CI `[-0.005847042414154864, 0.09100118175561955]`
- Output-KL oracle upper bound: `0.52503`
- RR fraction of oracle margin: `0.8427871731491126`
- Positive-margin sources: `10/10`
