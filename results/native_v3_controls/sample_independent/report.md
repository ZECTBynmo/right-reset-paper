# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.46850 | [0.42042, 0.53489] | 0.59777 | 0.36109 |
| `right_reset` | 0.39907 | [0.35362, 0.45500] | 0.66494 | 0.29538 |
| `output_nll_invariance` | 0.29590 | [0.21581, 0.39415] | 0.76480 | 0.50382 |
| `attention_isolation` | 0.10453 | [0.04424, 0.16142] | 0.94979 | 0.10464 |
| `sentence` | 0.07279 | [-0.00892, 0.15013] | 0.98055 | 0.04644 |
| `ppl_minimum` | 0.06288 | [-0.01475, 0.13859] | 0.99014 | 0.04853 |
| `embedding_jump` | 0.02783 | [-0.01239, 0.06604] | 1.02403 | 0.02020 |
| `punctuation` | 0.01508 | [-0.05498, 0.08312] | 1.03643 | 0.04871 |
| `random_seeded` | 0.01219 | [-0.04586, 0.07792] | 1.03910 | -0.01034 |
| `residual_jump` | 0.01056 | [-0.04324, 0.06184] | 1.04083 | -0.00292 |
| `fixed_grid` | 0.00861 | [-0.07960, 0.09467] | 1.04265 | -0.02258 |
| `boundary_surprisal` | -0.00854 | [-0.07360, 0.06304] | 1.05922 | 0.00339 |
| `window_surprisal` | -0.00938 | [-0.08211, 0.06213] | 1.06017 | 0.11877 |

## Frozen assessment

- RR KL margin: `0.39907`; CI `[0.35362330805691705, 0.4549956472862106]`
- Strongest non-target comparator: `output_nll_invariance` at `0.29590`
- RR gain: `0.10317`; adjusted CI `[0.047561956813126305, 0.15727564694517795]`
- Output-KL oracle upper bound: `0.46850`
- RR fraction of oracle margin: `0.8518109150171986`
- Positive-margin sources: `10/10`
