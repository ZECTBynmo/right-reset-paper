# Disjoint-horizon persistence

Boundaries are selected from the first 24 right-side tokens and evaluated only on later prediction states 25--95.

| Method | Disjoint KL margin [95% CI] | Oracle fraction | Positive sources | Disjoint NLL margin |
|---|---:|---:|---:|---:|
| `disjoint_kl_oracle` | 0.139255 [0.112711, 0.171602] | 1.000 | 10/10 | 0.143723 |
| `sentence` | 0.0289532 [-0.0104679, 0.0713908] | 0.208 | 7/10 | 0.025518 |
| `right_reset` | 0.0216371 [-0.0142985, 0.0613707] | 0.155 | 7/10 | 0.0120068 |
| `residual_jump` | 0.0198884 [-0.0101207, 0.0515339] | 0.143 | 5/10 | 0.00370799 |
| `random_seeded` | 0.0182839 [-0.0087698, 0.0496497] | 0.131 | 6/10 | 0.0140103 |
| `fixed_grid` | 0.012792 [-0.0107485, 0.0360083] | 0.092 | 5/10 | -0.00187355 |
| `window_surprisal` | 0.00460964 [-0.0418178, 0.0687044] | 0.033 | 5/10 | -0.0217718 |
| `attention_isolation` | -0.0329958 [-0.0727386, 0.0158879] | -0.237 | 2/10 | -0.0282359 |
| `local_counterfactual_nll` | -0.0584904 [-0.117052, -0.00264797] | -0.420 | 3/10 | -0.0950573 |

Primary success: **False**.
