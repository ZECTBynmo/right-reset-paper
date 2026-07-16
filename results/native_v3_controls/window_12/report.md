# Same-model causal atom benchmark

- Model: `Qwen/Qwen2.5-0.5B` at layer `18`
- Documents: `20` from `10` sources
- Frozen criteria passed: `True`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 0.83711 | [0.69920, 1.03317] | 0.88891 | 0.70146 |
| `right_reset` | 0.68726 | [0.56305, 0.86211] | 1.03418 | 0.58601 |
| `output_nll_invariance` | 0.52176 | [0.33280, 0.75334] | 1.19468 | 1.14557 |
| `embedding_jump` | 0.16899 | [0.06398, 0.27956] | 1.53642 | 0.19886 |
| `attention_isolation` | 0.15596 | [-0.00727, 0.34238] | 1.54923 | 0.27932 |
| `sentence` | 0.15531 | [0.01961, 0.26139] | 1.54985 | 0.08199 |
| `ppl_minimum` | 0.13261 | [0.00019, 0.24868] | 1.57183 | 0.05231 |
| `punctuation` | 0.09515 | [-0.02962, 0.21714] | 1.60814 | 0.03036 |
| `window_surprisal` | 0.05209 | [-0.07639, 0.18614] | 1.64972 | 0.46574 |
| `fixed_grid` | 0.01977 | [-0.06583, 0.10530] | 1.68111 | 0.05262 |
| `random_seeded` | 0.00914 | [-0.13307, 0.17774] | 1.69160 | -0.09745 |
| `residual_jump` | -0.01317 | [-0.11814, 0.07515] | 1.71293 | -0.03353 |
| `boundary_surprisal` | -0.01908 | [-0.14915, 0.08579] | 1.71891 | -0.07359 |

## Frozen assessment

- RR KL margin: `0.68726`; CI `[0.5630538171965714, 0.8621123719536818]`
- Strongest non-target comparator: `output_nll_invariance` at `0.52176`
- RR gain: `0.16550`; adjusted CI `[0.05136807494308892, 0.2809522775359763]`
- Output-KL oracle upper bound: `0.83711`
- RR fraction of oracle margin: `0.820990648789173`
- Positive-margin sources: `10/10`
