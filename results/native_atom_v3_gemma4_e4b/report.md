# Same-model causal atom benchmark

- Model: `google/gemma-4-E4B` at layer `32`
- Documents: `20` from `10` sources
- Frozen criteria passed: `False`

| Method | KL margin | 95% CI | Selected KL | NLL margin |
|---|---:|---:|---:|---:|
| `output_kl_oracle (target oracle)` | 1.19206 | [1.06694, 1.36200] | 2.56053 | 0.71843 |
| `output_nll_invariance` | 0.65474 | [0.50448, 0.80270] | 3.08014 | 1.43542 |
| `right_reset` | 0.44981 | [0.33511, 0.57534] | 3.27827 | 0.27249 |
| `attention_isolation` | 0.39634 | [0.20752, 0.59110] | 3.33000 | 0.15569 |
| `ppl_minimum` | 0.15773 | [0.02166, 0.29056] | 3.56054 | 0.17045 |
| `embedding_jump` | 0.14866 | [-0.06801, 0.39165] | 3.56944 | 0.06855 |
| `sentence` | 0.14341 | [0.00106, 0.28297] | 3.57441 | 0.10687 |
| `boundary_surprisal` | 0.01046 | [-0.13432, 0.16726] | 3.70319 | 0.01002 |
| `punctuation` | -0.00631 | [-0.17645, 0.13891] | 3.71957 | -0.05794 |
| `residual_jump` | -0.01369 | [-0.20157, 0.15872] | 3.72654 | 0.00899 |
| `window_surprisal` | -0.01517 | [-0.14963, 0.13286] | 3.72799 | 0.24783 |
| `fixed_grid` | -0.02039 | [-0.15354, 0.10819] | 3.73289 | -0.08455 |
| `random_seeded` | -0.04388 | [-0.18240, 0.08987] | 3.75582 | -0.10654 |

## Frozen assessment

- RR KL margin: `0.44981`; CI `[0.3351108701711608, 0.5753407668393811]`
- Strongest non-target comparator: `output_nll_invariance` at `0.65474`
- RR gain: `-0.20493`; adjusted CI `[-0.36175433141644986, -0.0602272149305328]`
- Output-KL oracle upper bound: `1.19206`
- RR fraction of oracle margin: `0.37733901518136254`
- Positive-margin sources: `10/10`
