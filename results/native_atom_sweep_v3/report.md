# Same-model native atom sweep

All runs use fixed atom counts, shared length constraints, shared DP, and same-model output-distribution KL as the primary target.

| Model | RR margin (95% CI) | Oracle fraction | Best likelihood prior | RR gain | Reset-NLL gain | Sources positive |
|---|---:|---:|---|---:|---:|---:|
| `Qwen/Qwen3-4B-Base` | 0.4043 [0.3397, 0.4822] | 0.786 | `boundary_surprisal` | 0.3565 | 0.0284 | 10/10 |
| `Qwen/Qwen3.5-9B-Base` | 0.4425 [0.3700, 0.5352] | 0.843 | `ppl_minimum` | 0.3756 | 0.0412 | 10/10 |
| `google/gemma-4-E4B` | 0.4498 [0.3351, 0.5753] | 0.377 | `ppl_minimum` | 0.2921 | -0.2049 | 10/10 |
| `Qwen/Qwen2.5-0.5B` | 0.4114 [0.3371, 0.5106] | 0.849 | `ppl_minimum` | 0.3464 | 0.0592 | 10/10 |
| `gpt2` | 1.0097 [0.8730, 1.1497] | 0.590 | `boundary_surprisal` | 0.6959 | -0.4655 | 10/10 |
| `EleutherAI/pythia-410m` | 0.3307 [0.2805, 0.3957] | 0.870 | `window_surprisal` | 0.2491 | 0.0588 | 10/10 |

- RR beat the strongest non-counterfactual baseline in 6/6 models.
- RR averaged 71.9% of the exact output-KL oracle margin.
- RR was positive on 60/60 source-model pairs.
- RR beat direct observed-token NLL selection in 4/6 models.
- RR beat the strongest likelihood-based prior-art adaptation in 6/6 models.

The non-counterfactual-baseline result is consistent and strong. Direct observed-token NLL is a genuinely competitive behavioral alternative and should remain a first-class comparator in the paper.
