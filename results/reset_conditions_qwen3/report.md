# Reset-condition controls

Model: `Qwen/Qwen3-4B-Base`

| Condition | Matched margin | Cuts evaluated on empty-reset KL [95% CI] | Empty cuts on condition KL | Cut overlap |
|---|---:|---:|---:|---:|
| `empty` | 0.424143 | 0.424143 [0.364037, 0.490816] | 0.424143 [0.363975, 0.492487] | 1.000 |
| `separator` | 0.427738 | 0.369757 [0.305279, 0.44483] | 0.365138 [0.302996, 0.427831] | 0.275 |
| `local8` | 0.241677 | 0.0249076 [-0.0865588, 0.130914] | 0.0987725 [0.0434391, 0.156886] | 0.050 |
