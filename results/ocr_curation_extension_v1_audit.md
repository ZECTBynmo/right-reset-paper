# OCR curation extension audit

- Protocol SHA-256 (canonical JSON): `8d8f8e202b5522b38d5492e7b9701689b7f38e370c43e17996238d7fdd610ddf`
- Same streams, record membership, and record order across conditions: **pass**
- Retained base scores exact in all conditions: **pass**
- Candidate masks identical across all scored methods: **pass**
- All open-count and candidate-oracle segmentations obey candidates and hard lengths: **pass**

| Condition | Candidate join recall | Oracle clean yield | Oracle partition F1 |
|---|---:|---:|---:|
| `flattened_original` | 0.9583 | 1.0000 | 0.9997 |
| `primary_180dpi` | 0.9074 | 1.0000 | 0.9990 |
| `degraded_110dpi` | 0.8657 | 1.0000 | 0.9985 |

## Paired condition effects

- `primary_180dpi - flattened_original`, `right_reset`, `clean_unit_yield_90`: 0.0094 [-0.0222, 0.0403]
- `primary_180dpi - flattened_original`, `embedding_boundary`, `clean_unit_yield_90`: 0.0106 [-0.0258, 0.0444]
- `primary_180dpi - flattened_original`, `right_reset`, `partition_f1`: 0.0049 [-0.0059, 0.0160]
- `primary_180dpi - flattened_original`, `embedding_boundary`, `partition_f1`: 0.0067 [-0.0031, 0.0168]
- `degraded_110dpi - flattened_original`, `right_reset`, `clean_unit_yield_90`: -0.1019 [-0.1578, -0.0458]
- `degraded_110dpi - flattened_original`, `embedding_boundary`, `clean_unit_yield_90`: 0.0053 [-0.0378, 0.0492]
- `degraded_110dpi - flattened_original`, `right_reset`, `partition_f1`: -0.0236 [-0.0373, -0.0094]
- `degraded_110dpi - flattened_original`, `embedding_boundary`, `partition_f1`: -0.0020 [-0.0151, 0.0111]
- `degraded_110dpi - primary_180dpi`, `right_reset`, `clean_unit_yield_90`: -0.1114 [-0.1678, -0.0528]
- `degraded_110dpi - primary_180dpi`, `embedding_boundary`, `clean_unit_yield_90`: -0.0053 [-0.0403, 0.0300]
- `degraded_110dpi - primary_180dpi`, `right_reset`, `partition_f1`: -0.0285 [-0.0455, -0.0120]
- `degraded_110dpi - primary_180dpi`, `embedding_boundary`, `partition_f1`: -0.0087 [-0.0193, 0.0023]

Overall audit: **pass**
