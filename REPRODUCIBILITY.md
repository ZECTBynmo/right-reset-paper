# Reproducibility

This repository separates cheap verification from full model reruns. Saved
artifacts are committed so every reported number can be audited without
downloading model weights. Full reruns require the pinned Hugging Face models
and, for OCR generation, macOS Apple Vision.

## Environment

```bash
uv sync --extra dev --extra experiment
uv run pytest
```

The prompted Qwen baseline uses MLX on Apple silicon:

```bash
uv sync --extra dev --extra experiment --extra apple-llm
```

The paper runs used float16 model weights and float32 readouts on an Apple M3
Max with 36 GB unified memory. Model revisions are pinned in the protocols and
saved preregistrations.

## Claim-to-artifact map

| Paper result | Frozen code or protocol | Authoritative output |
|---|---|---|
| Flattened-original and OCR record recovery | `experiments/ocr_curation_extension_protocol_v1.json`, `experiments/run_ocr_curation_extension.py` | `results/ocr_curation_extension_v1_*`, `results/ocr_curation_extension_v1_audit.json` |
| E5-packed construction control | `experiments/independent_adjacency_protocol_v1.json`, `experiments/build_independent_adjacency_control.py` | `results/independent_adjacency_v1*`, `results/independent_adjacency_v1_audit.json` |
| Prompted Qwen3-4B segmenter | `experiments/prompted_segmenter_protocol_v7.json`, `experiments/run_prompted_segmenter.py` | `results/prompted_segmenter_v7_*`, `results/prompted_segmenter_v7_audit.json` |
| Wiki-50 conventional-sectioning control | `experiments/wiki50_protocol_v2.json`, `experiments/build_wiki50_benchmark.py`, `experiments/run_wiki50_benchmark.py` | `results/wiki50_v2` |
| Six-model output-KL mechanism table | `experiments/run_native_atom_benchmark.py`, `experiments/summarize_native_atom_sweep.py` | `results/native_atom_v3_*`, `results/native_atom_sweep_v3` |
| Layer and position controls | `experiments/run_native_v3_controls.py` | `results/native_v3_controls` |
| Scoring-window matrix and disjoint tail | `experiments/run_native_window_matrix.py`, `experiments/native_persistence_protocol_v1.json` | `results/native_window_matrix_qwen3_5_4b`, `results/native_persistence_qwen3_5_4b` |
| Reset-prefix controls | `experiments/reset_condition_protocol_v1.json`, `experiments/run_reset_conditions.py` | `results/reset_conditions_*` |
| Qwen3-4B application runtime | `experiments/qwen3_application_runtime_protocol_v1.json`, `experiments/benchmark_qwen3_application_runtime.py` | `results/qwen3_application_runtime_v1` |
| Qualitative application figure | `experiments/generate_ocr_curation_figure.py` | `paper/figures/ocr_curation_examples.png` |

## Fast artifact audits

These commands operate on committed outputs and do not load language models:

```bash
uv run --extra experiment python -m experiments.audit_ocr_curation_extension
uv run --extra experiment python -m experiments.audit_independent_adjacency_control
uv run --extra experiment python -m experiments.audit_qwen3_application_runtime
uv run --extra experiment python -m experiments.audit_prompted_segmenter
uv run --extra experiment python -m experiments.summarize_native_atom_sweep \
  --output-dir tmp/native_atom_sweep_check
uv run python -m experiments.audit_public_release
```

The first audit covers the frozen flattened-original, primary OCR, and degraded
OCR conditions. Only the first two support claims in the main paper; the
degraded condition remains in the release because it is part of the frozen
cross-condition audit.

## Application data

The source records come from BEIR SciFact, NFCorpus, and FiQA. Dataset URLs and
MD5 hashes are pinned in `experiments/open_record_benchmark_protocol_v2.json`.
Raw archives, source text, rendered pages, and OCR transcriptions are not
committed. Extract the archives under:

```text
data/beir/scifact/
data/beir/nfcorpus/
data/beir/fiqa/
```

The text-free manifests in `results/corpus_manifests/` preserve exact stream
membership, record order, structural metadata, and SHA-256 hashes. The saved
score and metric artifacts remain directly auditable without reconstructing
the text. See `DATA_PROVENANCE.md` for source licenses and release scope.

To recreate Apple Vision OCR, compile the included Swift helper and then run
the corpus builder:

```bash
mkdir -p tmp/pdfs
swiftc experiments/vision_ocr.swift -o tmp/pdfs/vision_ocr
uv run --extra experiment python -m experiments.build_ocr_curation_corpus --help
```

The builders recreate the ignored local corpus files under
`results/ocr_curation_corpora/` and `results/independent_adjacency_v1/`.
Release maintainers with those files can regenerate the public manifests with:

```bash
uv run python -m experiments.prepare_public_artifacts
```

## Full model reruns

The runs below are expensive and download the pinned checkpoints unless
`--local-files-only` is used:

```bash
uv run --extra experiment python -m experiments.run_native_atom_benchmark --help
uv run --extra experiment python -m experiments.run_native_window_matrix --help
uv run --extra experiment python -m experiments.run_native_persistence --help
uv run --extra experiment python -m experiments.run_reset_conditions --help
uv run --extra experiment python -m experiments.run_ocr_curation_extension --help
uv run --extra experiment python -m experiments.benchmark_qwen3_application_runtime --help
uv run --extra experiment --extra apple-llm \
  python -m experiments.run_prompted_segmenter --help
```

Do not overwrite released directories during verification. Write reruns to a
new output directory and compare summaries and hashes.

The Wiki-50 conventional-sectioning control has separate preparation, scoring,
and audit commands in [`experiments/WIKI50.md`](experiments/WIKI50.md). Its
source articles remain local; the released manifests and scores are sufficient
to audit the reported metrics without redistributing the text.

## Paper

```bash
cd paper
tectonic --keep-logs --keep-intermediates main.tex
```

The arXiv bundle is intentionally minimal and can be compiled independently:

```bash
cd arxiv
pdflatex main.tex
pdflatex main.tex
```
