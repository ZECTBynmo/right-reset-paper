# Released artifacts

This directory contains the authoritative artifacts behind the paper. It is
not an archive of every experiment performed during development.

## Main application

- `ocr_curation_extension_v1_flattened_original/`: flattened-original result.
- `ocr_curation_extension_v1_primary/`: 180-DPI Apple Vision OCR result.
- `independent_adjacency_v1_evaluation/`: E5-packed construction control.
- `ocr_curation_extension_v1_audit.json`: frozen cross-condition audit.
- `independent_adjacency_v1_audit.json`: construction and evaluation audit.
- `corpus_manifests/`: text-free stream membership, structure, and content
  hashes used by the audits.
- `audit_inputs/`: the minimal saved base scores needed by the cross-condition
  audit.

The corresponding calibration and scored-result directories are included.
Source records, rendered pages, and OCR text are omitted; the manifests retain
their hashes. The 110-DPI degraded-OCR artifacts are supporting audit material,
not a main-paper result.

## Prompted segmenter

- `prompted_segmenter_v7_calibration/`: Qwen3-4B prompt outputs and frozen cut
  penalty on the 15 calibration streams.
- `prompted_segmenter_v7_evaluation/`: held-out scores, metrics, paired
  intervals, domain summaries, and runtime diagnostics.
- `prompted_segmenter_v7_audit.json`: exact recomputation and candidate,
  parsing, protocol-hash, and memory checks.

## Conventional sectioning control

- `wiki50_v2/`: text-free manifests, per-document RR and baseline scores,
  calibrated Wiki-50 evaluation, bootstrap intervals, and strict audit.

The source Wiki-727K and Wiki-50 text is omitted. See
[`../experiments/WIKI50.md`](../experiments/WIKI50.md) for preparation and
reproduction commands.

## Mechanism validation

- `native_atom_sweep_v3/`: six-model aggregate and pairwise inference.
- `native_atom_v3_*/`: saved per-model results and preregistrations.
- `native_v3_controls/`: layer, position, skip, length, and candidate controls.
- `native_window_matrix_qwen3_5_4b/`: scoring-window/evaluation-horizon matrix.
- `native_persistence_qwen3_5_4b/`: strict disjoint-tail test.
- `reset_conditions_*/`: empty, separator, BOS, and local-prefix controls.

## Runtime

- `qwen3_application_runtime_v1/`: timed Qwen3-4B flattened-record workload and
  independent count audit.

Every scored result directory contains machine-readable JSON or CSV output and
the frozen configuration or preregistration used to generate it.

See [`../DATA_PROVENANCE.md`](../DATA_PROVENANCE.md) for dataset sources,
licenses, and the scope of the repository's MIT license.
