# Released experiments

Only experiments used by the paper are included:

- flattened-record recovery and OCR robustness;
- the independent E5 adjacency control;
- six-model same-model mechanism validation;
- layer, scoring-window, persistence, and reset-prefix controls;
- Qwen3-4B application runtime;
- generation of the qualitative application figure.

Several frozen runners import common utilities from modules whose filenames
reflect earlier development (`run_cut_damage.py`,
`run_hidden_record_boundary.py`, `run_open_record_benchmark.py`, and
`run_qasper_retrieval.py`). They are retained because the reported runs import
their exact implementations; no results from those earlier studies are part of
this release or the paper.

See [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) for the claim-to-artifact
map and commands.
