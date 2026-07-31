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
and `run_open_record_benchmark.py`). `application_utils.py` and
`model_utils.py` contain shared boundary, model-loading, and embedding helpers.
No results from earlier RAG studies are part of this release or the paper.

See [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) for the claim-to-artifact
map and commands.
