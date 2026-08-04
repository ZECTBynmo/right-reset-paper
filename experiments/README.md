# Released experiments

Only experiments used by the paper are included:

- flattened-record recovery and OCR robustness;
- the independent E5 adjacency control;
- six-model same-model mechanism validation;
- layer, scoring-window, persistence, and reset-prefix controls;
- Qwen3-4B application runtime;
- prompted Qwen3-4B segmentation;
- the Wiki-50 conventional-sectioning control;
- generation of the qualitative application figure.

Several frozen runners import common utilities from modules whose filenames
reflect earlier development (`run_cut_damage.py`,
and `run_open_record_benchmark.py`). `application_utils.py` and
`model_utils.py` contain shared boundary, model-loading, and embedding helpers.
No results from earlier RAG studies are part of this release or the paper.

The prompted baseline uses the frozen
`prompted_segmenter_protocol_v7.json`: Qwen3-4B scores fixed batches of twelve
candidate edges with 96-token left and right contexts. Its saved outputs can
be checked without loading the model:

```bash
uv run --extra experiment python -m experiments.audit_prompted_segmenter
```

The Wiki-50 control uses `wiki50_protocol_v2.json`. Preparation, separate
memory-bounded scorers, evaluation, and audit commands are documented in
[`WIKI50.md`](WIKI50.md); source articles remain local and are not
redistributed.

See [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) for the claim-to-artifact
map and commands.
