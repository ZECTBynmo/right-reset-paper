# Right Reset

Right Reset (RR) scores a candidate chunk boundary by removing the complete
prefix to its left, reprocessing the same right-hand tokens, and measuring how
well their hidden-state trajectory is preserved. A dynamic program converts
the edge scores into variable-length chunks.

The paper's main application is flattened text: neighboring records are
topically similar, while separators and layout are removed. RR recovers 47.7%
of source records as clean units, compared with 25.9% for the strongest tested
conventional baseline without task-specific model training. The advantage
persists after rendering and OCR. A same-scale prompted Qwen3-4B segmenter
reaches 3.1% under the same candidate and open-count constraints.

- Paper: [paper/right_reset_paper.pdf](paper/right_reset_paper.pdf)
- Reproduction guide: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
- Released results: [results/README.md](results/README.md)
- Data provenance and license scope: [DATA_PROVENANCE.md](DATA_PROVENANCE.md)
- Minimal arXiv source: [arxiv/](arxiv/)

## Install

Python 3.10 or newer is required. The lockfile records the tested environment.

```bash
uv sync --extra dev --extra experiment
```

Reproducing the prompted Qwen baseline on Apple silicon additionally requires:

```bash
uv sync --extra dev --extra experiment --extra apple-llm
```

For the core library only:

```bash
pip install -e .
```

## Use

```bash
right-reset \
  --model Qwen/Qwen2.5-0.5B \
  --input-file input.txt \
  --output chunks.json
```

Important controls include `--layer`, `--reset-window-tokens`,
`--reset-skip-first`, `--reset-position-mode`, `--min-tokens`,
`--max-tokens-per-chunk`, and `--segment-penalty`. Run
`right-reset --help` for the complete interface.

Exact RR evaluates a reset window at every candidate edge. It is intended for
offline analysis and curation rather than latency-sensitive one-pass chunking.

## Test

```bash
uv run pytest
```

The optional real-model smoke test runs when `RIGHT_RESET_TEST_MODEL` is set:

```bash
RIGHT_RESET_TEST_MODEL=Qwen/Qwen2.5-0.5B uv run pytest tests/test_hf_integration.py
```

## Repository contents

- `src/right_reset/`: core RR scoring, hidden-state backend, dynamic
  programming, and CLI.
- `tests/`: core and released-experiment unit tests.
- `experiments/`: frozen scripts and protocols used by the paper.
- `results/`: saved scores, bootstrap outputs, audits, and source manifests for
  reported claims.
- `paper/`: manuscript source and verified PDF.
- `arxiv/`: minimal TeX source bundle, excluding repository-only material.

Exploratory RAG, compaction, generation-reset, cache-handoff, graph,
hierarchical, concept-memory, and training experiments are intentionally not
included.

## Citation and license

Citation metadata is in [CITATION.cff](CITATION.cff). Code is released under
the MIT License. The manuscript remains copyright Mike Vegeto. Third-party
source text is not redistributed; see [DATA_PROVENANCE.md](DATA_PROVENANCE.md).
