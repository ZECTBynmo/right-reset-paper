# Wiki-50 exploratory benchmark

This benchmark evaluates Right Reset on the standard Wiki-50 subset introduced
with Wiki-727K by Koshorek et al. (2018). It is included in the paper as a
conventional-sectioning control and provides scope evidence rather than an
RR-superiority result.

## Data

Download the original authors' archive from:

<https://github.com/koomri/text-segmentation>

The linked Dropbox folder contains `wiki_727K.tar.bz2` and
`wiki_test_50.tar.bz2`. The preparation script:

- uses 30 development articles for threshold calibration;
- uses all 50 canonical Wiki-50 test articles for evaluation;
- removes the Wikipedia preface;
- folds nested sections into top-level sections;
- applies the original evaluation loader's special-placeholder filtering;
- emits local corpora plus text-free manifests.

The source text and archives are intentionally not redistributed. Users are
responsible for complying with the source dataset and Wikipedia licensing
terms.

```bash
uv run --extra experiment python -m experiments.build_wiki50_benchmark \
  --wiki727-archive /path/to/wiki_727K.tar.bz2 \
  --wiki50-archive /path/to/wiki_test_50.tar.bz2 \
  --output-dir /path/to/wiki50_v2_data
```

When building inside this repository, use `results/wiki50_v2_data/`; that
source-text directory is ignored by Git and rejected by the public-release
audit.

Expected corpus statistics are:

| Split | Documents | Top-level sections | Sentences |
|---|---:|---:|---:|
| Calibration | 30 | 104 | 1,428 |
| Wiki-50 | 50 | 177 | 2,776 |

## Run

The Qwen scorer deliberately runs offline with `local_files_only=True`. Cache
the protocol's pinned checkpoint before starting:

```bash
uv run --extra experiment python -c \
  'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-4B-Base", revision="906bfd4b4dc7f14ee4320094d8b41684abff8539")'
```

Run scorers in separate processes so only one model is resident at a time:

```bash
uv run --extra experiment python -m experiments.run_wiki50_benchmark lexical \
  --corpus-dir /path/to/wiki50_v2_data \
  --output-dir /path/to/wiki50_v2

uv run --extra experiment python -m experiments.run_wiki50_benchmark bge \
  --corpus-dir /path/to/wiki50_v2_data \
  --output-dir /path/to/wiki50_v2

uv run --extra experiment python -m experiments.run_wiki50_benchmark qwen \
  --corpus-dir /path/to/wiki50_v2_data \
  --output-dir /path/to/wiki50_v2

uv run --extra experiment python -m experiments.run_wiki50_benchmark evaluate \
  --corpus-dir /path/to/wiki50_v2_data \
  --output-dir /path/to/wiki50_v2

uv run --extra experiment python -m experiments.audit_wiki50_benchmark \
  --corpus-dir /path/to/wiki50_v2_data \
  --output-dir /path/to/wiki50_v2 \
  --protocol experiments/wiki50_protocol_v2.json
```

Qwen scoring is resumable, processes shorter documents first, captures only
the requested hidden layer, and includes a macOS memory-pressure watchdog.

## Current result

The audited run gives:

- Right Reset Pk: 0.3379, 95% document-bootstrap interval 0.2754–0.3987;
- BGE boundary Pk: 0.3395;
- no-cut diagnostic Pk: 0.3043;
- published supervised Wiki-727K model Pk: 0.1824.

RR and BGE have nearly identical point estimates under calibrated thresholds,
and their paired interval includes zero. Both undersegment. This is useful
scope evidence, but it does not support an RR-superiority claim on ordinary
Wikipedia sectioning.
