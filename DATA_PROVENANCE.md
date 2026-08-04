# Data provenance and license scope

The flattened-record benchmark is derived from the BEIR distributions of
SciFact, NFCorpus, and FiQA-2018. Exact download URLs and archive hashes are
pinned in `experiments/open_record_benchmark_protocol_v2.json`.

This repository does **not** redistribute source records, queries, rendered
pages, or OCR transcriptions. `results/corpus_manifests/` contains only record
and query identifiers, stream structure, non-text metadata, and SHA-256
content hashes. Saved scores, aggregate metrics, and audit outputs are included
so the paper's reported results can be checked without publishing the source
text.

The upstream terms remain authoritative:

- [SciFact](https://github.com/allenai/scifact/blob/master/LICENSE.md) licenses
  its abstract corpus under ODC-By 1.0 and its claims and annotations under
  CC BY 4.0.
- The BEIR dataset cards list
  [NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus) and
  [FiQA](https://huggingface.co/datasets/BeIR/fiqa) under CC BY-SA 4.0.
- [BEIR](https://github.com/beir-cellar/beir) notes that users must verify each
  dataset's permission and cite the original dataset.

Anyone reconstructing or extending the benchmark is responsible for complying
with those upstream terms and citation requirements.

The conventional sectioning control uses the original Wiki-727K and Wiki-50
archives released by Koshorek et al. The archives and article text are not
redistributed. `results/wiki50_v2/` contains text-free document manifests,
content hashes, boundary metadata, saved scores, aggregate metrics, and audit
outputs. The preparation script pins the original archive hashes and reproduces
the authors' top-level section protocol. Users reconstructing this control are
responsible for the terms of the authors' release and the underlying Wikipedia
content.

The repository's MIT license applies only to software authored for Right
Reset. It does not relicense third-party datasets, model weights, the paper,
or third-party software. The manuscript is copyright Mike Vegeto.
