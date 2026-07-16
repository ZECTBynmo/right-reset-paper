# Paper

`main.tex` is the source for *Right Reset: Chunking by Prefix Removal* by Mike
Vegeto.

Build from this directory:

```bash
tectonic --keep-logs --keep-intermediates main.tex
```

The final verified PDF is `right_reset_paper.pdf`. The minimal source archive
for arXiv is in `../arxiv/`.

The paper introduces Right Reset as a prefix-removal boundary score. Flattened
record recovery is the application test; same-model output KL is mechanism
validation.
