# Paper texts

The paper conditioning layer embeds one text per source publication. The texts themselves are
data, not code:

- `manifest.yaml` — which papers exist, which cell lines each one produced, and where its text
  lives. Committed.
- `text/` — the paper text, one file per paper and section. **Not committed** (see
  `.gitignore`): papers are copyrighted and full text would bloat every diff.

## Adding a paper

1. Put the text under `text/`, split by section. From a PDF:
   `pdftotext -layout paper.pdf - | sed -n '/Methods/,/References/p' > text/<id>.design.txt`
   is usually enough — the layer wants the experimental design, not clean prose.
2. Add a record to `manifest.yaml` with its `cell_lines` spelled exactly as the loaded data
   spells them.
3. Rebuild the cache:
   `python scripts/embed_papers.py --manifest data/papers/manifest.yaml --backend sentence_transformers`

## What this layer can and cannot say

With one token per paper there are only as many distinct values as there are papers. Under
leave-one-cell-line-out the token of a held-out line is close to an indicator for that line, so
a gain here is not evidence that "the literature helps" — it can be the model learning which
dataset it is looking at. The layer is worth having as protocol-level context across datasets;
the ablation should be read conservatively and reported with that caveat.
