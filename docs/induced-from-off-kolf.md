# Do genes go from almost zero in controls to high after a perturbation? (KOLF2.1J)

Measured 28 Dec 2026, jobs 31159838 / 31159844 / 31159883 on DTU GBAR, CPU only.
Scripts: `scripts/induced_genes.py` (stages a and b) and `scripts/induced_report.py`.
Outputs: `/work3/s225191/geneflow2/data/induced_kolf_candidates.npz`, `induced_kolf.npz`,
`induced_kolf_report.json`.

## Short answer

Yes, but the phenomenon is **small and concentrated**. Nine genes in the whole atlas go from
effectively absent in control cells (detected in under 1% of 146,747 NTC cells) to a real level
after some perturbation, reproducibly in both halves of a random cell split. Loosening "off" to
under 5% detection gives 23 genes. No gene reaches the level of an ordinary expressed gene
(mean log1p >= 1.0) from under 1% detection, reproducibly: at that level the count is zero.

Against 11,364 usable perturbations and 37,567 genes, that is a rounding error in any mean-based
metric — and it is also the most biologically interesting response in the atlas.

## Why the existing files could not answer it

Every prebuilt effect file is restricted to a gene panel, and `kolf_expressed.json` is selected
from control cells (detected in >= 5% of them, 10,865 of 37,567 genes). A gene that is off in
controls is excluded from those files **by construction**, which is exactly the gene class the
question is about. So this went back to the full axis: `kolf_deg_stats.npz` (full-axis
batch-matched mean log1p shift per perturbation x gene) to pick the 4,731 genes whose largest
positive shift clears 0.3, then a direct read of those 4,731 gene columns from the atlas. `X` is
`csc`, so a gene is a contiguous slice and the second pass took 6 minutes.

The narrowing cannot hide an induction: a gene that goes from zero to a mean of 0.5 has a shift of
about 0.5, well inside the 0.3 cut.

## Definitions

Units are mean `log1p(count * 1e4 / cell total)`, matching `kolf_degs.py`. For scale, the median
control mean of the panel genes in this candidate set is **0.41**, so 0.5 is a modest but real
level and 1.0 is an ordinarily expressed gene.

- **off in controls**: detected (nonzero count) in under 1% — or under 5% — of the 146,747 NTC cells.
- **induced**: perturbed mean >= the level, while the control mean of the *same batches* those
  cells sit in stays under half the level.
- **supported**: the gene is carried by at least 10 perturbed cells and at least 10% of that
  perturbation's cells, so a call cannot rest on two cells with a near-zero denominator.
- **reproducible**: both halves of a seeded random split of that perturbation's cells clear the
  level on their own.

## Counts

| off in controls | level | genes off, of 4,731 read | induced | reproducible | in the control panel |
| --- | --- | --- | --- | --- | --- |
| < 1% | >= 0.5 | 26 | 10 | **9** | 0 of 9 |
| < 1% | >= 1.0 | 26 | 1 | **0** | — |
| < 5% | >= 0.5 | 80 | 27 | **23** | 0 of 23 |
| < 5% | >= 1.0 | 80 | 3 | **1** | 0 of 1 |
| < 5% | >= 1.5 | 80 | 0 | 0 | — |

Per gene, the induction is driven by **one perturbation** in 19 of the 23 cases (median 1, maximum
3). This is not a widespread programme; it is a few specific knockdowns.

**Noise**: none of the calls were created by thin support. The support rule dropped zero calls at
every threshold, because the inductions that exist are carried by 40-60% of the perturbation's
cells, not by a handful. Of 38 raw calls at the loose threshold, 29 survive the split-half test, so
roughly a quarter are not reproducible — those are the noise, and they are excluded above.

## The strongest examples, and they are textbook

| gene | control detection | perturbation | perturbed mean | halves | cells carrying it |
| --- | --- | --- | --- | --- | --- |
| GREB1L | 2.74% | POU5F1 | 1.16 | 1.08 / 1.25 | 81 of 132 |
| SIX3 | 0.24% | POU5F1 | 1.10 | 0.98 / 1.23 | 81 of 132 |
| HAPLN1 | 1.03% | POU5F1 | 1.03 | 0.97 / 1.11 | 67 of 132 |
| PRTG | 4.01% | POU5F1 | 0.99 | 0.96 / 1.02 | 74 of 132 |
| DLK1 | 0.23% | POU5F1 | 0.97 | 0.90 / 1.06 | 70 of 132 |
| LINC02476 | 1.22% | DNMT1 | 0.96 | 1.05 / 0.88 | 115 of 196 |
| DHRS2 | 1.07% | SETDB1 | 0.90 | 0.75 / 1.04 | 74 of 137 |
| MEG3 | 0.06% | DNMT1 | 0.80 | 0.88 / 0.74 | 106 of 196 |
| MEG8 | 0.10% | DNMT1 | 0.77 | 0.73 / 0.80 | 107 of 196 |
| CTCFL | 4.90% | SETDB1 | 0.72 | 0.64 / 0.79 | 75 of 137 |

Four perturbations account for nearly all of it, and each one is the perturbation a biologist
would name first:

- **POU5F1 (OCT4)** — SIX3, SIX6, DLX5, MEIS2, DLK1, HAPLN1, PRTG, GREB1L, FEZF1, MAFB. Knocking
  down the pluripotency factor lets the iPSC start differentiating, and the genes that come on are
  developmental transcription factors that a pluripotent cell keeps off.
- **DNMT1** — MEG3, MEG8, DPPA5, LINC02476, LINC02484. MEG3 and MEG8 are the imprinted DLK1-DIO3
  locus; losing maintenance methylation de-represses it. DLK1 itself comes up under POU5F1.
- **SETDB1** — CTCFL (BORIS) and DHRS2. CTCFL is a germline gene held down by H3K9me3, which is
  what SETDB1 deposits.
- **TOMM40 -> GDF15** and **VHL -> DIRC3**: a mitochondrial import knockdown switching on the
  integrated stress response marker, and a hypoxia regulator, both plausible.

So the signal is real, reproducible and mechanistically coherent. It is just rare.

## What it means for the readout panel

The panel question has a clean answer and an uncomfortable one.

**The panel drops all of them.** Every one of the 9 (and all 23 at the looser cut) is outside
`kolf_expressed.json`. The control-selected rule excludes exactly the most dramatic responses, as
suspected.

**But it drops almost nothing.** 4,651 of the 4,731 genes with a strong positive response are
already in the panel — 98%. The genes the rule loses are 23, against a panel of 10,865. Adding them
would not move delta Pearson, WMSE or any mean metric by a figure that survives rounding.

Recommendation: **do not add a union term to the primary panel.** It would change no number we
report, and it would cost the one property that makes the panel defensible — that it is a property
of the cell line, measured on control cells, with no perturbation anywhere near the selection.

Instead, carry these genes as a **named secondary readout**, reported separately and honestly as a
24-gene set. Two constraints if that is done:

1. The selection must come from **training-side perturbations only**. An induction term chosen by
   looking at the measured effects of held-out perturbations is a leak, and a bad one: the set is
   so small that a single leaked gene would dominate it.
2. Report it per perturbation, not pooled. The phenomenon lives in POU5F1, DNMT1 and SETDB1; a
   pooled average over 11,364 perturbations buries it.

The more useful framing for the report: this is the clearest case in the atlas of a response that a
**mean over a panel cannot see and a distributional model could**. The induced genes are bimodal —
40-60% of cells carry the gene and the rest do not — which is precisely the regime the spread
metrics were built for.

## Limits

- One line. The other lines cannot be asked the same way: K562, RPE1, HepG2 and Jurkat arrive with
  the gene axis **already reduced upstream by the depositors** to 8,563-9,624 genes, so genes that
  are off in controls were removed before we got the data. H1 (18,080 genes) and the X-Atlas lines
  (38,606) could be measured, and the script would need a second reader for their layouts.
- `kolf_deg_stats.npz` was built 26 Dec, before the batch-label fixes of 28 Dec, so the candidate
  *shortlist* comes from a pooled difference. Everything measured in stage b — control detection,
  control mean, perturbed mean, the halves — is batch-matched and was read fresh. A pooled
  shortlist can only have been generous, so the counts above are not understated.
- Halves are a random split of cells, not of channels, so they test sampling noise rather than
  channel-to-channel reproducibility.
