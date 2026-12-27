# Which KOLF2.1J perturbations do anything: the calibrated effect floor

Computed on the DTU cluster on 2026-12-26. This file records how the fine-tuning stage's gene
lists were derived, because the numbers in `configs/train/finetune*.yaml` point at files rather
than carrying the names, and a derived number with no derivation is a number nobody can check.

## The problem

The atlas reports 11,687 perturbations. Most of them do nothing measurable, and fine-tuning on all
of them would spend the run learning to predict noise. The paper says 1,332 perturbations have a
detectable effect, but publishes no per-gene table, and no such table exists anywhere on
`/work3` — so the figure cannot be applied to our own splits. We had to compute our own.

## Why the obvious approach fails

The obvious approach is a differential-expression test per perturbation, counting genes below some
FDR. `scripts/kolf_degs.py` does that, and also does the thing that shows it does not work: it
carves **fake perturbations out of the non-targeting control cells** and tests them exactly like
real ones. A fake perturbation is, by construction, nothing happening.

| probe | median DEGs, real | median DEGs, null |
|---|---|---|
| all 37,567 genes, cell-level | 1,718 | **9,840** |
| 300-gene probe, cell-level | 94 | 122 |
| 300-gene probe, guide-level pseudobulk | — | 106 |

The null scores *higher* than the real perturbations. This is pseudoreplication, not biology: cells
sharing a guide, a droplet channel and a batch are not independent replicates, so the test's
effective n is wrong by orders of magnitude and no multiple-testing correction repairs it.
Collapsing to guide-level pseudobulk — the experiment's actual unit of replication, a median of
three guides per target — does not rescue it either, because three replicates cannot support
37,567 tests.

So: **no p-value from this atlas means anything.** Significance is abandoned, deliberately, and
replaced with an effect size.

## The filter in use

An **effect floor**: a perturbation is usable if at least `min_genes` (10) genes move by at least
`floor` in `|mean log1p shift|`. The floor is not chosen by taste — it is the smallest value at
which the null perturbations fall silent. `scripts/deg_filter.py` prints the whole table:

| floor | null median | null usable | real median | real usable |
|---|---|---|---|---|
| 0.05 | 1,436 | 100 | 1,343 | 11,119 |
| 0.10 | 119 | 100 | 111 | 10,966 |
| 0.15 | 6 | 17 | 7 | 5,217 |
| **0.20** | **0** | **0** | **1** | **1,823** |
| 0.25 | 0 | 0 | 0 | 824 |
| 0.30 | 0 | 0 | 0 | 459 |

At 0.20 all 100 fake perturbations are rejected and **1,823 of 11,687** real ones survive. The
paper's own 1,332 sits between floors 0.21 (1,491) and 0.22 (1,271). Two pipelines with nothing in
common bracketing the same figure is the evidence that ours is sound — it was not tuned to match.

## The split, and the number that bounds the claim

Of the 11,687, **3,067 are perturbations no public training line covers** (`scripts/gene_overlap.py`,
reading `obs` alone). Of those, **303 survive the filter**, against 1,520 of the 8,620 shared ones.

```
                     perturbations    usable    share
novel to KOLF2.1J            3,067       303     9.9%
shared with a line           8,620     1,520    17.6%
```

Novel genes are about half as likely to do anything measurable, which is what you would expect: a
gene several labs chose to screen tends to be a gene that does something.

**Quote 303, not 3,067.** That set is the entire held-out side of the fine-tuning stage, and it is
the only place where a gene-knowledge layer can show something the additive baseline cannot. It is
also small, and any claim resting on it carries the standard error of ~300 perturbations.

## Reproducing

The statistics are cached, so re-thresholding costs seconds rather than another pass over the
189 GB atlas.

```sh
# one pass over the atlas, ~8 min on the hpc queue, writes kolf_deg_stats.npz
python scripts/kolf_degs.py --save-matrices --null-perturbations 100

# the floor table and the two gene lists, seconds
python scripts/deg_filter.py \
    --stats /work3/$USER/geneflow2/data/kolf_deg_stats.npz \
    --overlap /work3/$USER/geneflow2/runs/gene_overlap.json \
    --out /work3/$USER/geneflow2/data/kolf_usable_perturbations.json
```

The second command writes two files, and `configs/train/finetune_real.yaml` points at both:

* `kolf_usable_perturbations.json` — the 1,823, read as `stages.finetune.perturbations`.
* `kolf_novel_perturbations.json` — the 303, read as `stages.finetune.held_out_perturbations`.
