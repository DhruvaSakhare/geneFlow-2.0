# Overnight, 27–28 December: the floor was control noise

Written 04:00. Everything below was measured on the cluster; nothing is projected. Where a number
supersedes an earlier one, the earlier one is named.

## The one-paragraph version

With control cells properly estimated, the mean-effect floor on KOLF2.1J is **0.0384 ± 0.0005**, and
the best informed arm scores **0.0384 ± 0.0006** — the same number. The 0.64 floor this project has
been measuring against all week was an artefact of a 50-cell control mean, which injects one shared
component into every perturbation's effect, and a constant predicts a shared component perfectly. The
one place where information layers clearly help is the cell line with almost no training
perturbations.

## 1. The floor is control noise

Identical cells, identical 4,000-gene panel, identical 236 held-out genes. The only thing that
differs between rows is how many control cells each effect is differenced against.

| control cells | floor | linear | bilinear |
| --- | --- | --- | --- |
| 500 | 0.4590 | 0.4889 | 0.4891 |
| 5,000 | 0.1853 | 0.1877 | 0.1988 |
| all 146,747 | 0.0389 | 0.0242 | 0.0394 |

A 50-control build also ran, but with 50 cells spread over 90 channels most perturbations had no
matching channel and only 31 held-out genes survived. It is not the same comparison and is excluded
rather than footnoted.

**Mechanism.** One noisy control mean is subtracted from *every* perturbation, so it becomes a
component that all effects share. A constant predicts a shared component perfectly, which is how a
model that ignores which gene was knocked down reached 0.64.

**Separately,** differencing within channel removes more shared structure than pooling: a pooled build
at the full control pool scores 0.2819 against 0.0389 within channel. Batch structure and control-pool
size are two distinct sources of the same artefact.

### What this supersedes

Every **absolute** `delta_pearson` reported in this project, including the 0.644 floor, the 0.6453
residual result, the layer grid, the five-fold error bars, and the four-line table in section 3. They
were computed consistently, so arm-against-arm comparisons on identical effects survive; the scale
does not.

## 2. At honest scale, no informed arm beats a constant

Five folds over the training perturbations, full control pool, 236 held-out genes, STRING:

| arm | delta_pearson | fold spread |
| --- | --- | --- |
| mean-effect floor | 0.0384 | ± 0.0005 |
| bilinear | 0.0384 | ± 0.0006 |
| linear | 0.0223 | ± 0.0008 |

The margin is zero to four decimals, inside a spread of 0.0005. The +0.0005 seen in the single-fold
run does not survive averaging. The linear arm is reliably *worse* than a constant.

**Ceiling:** split-half on the same file is **0.0149**, from about 52 cells per half. The measurement
still predicts itself worse than a constant predicts it — the same statement as the earlier 0.377
against 0.618, at honest scale. The bottleneck has moved from the controls to the ~218 perturbed
cells.

## 3. Where layers do help: scarce perturbations

Four lines, each fitted alone, predicting its own held-out genes, each with its own ceiling. These
are **50-control numbers**, so their scale is subject to section 1; the comparison between lines is
what matters.

| line | training rows | floor | linear | bilinear | ceiling |
| --- | --- | --- | --- | --- | --- |
| KOLF2.1J | 11,114 | 0.649 | 0.627 | 0.653 | 0.3985 |
| HCT116 | 17,518 | 0.630 | 0.612 | 0.631 | 0.3473 |
| HEK293T | 17,728 | 0.634 | 0.612 | 0.634 | 0.3785 |
| **H1** | **240** | **0.080** | **0.135** | 0.117 | 0.2834 |

Three data-rich lines sit on their floor; the layers add between nothing and 0.004. H1, with 240
training rows, is a different regime: the floor collapses to 0.080 and linear-over-STRING reaches
0.135, a 69% relative gain. Linear beats bilinear there, which fits — with 240 rows an interaction
term has nothing to fit.

**The reading I gave this result is REFUTED.** I proposed that the mean response and the layers are
substitutes, so that layers should win once training is scarce. That is a prediction, and it was run
on KOLF2.1J at the full control pool, five folds a rung, everything else held fixed:

| training rows | floor | linear | bilinear | bilinear − floor |
| --- | --- | --- | --- | --- |
| 150 | 0.0137 ± 0.0009 | 0.0012 | 0.0115 | **−0.0022** |
| 300 | 0.0149 ± 0.0009 | 0.0018 | 0.0106 | **−0.0043** |
| 600 | 0.0212 ± 0.0003 | 0.0041 | 0.0134 | **−0.0078** |
| 1,200 | 0.0270 ± 0.0007 | 0.0070 | 0.0190 | **−0.0080** |
| 2,500 | 0.0314 ± 0.0009 | 0.0110 | 0.0265 | **−0.0049** |
| 11,385 | 0.0384 ± 0.0005 | 0.0223 | 0.0384 | **0.0000** |

The layers do not start winning as rows fall; they fall *further behind* the floor, and the gap closes
only at full data where they tie. Every margin is many times its own fold spread, so this is not noise.
The substitutes story predicted the opposite sign and is dead.

**What this leaves of the H1 result.** It stands as an observation and not as an explanation. H1's gain
is confounded with everything else that differs about H1 — its own dataset, 48 batches, a 10,000-cell
control cap, a different gene set, and 50-control effects. Scarcity alone does not produce it, because
scarcity on KOLF2.1J produces the opposite. Why H1 behaves differently is now open.

STRING beats DepMap in all four lines, by the most where anything moves at all (0.135 against 0.104).

## 4. Retractions and corrections

0. **The substitutes reading of section 3 is retracted**, refuted by the ladder in that section on the
   same cell line with error bars. I posted it as the night's real result about four hours before
   refuting it.

1. **The residual arm is bit-identical to plain bilinear on a single training line.** The wrapper
   subtracts a *per-line* mean, which with one line is the global mean that the inner arm's intercept
   already fits. Verified at 1, 5 and 50 cells per perturbation. Every `residual_bilinear` figure
   from the prebuilt and `kolf_only` runs is plain bilinear relabelled.
2. **The mechanism I gave for the residual arm was wrong.** It is per-line offset removal, not an
   unpenalised mean term. Its +0.0014 therefore holds only in multi-context training, which the donor
   comparison says scores worse overall than KOLF2.1J alone. A synthetic check with seven lines showed
   the wrapper *hurting* by 0.097, so the sign is not guaranteed.
3. **Batch-matched differencing was never applied in the grid** until last night. The labels were
   dropped in three places: `merge_populations` (the origin), `_restrict_to_panel`, and `_split`. Every
   earlier grid number was a pooled difference, despite the loader logging "within batch".
4. **My baseline explanation for the 0.039 was wrong** and is disproved, not merely unconfirmed:
   restoring the control profile changes nothing, by algebra, because the metric is computed on
   effects.

## 5. Open, with the reason

- **No validation split exists.** `run_within_line.py` makes one split, train and held-out. The ridge
  penalty is fixed at 1 from a separate sweep and is not selected per line. No selection leakage, but
  also no tuning for H1's 240 rows, where it might matter most. State as a limitation; do not fix by
  tuning on held-out data.
- **The four-line table has not been rebuilt at full controls.** Only KOLF2.1J has a streaming
  effects file; the other three lines need one each.
- **Why H1 gains where KOLF2.1J does not** is open, and the obvious explanation is now excluded.
- **The other three lines need a different reader.** The X-Atlas files store X densely with a `symbol`
  var key; H1 is CSR across three files; none carries a total-counts column. The streaming builder
  handles CSC with `_index` and a counts column, so the four-line table cannot be restated at the full
  control pool without that work. The 50-control version stays, labelled superseded, because the gap
  between the two IS the control-noise finding.
- **The flow model has not run.** It was last in the order and the night went on the closed-form
  arms and on the control artefact.

## 6. What cost the night, plainly

Jobs failed on: a missing attribute, a missing `PYTHONPATH`, a one-dataset config that made the gene
axis six times *wider* rather than narrower, a wrong control label, guessed npz key names, and reading
a keyed JSON file with `json.loads` instead of the repository's own reader written to prevent exactly
that. The batch bug was "fixed" three times before the cause was found, and each wrong fix produced
byte-identical output that looked like a null result.

The compute was never the constraint: each job runs in about eleven minutes. The checks that would
have caught these — resolve every import against its module, print the gene axis width, read the
file's actual keys, verify the launch path — were applied one at a time after each failure instead of
before the first submission.
