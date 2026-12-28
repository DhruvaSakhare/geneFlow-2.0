# Overnight, 27–28 December: the floor was control noise

Written 04:00. Everything below was measured on the cluster; nothing is projected. Where a number
supersedes an earlier one, the earlier one is named.

## The one-paragraph version

Two findings, and the second depends on the first. **One:** the floor rises with how few control cells
it is estimated from, because a small control mean injects one shared component into every effect
that a constant predicts perfectly. The 0.64 figure came from my own 50-control builds; the grid
configs cap controls at 10,000-20,000, where the floor is about 0.19 rather than 0.64 — inflated, but
not by as much. The scale of every arm this week moved with that cap; rebuilt from all the controls, KOLF2.1J's floor is
0.0384 and the best arm ties it. **Two:** once every line is rebuilt that way, what separates them is
**cells per perturbation**. H1, with about a thousand cells behind each effect, is the only line whose
measurement is more reproducible than a constant — ceiling 0.7047 — and it is the only line where a
layer beats the floor, STRING bilinear by +0.061 at roughly seven times its fold spread, with STRING
over DepMap by +0.058. Everywhere else the ceiling sits *below* the floor, so there is nothing to
resolve and every arm ties. The ties were the instrument.

## 1. The floor was control noise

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

## 2. All four lines, rebuilt at the full control pool

Five folds each, each line on its own held-out split, every line rebuilt from all its controls.

| line | cells per effect | ceiling | floor | STRING bilinear | margin |
| --- | --- | --- | --- | --- | --- |
| **H1** | **1,071** | **0.7047** | 0.2023 ± 0.0039 | **0.2632 ± 0.0084** | **+0.061** |
| KOLF2.1J | 218 | 0.0149 | 0.0384 ± 0.0005 | 0.0384 ± 0.0006 | 0.0000 |
| HEK293T | 34 | 0.0352 | 0.1144 ± 0.0002 | 0.1136 ± 0.0002 | −0.0008 |
| HCT116 | 38 | 0.0170 | 0.1079 ± 0.0002 | 0.1069 ± 0.0004 | −0.0010 |

H1 is the only line whose **ceiling exceeds its floor**, and the only line where a layer beats the
floor. On H1, STRING bilinear also beats DepMap bilinear by +0.058 (0.2632 against 0.2052) — the first
layer difference in this project that is large against its own error bars. DepMap ties the floor
there, which fits: co-essentiality measures viability similarity, not transcriptional similarity.

**The reading.** Cells per perturbation decide whether the question is askable. Below roughly a
thousand the measurement predicts itself worse than a constant does, so every arm ties and the tie
says nothing about biology. Above it, gene knowledge helps and STRING carries it.

## 3. The depth ladder: depth confirmed within one line

H1 differs from the other lines in depth, perturbation count, batch count, gene set and dataset at
once, so the H1 comparison cannot attribute anything to depth. This ladder can: KOLF2.1J, the 294
perturbations deep enough to reach every rung, 60 held out and 234 training (near-identical to H1's
60/240), with panel, control pool, folds and penalty fixed.

| cells per effect | ceiling | floor | bilinear | margin over floor |
| --- | --- | --- | --- | --- |
| 41 | 0.0020 | 0.0094 ± 0.0010 | 0.0033 ± 0.0003 | −0.0061 |
| 96 | 0.0053 | 0.0108 ± 0.0012 | 0.0102 ± 0.0009 | −0.0006 |
| 200 | 0.0108 | 0.0175 ± 0.0014 | 0.0174 ± 0.0019 | −0.0001 |
| 400 | 0.0150 | 0.0357 ± 0.0007 | **0.0389 ± 0.0020** | **+0.0032** |

Ceiling and margin both rise monotonically, and the margin changes sign at the deepest rung this line
can reach — about 1.5x bilinear's own spread and 4x the floor's. **Depth drives the layer benefit,
with dataset and everything else held fixed.** Linear stays below the floor at every rung.

**Two claims of mine that this does NOT support.** The margin appears *before* the ceiling crosses the
floor — at 400 cells the margin is positive while the ceiling, 0.0150, is well under the floor,
0.0357 — so those are two separate consequences of depth rather than one. And extrapolating this
ceiling trend to H1's 1,071 cells comes nowhere near H1's 0.7047, so H1 is deep *and* something else:
a cleaner line, 48 batches with controls in every one, or simply larger effects. Depth is necessary
for the margin; it does not account for H1's absolute numbers.

**The defensible sentence** is therefore the narrow one: more cells per perturbation monotonically
improve both reproducibility and the measurable benefit of STRING, demonstrated within a single line.
"Knowledge helps once the measurement can resolve it" has one line's direct support and one line's
suggestive support, and should not go in as a general rule.

The ladder stops at 400 because only four KOLF2.1J perturbations reach 700 cells.

## 4. At honest scale on KOLF2.1J, no informed arm beats a constant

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

## 5. SUPERSEDED: the 50-control four-line table

**This table is kept deliberately.** Every number in it was computed against a fifty-cell control
mean — a cap in my own effect exports, not in the grid configs, which cap at 10,000-20,000 — so
section 1 supersedes all of it. The gap between this table and section 2's is the evidence
for the control-noise finding rather than clutter, which is why it is labelled instead of deleted.

Four lines, each fitted alone, predicting its own held-out genes, each with its own ceiling.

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

## 6. Retractions and corrections

1. **The substitutes reading of the 50-control table is retracted.** It said layers win where training
   perturbations are scarce. The ladder in section 3 refutes it on KOLF2.1J — layers fall further
   behind as rows fall — and sections 2 and 3 put depth in its place. Perturbation count and cell depth
   are confounded in H1 and I read the wrong one twice, having posted each reading as the result.
2. **The residual arm is bit-identical to plain bilinear on a single training line.** The wrapper
   subtracts a *per-line* mean, which with one line is the global mean that the inner arm's intercept
   already fits. Verified at 1, 5 and 50 cells per perturbation. Every `residual_bilinear` figure
   from the prebuilt and `kolf_only` runs is plain bilinear relabelled.
3. **The mechanism I gave for the residual arm was wrong.** It is per-line offset removal, not an
   unpenalised mean term. Its +0.0014 therefore holds only in multi-context training, which the donor
   comparison says scores worse overall than KOLF2.1J alone. A synthetic check with seven lines showed
   the wrapper *hurting* by 0.097, so the sign is not guaranteed.
4. **Batch-matched differencing was never applied in the grid** until last night. The labels were
   dropped in three places: `merge_populations` (the origin), `_restrict_to_panel`, and `_split`. Every
   earlier grid number was a pooled difference, despite the loader logging "within batch".
5. **The crossing prediction is retracted.** I said the layer margin should appear where the
   split-half ceiling rises above the floor. Section 3 shows the margin appearing while the ceiling is
   still well below it, so the two are separate consequences of depth.
6. **My baseline explanation for the 0.039 was wrong** and is disproved, not merely unconfirmed:
   restoring the control profile changes nothing, by algebra, because the metric is computed on
   effects.

## 7. One decision for you: how to make the flow comparison like-for-like

The flow model has never run on any of this, and it cannot be run against these numbers without new
code. Two blockers. The prebuilt-effects path excludes it by construction — `BASELINE_KINDS` is
`MODEL_KINDS` minus `geneflow` — and more fundamentally the flow objective needs cell populations,
while the prebuilt files hold one mean vector per perturbation, so matching a point to a point is
degenerate. Its own scorer, `score_checkpoint.py`, does compute `delta_pearson` over a named
`--target-genes` list, so metric and gene set could match, but it needs a checkpoint trained on this
regime and takes its control pool from the config's `max_control_cells`, 10,000 for KOLF2.1J.

So the two sides currently cannot be placed beside each other, and there are two ways to fix that.

**Option A — teach the scorer the full control pool.** More correct: the flow model is then measured
against the same 0.0384 floor as everything else, and the depth at which it is scored is explicit.
Costs new code in the evaluation path and a retrain.

**Option B — re-run the closed-form arms at 10,000 controls.** Cheaper: no new code, and the arms are
already built for prebuilt effects, so it is one sweep. But it meets the flow model at a control pool
the sweep shows to be inflated, with the floor near 0.19 instead of 0.0384, so the comparison is
like-for-like at a scale we know is wrong.

I am not picking between these. A is the better measurement, B is the faster answer, and which is
worth it depends on whether the flow number is wanted for the write-up or for a decision about the
model.

Whichever is chosen, two conditions carry over from the findings above. Score through the same scorer
and the same held-out genes as the closed-form arms, and report the median cells behind each effect
beside the score — at a depth where the ceiling sits under the floor, a tie means nothing.

## 8. Open, with the reason

- **No validation split exists.** `run_within_line.py` makes one split, train and held-out. The ridge
  penalty is fixed at 1 from a separate sweep and is not selected per line. No selection leakage, but
  also no tuning for H1's 240 rows, where it might matter most. State as a limitation; do not fix by
  tuning on held-out data.
- **The four-line table has not been rebuilt at full controls.** Only KOLF2.1J has a streaming
  effects file; the other three lines need one each.
- **Why H1's ceiling is 0.7047 when KOLF2.1J's trend predicts nothing like it.** Depth is confirmed but
  insufficient; the remaining candidates are line quality, batch structure and effect size.
- **The ladder cannot be extended past 400 cells on this data.** A deeper line or pooled replicates
  would be needed to test where, or whether, the ceiling crosses the floor.
- **Reader support covers three of the four lines' layouts** — CSC, dense and CSR, all now built; the
  gap is not readers but that nothing beyond KOLF2.1J has a depth ladder.
- **H1's result rests on 60 held-out genes and 240 for training**, the smallest split in the study. The
  margin is seven times its fold spread, but the spread itself is twenty times KOLF2.1J's.
- **Normalisation is not identical across lines.** The X-Atlas export is already reduced to 4,000
  genes, so its library sizes are sums over those genes, while KOLF2.1J's and H1's come from their full
  var axes. This bears on comparing absolute scores between lines, not on the within-line margins.
- **The flow model has not run.** It was last in the order and the night went on the closed-form
  arms and on the control artefact.

## 9. What cost the night, plainly

Jobs failed on: a missing attribute, a missing `PYTHONPATH`, a one-dataset config that made the gene
axis six times *wider* rather than narrower, a wrong control label, guessed npz key names, and reading
a keyed JSON file with `json.loads` instead of the repository's own reader written to prevent exactly
that. The batch bug was "fixed" three times before the cause was found, and each wrong fix produced
byte-identical output that looked like a null result.

The compute was never the constraint: each job runs in about eleven minutes. The checks that would
have caught these — resolve every import against its module, print the gene axis width, read the
file's actual keys, verify the launch path — were applied one at a time after each failure instead of
before the first submission.
