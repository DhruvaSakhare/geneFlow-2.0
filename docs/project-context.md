# geneFlow — full project context

Written 31 December 2026. Everything this project has built, measured, retracted and decided,
assembled from project memory, the repository, the five pull requests and the written reports.
It is meant to be handed to a fresh collaborator (human or Claude) as the whole context.

---

## 0. How to read this document

Three rules, because this project has produced a lot of numbers and a meaningful fraction of
them turned out to be wrong in ways that were not visible from the number itself.

1. **Nothing here is a result unless it says which arm, which line, which gene set, how many
   cells, and its fold spread.** Absolute scores from this project do not compare across cell
   lines (different gene axes, different library-size denominators, different panels, disjoint
   perturbation sets). Only rankings compare across lines.
2. **Retracted and superseded figures are kept, marked, and placed next to what replaced
   them.** They are kept because several of them were reported to Dhruva and to the explainer
   pages, and because the retraction is itself part of the methods story.
3. **Measured vs inferred is marked.** "Measured" means a job produced it on real data.
   "Inferred" means it follows from something measured but was never run.

A note on dates: the project ran 17–31 December 2026, with the overwhelming majority of the
measurement happening 26–29 December. Where two notes disagree, **the later one wins** and this
document says so explicitly.

---

## 1. What geneFlow is, and its place beside the MSc thesis

**geneFlow is the MSc special course with MONA**, at DTU (Bioinformatics Engineering). It is
*not* Dhruva's thesis. He calls it a **precursor project** to the thesis (27 Dec 22:27), so
method choices here are meant to hold up under the thesis's constraints rather than be thrown
away.

The original design, from his December 2026 poster:

- Encode control cells with a single-cell foundation model (UCE, Arc's SE-600M) into a shared
  latent space.
- Latent **conditional flow matching** learns a velocity field `v(z, t, c)` transporting the
  control population onto the perturbed population.
- **Conditioning**: cell-line context (cell embeddings + TF activity via decoupleR over
  CollecTRI) and target-gene knowledge layers (STRING interactome, GO, DepMap co-dependency,
  ESM-C sequence).
- Decoder maps the latent back to expression.
- Training data: seven cell lines with public CRISPRi Perturb-seq, 255–2,161 perturbations
  each, ~7,800 total. Stated key limitation: only seven cellular contexts.
- Poster finding: cross-cell-line transfer carries perturbation-specific signal rather than a
  shared stress response, and improves with each added donor line.

**The poster's donor-scaling claim did not survive our own measurement** — see §7.6. That is
one of the more uncomfortable results and it is ours, on his data.

### The MSc thesis (for scope decisions only)

- CBMR, University of Copenhagen, **Simon Rasmussen's group** (Virtual Metabolism Initiative).
  Starts March/April 2027, 35 ECTS. Daily supervisor Dewei Kong; DTU supervisor and examiner
  Jes Frellsen; wet-lab side Svenja Hansson.
- Goal: predict CRISPRi knockdown transcriptional effects in **three obesity-relevant
  iPSC-derived cell types** (hypothalamic arcuate neurons, skeletal muscle myoblasts,
  adipocytes) by transfer from cancer-line Perturb-seq, then rank untested genes for wet-lab
  validation.
- Framing he wants: **computational co-design of the screen** — measure what each experimental
  design choice (MOI, cells per perturbation, batches, shared gene set, what gets logged) costs
  the model, and feed that into round-2 design.
- Constraints he has already established: Zo-1 (Brilli & Georgila, Dec 2026) shows a closed-form
  ridge beating State on cross-context transfer, reproduced independently by Dewei, so **the
  condition mean is close to saturated**; flow matching adds little on endpoint benchmarks;
  **he is not building a flow-matching thesis**.
- **STRING's text-mining and co-expression channels leak** from the Perturb-seq atlases used as
  benchmarks. Restrict to experimental + database, ≥ 0.7. We measured this leak ourselves and it
  is real — §7.4.

Our own measurements independently reproduce the Zo-1 picture: a 640-parameter closed-form
bilinear arm beat the 1024-wide, 6-deep flow network on every column we measured. **The report
has to explain that, not work around it.**

### Not the Virtual Cell Challenge

**Decided by Dhruva, 27 Dec: he is not submitting to the VCC.** The evaluation is ours, for his
report. So count-space predictions, the NB-decoder-for-scoring and the `vcc2026` preset are not
blockers. What survives from the challenge work is scientific: cell-level metrics in our own
scorer, the ~0.55 cross-screen reproducibility ceiling as a measured limit, and conservative DE
calling. cell-eval2 is a nice-to-have for external credibility.

---

## 2. Where the work happens

| | |
|---|---|
| Repo | `github.com/DhruvaSakhare/geneFlow-2.0` (private). Python package is `geneflow`. |
| Local tree | `/Users/dhruva/dtu/geneFlow-2` on his Mac, reached by Remote Control / folder access |
| Cluster | DTU GBAR, **LSF**. Code at `/work3/s225191/geneflow2/code`, data at `/work3/s225191/vcc/data` |
| Sync | `scripts/hpc/sync.sh` rsyncs the Mac working tree (uncommitted included) with `--delete` |
| SSH | Lives on his Mac; **only he can reopen it** (`sh scripts/hpc/connect.sh`). It drops when he changes network, not from sleep. Cluster jobs are unaffected. |

### Cluster rules he set

- Don't load the cluster absurdly: few jobs at a time, modest requests, nothing heavy on login
  nodes, no large copies into /work3. (Relaxed 27 Dec: several concurrent jobs are fine.)
- **Only flow matching needs a GPU.** Baselines, the layer grid, graph measurements and the
  X-Atlas conversion all run on CPU (`milan`, 8 cores, 16–48 GB). Every closed-form job script
  now *refuses to start* if `$LSB_QUEUE` matches gpu/a100/v100.
- Queue contention measured 27 Dec: `gpuv100` 3.3:1 pending:running, `gpua100` 11:1,
  `gpua100i`/`a100sh` (interactive) empty, `gpuh100` 2.2:1 but **he has no access** (worth
  asking MONA or his supervisor to be added). `gpuv100` is the documented default for short GPU
  jobs: 37 s/epoch against the A100's 33 s, and a GPU inside a minute.
- `a100sh` **rejects `-W`** ("walltime not supported!"), unlike every other queue here.
- **Always run `sh scripts/hpc/submit.sh preflight` before any scored run.** It is a tiny
  real-data end-to-end run asserting the three things that actually went wrong: units agree
  across stages, the scored split is the named held-out set, and the live conditioning tokens
  match the config with the new stage's context covered. It prints no metric on purpose.

### Repository state — read this before touching the code

**`main` is at the PR-1 merge (c68caf1) and is 78 commits behind the work.** Almost everything
described in this document lives on four open, unmerged branches that have diverged from each
other:

| PR | Branch | Ahead of main | Subject |
|---|---|---|---|
| [#1](https://github.com/DhruvaSakhare/geneFlow-2.0/pull/1) | `claude/project-thread-m2yiku` | merged 27 Dec | Two-stage flow matching, the baseline arms, three bugs that produced plausible numbers |
| [#2](https://github.com/DhruvaSakhare/geneFlow-2.0/pull/2) | `claude/project-thread-m2yiku` | 78 | The control pool was the floor, and cell depth decides whether a layer shows |
| [#3](https://github.com/DhruvaSakhare/geneFlow-2.0/pull/3) | `claude/project-thread-q8tkyn` | 76 | Calibrated metrics, and metrics on the spread |
| [#4](https://github.com/DhruvaSakhare/geneFlow-2.0/pull/4) | `claude/project-thread-l0vjtj` | 70 | A graph over STRING loses to a lookup over it, and the combined score is leaking |
| [#5](https://github.com/DhruvaSakhare/geneFlow-2.0/pull/5) | `claude/project-thread-g5u6zz` | 1 | Genes induced from off in KOLF2.1J controls |

PRs 2, 3 and 4 share a large common ancestor set (each is ~70–78 commits with 86–93 files
changed) and all three carry overlapping copies of the same fixes. **Merging them will need
care and probably a decision about ordering.** Note also that PR 1 and PR 2 are on the *same
branch name*: after PR 1 merged, new commits kept landing on that branch, which is why PR 2
exists and why its original title no longer describes its contents.

---

## 3. The design as it actually stands

The scaffold is real code with a large test suite (**~730–741 tests passing** on the active
branches; see §9 for why the count was misreported three times). But a lot of the poster's
design is written-and-never-selected or a stub. Honest inventory:

### 3.1 Latent space — `model.latent_space.kind`

| kind | state |
|---|---|
| `pca` | **The only one ever run.** `X_pca.npz`, 128 dims, `whiten: true`, `fit_on: train_lines_only` |
| `vae` | Fully implemented (scVI-style, NB decoder, `CellVAE`/`VAEEncoder`). **Never selected by any config.** |
| `uce` | `UCEEncoder` **raises NotImplementedError** |
| `se600m` | `StateEmbeddingEncoder` **raises NotImplementedError** |

So the foundation cell embedding — the thing the poster leads with — is a **stub, not a config
switch awaiting weights**. The VAE's NB decoder (`ExpressionDecoder`, with a correct negative
binomial likelihood) is also the only route to count-space predictions, and it is instantiated
only inside `VAEEncoder`, never selected. The live `PCAEncoder.decode` is an unconstrained
log1p-space inverse, which is what produces the fractional and negative values cell-eval2's
counts path refuses.

### 3.2 Conditioning — cross-attention, one token per layer

Cell state is the query; each information layer contributes one token. **Ablation masks a
token rather than reshaping the model.** Velocity field as configured: width 1024, depth 6, 8
heads, token_dim 256, time_dim 128, `conditioning: cross_attention`, `condition_on_source:
true`. Flow: `sigma: 0.0`, independent coupling, uniform time sampler, 50-step midpoint sampler.

Token inventory in `configs/model/geneflow_two_stage.yaml`:

| token | enabled | what it is |
|---|---|---|
| `cell_embedding` | **yes** | Per-dimension mean ⧺ per-dimension SD of the line's control-cell latents (128 PCA dims each = 256). Nothing learned. Spread half included because the flow's target is a population. Unknown line → zero row, coverage flag off, token masked. |
| `space` | **yes** | STRING frozen embedding, `string64.npz`, 64-dim, 18,533 genes |
| `tf_activity` | no | needs decoupleR over CollecTRI; nearly constant with one fine-tune context |
| `gnn` | no | the ablation arm against `space` |
| `go` | no → **built 27 Dec** | |
| `depmap` | no → **built 27 Dec** from Arc's `pie` extraction already on /work3 | |
| `esmc` | no → **found 27 Dec** on the cluster (`esmc600m_genes.npz`) | |
| `paper` | no | see §3.4 |
| `literature` | no | per-gene literature embeddings, never built |

**So only two conditioning tokens have ever been live in a trained run.** Dhruva's own
observation (27 Dec), and it is right: with two tokens, cross-attention over them is close to a
learned blend, so **the multi-layer cross-attention design has never actually been tested.**
That is the argument for building the layers before concluding anything about the architecture.

The four knowledge layers *do* now exist as files and have been scored through the closed-form
arms (§7.3) — but never inside a trained flow model.

Checkpoints carry the conditioning assembler's fitted state, and an older checkpoint is
*refused by name* rather than scored wrongly (added 26 Dec after finding `evaluate_context` was
a stub and a checkpoint could not be scored at all).

### 3.3 The graph arms (Dhruva's design, 27 Dec)

His specification, which is better than the frozen-embedding version:

- **One graph per cell line, pruned by expression** — keep a node if the gene is detected in
  enough of that line's *control* cells (5–10%), built once and cached.
- **The perturbation is a node mask on that base graph**, not a new graph: the knocked-down
  gene's node is *downweighted* (CRISPRi knocks down 70–90%, it does not delete), with full
  deletion as a comparison arm.
- **Readout is a pooled summary of the target's neighbourhood** after propagation, since with
  the target suppressed its own embedding is not the right thing to read.
- He first proposed pruning *per cell*; that was pushed back on (a single cell's zero at ~5,000
  UMIs is mostly dropout, and per-cell graphs are a different order of compute) and he agreed to
  average control cells per dataset. **Do not revisit strict per-cell pruning.** Soft per-cell
  gating is the follow-up if per-line pruning helps — it does not (§7.5).

Two arms were built and run:

- **`graph_neighbour`** — *zero trained parameters*. `effect(g) = bias + Σ w_gn (effect_n −
  bias) / (Σ w_gn + τ)` over training neighbours only, τ by inner CV. `hops=2` is the cheap
  stand-in for message passing.
- **`graph_net`** — `GeneGraphEncoder` feeding the same rank-10 bilinear head the frozen arm
  uses, zero-initialised so it starts at the mean-effect floor.

Settled: **no custom STRING edge set.** Graph work stops at neighbour tokens and a GNN over
STRING as shipped (with channel filtering). CollecTRI stays out.

### 3.4 The paper / literature layer — reframed

Built 23 Dec as one text embedding per source paper (methods section only, chosen deliberately:
methods is protocol, findings edge toward leakage), fetched from PubMed Central JATS with a
bioRxiv HTML fallback. Backends: hashing / sentence_transformers / voyage, disk cache keyed by
sha256 of backend signature + exact text so two encoders can never mix.

**It has no content and never has.** The job reports "embedded 0 papers"; the manifest declares
one paper with an empty title and DOI pointing at a text directory that does not exist. An
earlier note claiming methods text was fetched for four of five papers was **wrong**.
Structurally, with one paper the token is a constant.

**Decided**: the layer becomes a **structured description of each experiment** that we write —
CRISPRi system, library, MOI, selection, harvest day, platform, control definition, cell line,
differentiation state — not embedded prose, and it is reported as "experiment metadata", not
"paper embeddings". A gain then means experimental conditions predict response, which is
checkable. (`scripts/build_experiment_metadata.py` exists on PR 2's branch.)

### 3.5 Things decided and closed about the architecture

- **PyTorch only, no JAX.** CellFlow2 is not the base. Settled 23 Dec; do not revisit. It is
  JAX/Flax, PolyForm Noncommercial (derivative works inherit, which may conflict with MONA), a
  lab working fork of `theislab/scaleflow` rather than the maintained library, and has no CRISPRi
  example anywhere. Borrow instead: OT-CFM coupling, classifier-free guidance, adaLN-zero as an
  ablation arm, the data-layer design (split_covariates, weighted multi-dataset sampling,
  zarr/dask), centered PCA with projection onto reference components. Full review in
  `/channel_private/topics/cellflow2-review.md`.
- **No batch corrector, ever.** In our data the group *is* the cell line, so a corrector would
  delete the signal the thesis is about. Within-line batches are handled by **matching controls
  to the perturbed cells' own batch** — which changes control *selection*, not expression values,
  so it cannot remove perturbation signal.
- **Gene space stays intersection**, not union-with-masking. Measured: the intersection does not
  collapse as datasets accumulate (6,100 genes across all five, the last three datasets costing
  540 between them), and against a 4,000-gene panel the axis is not the binding constraint.
- **Training regime**: pretrain on the public lines, then fine-tune on KOLF2.1J on a subset of
  its perturbations and predict the held-out rest. Sequential transfer, not joint training —
  which also settles the mixed-units question (z-scored KOLF beside log1p public lines) without
  needing `allow_mixed_units`.
- **Flow matching goes last.** Dhruva, 28 Dec 14:11: "We go to flow the last now only linear and
  bilinear." Until the measurement side is sound, only the closed-form arms get cluster time.

### 3.6 The flow arm as he specified it (28 Dec, not yet built)

"We do a simple latent flow matching, our own VAE and all, and use adaLN with STRING once, and
then all the other layers to see the difference, and why can flow be better than average?"

- **Our own VAE** as the latent space (already written, never selected), not PCA and not a
  foundation embedding.
- Conditioning by **AdaLN** — scale and shift on the latent — STRING first and alone, then each
  other layer in turn.
- **Open design point raised with him, unanswered**: AdaLN is a much *narrower* channel than the
  per-layer cross-attention token the scaffold already implements. AdaLN makes the ablation clean
  and the model small, which suits 240 training perturbations; cross-attention can express a
  per-dimension, per-layer interaction AdaLN cannot. Suggested comparing both on STRING alone
  before committing.
- **The arm exists to answer "why can flow be better than average?" — and on every metric this
  project computed before 28 Dec, it structurally cannot be.** Every metric is on the
  per-perturbation *mean*, which is exactly what a constant predicts well. Hence the spread
  metrics (§6.3), which are not preparation but the experiment.

Two blockers that are code, not flags: the prebuilt-effects path structurally excludes the flow
arm (`BASELINE_KINDS` is `MODEL_KINDS` minus `geneflow`), and the flow objective needs cell
*populations* where the prebuilt files hold one mean vector per perturbation, so point-to-point
matching is degenerate.

---

## 4. The closed-form arms — what they are

These are not scaffolding; they are the arms every result in §7 rests on, and the best of them
beats the flow network.

| arm | form | note |
|---|---|---|
| `control_mean` | predict the control population | exactly 0 on effect metrics; a high floor on population metrics |
| **`mean_effect` (the floor)** | predict the same mean *training* effect for every gene | Dhruva's suggestion. The control that makes every DE-precision claim falsifiable. Scores **exactly 0.5000 discrimination by construction**, verified in a real run, not only in a unit test. No held-out effect enters its average (test fails if that changes). |
| `additive` | look up the gene's pooled donor-line effect | the baseline geneFlow must beat under leave-one-line-out: the gene was knocked down in donor lines, so carrying its average needs no model of context |
| `linear` | ridge from a gene-knowledge embedding onto the effect | ~15 lines of numpy; also covers genes never perturbed |
| **`bilinear`** | `Y = G W Pᵀ + b`, G a PCA basis of training pseudobulk (K≈10), P the knowledge embedding, W solved in closed form by ridge | **640 parameters, ~10 s on CPU. This is SLIM's form.** |
| `nearest_neighbour` | `NearestPerturbationBaseline` + `GeneSimilarity.from_effects/from_vectors/from_graph` | `exclude_self` defaults True, else it collapses into additive |
| `residual_*` | predict the per-line mean effect, fit the layer on the remainder | **Bit-identical to the inner arm on single-line runs** — see §8 |
| `graph_neighbour`, `graph_net` | §3.3 | |

### SLIM

`github.com/RasmussenLab/SLIM` (Rasmussen lab at DTU, MIT licence) **is the bilinear arm** —
they are one experiment, not two. Published delta Pearson includes RPE1 0.613, K562 0.499,
Jurkat 0.307, HepG2 0.359. Not like-for-like with ours (different gene sets and splits, nothing
reproduced; numbers read from README/abstract, full paper unread). Softening: **SLIM reports no
discrimination or rank metric anywhere**, and it is silent on VCC and KOLF2.1J, so nobody has
published on our actual target. It also ships DepMap embeddings with a working loader under a
permissive licence.

### The Rasmussen lab's VCC2026 write-up (`rasmussenlab.github.io/vcc2026`)

The single most useful external source. Their C-team placed **5th of 805 with no neural
network**, overall score 0.3193. (They did *not* enter SLIM.) Their pipeline, worth borrowing:

1. average CRISPRi screens from other lines (= our `additive`);
2. **gradient-boosted trees to denoise it**, trained on last year's challenge data, shrinking
   insignificant values toward zero, with features like significance, screen agreement and
   expression in the new line — and **gene names excluded so the rules transfer**. It learns how
   much to *trust* a measurement, not what it should be;
3. budget-aware magnitude, estimating each line's MSE budget from its control cells and aiming
   at 99% of it;
4. **a cell builder from real control cells** that matches the predicted mean exactly and
   shuffles counts between cells without changing totals — this is what geneFlow has to beat;
5. sign and call-count tuning.

Steps 2 and 5 are cheap and borrowable. Their reported cross-line agreement between *real*
screens is about **0.55** — our additive baseline reached 0.5542 delta Pearson on the 303, so
the correlation column was effectively at the reproducibility limit.

---

## 5. The datasets — what each one actually is

All on `/work3/s225191/vcc/data`, read-only from our side. **The corresponding-author email for
KOLF2.1J is not needed** — the 189 GB h5ad was already there.

| line | dataset | cells | targets | cells/pert (p50) | batches | UMI/cell (p50) | gene axis | layout |
|---|---|---|---|---|---|---|---|---|
| KOLF2.1J | iPSC Perturbation Cell Atlas | 2,659,209 | 11,688 | ~218 | 3 (`batch`) / 90 (`channel`) | 5,119 | 37,567 | h5ad, CSC, 189 GB |
| H1 | VCC 2025 | 221k+99k+171k | 300 | ~1,071 (max 4,760) | 48 | **54,573** | 18,080 | h5ad ×3, CSR |
| K562 essential | Replogle 2022 | 310,385 | 2,058 | 121 (47/269) | 48 | 13,396 | 8,563 | h5ad, dense |
| K562 genome-wide | Replogle 2022 | 1,993,694 | 9,867 | 178 (70/330) | 267 | 11,499 | 8,563 | h5ad, dense |
| RPE1 | Replogle 2022 | 247,914 | 2,394 | 72 (23/178) | 56 | 12,126 | 8,749 | h5ad, dense |
| HepG2 | GSE264667 / Nadig 2025 | 145,473 | 2,394 | 45 (20/102) | 56 (`gem_group`) | 15,641 | 9,624 | h5ad, dense |
| Jurkat | GSE264667 / Nadig 2025 | 262,956 | 2,394 | 83 (28/181) | 55 (`gem_group`) | 10,160 | 9,624 | h5ad, dense |
| HCT116 | X-Atlas/Orion | 3,409,169 | ~17,699 | 150 (p90 342) | 109 | — | 38,606 | parquet ×109 |
| HEK293T | X-Atlas/Orion | 4,534,299 | ~17,699 | 200 (p90 453) | 223 | — | 38,606 | parquet ×223 |

Control labels differ per source and **getting one wrong does not crash anything**: KOLF2.1J is
`NTC` (146,747 cells), the Replogle/GSE264667 files are `non-targeting`, HEK293T is
`Non-Targeting` (confirmed by reading the file). Perturbation columns: `gene` on the public
files, `target_gene` in ours; var key `gene_name` on the public pair.

### Structural facts that belong in a methods section

- **KOLF2.1J's `batch` column carries no replication.** With the 3-value `batch` column every
  perturbation's cells sit in **exactly one batch** (median 1, min 1, max 1), so within-batch
  differencing there averages nothing — it only changes which controls are compared against.
  With `channel` (90 values) each perturbation spans ~29 channels. **`channel` is the only
  column on that line carrying replication.**
- **Four of five datasets had an undeclared batch column** (Replogle `batch`, GSE264667
  `gem_group`, VCC2025 `batch`). Contexts have 48–56 batches each and every context has controls
  in every batch.
- **The Replogle/GSE264667 gene axes were already reduced upstream by the depositors** to
  8,563–9,624 genes. So on those lines there is **no full-axis control available** — say that
  rather than implying the panel is our choice. On RPE1 the expressed panel is 8,744 of 8,749, so
  the panel is close to a no-op there, against KOLF's 10,865 of 37,567.
- **The three H1 files share the same 38,176 control cells.** Naively concatenating triple-counts
  them. Effects are fine (each control appears 3× with an identical batch label, zero
  discrepancies), but the **split-half ceiling was inflated** — see §9.
- **X-Atlas parquet files store cells as token-id + expression lists**, needing an expansion
  step, and each file is a single row group, so reading one at full gene width means a 3.5 GB
  dense block. Each file *is* one batch, which is why `BatchwiseEffects` works there and
  **cannot** be reached for on the interleaved h5ad lines.
- Each X-Atlas target's cells spread over a median of **80 of HCT116's 109 batches**, giving
  1,369,744 (target, batch) groups — 44 GB of per-group sums at a 4,000-gene panel, 423 GB at
  full axis. K562 genome-wide is worse: **1,241,236 groups, 246 GB at float64**, which is why
  `--sums-dtype float32` exists (effects agree to five decimals; float64 stays the default).

### The gene-overlap arithmetic, which drove the benchmark design

- KOLF2.1J perturbs 11,687 genes; the seven training lines cover 9,890; 8,620 shared. **3,067
  genes are perturbed in KOLF2.1J and in none of the declared training lines.** 3,018 have ≥50
  cells, median depth 218 — same as shared genes.
- After the DEG filter, **only 303 survive. Quote 303, not 3,067.** Novel genes are less likely
  to do anything measurable than shared ones (9.9% usable vs 17.6%), which makes sense: a gene
  several labs chose to screen tends to be a gene that does something.
- The five stage-one contexts hold only **2,598 distinct perturbed genes between them** (HepG2
  2,394 / Jurkat 2,394 / RPE1 2,394 / K562-essential 2,058 / H1 301; union 2,598), because they
  are all essential-gene screens hitting the same core set. 9,541 context×perturbation
  combinations, 2,598 genes. KOLF2.1J has 11,688 with 9,329 appearing nowhere in stage one.
- **A correction to that scarcity story, and it was an error passed to Dhruva**: seven contexts
  do *not* multiply training genes ~7×. The fit already includes KOLF2.1J's own 11,128 training
  genes, and X-Atlas had been converted with `--targets kolf_usable_perturbations.json`, so it
  contributed ~1,490 genes per line, not 17,699. Five → seven contexts took distinct training
  genes from ~11,100 to 11,653, about **5%**.

### The DEG filter — settled, and it is a real result

The usual significance test is **unusable**. A null control (fake perturbations carved out of
non-targeting cells, which by construction did nothing) scored a **median of 9,840 DEGs across
37,567 genes, against 1,718 for real perturbations**. That is pure pseudoreplication — cells
share guide, droplet channel and batch, so testing them as independent replicates is almost
entirely false positives. Guide-level pseudobulk still gave fakes 106.

Replaced with an **effect floor calibrated so no fake perturbation clears ten genes**. At floor
0.20 (log1p mean shift) the nulls fall silent and 1,823 of 11,687 KOLF2.1J perturbations are
usable. The paper's own figure of 1,332 lands between floors 0.21 and 0.22 — one threshold step
away, so two independent pipelines bracket the same number. Reproducible with
`scripts/deg_filter.py`.

### The benchmark definition changed

**Decided by Dhruva, 27 Dec**: X-Atlas goes *into* stage one. It perturbs **272 of the 303**, so
the held-out 303 are now a **cross-line transfer test**, not knowledge-only generalisation. The
303 had been defined in `scripts/gene_overlap.py` as novel relative to the five *declared*
contexts, and X-Atlas was never in that subtraction. Report it as transfer; keep the old
knowledge-only definition reproducible so both can be quoted.

### The gene panel — primary definition changed twice

1. **Highly-variable (original).** Leaky in a specific way: `_population_matrix` stacked control
   *and perturbed* cells together, so the variance choosing the 4,000 genes partly selected genes
   that *respond*. Not a leak of the held-out 303, but a leak of the *kind* of gene that
   responds. (This was denied to Dhruva before being measured. He was right.)
2. **Expressed-from-controls per line (primary since 28 Dec, his own idea).** Keep a gene
   detected in ≥5% of that line's *control* cells. Controls cannot contain a perturbation
   response, which closes the leak as a side effect. Measured panels: KOLF2.1J 10,865, H1 12,760,
   HCT116 12,230, HEK293T 14,001, K562 essential 8,561, RPE1 8,744.
3. Highly-variable becomes the comparison; **full axis the control.**

**Measured: the panel matters ~5× more than the information layer.** Same arms, same 236 genes,
only the panel changing: highly-variable floor 0.686 / linear 0.667 / bilinear 0.690; expressed
panel 0.707 / 0.688 / 0.711 — **+0.021 for every arm, where the entire eight-row layer grid
spans 0.004 on bilinear.** Qualifications: the two panels share 88% of genes, and the gap
*between* arms is unchanged, so the panel lifts the whole field rather than changing the ranking.
(These absolute values are from the pooled-difference era — see §8.)

---

## 6. Evaluation

### 6.1 Metric conventions

- **Every metric is higher-is-better** (changed by Dhruva 27 Dec 16:00). Discrimination is
  reported as `1 − normalised rank`, chance still 0.5; the distance metric as a similarity.
  Old-format files are *refused*, not reinterpreted. Translating pre-change figures: linear
  0.4741 → 0.5259, bilinear 0.4767 → 0.5233, NN 0.4641 → 0.5359, additive 0.4988 → 0.5012,
  geneFlow 0.5005 → 0.4995, the old 0.405 STRING floor → 0.595.
- **Effects are batch-matched**: `y_b = mean(perturbed in b) − mean(controls in b)`, averaged
  over batches. Pooled fallback returns None and is counted, never silent.
  `effect_reliability` = spread of per-batch effects over mean magnitude (a knockdown doing the
  same thing in every batch scores ~0; opposite things in two batches scores >1 while its mean
  still looks healthy).
- **Refit the floor per scored line, always.** A global floor across seven lines predicts
  KOLF2.1J worse and *manufactures a margin*: with a global floor, bilinear 0.614 vs floor 0.494
  looked like a 0.12 win; with the correct per-line floor the arms do not move (linear 0.578,
  bilinear 0.614) and the floor is 0.644, so both informed arms are *below* it.
- **Matched coverage, always, with the covered-gene count on every row.** On its own coverage
  DepMap looked clearly better than STRING at which genes move (0.2393 vs 0.1989); on the 268
  genes both cover, STRING wins (0.2004 vs 0.1960). The advantage was *fallback rows*, not
  quality. And note this runs *opposite* to the "uncovered genes are harder" confound, which also
  exists — see below.
- **Report every layer at matched width.** ESM-C's native 1,152 dims scores far *worse* than
  reduced to 64 (linear 0.3668 → 0.5317) because 1,152 features against ~900 training
  perturbations is under-determined and the PCA was doing the ridge's regularisation. Reported
  natively it would read as a fact about protein language models instead of about ridge
  regression.
- **Coverage is not missing at random.** Every model discriminates *worse* on all 303 than on
  the 277 STRING covers, and every arm scores *higher* on the narrowed clean-graph panel
  (floor 0.2008 → 0.2079). The genes a knowledge base has never heard of are also the harder
  ones to predict.
- **Cell counts, settled and quotable**: 100 *predicted* cells per perturbation (`--n-cells
  100`) and ~50 *observed* (`--max-cells-per-group 50`) in the cell-based runs. The prebuilt
  effect files are uncapped.

### 6.2 Ceilings and floors — the measurement's own limits

Two instruments, and they are the most important things in this project:

- **Split-half ceiling**: estimate each effect from half a perturbation's cells, score against
  the other half. This is essentially Miller et al.'s technical duplicate.
- **Mean-effect floor**: the constant.

**Caveat on every ceiling this project has reported, H1's 0.70 included**: a split-half ceiling
compares two halves each built from *half* the cells, while the arms predict the full-depth
effect. It is therefore **pessimistic**. The Spearman-Brown correction `2r/(1+r)` gives the
implied full-depth figure. **Every earlier note quotes the raw halves figure; say which one a
table uses.** This is why K562 essential's STRING linear arm (0.2806) appeared to *exceed* its
own ceiling (0.2763) — not an error, just the pessimistic bound behaving as expected.

Split-half ceilings, each line on its own 240 held-out perturbations (measured 28 Dec, job
31159029):

| line | ceiling (halves) | cells/effect (p50) | Spearman-Brown, full depth |
|---|---|---|---|
| H1 (VCC 2025) | 0.7047 | ~1,071 | 0.827 |
| RPE1 | 0.4742 | 59 | 0.643 |
| HepG2 | 0.2794 | 24 | 0.437 |
| K562 essential | 0.2763 | 108 | 0.433 |
| Jurkat | 0.2561 | 66 | 0.408 |
| HEK293T | 0.0352 | ~38 (cap-50 file) | 0.068 |
| HCT116 | 0.0170 | ~38 (cap-50 file) | 0.033 |
| KOLF2.1J | 0.0149 | ~218 | 0.029 |

**"Only H1 resolves anything" is false** (it was believed 28 Dec morning). Five of eight lines
have a measurable ceiling. And note RPE1 beats K562 essential on *half* the cells per effect, and
HepG2 reaches 0.279 on 24 — so reproducibility is not set by cell count either.

### 6.3 Calibrated metrics (Miller et al. 2025) — PR 3

Paper: *"Deep Learning-Based Genetic Perturbation Models Do Outperform Uninformative Baselines
on Well-Calibrated Metrics"*, Shift Bioscience, bioRxiv 2025.10.20.683304. Dhruva brought it 28
Dec. Reference implementation `github.com/shiftbioscience/...` (package `cellsimbench`).
**Definitions were taken from their code, not the text** — several choices that move the numbers
are not in the paper.

Its claim is our finding, independently: control-referenced delta Pearson is **poorly
calibrated**, because of (a) **control bias** — systematic control-vs-perturbed differences
inflating control-referenced correlations — and (b) **signal dilution** — error metrics drowning
real effects when few genes are DE. They propose per-metric positive/negative controls and the
**Dynamic Range Fraction (DRF)**, and find WMSE, weighted R²_delta and **NIR** (normalised
inverse rank) consistently calibrated where MSE and Pearson(delta_ctrl) are not.

Choices not in the paper that change numbers: DRF clipped to [−1, 1]; the negative control chosen
**per metric** (a metric referenced to the perturbed mean is degenerate for the mean baseline, so
the *control* baseline is its negative control — a single negative control makes a third of the
table nan); DEG weights are |t| min-max normalised then **squared** (linear weighting still spends
its mass on the thousands of quiet genes); DEGs computed against **the other perturbed cells**,
never against controls (against controls you weight toward the shared "being perturbed at all"
response, which is what a constant already predicts); scanpy's `t-test_overestim_var` divides the
reference group's variance term by the *group's* cell count; the interpolated duplicate's alpha
comes from the *duplicate* half's p-values, never the ground-truth half's.

**DRF per line (28 Dec):**

| metric | H1 | KOLF2.1J | HCT116 | HEK293T |
|---|---|---|---|---|
| WMSE | **0.82** | 0.12 | 0.007 | 0.0001 |
| weighted R²_delta | **0.83** | 0.11 | 0.007 | 0.0001 |
| NIR | **0.80** | 0.07 | 0.007 | 0.0000 |
| delta Pearson | 0.50 | 0.02 | 0.0007 | 0.0001 |
| cells per perturbation | 400 | 400 | 50 | 50 |

Seed control (three disjoint held-out sets of 60 on H1): WMSE 0.8249 / 0.7658 / 0.7624; NIR
0.8044 / 0.7311 / 0.7514; delta Pearson 0.5046 / 0.4530 / 0.4468. Spread ~0.06, and the
calibrated-minus-delta-Pearson gap is **0.31 ± 0.01 at every split**. Median WMSE DRF on H1 is
**0.96**, not 0.82 — most perturbations are nearly fully resolved and a tail drags the mean down.

**Verdict: retire delta Pearson as a standalone number.** On H1 report it beside WMSE /
weighted R²_delta / NIR. On KOLF2.1J, HCT116 and HEK293T retire it: at DRF 0.0001–0.02 it cannot
distinguish a perturbation's own duplicate from a constant, so **every "no informed arm beats
the floor" result on those lines must be restated as "the measurement cannot resolve any arm"**
— a different and weaker claim. The calibrated metrics do *not* rescue underpowered lines; their
DRF collapses too. There is no metric fix for 25 cells a half.

**The purest control-bias number in the project, HCT116**: the mean baseline scores delta
Pearson **0.6383** and the interpolated duplicate **0.6386** — a perturbation's own duplicate
cells beat a constant by 0.0003, while our informed arms score 0.31–0.38 on the same genes. That
0.63 is almost entirely the shared control-vs-perturbed offset. (HEK293T: 0.6023 vs 0.6024.)

**Two things in our favour for the write-up**: their mean baseline is a *stronger* floor than
ours (delta Pearson 0.2141 vs our mean-effect arm's 0.0648 on the same genes — the difference is
control bias that our batch-matched differencing strips out; that is itself a methods result);
and WMSE and NIR **never touch the control pool**, which makes the flow-vs-closed-form
control-pool problem disappear under them.

**The uncomfortable part**: on H1, where the instrument works, **no arm of ours beats the
negative control on any calibrated metric except NIR**, where linear-over-STRING scores
0.549 / 0.538 / 0.579 across three seeds against a chance floor of exactly 0.5000 and a positive
control of 0.949. Headroom is 63× in WMSE, so this is not a metric artefact. Bilinear's WMSE
*flips sign with the split* (loses at seed 0, wins at seeds 1 and 2) — report it as a tie.
NIR for a constant is exactly 0.5 by symmetry, not a bug.

**DRF against cell depth on H1** (same 204 perturbations, same 50 held out by name, only the cap
changing) — use this to read every other DRF:

| cells | WMSE | weighted R²_d | NIR | delta Pearson | median DEGs |
|---|---|---|---|---|---|
| 50 | 0.4033 | 0.4033 | 0.2902 | 0.1230 | 1 |
| 100 | 0.5399 | 0.5399 | 0.4704 | 0.2171 | 1 |
| 200 | 0.6504 | 0.6504 | 0.5629 | 0.3206 | — |
| 400 | 0.7298 | 0.7298 | 0.7086 | 0.4254 | — |
| 800 | 0.7908 | 0.7908 | 0.7893 | 0.5312 | 14 |

Monotone and saturating, and the calibrated-minus-delta-Pearson gap is 0.26–0.37 at *every*
rung, so delta Pearson's deficit is **structural**, not a low-depth artefact more cells would
cure. Note H1 thinned to 50 cells still reaches 0.4033 where X-Atlas at the *same* 50 cells gave
0.0065 — sixty times less at identical depth.

Report: `/mnt/project-files/calibration/calibrated-metrics-report.md`.

### 6.4 Spread / distributional metrics — PR 3

Built because Dhruva asked "why can flow be better than average?" then "the evaluation based on
the spread". Positive control = the perturbation's own other half of real cells. **Negative
control = real control cells resampled and shifted to the observed mean** — which is exactly
what every closed-form arm here produces, and what the Rasmussen lab's cell builder produces.
Every metric has a `delta` form referenced to the control population, and the delta is the one
to report.

H1, same 204 deep perturbations, same 50 held out (gene count follows cell count, so the two
columns are not a clean depth ladder):

| metric | 200 cells | 800 cells | positive @800 | negative @800 |
|---|---|---|---|---|
| **bimodality (Pearson)** | 0.4792 | **0.4959** | 0.8766 | 0.6647 |
| cov_eig_ratio | 0.2969 | 0.3126 | 0.9644 | 0.8644 |
| delta_cov_ccc | 0.1927 | 0.2908 | 0.0657 | −0.1101 |
| delta_cov_corr | 0.1884 | 0.2833 | 0.0044 | −0.1427 |
| bimodality_mae | 0.3034 | 0.2355 | 0.0341 | 0.0482 |
| var_log_ratio_abs | 0.0386 | 0.1807 | 0.0715 | 0.0909 |
| **per-gene variance** | 0.0272 | **0.0427** | 0.9436 | 0.9361 |

- **Bimodality is the best distributional metric we have**, and it is exactly Dhruva's
  mechanism: CRISPRi knocks down 70–90% and cells differ in how strongly, so the real response
  has two modes and a mean smears them into one shifted point. Sarle's coefficient, chosen over
  Hartigan's dip because it is closed form with an exactly known value on a uniform sample (5/9),
  so it is testable.
- **Per-gene variance is a dead end.** Resampled control cells score 0.9361 where the real
  duplicate scores 0.9436 — perturbed cells have essentially the same per-gene variance as
  controls. "Getting the spread right" in that sense is solved by copying controls and **must
  not be reported as evidence of anything.**
- **The honest comparison, and it is not the flattering one**: on the *same* line at the *same*
  800-cell rung the mean metrics resolve **0.79** and the best spread metric resolves **0.50**.
  The spread metrics are **harder** to resolve, not easier. They give a generative model
  somewhere to win, but they are noisier instruments. **Do not quietly switch to the spread table
  because it suits the model.**
- No arm has been scored through these yet — only the controls. The closed-form arms *cannot*
  be: they emit a mean, not a population, and `score_distribution` refuses a profile by design.

### 6.5 cell-eval2 — the scorer of record, then demoted

Three corrections that matter, all from reading the source:

1. **cell-eval2 0.23.0 is a different package from cell-eval 0.8.2**, which has no `vcc2026`
   profile at all.
2. The `vcc2026` profile is **ten metrics, not six**.
3. **None of them is cell-level** — `COMPARISON_STATISTIC` is `"mean"`, so the competition scores
   the per-perturbation mean exactly as we do. (I had told Dhruva four of six were cell-level.
   That was wrong.) cell-eval2's genuinely cell-level covariance metrics (`cell_cov_corr`,
   `cell_cov_eig_ratio`, `cell_cov_ccc`) are in a separate `cell` profile the competition does
   not use.

Contract read off `EvalConfig`: `input_type: counts`, `allow_fractional_counts: False`,
autodetect off, control `'non-targeting'`, `control_source: 'real'`, `BULK_TARGET_SUM 50,000`.
`pert_col` defaults to `target` where ours is `target_gene` — must be passed. `var` is compared
with `np.array_equal`, so symbols vs Ensembl does not matter but **order must match exactly**.
Perturbation labels must themselves be genes present in `var`. Continuous shifts are refused, so
predictions are **rounded to integers** (default recorded in config). **Never use the lognorm
path**: the asymmetric counts-real/lognorm-pred run falls back to the per-cell comparator, which
disagrees with the real group-sum one by +0.8 to +1.4 on the same prediction, and **the gap is
largest where the prediction is best** (a concavity deficit, not an accuracy measure).

The baselines need **no decoder**: they resample real control cells and add a predicted effect in
gene space, never touching the PCA latent, so `log1p: false` on their read block is a config
change. Clamping at zero is biologically correct there.

Two real findings from the first cell-eval2 run: **the clamped fraction is large** — 16.1% for
the floor, 16.2% additive/NN, 16.7% bilinear, **23.7% linear** (control_mean 0%, since no change
cannot go negative) — so a sixth to a quarter of predicted values were negative before clamping,
biasing predictions upward exactly where the knockdown is strongest; at 24% the linear arm's
count-space score is partly measuring the clamp. And **only 145 of 236 perturbation targets
resolve to a measured gene in cell-eval2's `var` index**, a coverage caveat on the DE half of the
profile. Scoring runs at the full 37,567-gene axis, peak 198 GiB in a 256 GB job.

Since Dhruva is not submitting, cell-eval2 is now a nice-to-have for external credibility.

---

## 7. Results

Ordered by how well they survive scrutiny, not chronologically. **Read §8 before quoting any
absolute number.**

### 7.1 The central result: screen design decides measurability (29 Dec)

**K562 essential vs K562 genome-wide. Same cell line, same lab, same protocol, same 2,295-gene
readout panel, same five folds, penalty by inner CV, 240 held out each. Only the perturbation
library differs.**

| | K562 essential | K562 genome-wide |
|---|---|---|
| targets | 2,046 | 9,781 |
| cells per effect (p50) | 112 | 90 |
| batches per effect (p50) | 34 | 39 |
| mean-effect floor | 0.2118 ± 0.0004 | 0.0784 ± 0.0004 |
| STRING clean, bilinear | 0.2715 ± 0.0011 | 0.0814 ± 0.0006 |
| STRING clean, linear | **0.2770 ± 0.0029** | **0.0823 ± 0.0007** |
| **margin over floor (clean linear)** | **+0.0652** | **+0.0039** |
| ceiling, halves / full depth | 0.3459 / 0.5140 | 0.1566 / 0.2708 |
| share of headroom the layer covers | 20% | 1.6% |

**A twentyfold drop in the margin with the cell line, lab, protocol, panel and depth held
fixed.** Cells and batches per effect are if anything slightly *better* on the genome-wide side,
so depth cannot be the cause. This is the comparison no earlier swap could make, and it is the
project's cleanest causal statement:

> **What decides whether a knowledge layer is measurable is which genes the screen perturbed —
> not the cell line, not the sequencing depth, not the metric.** Essential-gene libraries are
> selected for large reproducible knockdown responses; a genome-wide library is not.

Two controls passed:
- **Panel**: K562 essential on this narrow panel (floor 0.2118, clean bilinear 0.2715, margin
  +0.0597) agrees with its own 8,561-gene reading (0.2043 / 0.2557, +0.0514). The narrow panel
  lifts every arm a little and leaves the margin where it was.
- **Channel leak scales with the margin** rather than being a fixed offset: shipped minus clean
  is −0.0223 on essential, −0.0071 on genome-wide. Consistent with text-mining and co-expression
  carrying a *share* of real signal, not a constant bonus.

**The floor itself collapses too** (0.2118 → 0.0784), as does the ceiling (0.5140 → 0.2708 at
full depth). A genome-wide screen is harder in every sense at once, and reporting an arm there
without its ceiling would read as a method failure when it is a measurement limit.

This explains the whole KOLF / H1 / X-Atlas pattern:

| screen design | lines | ceiling | layers beat the floor? |
|---|---|---|---|
| curated 300 (VCC chose them) | H1 | 0.70 | **yes, +0.064** |
| essential-gene library (~2,300) | K562ess, RPE1, HepG2, Jurkat | 0.26–0.47 | **yes** |
| genome-wide | KOLF (11,688), HCT116/HEK293T (~18,000) | 0.015–0.035 | **no** |

Important: RPE1, HepG2 and Jurkat are **not** an independent uncurated set as was assumed for a
while — they screen the same ~2,300-gene essential library as K562 essential (overlaps measured
from the effects files: rpe1 & hepg2 2,301, hepg2 & jurkat 2,305, rpe1 & jurkat 2,309, k562ess &
rpe1 2,006). And **k562ess ∩ the KOLF/X-Atlas 236-gene panel = 0**.

### 7.2 K562 essential — the best single-line table in the project (28 Dec 23:47, job 31159892)

2,046 perturbations, 240 held out, five folds, penalty by inner CV on training rows only,
expressed panel of 8,561 genes at 5% detection in 10,691 control cells, median 112 cells and 34
batches behind each effect.

| arm | STRING as shipped | STRING clean (exp + db ≥ 0.7) | channel leak |
|---|---|---|---|
| mean-effect floor | 0.2043 ± 0.0003 | 0.2043 ± 0.0003 | — |
| bilinear | 0.2738 ± 0.0010 | 0.2557 ± 0.0009 | **−0.0181** |
| linear | 0.2806 ± 0.0020 | 0.2574 ± 0.0018 | **−0.0232** |

Ceiling 0.2763 between halves, **0.4329 at full depth**.

On clean channels STRING still beats the floor by **+0.0514 (bilinear, ~57× the fold spread)**
and **+0.0531 (linear, ~29×)**. Against the full-depth ceiling the floor reaches 47% and clean
STRING 59% — **that** is the honest statement of headroom, not "near the ceiling". The
shipped-channel figures reproduced *exactly* across two independent jobs, so the fold machinery
is stable. Note **linear ≥ bilinear here, the reverse of H1** — the arm ranking is not a property
of the method, it moves with the line.

HepG2 confirms the pattern on an ordinary cancer line with 24 cells per effect: floor 0.2472 ±
0.0002, STRING bilinear **0.2770 ± 0.0005** (+0.0298, ~60× the spread), STRING linear 0.2696 ±
0.0002.

### 7.3 The layer grid on H1 — combining does not help, STRING alone wins (28 Dec)

Fifteen configurations, five folds, fixed 58-gene common panel, matched width, penalty by inner
CV. Floor 0.2008 ± 0.0016 at every configuration (it ignores features).

| layer(s) | bilinear | linear |
|---|---|---|
| **string** | **0.2643 ± 0.0032** | 0.2288 ± 0.0163 |
| string+depmap | 0.2577 ± 0.0028 | 0.2280 ± 0.0051 |
| string+esmc | 0.2400 ± 0.0072 | 0.2210 ± 0.0025 |
| string+go | 0.2353 ± 0.0070 | 0.2194 ± 0.0024 |
| all four | 0.2344 ± 0.0094 | **0.2360 ± 0.0040** |
| depmap | 0.2034 ± 0.0017 | 0.2172 ± 0.0034 |
| esmc | 0.2019 ± 0.0021 | 0.2063 ± 0.0024 |
| go | 0.2013 ± 0.0017 | 0.2051 ± 0.0021 |

STRING beats the floor by **+0.0635, ~20× the spread**. Every other layer *alone* is inside
noise of the floor. No combination beats STRING alone.

**The caveat that must travel with this table: the protocol is biased against combinations.**
Measured on synthetic effects where only two of four layers carried signal: at native width a
combination lost to its own best part *purely on width* (string 0.6876 → string+esmc 0.2033,
where esmc was pure noise), recovering to 0.5629 at matched width; and even at matched width,
adding a pure-noise block of equal width cost ~**18% relative**, because the ridge penalty is
shared across blocks. So **combined > single is strong evidence of complementarity; combined ≤
single is weak evidence of redundancy.** string+depmap's 0.0066 deficit is exactly what pure
noise costs on its own. Do not write "the layers are redundant". The proper fix is a per-block
(block-diagonal) penalty, which is not built. The protocol *does* detect real complementarity
when it is there — only string+go beat its best single layer on the synthetic ground truth.

**The fixed penalty was not neutral**, and this changes the combination verdict. On KOLF, STRING
alone scores 0.0387 at *every* penalty from 0.01 to 100, while the four-layer combination goes
0.0252 → 0.0334 → 0.0383 across the same range. A fixed penalty holds the *wide* configuration
down and leaves the narrow one alone. **Tuned, the four-way ties STRING on KOLF instead of
losing.** Any single-vs-combined table at a fixed penalty understates combinations and must not
be reported.

The three layers also **tie on DE precision at matched width** (ESM-C 0.2429, STRING 0.2439,
DepMap 0.2393) — built from completely different data, carrying the same coarse signal about
gene function.

Layer coverage on the 303: STRING 277, DepMap 287, **both 268** (the honest layer-vs-layer set),
either 296, neither 7. DepMap needed **zero symbol resolution** — the symbol mess is specific to
the ageing STRING asset, not a general property of knowledge bases. DepMap caveat:
`nan_fill_value 0.0` means unscreened pairs look like real nulls, measured at 3.1% of entries;
profiles are standardised per gene (pattern not magnitude).

**DepMap is the only layer that actively hurt** in the earlier 236-gene KOLF grid (discrimination
0.4961/0.4909 bilinear/linear, below chance in both arms, dragging STRING+DepMap down) — which is
defensible: co-essentiality measures how similar two genes' *viability* profiles are, not their
*transcriptional* responses. But note that on K562 essential DepMap *is* above the floor
(bilinear 0.2504, linear 0.2388), the first time anywhere.

### 7.4 The STRING channel leak — measured twice, same size (28 Dec, PR 4)

`load_string_graph` read STRING's **combined** score, and `string64.npz` is documented in-tree as
STRING v12 at combined **400**. Combined includes **text-mining and co-expression**, which the
thesis constraint flags as leaking from the Perturb-seq atlases used as benchmarks. So the one
layer result that beat its floor on H1 was built on leaky channels. Nothing in the repo records
string64's provenance because it was not built here.

On the 50 genes **both** layers cover, so neither is charged for fallback:

| | delta Pearson | fold sd |
|---|---|---|
| bilinear, string64 (combined channels) | 0.2798 | ± 0.0032 |
| bilinear, clean (experimental + database) | 0.2610 | ± 0.0024 |
| **difference** | **+0.0188** | ~6× the larger spread |

The mismatched panel gave +0.0184, matched gives +0.0188 — essentially unchanged, so it is a
**channel effect, not coverage** (which was the confound to rule out: string64 covers 58 of 58,
clean 50 of 58, since dropping channels drops *nodes* as well as edges, 18,246 → 11,551).

**Replicated on K562 essential: −0.018 to −0.023, about a third of the raw margin.** Two lines,
two different gene sets, the same size of leak. **Subtract it everywhere — and the layer result
survives subtracting it.**

Implementation note: a channel subset cannot be had by a max (understates a pair supported weakly
by both) or a sum (overstates it). The loader recombines a subset by STRING's own noisy-OR at the
0.041 prior. `CLEAN_CHANNELS = (experimental, database)` is the default everywhere, and
`scripts/embed_graph.py` rebuilds a frozen embedding from the same clean graph with a provenance
JSON beside it — otherwise the comparison would be a clean *graph* against a leaky *embedding*,
unfair in the direction that makes the GNN look bad.

### 7.5 The graph arms — a graph over STRING loses to a lookup over it (28 Dec, PR 4)

58-gene panel, `h1_full.npz`, five folds. Fold identity confirmed: bilinear over string64
reproduced 0.2643 ± 0.0032 exactly, so this table and the layer matrix's are one table.

| arm | delta Pearson |
|---|---|
| bilinear, string64 (combined channels) | 0.2643 ± 0.0032 |
| bilinear, clean-channel embedding | 0.2459 ± 0.0026 |
| **graph_neighbour, 2 hops, zero trained parameters** | **0.2452 ± 0.0036** |
| graph_neighbour, 1 hop | 0.2379 ± 0.0065 |
| linear, clean | 0.2220 ± 0.0033 |
| **mean-effect floor** | **0.2008 ± 0.0016** |
| **GNN over the clean graph** | **0.1874 ± 0.0030** |
| GNN, graph alone (learned node table) | 0.1853 ± 0.0083 |

- **The GNN is below the floor, both variants, by ~4 fold spreads.** 760,832 parameters against
  127–134 training rows a fold; best epoch ranged 3 to 65 across folds with validation MSE
  0.335–0.764, so the fit is not reproducible fold to fold. It lands near the floor rather than
  at noise only because the head is zero-initialised. **Read it as "H1's 240 rows cannot support
  a network", not as "STRING's topology is useless".**
- **The unexpected finding: depth, not learning, is what a graph contributes here.** The two-hop
  lookup has *zero trained parameters* and ties the trained clean bilinear arm. A
  confidence-weighted average of a gene's neighbours' measured effects already extracts whatever
  the graph carries on this panel.
- `graph_neighbour` finds a one-hop training neighbour for only ~16% of graph genes (1,843–1,936
  of 11,551): with 240 training genes most of the graph has no measured neighbour.

**Pruning the graph to expressed genes makes it worse, not better** (job 31160530, 29 Dec),
answering Dhruva's own question. The clean graph cut to genes detected in >5% of H1's control
cells loses **a quarter of the nodes and half the edges** (11,551 → 8,385 nodes; 225,690 →
119,756 edges); at 10%, 7,937 nodes / 112,808 edges.

| arm | unrestricted | >5% | >10% |
|---|---|---|---|
| graph_neighbour, 2 hops | **0.2452 ± 0.0036** | 0.2401 ± 0.0049 | 0.2398 ± 0.0049 |
| graph_neighbour, 1 hop | 0.2379 ± 0.0065 | 0.2379 ± 0.0065 | 0.2379 ± 0.0065 |
| graph_net (GNN) | 0.1874 ± 0.0030 | 0.1927 ± 0.0067 | 0.1932 ± 0.0067 |

**The prediction is refuted on the arm it was made for.** Two hops was where restriction should
have bitten hardest; it *fell* by about one fold spread, and the selected penalty went unstable.
Cutting untranscribed neighbours removed paths that were carrying something. The one-hop row is
**bit-identical across all three thresholds** — every one-hop training neighbour of a scored gene
was already expressed, so at one hop the restriction is a no-op *by construction*. **That row is
not evidence either way.** The GNN ticks up but stays below the floor with double the spread.

**Coverage is not an expression problem**: no held-out gene loses its node at either threshold,
the missing set is the same eight at both (CENPB, JMJD8, MORN2, NISCH, PLAGL2, SAFB, SMAGP,
ZFP62), and **all eight are expressed above both thresholds**. They are absent for want of a
STRING *edge*, not for want of transcription.

*Qualification before this is written up as a negative result*: the thresholds were computed on
10,000 control cells, not all 38,176, because the cap fix landed after `h1_detection.npz` was
written. The two thresholds agree closely, so it looks sample-robust — but regenerate it.

**The subgraph question (Dhruva asked 28 Dec), answered**: the built `GeneGraphEncoder` convolves
the whole 18.5k-node graph and gathers target rows, but with two message-passing layers that is
*arithmetically identical* to a per-target 2-hop subgraph forward, as long as degree
normalisation stays global. Pinned by test, not prose: delete an edge three hops away and node 0
does not move (atol 1e-6); delete one inside the neighbourhood and it does. What *would* differ:
renormalising degrees inside the subgraph, or pooling the neighbourhood instead of reading the
centre node out — and that second one *is* the `graph_neighbour` arm.

**Harness calibration**: on synthetic effects where the graph genuinely carried the signal the
ordering came out graph_net 0.864 > bilinear 0.778 > graph_neighbour 0.181 > floor 0.160. So the
harness can detect a real graph effect.

### 7.6 Cross-line pooling never helped (27 Dec 21:25)

Five fits on STRING, bilinear / linear delta Pearson:

| training data | rows | bilinear | linear |
|---|---|---|---|
| **KOLF2.1J alone** | 11,128 | **0.646** | 0.619 |
| balanced donors, capped | 20,962 | 0.587 | 0.539 |
| all donors pooled | 55,380 | 0.236 | 0.188 |
| mean-effect floor | — | 0.644 | — |

**Monotonically worse with every donor added.** Fitting on KOLF2.1J alone is the only
configuration that beats its floor, and the earlier 0.614 at seven contexts was KOLF's own data
working *despite* the donors. The two X-Atlas lines are **actively harmful as training data for
this target**.

**This cuts against the poster's claim that cross-cell-line transfer improves with each added
donor line.** Report the measurement.

Caveats: the margin is only +0.002, these are pooled-difference numbers (§8), and the residual
arm that appeared to exploit the multi-line structure is degenerate on single lines (§8).

### 7.7 Four explanations for KOLF's flatness, all tested and dead

KOLF2.1J is the project's main target and its measurement **does not reproduce itself** (split-half
ceiling 0.0149 against a floor of ~0.038). Four candidate explanations were each tested and ruled
out:

1. **Cells per perturbation.** A depth ladder within KOLF (294 perturbations deep enough to reach
   every rung, 60 held out, five folds a rung) gives ceiling / floor / bilinear / margin:
   41 cells 0.0020 / 0.0094 ± 0.0010 / 0.0033 / −0.0061; 96 cells 0.0053 / 0.0108 / 0.0102 /
   −0.0006; 200 cells 0.0108 / 0.0175 / 0.0174 / −0.0001; 400 cells 0.0150 / 0.0357 ± 0.0007 /
   0.0389 ± 0.0020 / **+0.0032**. Both ceiling and margin rise monotonically with depth, so depth
   *within one line* is real — but KOLF **cannot go above 400 cells**: 294 perturbations reach
   400, 123 reach 450, 18 reach 600, **exactly one reaches 1,000**. (The "KOLF tops out at 1,025
   cells" note is that single perturbation and is misleading.) Extrapolating KOLF's ladder comes
   nowhere near H1's 0.7047.
2. **Depth per cell.** H1's cells binomially thinned to KOLF's exact 5,119 counts, everything else
   fixed: counts/cell → ceiling / floor / string bilinear / margin — 2,500: 0.3023 / 0.1813 ±
   0.0028 / 0.2229 ± 0.0061 / +0.0416; **5,119 (KOLF's own)**: 0.3889 / 0.1892 ± 0.0034 / 0.2374 ±
   0.0067 / **+0.0482**; 15,000: 0.5447 / 0.1963 / 0.2527 / +0.0564; 54,573 (as it is): 0.6902 /
   0.2019 / 0.2626 / +0.0607. **The ceiling collapses as predicted; the margin barely moves.** So
   per-cell depth sets *reproducibility*, not whether a layer helps.
3. **The gene panel.** KOLF, same cells and same effects file, only the scored gene set changing:
   its own 235 genes floor 0.0385 ± 0.0005 / linear 0.0224 / bilinear 0.0387 / ceiling 0.0149;
   a **random** 57 of its genes 0.0356 ± 0.0003 / 0.0325 / 0.0355 / 0.0151; **H1's 57 genes**
   0.0443 ± 0.0003 / **0.0584 ± 0.0010** / 0.0441 / **0.0344**. A random same-size panel does
   nothing, so it is not panel *size*. H1's genes flip the linear arm to +0.0141 above the floor
   at ~14× the spread, and their ceiling in KOLF is **twice** that of random genes. **So part of
   "H1 is special" travels with the genes** — which is the 7.1 result seen from a different angle.
4. **Dilution by unresponsive genes** (Dhruva's own hypothesis, 28 Dec 21:26, and the strongest
   live alternative at the time). KOLF's 240 held-out perturbations split in half by effect
   magnitude, with **three** selection sources whose standing is written into the stratum file:
   `line` = magnitude in K562 essential (**no leak**, the honest number), `half` = magnitude in
   half of KOLF's own cells (weakly leaky), `own` = the scored effects themselves (**leaks**,
   upper bound only).

   | stratum | floor | linear | bilinear | margin | ceiling |
   |---|---|---|---|---|---|
   | line / responsive | 0.0358 ± 0.0004 | 0.0391 ± 0.0007 | 0.0352 | +0.0033 | 0.0237 |
   | half / unresponsive | 0.0462 ± 0.0005 | 0.0488 ± 0.0013 | 0.0454 | +0.0026 | 0.0279 |
   | own / responsive | 0.0274 ± 0.0004 | 0.0306 ± 0.0006 | 0.0274 | +0.0032 | 0.0220 |
   | own / unresponsive | 0.0465 ± 0.0003 | 0.0487 ± 0.0007 | 0.0456 | +0.0022 | 0.0263 |

   **The ceiling is below the floor in every stratum** (0.022–0.028 against floors of
   0.027–0.047), so no margin in this table is interpretable; the margin is ~+0.003 everywhere,
   responsive or not, *including the cheating version*. The responsive stratum's median magnitude
   is roughly twice the unresponsive one, so the split did separate magnitude — and
   reproducibility did not follow. **Twist worth keeping: the unresponsive strata score *higher*
   in absolute delta Pearson (0.046 vs 0.027).** On small effects delta Pearson is carried by the
   shared mean direction, so a stratum of weak effects flatters itself: **on KOLF, picking the
   genes with the biggest measured effects makes the score go down.** Another reason delta Pearson
   cannot be read as a quality measure.

**What remains is simply that KOLF's measurement does not reproduce itself**, and §7.1 says why:
it is a genome-wide screen.

### 7.8 The control pool was the floor (28 Dec 01:40)

Identical cells, panel and 236 held-out genes; only the number of control cells the effects are
differenced against changes:

| control cells | floor | linear | bilinear / residual |
|---|---|---|---|
| 500 | 0.4590 | 0.4889 | 0.4891 |
| 5,000 | 0.1853 | 0.1877 | 0.1988 |
| **all 146,747** | **0.0389** | 0.0242 | 0.0394 |

**Mechanism**: a noisy control mean is subtracted from *every* perturbation, so it injects one
and the same component into every effect — and a constant predicts a shared component perfectly.
The cell-based pipeline capped controls at 50 cells, so that component was large and a constant
scored 0.64 off it.

Consequences, both to be stated plainly:
- **Every absolute number this project reported before this point sits on that artefact**: the
  0.644 floor, the residual arm's 0.6453, the layer grid, the five-fold error bars, the four-line
  table. They were computed consistently, so **arm-against-arm comparisons on the same effects
  survive; the absolute scale does not.**
- **The informed arms' margin shrinks with the artefact**: bilinear beats the floor by 0.030 at
  500 controls, 0.013 at 5,000, 0.0005 at the full pool. Part of what looked like knowledge
  helping was the arms fitting the shared control component slightly better than a constant did.

**Scope correction (28 Dec 04:14)**: the claim "the floor measured against all week was a
fifty-cell control mean" is **too broad**. The 50-cell cap was in the within-line *effect
exports*; the **grid** configs cap controls at 10,000–20,000, where the sweep puts the floor near
**0.19, not 0.64**. The control-noise finding itself stands (it rests on the 500 / 5,000 /
146,747 sweep), but which numbers it supersedes was overstated.

**It replicates** on HCT116 (five folds, 226 of the same held-out genes): floor 0.630 → 0.1079 ±
0.0002, bilinear 0.631 → 0.1069 ± 0.0004, linear 0.612 → 0.0884 ± 0.0008, ceiling 0.0170 — again
under the floor. Two independent cell lines, two datasets, two file layouts, the same collapse.
**This goes in the thesis as a methods result, not a quirk of one atlas.**

Also measured: **within-channel differencing removes more shared structure than pooling** —
pooled with the full control pool scores 0.2819 against 0.0389 within channel. Batch structure
and control-pool size are two distinct sources of the same artefact.

### 7.9 The oracle / noise ladder — about the benchmark, not the models (27 Dec 21:10)

Feeding the scorer the true answer (correlation / discrimination), KOLF, ~50 observed cells:

| | delta Pearson | discrimination |
|---|---|---|
| oracle (the true effect) | 0.9094 | 1.0000 |
| +10% noise | 0.9057 | 1.0000 |
| +25% noise | 0.8868 | 1.0000 |
| +50% noise | 0.8278 | 1.0000 |
| +100% noise | 0.6730 | 1.0000 |
| **split-half** | **0.3774** | 0.6265 |
| mean-effect floor | 0.6177 | 0.5019 |

Two findings, both of which reframe everything measured before them:

1. **The measurement is a worse predictor of itself than a constant is** (0.377 vs 0.618). At ~50
   observed cells the benchmark's own sampling noise *exceeds* the gene-specific signal, so
   anything genuinely predicting gene-specific response loses to something ignoring it. **Dhruva's
   instruction to use as many cells as possible is therefore a precondition, not an optimisation.**
2. **Discrimination has saturated and is nearly useless**: a prediction wrong by a **full effect
   size** still scores 1.0000. It only separates "has some gene-specific structure" from "has
   none". So arms at 0.50–0.52 mean **almost entirely constant**, not "slightly above chance".
   **Retracted: every earlier claim that discrimination is "the one place knowledge shows up".**

Caveat: split-half is scored against different observed cells by construction, so it is not a
drop-in table row.

**A caveat that was retired**: the 236-gene layer intersection is *not* a flattered subset. On 277
vs 236 — oracle 0.9097/0.9094, split-half 0.3778/0.3774, floor 0.6172/0.6177. Identical to three
decimals.

### 7.10 Genes induced from off — PR 5 (28 Dec)

Dhruva asked whether some genes go from almost zero to high after a perturbation. They do, and
the answer is textbook but tiny.

- **9 genes** go from under 1% detection in the 146,747 NTC cells to mean log1p ≥ 0.5 under some
  perturbation, surviving a split-half check. **23 genes** at the looser "under 5% detection" cut.
  At level ≥ 1.0 from under 1% detection the reproducible count is **zero**.
- 19 of the 23 are induced by **one** perturbation (median 1, max 3). Not a programme.
- **Noise was not the story**: the support rule (≥10 cells and ≥10% of the perturbation's cells
  carrying the gene) dropped **zero** calls — the inductions are carried by **40–60% of cells**.
  About a quarter of raw calls fail split-half and are excluded.

Four knockdowns account for nearly all of it, each mechanistically sensible:
- **POU5F1 (OCT4)** → SIX3, SIX6, DLX5, MEIS2, DLK1, HAPLN1, PRTG, GREB1L, FEZF1, MAFB
  (differentiation TFs an iPSC keeps off)
- **DNMT1** → MEG3, MEG8 (the imprinted DLK1-DIO3 locus), DPPA5, LINC02476, LINC02484
- **SETDB1** → CTCFL/BORIS (an H3K9me3-silenced germline gene), DHRS2
- **TOMM40 → GDF15**; **VHL → DIRC3**

**Panel verdict: do not add a union term.** The expressed-from-controls panel drops **all 23**, so
the suspicion was right in kind — but it keeps **4,651 of 4,731 genes with a strong positive
response (98%)**, and 23 genes against a panel of 10,865 moves no mean metric. Keep the panel as
a property of the cell line measured on controls alone, and carry these as a **named secondary
readout** of ~24 genes, reported per perturbation, **selected from training-side perturbations
only** (with a set this small a single leaked gene would dominate).

**Best framing for the report**: the clearest case in the atlas of a response a panel mean cannot
see and a distributional model could. The induced genes are bimodal (40–60% of cells), which is
exactly the regime the spread metrics exist for — **the flow-matching argument with gene names
attached.**

Method catch: every prebuilt effect file is panel-restricted and the panel comes from control
cells, so a gene off in controls is excluded **by construction** — the prebuilt files cannot
answer this at all. Needed the full 37,567-gene axis. **K562, RPE1, HepG2 and Jurkat cannot be
asked** (axes reduced upstream); H1 and the X-Atlas lines could be, with a reader for their
layouts. Write-up: `/mnt/project-files/induced-genes/induced-from-off-kolf.md`.

### 7.11 geneFlow's own numbers — and why they are all superseded

For completeness, the trained flow model's history, in order. **None of these should be quoted
now.**

| when | number | status |
|---|---|---|
| 26 Dec 17:14 | "the pretrain overfit on two contexts" (early-stopped at 4, best val at epoch 0) | **WRONG** — energy distance was the monitor and rewards a model that barely moves the cells, so every `best.pt` was the *least-trained* checkpoint of its run. Fixed to `monitor: flow_loss`, with a test asserting the monitor is not a population distance. |
| 26 Dec 23:05 | context-scaling curve, validation **flow loss**, same held-out line, same 218,180 pairs, same pinned basis and panel: 1 donor (H1) 0.598 @ ep 11; 2 (+HepG2) 0.162 @ ep 10; 3 (+K562) 0.077 @ ep 11 — **3.7× then 2.1×, 7.8× overall, monotonic** | **stands as a training-objective measurement.** Caveats: all three points were still improving at epoch 12, so it is a lower bound and the flattening between 2 and 3 may be the epoch ceiling; and it is the objective, not biology. |
| 27 Dec 02:06 | scored discrimination on RPE1, 300 perturbations: 1 donor 0.488 / 2 donors 0.431 / 3 donors 0.453 (baselines: control 0.501, additive 0.462, NN 0.423) | **stands, read as flat.** With one seed per point 0.431 vs 0.453 is not a real difference. **Key methodological finding: flow loss is a poor proxy for discrimination** — it improved sevenfold from 2 to 3 donors while discrimination went sideways. |
| 27 Dec 04:29 | fine-tuned on KOLF, scored on the 303: discrimination 0.4866, delta Pearson 0.1396 | **VOID** — `load_checkpoint` restored saved conditioning on *every* load, so the stage-one checkpoint's conditioning (three public lines, KOLF absent) replaced the correctly-fitted KOLF summary five seconds later. **The cell-line token was blank on every row.** |
| 27 Dec 07:38 | the first "303-gene comparison" | **INVALID** — pointed at the z-scoring atlas config while the model ran log1p, *and* `--target-genes` only filtered the multi-context branch so it scored 89 alphabetically-last genes, not the 303, with nothing in the output saying so. |
| **27 Dec 11:25** | **the valid run** (job 31146382, conditioning live, gate-checked): geneFlow **0.5005 / 0.2365 / 0.0554** against control 0.5127 / −0.0017 / 0.0094, additive 0.5173 / 0.5542 / 0.1110, NN-STRING 0.4822 / 0.4466 / 0.0828 (old lower-is-better discrimination convention) | **the number to quote for the flow model** — but on pooled differences and a 50-cell cap. Fixing the blank-token bug raised correlation 0.1396 → 0.2365 (so the cell token *does* carry signal) while discrimination went 0.4866 → **0.5005**: the morning's better-than-chance figure was an artefact of the masked token. **geneFlow has never beaten chance on discrimination on the novel genes.** |

Training was healthy, so this is diagnostic rather than broken: stage one converged (0.0595 at
epoch 24, flat to 29), fine-tune 0.0130 → 0.0081, and the preflight gate confirmed split, units
and live tokens.

**The forgetting diagnostic — a clear answer.** Same checkpoint scored back on RPE1,
before → after fine-tune: discrimination 0.4526 → 0.4613; delta Pearson **0.1856 → 0.0791**; DE
Jaccard 0.0702 → 0.0569. Effect correlation on the donor line drops by over half while
discrimination barely moves, so it lost a *specific* ability (direction and size of effect on a
line no longer trained on), not quality overall. A full-weight fine-tune at lr 1e-5 already erodes
stage one.

**The headline that followed**: a 640-parameter closed-form model beat the 1024-wide, 6-deep flow
network on every column measured. Same conclusion the Rasmussen lab reached at 5th of 805. But
read it with §3.2: only two tokens were ever live, so the honest claim is *"a 3-donor model with
one knowledge layer ties that layer's own lookup on discrimination and loses on magnitude"*, not
*"geneFlow loses to a frozen lookup"*.

---

## 8. Retracted, superseded, and how to read any number

### 8.1 The two corrections that touch nearly every figure

**(a) Batch labels were dropped in three places** (found 28 Dec 00:06). `merge_populations` (the
origin — it stacks datasets and dropped both label dicts), `_restrict_to_panel`, and `_split`.
The loader truthfully logged "effects will be computed within batch" and the labels were dropped
one step later; the diagnostic read "batches contributing per scored effect: median 0, min 0, max
0, 236 with none". Fixed from the symptom backwards, so each rerun came back **byte-identical
until the third**. All three fixed, with tests at each step plus two for the chain (one asserts
each context is differenced against its *own* batch names and cannot reach another dataset's).

> **Consequence: every closed-form number reported on 27 December — the five-fold error bars,
> the residual arm's margin, the layer grid, the oracle calibration, the donor comparison — used
> a pooled difference.** Rankings should survive (arms were compared on identical effects) but
> **every absolute number may move.** The 28–29 December tables (§7.1, §7.2, §7.3, §7.5, §7.7,
> §7.8) are on properly differenced effects.

This also means the 27 Dec 16:00 note *"what batch-matching cost — discrimination collapsed"*
**does not apply to the grid arms**: it came from a different code path. **What batch matching
actually costs the grid arms is still unmeasured.**

**(b) The control pool was the floor** — §7.8. Everything before 28 Dec 01:40 sits on a 50-cell
control mean (within-line exports) or a 10,000–20,000-cell one (grids).

### 8.2 Individually retracted claims, each beside its replacement

| retracted | replaced by |
|---|---|
| "The pretrain overfit on two contexts" (26 Dec) | Wrong monitor, not overfitting. §7.11 |
| "0.405 STRING discrimination is geneFlow's bar" | Measured on KOLF2.1J, **not comparable** to the RPE1 leave-one-line-out runs. The right bar there is nearest_neighbour 0.423. |
| "geneFlow 0.4866 discrimination on the 303" (27 Dec 04:29) | Blank conditioning token. Valid figure is 0.5005. §7.11 |
| "The bilinear/SLIM arm scores 0.0106 — rank-10 bottleneck" (27 Dec) | **Our bug**: the bias term was left out and the two halves disagreed about where zero was (basis fitted on *centred* effects, weights solved against *uncentred* ones, no intercept in the prediction). Verified by reverting: cosine **−0.735** on old code vs >0.99 fixed. Says nothing about bilinear models or SLIM. |
| "Discrimination is the one place knowledge shows up" (27 Dec 17:22 layer grid) | **Discrimination is saturated.** §7.9 |
| "Seven contexts is a breakthrough: bilinear 0.614 vs floor 0.494" | Global floor artefact. Per-line floor is 0.644 and both informed arms are *below* it. §6.1 |
| "Seven contexts multiplies training genes ~7×" (told to Dhruva) | **~5%**. §5 |
| "Methods text was fetched for four of five papers" | The paper layer has **no content and never has**. §3.4 |
| "Four of six vcc2026 metrics are cell-level" (told to Dhruva) | **None of the ten is.** §6.5 |
| "DepMap is better than STRING at which genes move" | Fallback rows, not quality. At matched coverage STRING wins. §6.1 |
| "50 cells is the ceiling of the X-Atlas lines" | **It was our own export cap.** True medians are 150 (HCT116) and 200 (HEK293T). §5 |
| "X-Atlas arrives pre-reduced to 4,000 genes" | **Ours**, from `--panel panel_4000.json`. Raw parquet carries 38,606 genes. |
| "KOLF2.1J tops out at 1,025 cells" | That is **one** perturbation. The real ceiling is the 400-cell rung. §7.7 |
| "`ReadSpec.max_control_cells` is unwired" | It **is** wired in `registry.py` and applied by the loaders. |
| "The information layers and the mean response are substitutes" (28 Dec 02:04, posted to him) | **Refuted by its own first test.** Subsampling KOLF's training rows 150 → 11,385: the layers do not start winning as perturbations get scarce, they fall *further* behind the floor (bilinear − floor: −0.0022 / −0.0043 / −0.0078 / −0.0080 / −0.0049 / 0.0000) and only tie at full data. |
| **"The residual arm is the one arm that beats a constant"** (posted to him twice, 27 Dec 22:50 and 28 Dec 02:04) | **`residual_bilinear` is bit-identical to plain bilinear whenever training is a single cell line.** Not a bug: the wrapper subtracts the *per-line* mean, which with one line is the global mean the inner arm's intercept already fits. Verified three ways. The mechanism given earlier was also wrong — it does not make the mean an unpenalised term, it removes per-line offsets, so it needs several training lines, and the donor comparison says multi-line fits score *worse*. On synthetic data with seven training lines the wrapper **hurt by 0.097**, so even the sign is not guaranteed. |
| "Dilution by unresponsive genes explains KOLF" (his own hypothesis) | Dead. §7.7 |
| "Cell depth is the gate" (28 Dec 03:38 headline) | Depth is **necessary, not sufficient**, and then ruled out three separate ways. §7.7, §7.1 |
| "H1 is X-Atlas" | **H1 is VCC 2025.** Only HCT116 and HEK293T are X-Atlas. He corrected this himself. Every table must name each line's dataset. |
| "H1's split-half ceiling is 0.7047" (as a clean figure) | **Inflated** by the tripled control cells, though only by 0.004 (de-duplicated 0.7007). The 0.7176 figure on the graph panel is the same inflation — **do not quote it**. |
| "`geneflow` was imported from the job's snapshot" | **The snapshot only ever isolated `scripts/`.** §9 |

### 8.3 The standing caveats, in one place

- Absolute scores compare **only within a line**: different gene axes, different library-size
  denominators, different panels, disjoint perturbation sets.
- **Every cross-line comparison in this project has been on disjoint gene sets.** H1's 58-gene
  panel and the other lines' 236-gene panel **share no genes at all**, and none of the 236 is
  perturbed in H1. The mirror swap is impossible.
- **Our one H1 layer result sits on a curated gene set, and part of the effect is that
  curation.** State this wherever the H1 numbers appear.
- **Every ceiling reported is the pessimistic (halves) version** unless it says Spearman-Brown.
- **Subtract the channel leak** (~0.019–0.023, about a third of the raw margin) from every
  STRING figure that used `string64.npz`.
- The layer-combination protocol is **biased against combinations** by ~18% relative.
- **No validation split exists.** `run_within_line.py` makes one split, train and held-out, and
  nothing else; the ridge penalty was fixed at 1, chosen once in a separate sweep (later replaced
  by inner CV *within training rows*). So there is no per-line selection and therefore no leakage
  through selection — but state it as a methods limitation and **do not fix it by tuning on the
  held-out set.**
- The penalty sweep closes the under-regularisation question: ridge 0.001/1/100/1000 give mean
  0.7476/0.7494/0.7477/0.7477, so the default was already best. But the **fraction of genes
  beating the floor climbs 55% → 64% → 91% → 89% while the mean does not improve** — that is the
  arm *shrinking towards the floor*, since a heavily penalised ridge converges on predicting the
  average effect. Winning on 91% of genes while gaining 0.0004 is the same result as winning on
  64% while gaining 0.0021.

---

## 9. Bug history — this is why every number has to be read carefully

Not incidental. **Every one of these produced a plausible, internally consistent number under a
label that did not describe it, and not one was caught by the test suite** (which passed, at
600–741 tests, throughout). They were caught by patterns that made no sense: a monotone curve
that should plateau, a metric moving the wrong way, a flat sweep that should trend, two arms
agreeing to four decimals, a rerun coming back byte-identical.

### The four (then five, then more) silent-wrong-number bugs

1. **Wrong units.** A KOLF baselines run used the atlas config's `zscore_against_ntc` while the
   model ran log1p; dividing by a near-zero batch SD blows up the scale. Signature: Wasserstein
   ~293,000–388,808, discrimination *exactly* 0.5000 for every arm, additive and
   nearest-neighbour agreeing to four decimals.
2. **Baseline scored on 89 easier genes.** `--target-genes` only filtered the multi-context
   branch, so the single-context path held out the last tenth of gene names *alphabetically* and
   scored 89 genes, not the 303, **with nothing in the output saying so**. This shape — baseline
   measured on an easier set than the model, silently — is the dangerous one for this project.
3. **Blank conditioning token.** `load_checkpoint` restored saved conditioning on every load,
   including when a new stage starts from old weights. §7.11.
4. **Missing STRING aliases.** Of the 303 held-out genes only 255 had a STRING vector; 48 (16%)
   had **none** — and it was gene-symbol **versioning**, not missing biology (CARS1 filed as CARS,
   CEP43 as FGFR1OP, CENATAC as CCDC84, ATP5MJ as ATP5MPL, ATP5MK as ATP5MD). So for one gene in
   six geneFlow had no gene knowledge at all, **and the STRING lookup that beat it read the same
   file**. "geneFlow ties a STRING lookup" was measured with one gene in six invisible to both.
5. **The missing intercept** in the bilinear arm. §8.2. Biologically the worst place to lose it:
   real knockdowns share a large common response (stress, cell-cycle arrest) on top of the
   gene-specific part.
6. **Pooled controls / dropped batch labels**, in three places. §8.1.
7. **X-Atlas controls.** The per-perturbation cap had applied to *controls* too — 200 control
   cells across 223 batches, so no usable within-batch controls and every X-Atlas effect would
   have fallen back to pooled. Then the replacement 20,000 cap was **global** and filled greedily
   in file order, so the first batches absorbed it all and only 15 of 109 batches carried 10+
   controls. **A global cap cannot produce per-batch coverage.** Caught twice only because the
   script prints *coverage* rather than the count it was aiming at.
8. **The GSE264667 decode bug** (HepG2 and Jurkat). Those files store `obs/gene` as **integer
   codes** with the names in one `obs/__categories/gene` list (anndata's pre-0.8 layout). Read as
   written it gives `'2393'` where `'non-targeting'` belongs, and **nothing downstream treats that
   as an error**: the control label simply matches no cell, so the builder differences each
   perturbation against whatever it finds and the job **finishes and reports numbers**. Fixed in
   `e494a56` — `_categorical` now follows the column's own `categories` reference, falls back to
   the `__categories` group, and raises `SystemExit` if codes reach past the names. Verified on
   the real file: 4,976 non-targeting cells of 145,473, 2,394 distinct targets.
   **The same bug is in `var` on that pair** (fixed in `41bbc4b`): `var/gene_name` is coded too,
   and `expressed_panel.py` wrote a panel of `'0', '1', '10', '100'` — **a valid gene list as far
   as the panel writer was concerned** — logging "wrote hepg2_expressed.json: 9615 genes" and
   surfacing one step later as "none of the panel's genes are in this file's var". **Rule: when a
   file has an `__categories` group, assume every integer column in it is coded and check, rather
   than fixing the one column that broke.**
9. **The STRING loader read the combined score from column 2.** Correct for `protein.links`,
   **wrong for `protein.links.detailed`**, where column 2 is the `neighborhood` channel and
   combined is last. Pointed at a detailed file it would have scored every edge by one channel —
   a sparse graph that looks like data, not like a bug. Now found by column name.
10. **The cell-eval2 flattener averaged every numeric column** of a long (perturbation, metric,
    value) table, so one run returned **one** number per arm instead of ten — an average over
    correlations, MSEs and Jaccard indices, sitting exactly where a score belongs and looking like
    the near-ties seen all day.
11. **The snapshot never isolated the library.** The cluster venv holds an editable install
    pinned to `/work3/s225191/geneflow2/code/src`, and the jobs' `PYTHONPATH=$CODE` could not
    override it because the package sits one directory deeper (`$CODE/src/geneflow`, not
    `$CODE/geneflow`). **So every `import geneflow` in every snapshot job resolved to the shared
    tree at whatever state the last rsync left it**, while the job's own self-check passed and
    made the isolation look real. Fixed to `PYTHONPATH=$CODE/src:$CODE:...` plus a startup check
    that prints `geneflow.__file__` and **exits non-zero** if it is not under `$CODE`.
    **Closed: PR 4's tables stand** — diffed rather than inferred. The main run's library is
    byte-identical to its commit; the coverage run (attributable to `78e6457`, not `1bba6f5`,
    which is a descendant that did not exist at submission) differs in exactly one file, in a
    fallback branch that never executes because both jobs pass the STRING info path explicitly.
12. **`--max-control-cells` is a ceiling, not an override.** The cap binds at *read* time, before
    the CLI value is consulted, so asking for *more* than the config's cap silently does nothing.
    **The worst kind of flag: one that appears to function whenever it is making things smaller.**
    This is why one thread's detection set read 10,000 controls and another's read 38,176. Fixed
    on the override path (`with_control_cap()`), not by changing the config default, which would
    have moved another thread's numbers silently.
13. **`np.load` on an `.npz` is lazy**, and `handle["emb"]` decompresses the whole array and
    returns a fresh copy **every time it is indexed**. The idiom used throughout this project —
    `{gene: handle["emb"][row] for row, gene in ...}` — therefore decompressed an 18,500-row array
    once per gene: measured **2,808× slower**, and it killed three jobs at 32, 64 and 96 GB with
    under 2 GB of data to hold. **Only `scripts/run_within_line.py` carried it** (an earlier note
    also naming `layer_matrix.py` was wrong). Fixed, with a test that wraps `np.load` and asserts
    exactly three fetches — a cost-only bug can be caught no other way.
14. **Two reporting faults in one graph run**, both in the output rather than the fit:
    `--split-half` takes no layers, so a 58-gene ceiling printed under a "narrowed panel" banner;
    and `graph_neighbour` reads the *graph*, never the layer embedding, so against two layers it
    printed the identical figure on both rows — including the combined-channel row, where it reads
    as a combined-channel result. Now labelled in the line and flagged in the JSON
    (`LAYER_INDEPENDENT_ARMS`), not suppressed.
15. **A vacuous test.** The reliability round-trip passed because the fixture had no batch labels,
    so the dict was empty and the test asserted only that a key existed. Now checks real values for
    a batched fixture *and* emptiness for an unbatched one. (Reliability was also written to the
    prepared-dataset file but never read back on load.)
16. **A `tail` in a command chain swallowed pytest's exit code**, so a failing test looked green.
    And a `grep` "confirming" a flag was matching the script's own docstring.
17. **The test count was misreported three times** (432, 655, 194) by reading progress dots off
    `tail -3` instead of pytest's summary line.
18. **A preflight check that compared `None` with `None` and passed while checking nothing.** It
    was fixed, and then verified by confirming it **refuses** the z-scored atlas pairing — not
    merely that the good case passes.

### What to do about it, operationally

- **Before trusting a check, ask what would make it fail.** Tests written after a fix prove
  nothing; break the fix and watch them fail.
- **Verify units, split, live conditioning tokens and coverage counts before quoting any number.**
  That is what the preflight gate is for.
- **An arm that cannot be built is now refused, not skipped with a warning.** A table missing an
  arm reads exactly like an arm that lost.
- **A combined layer, a narrowed panel and a fallback row each change the question being asked.**
  Put the covered-gene count on every row.

### Operational hazards that are not bugs but cost days

- **`/work3/.../code` is a shared mirror.** `sync.sh` rsyncs the Mac's *working tree* with
  `--delete`, and every thread resyncs before submitting, so one thread's in-progress edit was
  synced over another's submitted code while it pended. Jobs now run from a snapshot taken at
  submit time, built with `git archive <commit>` from the **committed** tree.
- **After any code change, write the file to the Mac tree too** (not only to /work3), or the next
  `submit.sh` undoes it. Check the file's mtime on /work3 before trusting a copy.
- **Just clone from GitHub**: `hpclogin1` can reach github.com and clone the private repo with no
  extra credentials. Do not do tar | xz | base64 | heredoc chunking.
- `submit.sh` injects settings after a `set -eu` line and **refuses a script with only `set -e`**.
- **anndata 0.14.0 breaks the h5ad loaders** (49 failures, `Accessing a group is done with bytes
  or str, not slice`). `requirements.lock` pins **0.12.19**. Do not let the pin drift.
- `runs/<line>/panel.json` is `{"genes": [...]}` and `data/layer_overlap_four.json` is
  `{"perturbations": [...], ...}` — neither is a bare JSON list, and `json.load(...)` straight into
  a `set()` silently gives you the **key names**, which looks like a panel of 1 or 4 genes rather
  than an error. Cost one failed job.
- **Memory sizing**: closed-form jobs use ~20.6 GB, not the 256 GB copied from a training
  template. `milan` starts jobs in ~13 seconds and has 1 TB / 64 cores.
- **DTU HPC support ticket #43595** (Sebastian): a job holding a GPU node without using the GPU.
  Checked across the whole account — **no job of these threads was on a GPU queue**; the last GPU
  submission was 27 Dec 15:39 to `gpuv100`, the parked flow runs. Most likely he profiled a flow
  training run during its numpy data-prep phase before it touched the GPU, which is expected and
  does not recur now flow is parked. Note the profile (`random_standard_normal` 25%,
  `pcg64_uint64` 11%, `dgemm` 13%) is *also* a close fingerprint of node2vec, which was running —
  but on `milan`, with no GPU requested, starting 40 s *after* the ticket. **Do not tell support
  "submitted to a GPU queue by mistake" — that is unsupported.** Say the work is all CPU on
  `milan` so they can rule it out, and ask for the job id and the time observed. A reply is still
  owed.

---

## 10. Decided and settled — do not reopen

- **PyTorch, not JAX.** CellFlow2 is not the base.
- **Genetic perturbation only, CRISPRi knockdown.** No drugs or compounds (which is why
  CellFlow2's compound machinery counts against it).
- **No batch corrector, ever.** Within-line batches handled by matching controls to the perturbed
  cells' own batch.
- **No custom STRING edge set.** Neighbour tokens and a GNN over STRING as shipped, channel-filtered.
- **Gene space stays intersection.**
- **Sequential transfer** (pretrain on public lines, fine-tune on KOLF), not joint training.
- **Every metric higher-is-better**; old-format files refused.
- **Primary panel is expressed-from-controls per line**; highly-variable is the comparison, full
  axis the control.
- **Primary benchmark framing is cross-line transfer** (X-Atlas is in stage one), with the
  knowledge-only definition kept reproducible.
- **Not submitting to the VCC.** Our scorer is the reported one.
- **Flow matching goes last.**
- **Scope narrowed to one line: K562 essential** (28 Dec 22:31, "lets select one and do the things
  and then move to the others"), prompted by the HPC ticket and his own "maybe we are over doing
  it?" — which was right: that day was 15 configurations × 8 lines × 3 panels × 3 graph
  restrictions × 3 strata × 4 frozen vectors, mostly control rather than result. The
  fifteen-configuration grids were **killed** on KOLF, HCT116, HEK293T, RPE1, HepG2 and Jurkat.
  H1 is the second line, not the first. Combinations come back only if a single layer shows
  something worth combining.
- **The paper layer becomes experiment metadata**, not embedded prose.
- **No union term in the panel** for induced-from-off genes; carry them as a named secondary
  readout.
- **Do not raise `max_cells_per_group` to get more cells** — that OOMed four times. Pseudobulk
  while streaming instead: the closed-form arms only ever see one mean effect per perturbation, so
  memory scales with ~11,688 perturbations, not 2.66M cells. (Dhruva's own point, 28 Dec, and it
  is right. All 2,659,209 KOLF cells now go in; 2,512,455 used, 94% against 7.5% under the cap;
  11,680 of 11,688 targets get an effect at median ~218 cells.)
- **Style**: short posts, fewer calls ("i feel like u talking a lot", "use less tokens pls").

---

## 11. Open

### Questions put to him and never answered
- All conditioning layers at once, vs cell-line context plus one gene layer, given few contexts.
- Per-gene literature embeddings as well as per-paper. (Default taken: skipped.)
- **AdaLN vs cross-attention** for the flow arm's conditioning (§3.6). This one matters and is
  cheap to answer.
- Whether each line gets a distinct **validation** split for selection, or only train + held-out.
  (Currently: only train + held-out. §8.3.)
- Whether the basis filename should be derived from the dataset set, making collisions
  impossible rather than merely caught. Left alone because it renames the artefact for every
  config.
- cell-eval2 counts question — now moot since he is not submitting, but the structural finding
  stands: a baseline fit in log1p space predicts **negative** values, which the counts path
  refuses, so a real submission needs count-space predictions from unnormalised data or the
  decoder. Not fixable with a formatting flag at the end.

### Measurement still owed
- **Re-report the five folds on properly differenced effects** before any 27 Dec figure goes in a
  methods section.
- **Split-half and the folds on the full-cell effect files.** Split-half at ~218 cells rather than
  ~50 is the number that says whether KOLF is measurable at all. (The full-cell files
  `kolf_effects_batch.npz` / `kolf_effects_channel.npz`, 174 MB each, were **orphaned** — a
  tree-wide search for `kolf_effects` returned nothing, because `run_effects_fit.py` takes the
  `.npz` path as its first *argument*. Keep the 50-cell runs as the reference point; the
  cell-count answer needs both ends.)
- **What batch matching actually costs the grid arms** — still unmeasured (§8.1).
- **The per-gene picture** on the layer grid: on what fraction of genes the informed arm beats the
  floor, and whether any gain is concentrated or spread thin. An average cannot tell those apart.
- **Spread metrics on K562 essential** — next in his order, and the first time the spread table is
  computed on a line other than H1.
- **No arm has ever been scored through the spread metrics** — only the controls.
- Regenerate H1's detection thresholds on all 38,176 control cells (§7.5).
- node2vec (deferred).
- Seed replication on the context-scaling curve (3 seeds per point, ~90 min GPU in one job);
  `context_scaling.py` has no `--seed`.
- Reply to DTU ticket #43595.

### Loose ends
- Two leftover tarballs at his repo root for him to delete: `.gf-snapshot.tgz`, `.gf-verify.tgz`
  (threads cannot delete in the connected folder).
- `configs/model/geneflow_two_stage.yaml` carries a **stale comment** claiming string64 "needs no
  alias table — the file is already symbol-keyed". True as far as it goes, but the 27 Dec symbol
  work showed 48 of 303 genes were missing anyway through HGNC *versioning*, and the fix was the
  **HGNC complete set**, not STRING's own `protein.aliases` (which is the same vintage as the
  embedding and recovered only 8 of 48). Coverage went 255 → 288 of 303 (255 direct, 33 via
  earlier symbols, 1 ambiguous, 14 genuinely absent under every HGNC name). The resolver
  **refuses ambiguous mappings rather than guessing**: across the HGNC table 86 previous symbols
  and 1,100 aliases are claimed by multiple current genes (ASP is an alias of seven), so without
  that rule the "fix" would have introduced worse bugs than it removed.
- The README's HPC section still wrongly describes `GENEFLOW_ENV` as a miniforge prefix and should
  point at `docs/hpc.md`.
- **One unreconciled count**: a 27 Dec run reported **277** covered genes where the symbol fix
  reported **288** of 303. Which intersection each is was asked for and never resolved. Both
  figures appear in this document; treat 277 as "covered in that scoring run" and 288 as "resolved
  by the symbol table", and check before quoting either as *the* coverage.

---

## 12. What comes next, in his order

1. **Spread metrics on K562 essential** (in flight as of 31 Dec).
2. **The flow arm** — own VAE, AdaLN, STRING first and alone, then each layer in turn (§3.6).
3. Then the other lines.

Standing judgement about where the science is: the correlation column is at or above the ~0.55
reproducibility limit and no longer separates methods; discrimination is saturated and separates
little; the calibrated metrics work on exactly the lines whose screens were curated; and the only
instrument that gives a generative model somewhere to win is the spread table, which is the
noisiest of the lot. **The honest shape of the report is a measurement study**: what this
benchmark can and cannot resolve, why a 640-parameter closed-form model wins, and what a screen
would have to look like for a knowledge layer — or a population model — to be measurable at all.

---

## 13. Pointers

**Project memory** (`/channel_private/`): `MEMORY.md` (the long chronological record) plus
`topics/` — `calibrated-metrics`, `cellflow2-review`, `dev-workflow`, `distributional-metrics`,
`flow-arm-design`, `induced-from-off-genes`, `layer-matrix-protocol`, `msc-thesis-ku`,
`replogle-and-gse264667-lines`, `results-2026-12-28`, `retrieval-and-lora-design`,
`screen-design-result`, `string-graph-arms`.

**Project files** (`/mnt/project-files/`): `calibration/calibrated-metrics-report.md`,
`induced-genes/induced-from-off-kolf.md`, `hpc.md`, three `2026-12-28-overnight-summary*.md`,
`architecture/` (flow chart, PNG/SVG/HTML), `sync-to-mac/` (scripts staged for his Mac),
`baselines-20261223/`, `geneflow-scaffold/`, `paper-methods/`.

**Explainer pages for him**: pipeline + conditioning diagrams
<https://claude.ai/artifact/8TUWYutrok1WASppgHdqMm>; arm-by-arm maths
<https://claude.ai/artifact/7RFWexeZD53guWpcii3t6t>; retrieval/LoRA design note
<https://claude.ai/artifact/JML8BGgNBsTLgmgVXh92Ly>.

**Running the tests from a thread**: the Mac's `.venv` is unusable from `device_bash` (a broken
symlink to a macOS interpreter) and the device VM has no torch, no pytest and no network. Tar the
tree in the VM, stage the tarball, run in the cloud container with
`PYTHONPATH=src python3 -m pytest tests -p no:cacheprovider`. Use plain `pytest`, not `-q`, or the
pass count is swallowed. Full recipe in `/channel_private/topics/dev-workflow.md`.

**Retrieval conditioning and LoRA** — designed, not built. Recommendation: build retrieval, treat
LoRA as optional. Retrieval is `NearestPerturbationBaseline` with the averaging removed, so the
baseline is the degenerate case of the same mechanism rather than a rival. LoRA was flagged as
probably not worth it: it bounds the **rank** of the update, not its **magnitude**, and L2 on
`(θ − θ_pretrained)` does the intended job in one line. The cheap diagnostic (full fine-tune, then
evaluate back on the donor lines) was run instead, and it found real forgetting — §7.11.
Full note: `/channel_private/topics/retrieval-and-lora-design.md`.
