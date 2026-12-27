# geneFlow 2.0

**Predicting CRISPRi responses in unseen cell contexts with conditional flow matching.**

MSc Bioinformatics project, DTU, in collaboration with MONA. Built for the 2026 Virtual Cell Challenge.

## Problem

The challenge asks for the transcriptional response to a CRISPRi knockdown in a cell context that
was never seen during training, given only that context's unperturbed (control) expression.

Perturbations themselves are plentiful — public Perturb-seq atlases cover thousands of target
genes. What is scarce is *cellular context*: we train on seven cell lines (K562, HCT116, HEK293T,
Jurkat, RPE1, HepG2, H1), 255–2,161 perturbations each, ~7,800 in total. Anything the model learns
about how a response changes between contexts rests on those seven examples.

Two observations motivate the design:

1. Unperturbed cells from different lines sit far apart in expression space — the contexts have no
   near neighbours — while perturbation *effects* largely overlap across lines.
2. Transfer between cell lines carries perturbation-specific signal, not a shared stress response,
   and it improves steadily with every additional donor line.

## Approach

Rather than regressing a mean expression shift, geneFlow predicts the **whole population** of
knocked-down cells from a context's control cells, by learning a transport map in a latent space.

```
control cells (cells x genes)
        │
        ▼
    Encoder  ── one of three latent spaces, swapped by config:
        │         PCA  |  foundation model (UCE / SE-600M)  |  our own VAE
        ▼
      z_0 ──────────── latent conditional flow matching ───────────► z_1
                 velocity field v_θ(z, t, c), integrated t: 0 → 1
                               ▲
                   cross-attention over the information layers
          ┌────────┬────────┬───┴────┬───────┬────────┬────────┬───────┐
       cell      TF       SPACE     GNN     GO    DepMap   ESM-C   paper
     embedding  activity  (frozen) (learned)                            (per dataset)
        │
        ▼
    Decoder  ── latent back to expression
        │
        ▼
predicted knocked-down cells (cells x genes)
```

### Three latent spaces, one flow

Which latent space the flow runs in is `model.latent_space.kind`, not a code change, because
comparing them is the first experiment:

| kind | invertible | fitted on our data | what it tests |
|---|---|---|---|
| `pca` | yes, in closed form | yes | whether a linear baseline is already enough |
| `foundation` | no — needs the learned decoder | no, frozen | whether pretraining on large atlases transfers |
| `vae` | yes | yes | whether a latent space learned on our own seven lines beats both |

PCA is the control. If flow matching in PCA space matches flow matching in a foundation-model
space, the foundation model is not earning its keep and the write-up should say so. The VAE is
ours: a plain scVI-style encoder with a negative-binomial decoder, trained on the training lines
only. All three reconstruct the same gene panel, so reconstruction error is comparable.

Both PCA and the VAE are fitted on training lines only. Fitting either on the held-out line
would leak the unseen context the project is about.

### Conditioning by cross-attention

Each information layer is its own token. The cell state is the query, the layers are the keys
and values, and every block of the velocity field attends over them.

That is not decoration. It is what makes the comparison askable:

- **A layer can be removed without reshaping the model.** Dropping SPACE masks one token; the
  weights and shapes are untouched. With a concatenated vector, removing a layer changes the
  input width and every weight downstream of it, so the ablated model is a different model.
- **Coverage is explicit.** SPACE, GO, DepMap and ESM-C each miss a different slice of target
  genes. A missing annotation is a masked token, so the model never has to guess whether a zero
  means "no annotation" or "an embedding that happens to be zero".
- **Attention weights come out for free**, per cell and per time step. They are a *readout, not
  an attribution*: they say where the model looked, not how much the answer depended on it. See
  below.

A FiLM variant over the concatenated vector is kept as the control
(`model.velocity_field.conditioning: film`).

### The source paper as a layer

One further token describes neither a cell line nor a gene but the *experiment*: an LLM text
embedding of the publication that produced each dataset. CRISPRi system, guide library, MOI,
day of harvest, sequencing depth, batch structure — all of it shapes the response we predict and
none of it is in the count matrix. Training spans datasets from different labs, so this is the
token that can say two populations differ because the protocols differed.

- Text lives in `data/papers/`: a committed `manifest.yaml` saying which paper produced which
  cell lines, and uncommitted per-section text files it points at (papers are copyrighted).
- The encoder is pluggable and recorded — `hashing` (deterministic, dependency-free, for CI and
  for testing the pipeline, never for a reported result), `sentence_transformers` (a local
  model, the default on the cluster), `voyage` (API). Long text is chunked, embedded, mean-pooled
  and L2-normalised, and every vector is cached under a key that includes the encoder's
  signature, so two encoders can never mix.
- A dataset whose paper text has not been collected yet gets a masked token, the same
  degradation as a missing GO annotation, so the layer can be declared before the text exists.

```bash
geneflow embed-papers --config configs/train/default.yaml          # build the cache
python scripts/embed_papers.py --manifest data/papers/manifest.yaml \
    --backend sentence_transformers --model pritamdeka/S-PubMedBert-MS-MARCO
```

Read its ablation conservatively. With one token per paper the layer has as many distinct values
as we have papers, so under leave-one-cell-line-out it is close to an indicator for the held-out
context: a gain can be the model recognising which dataset it is looking at rather than using
anything the literature says. It is honest context for calibrating across protocols, and that is
how the write-up should frame it.

### The interactome, twice

The interactome occupies two slots on purpose, and the difference between them is the
experiment:

- **SPACE** — the STRING team's own protein embeddings, combining the network with sequence.
  Frozen, pretrained, and never fitted to anything of ours.
- **GNN** — message passing over the same STRING graph (or CollecTRI, where direction carries
  the regulation), trained with the flow matching loss, so the gene representation is shaped by
  what actually helps predict the response.

Same network, one representation fixed in advance and one learned against the task. Ablating
them against each other says whether learning the gene representation buys anything over a good
pretrained one. Hub genes are damped by a symmetric normalisation, or a target gene's embedding
becomes mostly a readout of how well studied its neighbours are.

### Measuring what a layer is worth

Neither the attention weights nor test-time masking answers this, and the repository is laid out
so the distinction is hard to lose:

| method | what it tells you | status |
|---|---|---|
| attention weights | where the model looked | hint |
| masking a token at eval | how the trained model reacts to losing an input it never saw — part of the drop is distribution shift | screen |
| **retraining without the layer** | what a model without that layer can do | **the result** |

So the plan is: train the full model on all seven folds, then remove one layer at a time and
retrain on the same data, the same folds and the same seeds. Leave-one-out answers "what is lost
without this layer"; note that where layers are redundant — SPACE, the GNN, GO and DepMap all
read overlapping biology — it understates them, because the others cover the gap.
`mode: add_one_in` gives the complementary reading.

```bash
geneflow ablate --config configs/train/default.yaml --dry-run   # 63 runs; look first
geneflow ablate --config configs/train/default.yaml             # write the plan
sh scripts/ablate.sh                                            # submit it (ARM=full to stop after step one)
```

The sweep is config-driven on purpose: every run shares the config, the splits and the per-fold
seed, so a difference between two runs is the layer and nothing else. Results land in a table
keyed by layer set and held-out line, and contributions are only reported for folds where both
arms finished.

## Two datasets, two questions

| dataset | contexts | split | the question it answers |
|---|---|---|---|
| seven-line Perturb-seq | K562, HEK293T, HCT116, Jurkat, RPE1, H1, HepG2 | leave one **cell line** out | a known knockdown in an **unseen context** |
| KOLF2.1J iPSC atlas | one iPSC line | hold out **perturbations** | an **unseen knockdown** in a known context |

KOLF2.1J is the dataset the flow matching is tested on first, before the thesis data lands:
~2.5M cells, 11,739 genes targeted, median ~5,000 UMIs per cell, harvested day 6 over three
batches. Only **1,332 perturbations clear ten DEGs**, and that filtered subset is selectable
(`data.filter.min_degs`) rather than hard-coded, because what counts as a real effect is a
choice the write-up has to defend. Batch handling is the atlas's own: every cell is z-scored
against the non-targeting controls of **its own batch**, so a batch effect hitting controls and
perturbed cells alike cancels.

Because it is a single line, leave-one-cell-line-out does not apply to it — there is no second
context to hold out. The two splits are different types (`ContextHeldOutSplit` and
`HeldOutPerturbationSplit`) rather than one type with a flag, so a result from one cannot be
reported as the other by accident.

Raw KOLF2.1J data goes through the paper's corresponding author rather than a public
repository, so nothing here downloads it; `configs/data/kolf21j.yaml` describes the expected
layout. Code: [y-doctor/KOLF2.1J_Perturbation_Cell_Atlas](https://github.com/y-doctor/KOLF2.1J_Perturbation_Cell_Atlas).

## Baselines

Three of them, in `geneflow.baselines`, selected with `model.kind` in a run config or
`--model-kind` on the command line. They exist to make the main result falsifiable: each removes
something geneFlow claims to need.

| `model.kind` | What it does | What it removes |
| --- | --- | --- |
| `control_mean` | returns the context's control cells unchanged | the perturbation |
| `additive` | adds the target gene's mean effect, pooled over the donor lines that measured it | the cellular context |
| `linear` | ridge from a knowledge-layer embedding of the gene onto its effect | the context, and any gene that was perturbed in training |
| `nearest_neighbour` | borrows the effect of the *k* most similar training perturbations | the model, keeping only the gene-similarity premise |

`control_mean` is a high floor and worth reading carefully: most of the transcriptome is
unchanged by one knockdown, so it scores well on anything measuring whether the predicted
*population* matches the observed one, while its predicted effect is exactly zero and it sits at
chance on perturbation discrimination. **Any population-level score it matches is a score that
says nothing about perturbation response.**

`additive` is the one geneFlow has to beat. Under leave-one-cell-line-out the target gene *was*
knocked down in the donor lines, so carrying its average effect across contexts needs no model of
context at all. If the conditioned velocity field does not clearly beat that, the cell-line
conditioning is not earning its place.

`nearest_neighbour`'s similarity source is a config choice, because each answers a different
question: `effect` (observed effects in the training data — the strongest neighbour, but it can
only place a gene that was itself measured), `features` (cosine over knowledge-layer embeddings,
the floor for the gene-knowledge layers), `graph` (STRING or CollecTRI adjacency weighted by edge
confidence, the floor for the GNN layer). By default the gene is excluded from its own neighbour
list; leaving it in collapses this baseline into `additive`.

```bash
geneflow evaluate --config configs/train/baseline.yaml --model-kind additive \
    --held-out-line HepG2
```

They are not trained with gradients, so `geneflow train` has nothing to do for them and there is
no checkpoint; they are fitted inside the evaluation call, in seconds, which is cheap enough to
rerun on every fold of every ablation.

The point is that nothing else about the run changes. geneFlow and all four baselines implement
`geneflow.models.predictor.PerturbationPredictor`, are fitted on the same `PopulationData`
restricted to the training side of the same split, and are scored through the same
`geneflow.evaluation.predictions.evaluate_predictor` into the same cell-eval2 invocation. A floor
measured through a pipeline of its own is not a floor.

## Evaluation

Development metrics live in `geneflow.evaluation.metrics` and are cheap enough to watch while
training. **They are not the result.** The reported numbers come from Arc Institute's
[cell-eval2](https://github.com/ArcInstitute/cell-eval2) under its `vcc2026` preset, which is
what the challenge actually scores:

```bash
cell-eval2 run -ap pred.h5ad -ar real.h5ad --preset vcc2026 \
    --pert-col target_gene --control non-targeting -o out/
```

`geneflow.evaluation.cell_eval` writes predictions in that format and checks, before writing,
the two rules that bite on anything this model produces:

- **Fractional counts.** cell-eval2's `validate_input` refuses fractional values declared as
  `counts`, and our decoder emits expected counts, which are fractional by construction.
  `prepare_counts` makes the choice explicit — Poisson `sample` (keeps the population spread,
  adds sampling noise to the mean), `round` (no noise, understates the spread), or `none` (then
  do not declare `counts`). It will not pick for you.
- **At least 50 cells per perturbation on both sides**, or cell-eval2 skips that perturbation's
  cell-level checks. How many control cells we transport is our own choice, so falling below it
  is self-inflicted.

What their README does not settle — var naming, whether var order must match, per-cell versus
pseudobulk — is listed in `CELL_EVAL_UNVERIFIED` rather than guessed at. Confirm those against
their `docs/` before trusting a submission.

## Layout

```
src/geneflow/
  data/          loading, preprocessing, and both split strategies
  encoders/      the three latent spaces (PCA, UCE/SE-600M, our VAE) and the expression decoder
  conditioning/  cell-line context, target-gene knowledge and source-paper layers -> tokens
  models/        velocity field (cross-attention and FiLM), flow matching objective, ODE sampler,
                 and the predictor interface geneFlow and the baselines share
  baselines/     control mean, additive and linear effects, nearest-perturbation transfer
  training/      training loop, losses, checkpointing
  evaluation/    development metrics, prediction assembly, the ablation sweep, cell-eval2 adapter
  utils/         config loading, seeding, logging
configs/         data (perturb_seq, kolf21j) / model (geneflow_base, baselines) / training
scripts/         cluster submission templates and the offline embedding jobs
tests/           unit tests for the flow matching maths, conditioning and data plumbing
```

The repository is `geneFlow-2.0`; the importable package inside it is `geneflow`.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,conditioning]"
```

## Use

```bash
geneflow train    --config configs/train/default.yaml --latent-space pca
geneflow evaluate --config configs/train/default.yaml --checkpoint checkpoints/last.pt
geneflow predict  --config configs/train/default.yaml --checkpoint checkpoints/last.pt \
                  --controls path/to/controls.h5ad --target-gene SMARCA5 --out predictions.h5ad
geneflow evaluate --config configs/train/baseline.yaml --model-kind additive
```

## Running on HPC

Training is meant to run on the cluster, not locally. `scripts/` holds LSF submission
templates for DTU GBAR (`bsub`), plus a SLURM variant for clusters that use `sbatch`.

```bash
bsub < scripts/encode.sh          # one-off: cache foundation-model latents per line
bsub < scripts/train.sh           # single fold (held-out line from $HELD_OUT_LINE)
sh scripts/sweep_folds.sh         # all seven leave-one-cell-line-out folds
```

The scripts read `GENEFLOW_ENV` (conda prefix, default `/work3/$USER/miniforge3`),
`GENEFLOW_WORK` (scratch for checkpoints) and `HELD_OUT_LINE`, so nothing machine
specific is hard-coded. Checkpoints and latents go to scratch, never into the repo.

## Status

Scaffold. The interfaces and the flow matching core are in place; encoders, knowledge layers and
the data pipeline are skeletons with defined contracts and are marked `NotImplementedError` where
real resources (foundation-model weights, STRING/GO/DepMap/ESM-C assets, Perturb-seq atlases) still
need wiring up. No results here are measured.

The baselines are an exception and are fully implemented: given populations, they fit and
predict for real. What they still need is the loader that turns an `.h5ad` into a
`PopulationData`, which is the same piece geneFlow is waiting on.

## Data

Raw Perturb-seq data, foundation-model weights and knowledge-base dumps are **not** in this
repository. `data/` is gitignored; see `configs/data/perturb_seq.yaml` for the expected paths.

## Prior work

geneFlow 1.0 ran deterministic flow matching directly in 4,721-dimensional log1p
expression space on H1 alone, conditioned on ESM-2 sequence embeddings. It beat the
cell-mean baseline on DES and perturbation discrimination but lost on Pearson r and
pseudobulk MAE. Two lessons carried into 2.0: condition on more than sequence, and
penalise pseudobulk error directly rather than hoping the transport gets it right.

## License

MIT.
