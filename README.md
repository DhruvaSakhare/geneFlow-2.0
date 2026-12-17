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
    Encoder  ── single-cell foundation model (UCE / Arc SE-600M)
        │       maps cells into a shared latent space, independent of
        │       which genes each dataset measured
        ▼
      z_0 ──────────── latent conditional flow matching ───────────► z_1
                 velocity field v_θ(z, t, c), integrated t: 0 → 1
                               ▲
                               │ conditioning c
             ┌─────────────────┴─────────────────┐
     cell-line context                     target gene
   • cell embeddings                   • STRING interactome embedding
   • TF activity (decoupleR            • GO terms
     over CollecTRI, from the          • DepMap co-dependency
     line's own control cells)         • ESM-C sequence
        │
        ▼
    Decoder  ── latent back to expression
        │
        ▼
predicted knocked-down cells (cells x genes)
```

- **Encode.** A single-cell foundation model maps control cells into a shared latent space, so
  datasets with different gene panels become comparable.
- **Flow.** Conditional flow matching learns a velocity field that transports the control
  population onto the perturbed population. Sampling integrates the field from a control cell.
- **Cell-line context.** The flow is conditioned on cell embeddings and transcription-factor
  activities inferred with decoupleR over the CollecTRI network from the line's control cells.
- **Target gene.** Knowledge layers, led by the STRING interactome embedding, plus GO terms,
  DepMap co-dependency and ESM-C sequence.
- **Decode.** A decoder maps the transported latents back to expression.

## Layout

```
src/geneflow/
  data/          Perturb-seq loading, preprocessing, context-held-out splits
  encoders/      foundation-model encoders (UCE, SE-600M) and the expression decoder
  conditioning/  cell-line context and target-gene knowledge layers -> conditioning vector c
  models/        velocity field network, flow matching objective, ODE sampler
  training/      training loop, losses, checkpointing
  evaluation/    held-out-context metrics and evaluation entry point
  utils/         config loading, seeding, logging
configs/         data / model / training YAML configs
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
geneflow train    --config configs/train/default.yaml
geneflow evaluate --config configs/train/default.yaml --checkpoint checkpoints/last.pt
geneflow predict  --config configs/train/default.yaml --checkpoint checkpoints/last.pt \
                  --controls path/to/controls.h5ad --target-gene SMARCA5 --out predictions.h5ad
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
