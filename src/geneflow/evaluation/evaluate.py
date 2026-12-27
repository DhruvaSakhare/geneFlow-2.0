"""Evaluation entry points."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from geneflow.data.splits import SplitSpec
from geneflow.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from geneflow.utils.config import Config

logger = get_logger(__name__)


def evaluate_context(
    checkpoint: str | Path,
    cfg: Config,
    cell_line: str,
    target_genes: list[str] | None = None,
    n_cells: int | None = None,
    max_perturbations: int | None = None,
    seed: int | None = None,
) -> dict[str, float]:
    """Evaluate a trained model on one held-out cell line.

    For each target gene, transports that line's control cells, decodes them, and compares the
    predicted population with the observed one.

    Args:
        checkpoint: Path to the trained checkpoint.
        cfg: The config the model was trained with.
        cell_line: The held-out line.
        target_genes: Which perturbations to score; ``None`` scores every one available in that
            line.

    Returns:
        Metric name to value, averaged over target genes.

    Raises:
        FileNotFoundError: If the checkpoint or the cached latent basis is missing. The basis is
            not optional and not refittable here: it defines the coordinates the checkpoint's
            weights were trained in, so a fresh one would score the model in a space it has never
            seen. Failing by name beats reporting a number that means nothing.
    """
    import numpy as np
    import torch

    from geneflow.data.loaders import (
        dataset_feature_axis,
        latent_basis_path,
        load_population,
    )
    from geneflow.data.registry import specs_from_config
    from geneflow.encoders.pca import PCAEncoder
    from geneflow.evaluation.report import score_predictor
    from geneflow.models.predictor import GeneFlowPredictor
    from geneflow.models.sampler import FlowSampler
    from geneflow.training.trainer import Trainer, build_assembler

    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"no checkpoint at {checkpoint}")

    basis_path = latent_basis_path(cfg)
    if not basis_path.exists():
        raise FileNotFoundError(
            f"no cached latent basis at {basis_path}. The checkpoint's weights describe that "
            "basis's coordinates; fitting a new one here would score the model in a space it was "
            "never trained in."
        )

    # The gene axis is the run's, as it is in training, and the panel is whatever the basis was
    # fitted over — read from the basis itself rather than reselected, since reselecting on this
    # context's own cells would give the encoder columns in the wrong order.
    run_seed = int(cfg.get("train", {}).get("seed", 0)) if seed is None else int(seed)
    specs = specs_from_config(cfg)
    gene_space = _shared_axis(specs)
    latent_dim = int(cfg.get("model", {}).get("latent_space", {}).get("pca", {}).get(
        "latent_dim", 128
    ))
    encoder = PCAEncoder(latent_dim=latent_dim)
    encoder.load_weights(basis_path)
    panel = list(getattr(encoder, "gene_names", []) or gene_space)

    spec = _spec_for_context(specs, cell_line)
    population = load_population(
        spec,
        contexts=[cell_line],
        target_genes=target_genes,
        gene_space=dataset_feature_axis(spec) if len(specs) == 1 else gene_space,
    )
    population = _restrict(population, panel)

    # Populations are keyed by the namespaced context ("pubs:D"), as they are in training, and
    # so is the conditioning the checkpoint was fitted with. Scoring under the bare name would
    # find no control population and condition on an unknown line.
    bare = cell_line.split(":", 1)[-1]
    matches = [name for name in population.cell_lines if name.split(":", 1)[-1] == bare]
    if not matches:
        raise KeyError(
            f"loaded no context matching {cell_line!r}; got {population.cell_lines}"
        )
    context_key = matches[0]

    genes = sorted({key.target_gene for key in population.perturbed})
    if target_genes:
        genes = [gene for gene in genes if gene in set(target_genes)]
    if max_perturbations is not None and len(genes) > max_perturbations:
        # Sampled, not truncated: the gene axis is alphabetical, so taking the first N would score
        # one end of the alphabet, and gene families cluster by name.
        rng = np.random.default_rng(run_seed)
        genes = sorted(rng.choice(genes, size=max_perturbations, replace=False).tolist())
        logger.info("scoring a sample of %d perturbations", len(genes))
    if not genes:
        raise ValueError(
            f"context {context_key!r} carries none of the requested perturbations; nothing to score"
        )

    # The conditioning is restored BEFORE the field is built, not after: a layer that learns its
    # width (CellEmbeddingContext) has width 0 until it is fitted, and build_velocity_field sizes
    # the field's per-layer projections from those widths. Refitting instead of restoring would
    # standardise the field's inputs differently from training — every prediction changes and
    # nothing raises.
    assembler = build_assembler(cfg)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False).get("conditioning")
    if not saved:
        raise ValueError(
            f"{checkpoint} carries no conditioning state, so the token layout the weights were "
            "trained against cannot be reproduced. Checkpoints written before conditioning was "
            "persisted can only be evaluated by refitting on the exact training contexts; "
            "retraining is cheaper and honest."
        )
    assembler.load_state_dict(saved)

    trainer = Trainer.from_config(cfg, assembler=assembler, device=None)
    trainer.load_checkpoint(
        checkpoint, load_optimizer=False, load_state=False, load_rng=False
    )
    trainer.matcher.eval()

    sampler_cfg = dict(cfg.get("model", {}).get("sampler", {}) or {})
    sampler = FlowSampler(
        trainer.matcher.field,
        n_steps=int(sampler_cfg.get("n_steps", 50)),
        method=str(sampler_cfg.get("method", "midpoint")),
    )

    def encode(counts):
        # Onto the trainer's device, not the CPU default. The field and the conditioning both live
        # on trainer.device, so a CPU latent here fails only where a GPU is present — a local
        # CPU-only smoke test cannot catch it.
        return torch.as_tensor(encoder.encode(counts, panel), dtype=torch.float32).to(
            trainer.device
        )

    def decode(latents):
        return encoder.decode(latents.detach().cpu().numpy())

    predictor = GeneFlowPredictor(
        sampler=sampler,
        # Through the trainer's own builder, not assembler.assemble: the cross-attention field
        # takes one token per layer (assemble_blocks + field.tokenize) and only the FiLM variant
        # takes the flat vector. Calling the wrong one here would score a different architecture
        # from the one that was trained.
        conditioning=lambda line, gene: trainer.build_conditioning([line], [gene]).cond,
        encode=encode,
        decode=decode,
        seed=run_seed,
    )

    logger.info(
        "evaluating %s on %s over %d perturbations, %d-gene panel",
        checkpoint.name,
        context_key,
        len(genes),
        len(panel),
    )
    # ``fit=False``: geneFlow's fit is a no-op, and passing the evaluation population as a
    # training set would read as a leak even though nothing is fitted from it.
    return score_predictor(
        predictor,
        population,
        population,
        context_key,
        target_genes=genes,
        fit=False,
        n_cells=n_cells,
        top_k=int(cfg.get("eval", {}).get("top_k_de", 100)),
        seed=run_seed,
    )


def _shared_axis(specs) -> list[str]:
    from geneflow.data.harmonise import GeneSpacePolicy, build_gene_space
    from geneflow.data.loaders import dataset_feature_axis

    space = build_gene_space(
        {spec.name: dataset_feature_axis(spec) for spec in specs},
        policy=GeneSpacePolicy.INTERSECTION,
    )
    return list(space.genes)


def _spec_for_context(specs, cell_line: str):
    bare = cell_line.split(":", 1)[-1]
    for spec in specs:
        if any(context.split(":", 1)[-1] == bare for context in spec.contexts):
            return spec
    raise KeyError(
        f"no configured dataset carries context {cell_line!r}; the config has "
        f"{[c for spec in specs for c in spec.contexts]}"
    )


def _restrict(population, panel: list[str]):
    from geneflow.data.loaders import _restrict_to_panel  # noqa: PLC2701

    axis = list(population.feature_names or [])
    if axis == panel:
        return population
    return _restrict_to_panel(population, axis, panel)



def evaluate_split(
    checkpoint: str | Path, cfg: Config, split: SplitSpec
) -> dict[str, dict[str, float]]:
    """Evaluate on every test line in a split, keyed by line."""
    return {
        line: evaluate_context(checkpoint, cfg, line) for line in split.test_lines
    }


def ablate_conditioning(
    checkpoint: str | Path,
    cfg: Config,
    cell_line: str,
    blocks: list[str],
) -> dict[str, dict[str, float]]:
    """Re-evaluate with each named conditioning layer masked in turn.

    A **screen**, not a result. No retraining is needed, so it is cheap enough to run on every
    checkpoint, but a masked token is an input the trained model never saw: part of any drop is
    distribution shift rather than lost information. Use it to order the layers before spending
    cluster time; the reported contributions come from
    :mod:`geneflow.evaluation.ablation`, which retrains without the layer.
    """
    raise NotImplementedError
