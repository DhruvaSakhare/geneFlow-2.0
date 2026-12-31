"""Building a predictor from a run config, so the baselines are selected the same way as geneFlow.

``model.kind`` in the config decides what a run trains and evaluates. Everything downstream — the
splits, the requests, the prediction file, the cell-eval2 command — is identical whichever it is.
That is the point: a floor measured through a different pipeline is not a floor.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from geneflow.baselines.additive import AdditiveEffectBaseline, LinearEffectBaseline
from geneflow.baselines.bilinear import BilinearPredictor
from geneflow.baselines.control_mean import ControlMeanBaseline
from geneflow.baselines.mean_effect import MeanEffectBaseline
from geneflow.baselines.neighbour import GeneSimilarity, NearestPerturbationBaseline
from geneflow.models.predictor import GeneFlowPredictor, PerturbationPredictor

#: Everything ``model.kind`` accepts.
MODEL_KINDS = (
    "geneflow",
    "control_mean",
    # Between control_mean and additive: predicts an effect, but the same one for every gene.
    "mean_effect",
    "additive",
    "linear",
    "bilinear",
    # Dhruva's residual form of each: the mean effect as an explicit unpenalised term, with the
    # knowledge layer fitted on what is left. Not equivalent to the plain arm with an intercept,
    # because a penalty shrinks the whole solution including the part reproducing the mean.
    "residual_linear",
    "residual_bilinear",
    "nearest_neighbour",
    # The graph itself, against a frozen embedding of the same graph. Both read their GeneGraph
    # out of their own config block under "graph", because the graph is an external asset that
    # takes minutes to parse and must be loaded once per run rather than once per fold.
    "graph_neighbour",
    "graph_net",
)

#: The baselines alone, for sweeps that run the floor on every fold.
BASELINE_KINDS = tuple(kind for kind in MODEL_KINDS if kind != "geneflow")


def build_baseline(
    kind: str,
    cfg: Mapping[str, Any] | None = None,
    gene_features: Mapping[str, np.ndarray] | None = None,
    similarity: GeneSimilarity | None = None,
    seed: int = 0,
) -> PerturbationPredictor:
    """Construct one baseline from the ``baseline`` config block.

    Args:
        kind: One of :data:`BASELINE_KINDS`.
        cfg: The ``baseline`` block of the run config. Each baseline reads its own sub-block;
            ``clip_min`` is read from the top of the block, since it follows from the data's
            units rather than from the model.
        gene_features: ``{gene: vector}`` for ``"linear"``, and for ``"nearest_neighbour"`` with
            ``similarity: features``. These come from a conditioning source, which needs its
            external asset on disk.
        similarity: A ready :class:`~geneflow.baselines.neighbour.GeneSimilarity`, overriding
            whatever the config names.
        seed: Seed, so a baseline's resampling is reproducible across folds like the model's.
    """
    if kind not in BASELINE_KINDS:
        raise ValueError(f"unknown baseline {kind!r}; expected one of {BASELINE_KINDS}")
    block = dict(cfg or {})
    clip_min = block.get("clip_min")
    options = dict(block.get(kind, {}) or {})

    if kind == "control_mean":
        return ControlMeanBaseline(mode=options.get("mode", "cells"), seed=seed)

    if kind == "mean_effect":
        return MeanEffectBaseline(per_line=bool(options.get("per_line", False)), seed=seed)

    if kind == "additive":
        return AdditiveEffectBaseline(
            pool=options.get("pool", "mean"),
            shrinkage=options.get("shrinkage", 0.0),
            fallback=options.get("fallback", "global"),
            clip_min=clip_min,
            seed=seed,
        )

    if kind in ("residual_linear", "residual_bilinear"):
        from geneflow.baselines.residual import ResidualBaseline, effect_by_target_gene

        inner_kind = kind.removeprefix("residual_")
        inner = build_baseline(
            inner_kind,
            # The inner arm reads its OWN block, so residual_linear and linear share a penalty
            # setting rather than silently diverging. The residual block may override it.
            {inner_kind: {**dict(options), **dict((cfg or {}).get(inner_kind, {}))}},
            gene_features=gene_features,
            similarity=similarity,
            seed=seed,
        )
        return ResidualBaseline(
            inner,
            effect_by_target_gene,  # both inner arms key effect_for by gene symbol
            per_line=bool(options.get("per_line", True)),
            seed=seed,
        )

    if kind == "linear":
        if gene_features is None:
            raise ValueError(
                "the linear baseline needs gene_features=; build them from a conditioning "
                f"source such as {options.get('features', 'esmc')!r} and pass them in"
            )
        model = LinearEffectBaseline(
            alpha=options.get("alpha", 1.0),
            standardise=options.get("standardise", True),
            fallback=options.get("fallback", "global"),
            clip_min=clip_min,
            seed=seed,
        )
        model.gene_features = {
            gene: np.asarray(vector, dtype=np.float64).reshape(-1)
            for gene, vector in gene_features.items()
        }
        return model

    if kind == "bilinear":
        if gene_features is None:
            raise ValueError(
                "the bilinear baseline needs gene_features=; it regresses effects onto the gene "
                "embedding, so with no embedding there is nothing to regress on"
            )
        return BilinearPredictor(
            gene_features=gene_features,
            rank=int(options.get("rank", 10)),
            ridge=float(options.get("ridge", 1.0)),
            basis=options.get("basis", "pca"),
            fallback=options.get("fallback", "error"),
            seed=seed,
        )

    if kind in ("graph_neighbour", "graph_net"):
        from geneflow.conditioning.graph import GeneGraph

        graph = options.get("graph")
        if not isinstance(graph, GeneGraph):
            raise ValueError(
                f"the {kind} baseline needs a GeneGraph under cfg[{kind!r}]['graph']; load it "
                "once with geneflow.conditioning.graph.load_string_graph and pass the object, "
                "since reparsing STRING per fold costs minutes a fold"
            )
        if kind == "graph_neighbour":
            from geneflow.baselines.graph import GraphNeighbourPredictor

            return GraphNeighbourPredictor(
                graph=graph,
                tau=float(options.get("tau", 1.0)),
                hops=int(options.get("hops", 1)),
                seed=seed,
            )
        from geneflow.baselines.graph import GraphNetPredictor

        node_features = options.get("node_features", "embedding")
        return GraphNetPredictor(
            graph=graph,
            gene_features=gene_features if node_features == "embedding" else None,
            node_features=node_features,
            rank=int(options.get("rank", 10)),
            hidden_dim=int(options.get("hidden_dim", 64)),
            out_dim=int(options.get("out_dim", 64)),
            n_layers=int(options.get("n_layers", 2)),
            dropout=float(options.get("dropout", 0.1)),
            weight_decay=float(options.get("weight_decay", 1e-2)),
            max_epochs=int(options.get("max_epochs", 400)),
            patience=int(options.get("patience", 40)),
            val_fraction=float(options.get("val_fraction", 0.2)),
            lr=float(options.get("lr", 3e-3)),
            # A trained arm's own seed may be set per fold, so that the fold spread carries the
            # variation from initialisation as well as from the training set. The closed-form
            # arms are unaffected either way: their fit is deterministic and the seed reaches
            # only the cell resampling.
            seed=int(options.get("seed", seed)),
        )

    source = options.get("similarity", "effect")
    if similarity is None and source == "features":
        if gene_features is None:
            raise ValueError(
                "nearest_neighbour with similarity: features needs gene_features=, or a ready "
                "GeneSimilarity"
            )
        similarity = GeneSimilarity.from_vectors(gene_features)
    if similarity is None and source == "graph":
        raise ValueError(
            "nearest_neighbour with similarity: graph needs a GeneSimilarity built from the "
            "STRING or CollecTRI graph; load it with geneflow.conditioning.graph and pass "
            "GeneSimilarity.from_graph(graph)"
        )
    return NearestPerturbationBaseline(
        similarity=similarity if similarity is not None else source,
        k=options.get("k", 1),
        weighting=options.get("weighting", "similarity"),
        exclude_self=options.get("exclude_self", True),
        min_similarity=options.get("min_similarity"),
        fallback=options.get("fallback", "global"),
        clip_min=clip_min,
        pool=options.get("pool", "mean"),
        seed=seed,
    )


def build_predictor(
    cfg: Mapping[str, Any],
    field: Any | None = None,
    conditioning: Callable[[str, str], Any] | None = None,
    encode: Callable[[np.ndarray], Any] | None = None,
    decode: Callable[[Any], np.ndarray] | None = None,
    gene_features: Mapping[str, np.ndarray] | None = None,
    similarity: GeneSimilarity | None = None,
    seed: int = 0,
) -> PerturbationPredictor:
    """Build whichever predictor ``cfg['model']['kind']`` names.

    For ``"geneflow"``, ``field`` and ``conditioning`` are required: the trained velocity field
    comes from a checkpoint, not from a config. The baselines need nothing but their config block,
    except where they read a knowledge layer, which is an external asset.
    """
    model_cfg = dict(cfg.get("model", {}) or {})
    kind = model_cfg.get("kind", "geneflow")
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown model.kind {kind!r}; expected one of {MODEL_KINDS}")

    if kind != "geneflow":
        return build_baseline(
            kind,
            cfg.get("baseline", {}),
            gene_features=gene_features,
            similarity=similarity,
            seed=seed,
        )

    if field is None or conditioning is None:
        raise ValueError(
            "model.kind is 'geneflow', so pass the trained velocity field and a conditioning "
            "callable; load them from a checkpoint first"
        )
    from geneflow.models.sampler import FlowSampler

    sampling = dict(model_cfg.get("sampling", {}) or {})
    sampler = FlowSampler(
        field,
        n_steps=sampling.get("n_steps", 50),
        method=sampling.get("method", "midpoint"),
    )
    return GeneFlowPredictor(
        sampler, conditioning=conditioning, encode=encode, decode=decode, seed=seed
    )
