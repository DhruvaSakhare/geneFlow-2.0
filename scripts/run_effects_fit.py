#!/usr/bin/env python
"""Score the closed-form arms against PREBUILT effects, so the cell count is a variable.

``scripts/build_effects.py`` streams the whole atlas and writes one mean effect per perturbation,
with a median of 218 cells behind each rather than the loader's ~50. Those files were orphaned:
nothing read them, so every scored number still came from the 50-cell path and the claim that more
cells is the lever was not true of any result. This is the consumer.

The arms need no change. An arm asks a population for ``mean_effect(key)``, and that is
``perturbed[key].mean(axis=0) - control[line].mean(axis=0)``. So a prebuilt effect is expressed
exactly by one perturbed row holding the effect and one control row of zeros:

    mean_effect(key) = effect - 0 = effect

No batch labels are attached, and that is correct rather than a shortcut: the differencing already
happened inside the builder, within batch, and attaching labels here would difference twice.

    python scripts/run_effects_fit.py effects.npz --target-genes held_out.json \
        --layers string=string64.npz --kinds mean_effect linear bilinear residual_bilinear
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geneflow.conditioning.graph import CLEAN_CHANNELS

#: Arms whose prediction does not read the layer embedding at all -- graph_neighbour reads the
#: GRAPH. Scored against several layers they print the same fit once per layer, and a reader
#: seeing that figure on the `string` row would take it for a combined-channel result. Labelled
#: rather than suppressed, because the row still belongs in each layer's table as the comparison.
LAYER_INDEPENDENT_ARMS = frozenset({"graph_neighbour"})
from geneflow.data.gene_lists import read_gene_list
from geneflow.models.predictor import ExperimentKey, PopulationData
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("run_effects_fit")

LINE = "prebuilt:effects"


def _population(
    effects: np.ndarray,
    targets: list[str],
    genes: list[str],
    baseline: np.ndarray | None = None,
) -> PopulationData:
    """One row per perturbation and one control row, so mean_effect returns the effect.

    With ``baseline`` None the control row is zeros, so each perturbed row IS its effect. With a
    baseline the control row is that profile and each perturbed row is baseline + effect. The
    effect, and so every arm's fit, is identical in both cases -- what differs is what a metric
    computed on whole profiles sees, since the baseline is shared by every perturbation.
    """
    control = (
        np.zeros((1, effects.shape[1]), dtype=np.float32)
        if baseline is None
        else baseline.astype(np.float32)[None, :]
    )
    shift = 0.0 if baseline is None else baseline.astype(np.float32)
    return PopulationData(
        control={LINE: control},
        perturbed={
            ExperimentKey(cell_line=LINE, target_gene=target): (
                effects[i].astype(np.float32) + shift
            )[None, :]
            for i, target in enumerate(targets)
        },
        feature_names=list(genes),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("effects", help="an .npz from scripts/build_effects.py")
    parser.add_argument("--target-genes", required=True, help="JSON list of held-out genes")
    parser.add_argument("--layers", nargs="+", required=True, help="NAME=PATH")
    parser.add_argument(
        "--kinds", nargs="+", default=["mean_effect", "linear", "bilinear", "residual_bilinear"]
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=0,
        help="drop perturbations with fewer cells behind their effect, to sweep the cell count "
        "on identical genes rather than by rebuilding at a different cap",
    )
    parser.add_argument(
        "--split-half",
        action="store_true",
        help="report the ceiling instead of fitting: how well one half of each perturbation's "
        "cells predicts the other half, under the same metric the arms are scored by. Needs an "
        "effects file built with --halves.",
    )
    parser.add_argument(
        "--with-baseline",
        action="store_true",
        help="put the stored control profile in the control row and add it to every perturbed "
        "row, instead of using a zero control. The effects are identical either way; what changes "
        "is what the metric sees, because a metric computed on whole expression profiles is partly "
        "measuring the baseline every perturbation shares. Run both to find out how much.",
    )
    parser.add_argument(
        "--max-train",
        type=int,
        default=0,
        help="cap the number of TRAINING perturbations, held-out set untouched. This tests the "
        "prediction that the layers and the mean response are substitutes: with thousands of "
        "perturbations the mean carries what a layer would say, so a layer should start to win "
        "only once training is scarce, as it is for H1 with 240 rows.",
    )
    parser.add_argument(
        "--ridge-grid",
        nargs="+",
        type=float,
        default=None,
        help="candidate penalties. With more than one, the penalty is chosen by an INNER "
        "cross-validation over the TRAINING perturbations only -- the held-out set is never "
        "scored at a penalty that was not already fixed. This exists because the penalty was "
        "fixed at 1 and never tuned, and concatenating layers changes the effective "
        "dimensionality, so one shared fixed penalty would not be neutral between an arm over 64 "
        "features and the same arm over a thousand.",
    )
    parser.add_argument(
        "--inner-folds",
        type=int,
        default=3,
        help="folds of the inner penalty selection, over training perturbations only",
    )
    parser.add_argument(
        "--arm-grid",
        action="append",
        default=None,
        metavar="ARM=V1,V2",
        help="repeatable; the penalty grid for ONE arm, overriding --ridge-grid. The arms do not "
        "share a parameter: the closed-form arms take a ridge penalty, graph_neighbour takes a "
        "shrinkage denominator in units of summed edge confidence, and a ridge grid is not a "
        "sensible shrinkage grid. Each arm's inner cross-validation runs over its own grid and "
        "scores only itself, so an arm with a single value costs no inner fits at all.",
    )
    parser.add_argument(
        "--string-links",
        default=None,
        help="STRING links file, for the graph arms. Pass the protein.links.DETAILED file when "
        "restricting channels.",
    )
    parser.add_argument("--string-info", default=None, help="STRING protein.info; found beside links")
    parser.add_argument(
        "--string-channels",
        nargs="+",
        default=list(CLEAN_CHANNELS),
        help="STRING evidence channels to keep. The default is experimental+database. This is NOT "
        "a tuning knob: text-mining is built from the literature and co-expression from public "
        "expression compendia, and the Perturb-seq atlases scored here are in both, so an edge "
        "resting on those channels can encode the measurement the model is asked to predict. "
        "Pass `combined` to use STRING's own combined score and accept that leak.",
    )
    parser.add_argument("--string-min-score", type=int, default=700)
    parser.add_argument(
        "--graph-expressed",
        default=None,
        help="an .npz from scripts/expressed_genes.py. Restricts the graph to genes DETECTED in "
        "the scored line's control cells, so neither message passing nor the neighbour average "
        "reaches a gene the cell type does not transcribe. Degree normalisation is recomputed "
        "inside the restricted graph, so a node's degree becomes its degree among expressed "
        "neighbours -- keeping the full-graph degrees would divide an expressed neighbourhood by a "
        "count including neighbours no longer there.",
    )
    parser.add_argument(
        "--graph-expressed-context",
        default=None,
        help="which context's detection rates to use, as dataset:line. Required with "
        "--graph-expressed when the file holds more than one.",
    )
    parser.add_argument(
        "--graph-min-detection",
        type=float,
        default=0.05,
        help="a gene counts as expressed above this fraction of control cells. 0.05 and 0.10 are "
        "the two worth reporting; per CELL is the wrong granularity, since at a few thousand UMIs "
        "most expressed genes read zero in any one cell.",
    )
    parser.add_argument(
        "--graph-hops",
        type=int,
        default=1,
        help="hops the graph_neighbour arm reaches. 2 is the cheap stand-in for message passing, "
        "and is worth having beside the GNN: if two hops closes the gap, depth rather than "
        "learning is what the network contributed.",
    )
    parser.add_argument(
        "--gnn-node-features",
        default="embedding",
        choices=["embedding", "learned"],
        help="what a GNN node starts as. 'embedding' seeds each node with its frozen vector from "
        "--layers, so the GNN is strictly the embedding plus propagation; 'learned' gives each "
        "node a free row, so the graph is the only thing carrying information between genes.",
    )
    parser.add_argument("--gnn-out-dim", type=int, default=64)
    parser.add_argument("--gnn-hidden-dim", type=int, default=64)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--gnn-dropout", type=float, default=0.1)
    parser.add_argument("--gnn-weight-decay", type=float, default=1e-2)
    parser.add_argument("--gnn-max-epochs", type=int, default=400)
    parser.add_argument("--gnn-patience", type=int, default=40)
    parser.add_argument(
        "--gnn-fold-seeds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="seed the GNN differently per fold, so the reported spread carries the variation "
        "from initialisation as well as from the training set. On by default because under-"
        "reporting a network's spread is the worse error. The closed-form arms are unaffected: "
        "their fit is deterministic and the seed reaches only the cell resampling.",
    )
    parser.add_argument(
        "--common-panel-across-layers",
        action="store_true",
        help="score every layer on the genes EVERY layer covers, instead of each on its own "
        "coverage. Without it a layer covering fewer of the held-out genes is scored partly on "
        "its fallback, so its deficit mixes 'this layer is worse' with 'this layer covers less' "
        "-- which is exactly what a combined-against-clean-channel comparison runs into, since "
        "restricting STRING to experimental+database drops nodes as well as edges. Genes outside "
        "the common panel are dropped from SCORING only; they stay out of training, so narrowing "
        "the panel can never move a held-out gene into the training set.",
    )
    parser.add_argument("--folds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    configure_logging()

    from geneflow.evaluation.report import run_baselines

    with np.load(args.effects, allow_pickle=False) as stored:
        effects = stored["effects"]
        targets = [str(t) for t in stored["targets"]]
        genes = [str(g) for g in stored["genes"]]
        n_cells = stored["n_cells"] if "n_cells" in stored.files else None
        n_batches = stored["n_batches"] if "n_batches" in stored.files else None
        # Loaded here, with everything else, so that --min-cells reindexes the halves along with
        # the effects. Loading them later would silently pair half-effects with the wrong genes.
        control_mean = (
            stored["control_mean"] if "control_mean" in stored.files else None
        )
        halves = (
            [stored["effects_half0"], stored["effects_half1"]]
            if "effects_half0" in stored.files
            else None
        )
    logger.info("%d effects over %d genes, from %s", len(targets), len(genes), args.effects)
    if n_cells is not None:
        logger.info(
            "cells behind each effect: median %d, min %d, max %d",
            int(np.median(n_cells)),
            int(n_cells.min()),
            int(n_cells.max()),
        )
    if n_batches is not None:
        logger.info("batches behind each effect: median %d", int(np.median(n_batches)))

    if args.min_cells and n_cells is not None:
        keep = np.flatnonzero(n_cells >= args.min_cells)
        if not len(keep):
            raise SystemExit(
                f"no perturbation has {args.min_cells} cells behind it; the most any has is "
                f"{int(n_cells.max())}"
            )
        logger.info(
            "keeping %d of %d perturbations with at least %d cells",
            len(keep),
            len(targets),
            args.min_cells,
        )
        effects, targets = effects[keep], [targets[i] for i in keep]
        n_cells = n_cells[keep]
        if halves is not None:
            halves = [half[keep] for half in halves]

    held_out_preview = set(read_gene_list(args.target_genes) or [])
    graph = None
    graph_kinds = (
        [k for k in args.kinds if k.startswith("graph_")]
        if not args.split_half or args.common_panel_across_layers
        else []
    )
    if graph_kinds:
        if not args.string_links:
            raise SystemExit(
                f"{graph_kinds} need --string-links; the graph is an external asset and building "
                "one from the embedding would be the thing these arms exist to test against"
            )
        from geneflow.conditioning.graph import load_string_graph

        channels = (
            None
            if list(args.string_channels) == ["combined"]
            else tuple(args.string_channels)
        )
        # Loaded once for the whole run. Reparsing STRING costs minutes, and with five folds and
        # an inner selection it would be parsed dozens of times.
        graph = load_string_graph(
            args.string_links,
            min_score=args.string_min_score,
            info_path=args.string_info,
            channels=channels,
        )
        logger.info(
            "graph: %d nodes, %d edges, channels %s at or above %d",
            graph.n_genes,
            graph.n_edges,
            "combined" if channels is None else "+".join(channels),
            args.string_min_score,
        )
        if args.graph_expressed:
            with np.load(args.graph_expressed, allow_pickle=False) as stored:
                contexts = [k[len("rate__"):] for k in stored.files if k.startswith("rate__")]
                if not contexts:
                    raise SystemExit(
                        f"{args.graph_expressed} holds no rate__<context> array; build it with "
                        "scripts/expressed_genes.py. It holds "
                        f"{sorted(stored.files)}."
                    )
                context = args.graph_expressed_context or (
                    contexts[0] if len(contexts) == 1 else None
                )
                if context is None:
                    raise SystemExit(
                        f"{args.graph_expressed} holds {len(contexts)} contexts {sorted(contexts)};"
                        " name one with --graph-expressed-context rather than letting the run pick."
                    )
                if context not in contexts:
                    raise SystemExit(
                        f"{context!r} is not in {args.graph_expressed}; it holds "
                        f"{sorted(contexts)}"
                    )
                axis = [str(g) for g in stored["genes"]]
                rate = stored[f"rate__{context}"]
                n_cells_seen = (
                    int(stored[f"cells__{context}"][0])
                    if f"cells__{context}" in stored.files
                    else -1
                )
            expressed = {
                gene for gene, r in zip(axis, rate, strict=True) if r > args.graph_min_detection
            }
            before = (graph.n_genes, graph.n_edges)
            graph = graph.restrict_to(expressed)
            logger.info(
                "graph restricted to %s: %d of %d genes detected in more than %.0f%% of %d "
                "control cells; %d -> %d nodes (%.1f%%), %d -> %d edges (%.1f%%)",
                context,
                len(expressed),
                len(axis),
                100 * args.graph_min_detection,
                n_cells_seen,
                before[0],
                graph.n_genes,
                100 * graph.n_genes / before[0],
                before[1],
                graph.n_edges,
                100 * graph.n_edges / max(before[1], 1),
            )
            missing = [t for t in sorted(held_out_preview) if t not in expressed]
            if missing:
                # A knocked-down gene is normally expressed by construction -- you cannot knock
                # down what is not transcribed -- so a scored gene failing this is worth seeing
                # rather than silently losing its node.
                logger.warning(
                    "%d of the held-out genes are NOT detected above the threshold and have lost "
                    "their node: %s",
                    len(missing),
                    ", ".join(missing[:12]),
                )

    layers: dict[str, dict[str, np.ndarray]] = {}
    # --split-half measures the data against itself and reads no features, so it needs no layer
    # file -- unless the panel is being narrowed to what the layers cover, where the ceiling has
    # to be computed on the same genes the arms are scored on.
    needed = not args.split_half or args.common_panel_across_layers
    for item in args.layers if needed else []:
        if "=" not in item:
            raise SystemExit(f"--layers takes NAME=PATH, got {item!r}")
        name, _, path = item.partition("=")
        # The same keys the grid reads: emb, genes, and the have mask. The mask is not optional --
        # a row where have is False carries a placeholder, and including it would hand the arms a
        # vector of zeros as though the gene had a measured feature. I guessed "features" and
        # "embeddings" first and the run died on the KeyError, which was the cheap outcome.
        with np.load(path, allow_pickle=False) as stored:
            missing = [k for k in ("emb", "genes", "have") if k not in stored.files]
            if missing:
                raise SystemExit(
                    f"{path} is missing {missing}; it holds {stored.files}. A layer file carries "
                    "emb, genes and have."
                )
            vectors = stored["emb"]
            layers[name] = {
                str(gene): vectors[row]
                for row, (gene, ok) in enumerate(
                    zip(stored["genes"], stored["have"], strict=True)
                )
                if ok
            }
        logger.info(
            "layer %s: %d genes with features of %d rows, %d dims",
            name,
            len(layers[name]),
            len(vectors),
            vectors.shape[1],
        )

    # read_gene_list, not json.loads: the held-out file is an object with the list under
    # "perturbations", and reading its KEYS as gene names is a run over the wrong genes. That is
    # the mistake this reader exists to prevent, and I made it anyway -- the run only failed
    # loudly because none of the four keys happened to be a real target.
    held_out = set(read_gene_list(args.target_genes) or [])
    if not held_out:
        raise SystemExit(f"{args.target_genes} holds no gene list")
    test_names = [t for t in targets if t in held_out]
    train_names = [t for t in targets if t not in held_out]
    if not test_names:
        raise SystemExit(
            f"none of {len(held_out)} held-out genes has an effect in this file; its targets look "
            f"like {targets[:3]}"
        )
    if not train_names:
        raise SystemExit(
            f"every one of the {len(test_names)} perturbations left is held out, so there is "
            "nothing to train on. A --min-cells threshold narrows the pool before the split, so a "
            "high one can remove the training side entirely."
        )
    logger.info("%d held out, %d for training", len(test_names), len(train_names))

    if args.common_panel_across_layers and len(layers) > 1:
        common = set.intersection(*(set(f) for f in layers.values()))
        narrowed = [t for t in test_names if t in common]
        if not narrowed:
            raise SystemExit(
                f"no held-out gene is covered by all {len(layers)} layers, so there is no panel "
                "on which they can be compared. Drop a layer rather than scoring them on "
                "different genes."
            )
        logger.info(
            "common panel: %d of %d held-out genes covered by every layer (%s). The %d dropped "
            "stay out of training too.",
            len(narrowed),
            len(test_names),
            ", ".join(f"{n} {sum(1 for t in test_names if t in f)}" for n, f in layers.items()),
            len(test_names) - len(narrowed),
        )
        test_names = narrowed

    if args.split_half:
        if halves is None:
            raise SystemExit(
                f"{args.effects} holds no halves; rebuild it with --halves. Splitting the stored "
                "effect here would compare it with itself and report a ceiling of 1."
            )
        first, second = halves
        # test_names, not held_out: --common-panel-across-layers narrows the scored set, and a
        # ceiling computed over the WIDER held-out list would not be the ceiling of the table it
        # is quoted beside. The previous run printed a 58-gene ceiling under a banner saying
        # "narrowed panel" for exactly this reason.
        scored = set(test_names)
        rows = [i for i, t in enumerate(targets) if t in scored]
        usable = [
            i
            for i in rows
            if np.all(np.isfinite(first[i])) and np.all(np.isfinite(second[i]))
        ]
        if not usable:
            raise SystemExit("no held-out perturbation has both halves measurable")
        per_gene = [
            float(np.corrcoef(first[i], second[i])[0, 1])
            for i in usable
            if np.std(first[i]) > 0 and np.std(second[i]) > 0
        ]
        ceiling = float(np.mean(per_gene))
        print(
            f"\nsplit-half ceiling on {len(per_gene)} of {len(rows)} held-out perturbations: "
            f"{ceiling:.4f}"
        )
        if n_cells is not None:
            behind = n_cells[usable]
            print(
                f"cells behind each half: about {int(np.median(behind)) // 2}, "
                f"from {int(np.median(behind))} per perturbation"
            )
        if args.out:
            Path(args.out).write_text(
                json.dumps(
                    {
                        "effects": str(args.effects),
                        "split_half": ceiling,
                        "n_scored": len(per_gene),
                        "median_cells": (
                            int(np.median(n_cells[usable])) if n_cells is not None else None
                        ),
                        "min_cells": args.min_cells,
                    },
                    indent=2,
                )
            )
        return 0

    if args.max_train and len(train_names) > args.max_train:
        # Drawn at random rather than taken from the front: the targets are in alphabetical order,
        # so the first N would share gene-name prefixes and with them whatever the layers encode
        # about related families.
        chosen = np.random.default_rng(args.seed).permutation(len(train_names))[: args.max_train]
        train_names = [train_names[i] for i in sorted(chosen)]
        logger.info("training set capped to %d perturbations", len(train_names))

    index = {t: i for i, t in enumerate(targets)}
    baseline = None
    if args.with_baseline:
        if control_mean is None:
            raise SystemExit(
                f"{args.effects} stores no control_mean; rebuild it so the baseline can be put "
                "back, rather than approximating it from the effects."
            )
        baseline = control_mean
        logger.info(
            "baseline restored: control profile with mean %.3f over %d genes",
            float(np.mean(baseline)),
            len(baseline),
        )
    def _folds(names: list[str]) -> list[list[str]]:
        """Training subsets, leaving out one fold of PERTURBATIONS each time.

        The fit's unit is the perturbation, so a fold leaves out rows rather than cells. The spread
        across folds measures how much the answer depends on which training perturbations were
        seen -- not the noise in the held-out target, which is shared by every arm and largely
        cancels when arms are compared on the same genes.
        """
        if args.folds <= 1:
            return [names]
        slots = np.random.default_rng(args.seed).permutation(len(names)) % args.folds
        return [
            [n for n, slot in zip(names, slots, strict=True) if slot != fold]
            for fold in range(args.folds)
        ]

    per_arm_grid: dict[str, list[float]] = {}
    for item in args.arm_grid or []:
        if "=" not in item:
            raise SystemExit(f"--arm-grid takes ARM=V1,V2, got {item!r}")
        arm, _, values = item.partition("=")
        if arm not in args.kinds:
            raise SystemExit(
                f"--arm-grid names {arm!r}, which is not in --kinds {list(args.kinds)}"
            )
        per_arm_grid[arm] = [float(v) for v in values.split(",") if v.strip()]
        if not per_arm_grid[arm]:
            raise SystemExit(f"--arm-grid for {arm!r} is empty")

    def _grid_for(arm: str) -> list[float]:
        return per_arm_grid.get(arm, list(args.ridge_grid or [1.0]))

    def _cfg(penalty: float, fold: int = 0) -> dict[str, dict[str, object]]:
        """Arm options at one penalty. The bilinear arm calls it `ridge`, the linear one `alpha`,
        and they are the same quantity: the coefficient on the identity added to the Gram. The
        graph arms do NOT share that parameter -- graph_neighbour's is a shrinkage denominator and
        the GNN's is a weight decay fixed by --gnn-weight-decay -- which is why each arm selects
        over its own grid."""
        return {
            "bilinear": {"fallback": "bias", "ridge": float(penalty)},
            "linear": {"fallback": "global", "alpha": float(penalty)},
            "mean_effect": {"per_line": True},
            "graph_neighbour": {
                "graph": graph,
                "tau": float(penalty),
                "hops": args.graph_hops,
            },
            "graph_net": {
                "graph": graph,
                "node_features": args.gnn_node_features,
                "out_dim": args.gnn_out_dim,
                "hidden_dim": args.gnn_hidden_dim,
                "n_layers": args.gnn_layers,
                "dropout": args.gnn_dropout,
                "weight_decay": args.gnn_weight_decay,
                "max_epochs": args.gnn_max_epochs,
                "patience": args.gnn_patience,
                "seed": args.seed + (fold if args.gnn_fold_seeds else 0),
            },
        }

    def _score(
        fit_names: list[str],
        score_names: list[str],
        features: dict[str, np.ndarray],
        penalty: float,
        kinds: tuple[str, ...] | None = None,
        fold: int = 0,
    ) -> dict[str, float]:
        """delta_pearson per arm, fitting on one set of perturbations and scoring on another.

        ``kinds`` narrows which arms are built, so an inner selection over one arm's grid does not
        pay to fit the others. Per-arm results are unchanged by the narrowing: each arm is fitted
        on the same rows from the same features at the same penalty either way.
        """
        scored = run_baselines(
            _population(
                effects[[index[t] for t in fit_names]], fit_names, genes, baseline
            ),
            _population(
                effects[[index[t] for t in score_names]], score_names, genes, baseline
            ),
            LINE,
            cfg=_cfg(penalty, fold),
            gene_features=features,
            kinds=tuple(kinds if kinds is not None else args.kinds),
            target_genes=sorted(score_names),
            n_cells=1,
            top_k=50,
            seed=args.seed,
        )
        out = {
            arm: float(metrics.get("delta_pearson", np.nan))
            for arm, metrics in scored.items()
        }
        del scored
        return out

    def _select_penalty(
        pool: list[str], features: dict[str, np.ndarray], fold: int = 0
    ) -> dict[str, float]:
        """Choose each arm's penalty by cross-validation INSIDE ``pool``.

        ``pool`` is the fold's training perturbations and nothing else, so no held-out effect
        enters the choice. Returns one penalty per arm: the arms have different effective
        dimensionalities at the same feature width -- the bilinear one regularises a rank-10
        basis as well as the embedding -- so forcing them to share a value would hand one of them
        a penalty chosen for the other. Each arm selects over its OWN grid and is scored alone,
        which is also what keeps a trained arm out of the other arms' inner fits.
        """
        slots = np.random.default_rng(args.seed + 991).permutation(len(pool)) % args.inner_folds
        chosen: dict[str, float] = {}
        for arm in args.kinds:
            grid = _grid_for(arm)
            if len(grid) == 1:
                chosen[arm] = float(grid[0])
                continue
            scores: dict[float, float] = {}
            for penalty in grid:
                values: list[float] = []
                for inner in range(args.inner_folds):
                    fit_names = [n for n, s_ in zip(pool, slots, strict=True) if s_ != inner]
                    score_names = [n for n, s_ in zip(pool, slots, strict=True) if s_ == inner]
                    if len(fit_names) < 2 or not score_names:
                        continue
                    value = _score(
                        fit_names, score_names, features, penalty, kinds=(arm,), fold=fold
                    ).get(arm)
                    if value is not None:
                        values.append(value)
                if values and np.isfinite(np.mean(values)):
                    scores[penalty] = float(np.mean(values))
            chosen[arm] = max(scores, key=scores.get) if scores else float(grid[0])
        return chosen

    results: dict[str, dict] = {}
    for name, features in layers.items():
        covered = sum(1 for t in test_names if t in features)
        logger.info("%s covers %d of %d held-out genes", name, covered, len(test_names))
        per_fold: dict[str, list[float]] = {}
        picked: dict[str, list[float]] = {}
        for fold_number, fold_names in enumerate(_folds(train_names)):
            # Selected inside the fold, not once over all of the training rows: a penalty chosen
            # on rows that a later fold does not see would make the fold spread understate how
            # much the answer depends on the training set, which is the one thing it measures.
            penalties = _select_penalty(fold_names, features, fold=fold_number)
            for arm, value in penalties.items():
                picked.setdefault(arm, []).append(value)
            # One call per distinct penalty, each reporting only the arms that chose it.
            for penalty in sorted(set(penalties.values())):
                wanted = [a for a, p_ in penalties.items() if p_ == penalty]
                scored = _score(
                    fold_names, test_names, features, penalty, kinds=tuple(wanted), fold=fold_number
                )
                for arm in wanted:
                    if arm in scored:
                        per_fold.setdefault(arm, []).append(scored[arm])
        # An arm that could not be built is skipped with a warning by run_baselines, which would
        # leave it out of the table -- and a table missing an arm reads exactly like an arm that
        # lost. Refuse instead.
        absent = [k for k in args.kinds if k not in per_fold]
        if absent:
            raise SystemExit(
                f"these arms produced no score on layer {name!r}: {absent}. They were skipped "
                "rather than failing, which usually means a missing asset -- a graph arm with no "
                "--string-links, or a feature-based arm whose layer covers nothing. Fix the "
                "asset; do not report the table without them."
            )
        for arm, values in per_fold.items():
            spread = float(np.std(values)) if len(values) > 1 else float("nan")
            chosen = picked.get(arm, [])
            where = (
                f" penalty {np.mean(chosen):g}"
                + (f" (varies {min(chosen):g}-{max(chosen):g})" if len(set(chosen)) > 1 else "")
                if chosen
                else ""
            )
            note = (
                "  [reads the graph, not this embedding -- same fit under every layer]"
                if arm in LAYER_INDEPENDENT_ARMS
                else ""
            )
            print(
                f"{name:>20} | {arm}: delta_pearson={np.mean(values):.4f} "
                f"+/- {spread:.4f} over {len(values)} folds{where}{note}"
            )
        results[name] = {
            arm: {
                "delta_pearson": float(np.mean(v)),
                "fold_sd": float(np.std(v)) if len(v) > 1 else None,
                "n_folds": len(v),
                "penalty_mean": float(np.mean(picked[arm])) if picked.get(arm) else None,
                "penalty_per_fold": [float(x) for x in picked.get(arm, [])],
                "layer_independent": arm in LAYER_INDEPENDENT_ARMS,
            }
            for arm, v in per_fold.items()
        }
        results[name]["_coverage"] = {
            "held_out_covered": covered,
            "held_out_total": len(test_names),
            "layer_genes": len(features),
            "dims": int(next(iter(features.values())).shape[0]) if features else 0,
        }

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "effects": str(args.effects),
                    "min_cells": args.min_cells,
                    "with_baseline": args.with_baseline,
                    "n_held_out": len(test_names),
                    "median_cells": int(np.median(n_cells)) if n_cells is not None else None,
                    "results": results,
                },
                indent=2,
            )
        )
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
