#!/usr/bin/env python
"""Build one STRING graph per cell line, pruned to what that line actually expresses.

This answers two questions in one pass, because both need the same control cells:

1. **How much does the graph shrink per line?** If pruning removes almost nothing, a per-line
   graph is the same graph five times over and the whole arm is pointless. If it removes a lot,
   the pruned-versus-full comparison is a real test of whether cellular context changes which
   interactions matter -- which the project currently asserts rather than tests.
2. **Does the detection threshold matter?** If 5% and 10% give near-identical topologies, it
   should not become a swept hyperparameter. Better to know that before sweeping it.

The pruning rule is a detection rate over a line's **control** cells: keep a gene if it is
detected in more than `--min-detection` of them. Per cell would be the wrong granularity --
at a few thousand UMIs most genuinely expressed genes read zero in any given cell, so deleting a
node whenever one cell shows no counts mostly deletes nodes for want of sequencing depth, and the
model would learn depth. Pooling thousands of control cells averages dropout out and leaves a real
statement about the context. Controls only, because a perturbed cell's expression is what we are
trying to predict.

STRING symbols go through the same HGNC resolver the embedding uses, with the same refusal on
ambiguous mappings. A graph built by guessing at symbols would put today's symbol bug somewhere
far harder to see: a wrong symbol is a wrong edge, and nothing downstream would complain.

    python scripts/build_line_graphs.py --config configs/data/two_stage.yaml \
        --links /work3/s225191/vcc/data/string/9606.protein.links.v12.0.txt.gz \
        --hgnc /work3/s225191/vcc/data/string/hgnc_complete_set.txt \
        --out /work3/s225191/geneflow2/data/line_graphs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geneflow.utils.config import load_config
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("line_graphs")


def _context_key(dataset: str, line: str) -> str:
    """``dataset:line``, without doubling a prefix the line already carries.

    `load_populations` namespaces a context as ``dataset:line`` for a multi-line dataset, but a
    single-line config can arrive with the line ALREADY namespaced. Prefixing unconditionally then
    produced ``vcc2025:vcc2025:H1``, and a --context filter naming the real key matched nothing --
    which is how a job died 101 seconds in after reading all three h5ads correctly.
    """
    return line if line.startswith(f"{dataset}:") else f"{dataset}:{line}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--links", required=True, help="STRING protein.links file")
    parser.add_argument("--info", default=None, help="STRING protein.info; found beside links")
    parser.add_argument("--hgnc", default=None, help="hgnc_complete_set.txt for symbol mapping")
    parser.add_argument("--min-score", type=int, default=700)
    parser.add_argument(
        "--min-detection",
        type=float,
        nargs="+",
        default=[0.05, 0.10],
        help="fractions of control cells a gene must be detected in; each is reported",
    )
    parser.add_argument("--max-control-cells", type=int, default=20000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    configure_logging()

    from geneflow.conditioning.graph import load_string_graph
    from geneflow.conditioning.symbols import SymbolResolver
    from geneflow.data.loaders import _shared_gene_space, load_populations
    from geneflow.data.registry import specs_from_config

    cfg = load_config(args.config)
    specs = specs_from_config(cfg)

    # `load_populations`' second argument is the gene space, not the config. Every context has to
    # land on one axis or the graphs are not comparable, so the shared intersection is computed
    # once here. `_shared_gene_space` is private, but it is the function the loaders themselves
    # use, and reimplementing the intersection is how axes quietly drift apart.
    gene_space = _shared_gene_space(specs)
    logger.info("shared gene space: %d genes across %d datasets", len(gene_space), len(specs))
    populations = load_populations(specs, gene_space=gene_space)
    axis: list[str] | None = None
    detection: dict[str, np.ndarray] = {}
    for name, data in populations.items():
        for line, control in data.control.items():
            matrix = np.asarray(control)
            if matrix.shape[0] > args.max_control_cells:
                matrix = matrix[: args.max_control_cells]
            # Detection rate, not mean expression: "is this protein here at all".
            detection[_context_key(name, line)] = (matrix > 0).mean(axis=0)
            logger.info("%s:%s -- %d control cells", name, line, matrix.shape[0])
        axis = axis or list(data.feature_names or [])

    if not detection:
        raise SystemExit("no control cells found, so no detection rate can be computed")
    if not axis:
        raise SystemExit(
            "the populations carry no gene names, so graph nodes cannot be matched to genes"
        )

    resolver = SymbolResolver.from_hgnc(args.hgnc) if args.hgnc else None
    if resolver is None:
        logger.warning(
            "no --hgnc given: STRING symbols will only match genes already named the same way, "
            "which cost us 48 of 303 genes on the embedding"
        )

    full = load_string_graph(
        args.links,
        gene_names=axis,
        min_score=args.min_score,
        info_path=args.info,
        resolver=resolver,
    )
    index = {gene: i for i, gene in enumerate(full.gene_names)}
    edges = full.edge_index.numpy()
    print(f"\nfull STRING graph on the shared axis: {full.n_genes} nodes, {full.n_edges} edges")

    report: dict[str, object] = {
        "full": {"nodes": int(full.n_genes), "edges": int(full.n_edges)},
        "min_score": args.min_score,
        "lines": {},
    }

    for threshold in args.min_detection:
        print(f"\n--- detection threshold {threshold:.0%} ---")
        print(f"{'context':28s}{'nodes':>9s}{'kept':>8s}{'edges':>10s}{'kept':>8s}")
        for context, rates in sorted(detection.items()):
            expressed = np.zeros(full.n_genes, dtype=bool)
            for gene, rate in zip(axis, rates, strict=False):
                row = index.get(gene)
                if row is not None and rate > threshold:
                    expressed[row] = True
            keep_edge = expressed[edges[0]] & expressed[edges[1]]
            n_nodes, n_edges = int(expressed.sum()), int(keep_edge.sum())
            print(
                f"{context:28s}{n_nodes:9d}{n_nodes / full.n_genes:8.1%}"
                f"{n_edges:10d}{n_edges / full.n_edges:8.1%}"
            )
            lines = report["lines"]
            assert isinstance(lines, dict)
            lines.setdefault(context, {})[f"{threshold}"] = {
                "nodes": n_nodes,
                "edges": n_edges,
            }

    # Whether the thresholds actually differ, which decides if this is worth sweeping.
    if len(args.min_detection) > 1:
        lines = report["lines"]
        assert isinstance(lines, dict)
        first, last = f"{args.min_detection[0]}", f"{args.min_detection[-1]}"
        print(f"\nnode overlap between the {first} and {last} graphs, per context:")
        for context, by_threshold in sorted(lines.items()):
            a, b = by_threshold[first]["nodes"], by_threshold[last]["nodes"]
            print(f"  {context:28s} {a:7d} -> {b:7d}  ({b / a:.1%} retained)")
        print(
            "\nNear-identical counts mean the threshold is not worth sweeping. They do not prove\n"
            "the same genes were kept, only that as many were; the saved graphs settle that."
        )

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(f"\nwrote {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
