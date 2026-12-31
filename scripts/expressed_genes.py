#!/usr/bin/env python
"""Detection rate per gene over a line's CONTROL cells, for pruning the graph to that line.

Dhruva's point, and it is a real one: the STRING graph is the same 11,551 nodes whichever line is
being fitted, so both message passing and the neighbour average pull in genes the cell type does
not transcribe. An edge to a gene that is not expressed there cannot stand for a functional
relationship in that line -- it only dilutes the neighbourhood.

What this writes is the input to that pruning: the fraction of control cells in which each gene is
detected at all. Controls, because a perturbed cell's expression is the thing being predicted, and
detection rather than mean expression, because the question is "is this protein present here",
not "how much of it".

PER LINE, NOT PER CELL. At a few thousand UMIs most genuinely expressed genes read zero in any one
cell, so a per-cell rule mostly deletes nodes for want of sequencing depth and the model would
learn depth. Pooling thousands of control cells averages dropout out and leaves a statement about
the cell type. (Dhruva proposed per cell first and agreed to per line on 27 Dec; soft per-cell
gating -- keep every node, weight it by that cell's expression -- is the follow-up if this helps.)

    python scripts/expressed_genes.py --config configs/data/two_stage.yaml \\
        --context vcc2025:H1 --out /work3/s225191/geneflow2/data/h1_detection.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geneflow.utils.config import load_config
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("expressed_genes")


def _context_key(dataset: str, line: str) -> str:
    """``dataset:line``, without doubling a prefix the line already carries.

    `load_populations` namespaces a context as ``dataset:line`` for a multi-line dataset, but a
    single-line config can arrive with the line ALREADY namespaced. Prefixing unconditionally then
    produced ``vcc2025:vcc2025:H1``, and a --context filter naming the real key matched nothing --
    which is how a job died 101 seconds in after reading all three h5ads correctly.
    """
    return line if line.startswith(f"{dataset}:") else f"{dataset}:{line}"


def check_cell_counts(counts: dict[str, int], minimum: int) -> str | None:
    """The refusal message when a context used fewer control cells than the job demanded.

    A capped sample reads exactly like a full one in the output file -- a detection rate is a
    detection rate whether it came from 10,000 cells or 38,176 -- so the only place the sample
    size can be enforced is here, against a number the caller states. `h1_detection.npz` was
    written from 10,000 of H1's 38,176 control cells for a week, and a negative finding was
    nearly reported on it, because nothing asked.
    """
    if minimum <= 0:
        return None
    short = {c: n for c, n in counts.items() if n < minimum}
    if not short:
        return None
    return (
        f"--require-min-cells {minimum} not met: "
        + ", ".join(f"{c} used {n} control cells" for c, n in sorted(short.items()))
        + ". Raise the config's read.max_control_cells for this context, or lower the requirement "
        "deliberately; writing the file anyway would hide the sample size inside a number that "
        "looks like a detection rate."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--context",
        default=None,
        help="only this context, named dataset:line. Omit to write every context in the config.",
    )
    parser.add_argument("--max-control-cells", type=int, default=20000)
    parser.add_argument(
        "--require-min-cells",
        type=int,
        default=0,
        help=(
            "fail unless every written context used at least this many control cells. A capped "
            "sample reads exactly like a full one in the output file, so a job that means to use "
            "the whole control set has to be able to say so and be refused when it does not get "
            "it: h1_detection.npz was written from 10,000 cells of 38,176 for a week before "
            "anyone noticed, because nothing checked."
        ),
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    configure_logging()

    from geneflow.data.loaders import _shared_gene_space, load_populations
    from geneflow.data.registry import specs_from_config, with_control_cap

    cfg = load_config(args.config)
    # Before the load, not after: the cap binds while reading, so a value applied to the
    # returned matrix could only shrink what the loader already kept.
    specs = with_control_cap(specs_from_config(cfg), args.max_control_cells)
    gene_space = _shared_gene_space(specs)
    logger.info("shared gene space: %d genes across %d datasets", len(gene_space), len(specs))
    populations = load_populations(specs, gene_space=gene_space)

    axis: list[str] | None = None
    rates: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for name, data in populations.items():
        for line, control in data.control.items():
            context = _context_key(name, line)
            if args.context and context != args.context:
                continue
            matrix = np.asarray(control)
            if matrix.shape[0] > args.max_control_cells:
                matrix = matrix[: args.max_control_cells]
            rates[context] = (matrix > 0).mean(axis=0)
            counts[context] = int(matrix.shape[0])
            logger.info("%s: %d control cells", context, matrix.shape[0])
        axis = axis or list(data.feature_names or [])

    if not rates:
        raise SystemExit(
            f"no control cells for {args.context!r}; the config's contexts are "
            f"{sorted(f'{n}:{l}' for n, d in populations.items() for l in d.control)}"
        )
    if not axis:
        raise SystemExit("the populations carry no gene names, so rates cannot be keyed by gene")

    message = check_cell_counts(counts, args.require_min_cells)
    if message:
        raise SystemExit(message)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        genes=np.array(axis),
        **{f"rate__{c}": r.astype(np.float32) for c, r in rates.items()},
        **{f"cells__{c}": np.array([n]) for c, n in counts.items()},
    )
    for context, rate in sorted(rates.items()):
        for threshold in (0.01, 0.05, 0.10, 0.25):
            logger.info(
                "%s: %d of %d genes detected in more than %.0f%% of control cells",
                context,
                int((rate > threshold).sum()),
                len(rate),
                100 * threshold,
            )
    logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
