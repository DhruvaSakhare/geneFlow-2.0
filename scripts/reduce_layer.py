#!/usr/bin/env python
"""Reduce a knowledge layer to a given width, so layers can be compared at matched capacity.

The layers arrive at whatever width their source published: STRING and DepMap at 64, ESM-C at
1,152. Scoring them as they come confounds two different questions -- whether a layer carries more
information, and whether it was simply given more parameters to carry it with. A ridge over 1,152
features and a ridge over 64 are not the same model, and the wider one wins some of the time for
reasons that have nothing to do with biology.

So every layer is also reduced to a common width and reported at both: native, which is what the
layer actually offers, and matched, which is what isolates the information from the capacity. Where
the two disagree, the gap is the capacity effect, and that is worth reporting rather than hiding.

The reduction is PCA fitted on the rows that carry an embedding -- never on the zero rows, which
would drag every component toward the absent genes and make the `have` mask meaningless.

    python scripts/reduce_layer.py --layer esmc600m_genes.npz --dim 64 --out esmc64.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("reduce_layer")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", required=True, help="an emb/have/genes npz")
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    configure_logging()

    with np.load(args.layer, allow_pickle=False) as handle:
        missing = {"emb", "have", "genes"} - set(handle.files)
        if missing:
            raise SystemExit(
                f"{args.layer} has no {sorted(missing)}; this expects the emb/have/genes layout "
                "the other layers use, so that one reader serves all of them"
            )
        emb = handle["emb"].astype(np.float64)
        have = handle["have"]
        genes = handle["genes"]

    width = emb.shape[1]
    if args.dim >= width:
        raise SystemExit(
            f"{args.layer} is already {width}-wide; reducing to {args.dim} would widen it, and "
            "padding a layer with empty columns is not a matched comparison"
        )

    present = emb[have]
    logger.info(
        "%s: %d of %d genes carry an embedding, %d-wide",
        args.layer,
        len(present),
        len(genes),
        width,
    )

    # Fitted on the present rows only. Including the absent rows -- which are exactly zero -- would
    # put a large fraction of the variance into "is this gene absent", so the first component would
    # encode the `have` mask rather than anything about proteins.
    from sklearn.decomposition import PCA

    pca = PCA(n_components=args.dim, random_state=args.seed)
    reduced_present = pca.fit_transform(present)
    kept = float(pca.explained_variance_ratio_.sum())

    reduced = np.zeros((len(genes), args.dim), dtype=np.float32)
    reduced[have] = reduced_present.astype(np.float32)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, emb=reduced, have=have, genes=genes)
    logger.info(
        "wrote %s: %d x %d, keeping %.1f%% of the variance", out, len(genes), args.dim, 100 * kept
    )
    if kept < 0.5:
        print(
            f"NOTE: {args.dim} components keep only {100 * kept:.1f}% of the variance. A matched "
            "comparison at this width is still fair, but it is measuring a heavily compressed "
            "version of this layer, which is worth saying when reporting it."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
