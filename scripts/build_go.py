#!/usr/bin/env python
"""Build the GO layer as an emb/have/genes npz, the layout every other layer uses.

One layout means one reader: `--gene-features` serves STRING, DepMap, ESM-C and now GO without
knowing which it was handed, and `scripts/layer_overlap.py` counts coverage for all of them the
same way. A fourth bespoke format would mean a fourth place for a coverage count to be computed
slightly differently.

GO is the only one of the four not already on the cluster. The two source files come from
current.geneontology.org and are versioned by date rather than by release number, so the date they
were fetched is recorded in the output.

    python scripts/build_go.py --obo go-basic.obo --annotations goa_human.gaf.gz \
        --dim 64 --out go64.npz
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from geneflow.conditioning.gene_knowledge import GOTerms
from geneflow.data.gene_lists import read_gene_list
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("build_go")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obo", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--min-genes", type=int, default=10)
    parser.add_argument(
        "--namespaces",
        nargs="+",
        default=["biological_process", "molecular_function"],
        help=(
            "cellular_component is excluded by default: where a protein is localised says less "
            "about what knocking it down does than what process it participates in"
        ),
    )
    parser.add_argument("--target-genes", default=None, help="report coverage of this gene list")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    configure_logging()

    go = GOTerms(
        obo=args.obo,
        annotations=args.annotations,
        namespaces=tuple(args.namespaces),
        min_genes=args.min_genes,
        dim=args.dim,
    ).fit()

    genes = sorted(go._vectors)
    emb = np.stack([go._vectors[gene] for gene in genes]).astype(np.float32)
    # Every gene here has a vector by construction -- `_vectors` holds only annotated genes -- so
    # `have` is all true. It is written anyway so the file matches the layout exactly rather than
    # nearly, and a reader never has to special-case this one.
    have = np.ones(len(genes), dtype=bool)

    if args.target_genes:
        targets = read_gene_list(args.target_genes)
        assert targets is not None
        # Unresolved: no HGNC mapping is applied here, so this counts only genes matching under
        # their current name. For the number to compare against another layer, use
        # scripts/layer_overlap.py, which applies the resolver uniformly across every layer.
        # A --compare option lived here briefly and reported STRING at 255 against the resolved
        # 277, which is precisely the second-opinion-on-coverage that layer_overlap exists to
        # prevent.
        covered = int(go.covers(targets).sum())
        print(f"GO covers {covered} of the {len(targets)} target genes, before symbol resolution")
        print("for coverage comparable with the other layers, run scripts/layer_overlap.py")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        emb=emb,
        have=have,
        genes=np.asarray(genes),
        # GO releases are dated, not numbered, so the fetch date is the only version there is.
        meta=np.asarray(
            json.dumps(
                {
                    "built": dt.date.today().isoformat(),
                    "namespaces": list(args.namespaces),
                    "min_genes": args.min_genes,
                    "dim": args.dim,
                }
            )
        ),
    )
    logger.info("wrote %s: %d genes x %d", out, len(genes), emb.shape[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
