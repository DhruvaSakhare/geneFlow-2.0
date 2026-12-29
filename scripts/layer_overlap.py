#!/usr/bin/env python
"""Write the gene list on which two knowledge layers can be fairly compared.

Each layer covers a different subset of the held-out genes -- STRING 277 of the 303, DepMap 287 --
so a comparison read at each layer's own coverage is confounded by which genes each happens to
cover. That confound has a direction rather than merely adding noise: coverage is not missing at
random, and the genes a layer omits are systematically harder, so reading each layer at its own
coverage flatters whichever layer covers more.

This writes the intersection, which is where the comparison is honest, and reports the split so
the cost of insisting on it is visible.

    python scripts/layer_overlap.py --targets .../kolf_novel_perturbations.json \
        --layers string=.../string64.npz depmap=.../depmap64.npz \
        --hgnc .../hgnc_complete_set.txt --out .../layer_overlap_268.json
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

from geneflow.conditioning.symbols import SymbolResolver
from geneflow.data.gene_lists import read_gene_list
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("layer_overlap")


def _covered(path: Path, genes: list[str], resolver: SymbolResolver | None) -> set[str]:
    """Which of ``genes`` the layer at ``path`` actually serves.

    Read exactly as ``scripts/run_baselines.py`` reads it -- through ``SPACEEmbedding``, with
    ``dim`` taken from the file -- so coverage counted here and coverage used when scoring cannot
    disagree. The layer applies the file's boolean ``have`` mask, which marks rows carrying no
    embedding; counting the npz's keys instead is the difference between 288 and 277.

    Symbols are resolved the same way too, since HGNC recovers genes whose names changed after
    the embedding was built -- 22 of them for STRING's May 2023 vintage.
    """
    import numpy as np

    from geneflow.conditioning.gene_knowledge import SPACEEmbedding

    with np.load(path, allow_pickle=False) as handle:
        dim = int(handle["emb"].shape[1])
    available = set(SPACEEmbedding(embeddings=path, dim=dim).load().as_mapping())

    if resolver is None:
        return {gene for gene in genes if gene in available}
    resolution = resolver.resolve(genes, available)
    # `resolved` holds ONLY the symbols that needed mapping; the ones already present under their
    # own name are in `direct`. Taking `resolved` alone gave STRING 22 of 303 and DepMap 0 -- the
    # rename counts, not the coverage -- and would have reported an empty intersection.
    return set(resolution.direct) | set(resolution.resolved)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True, help="the held-out gene list")
    parser.add_argument(
        "--layers",
        nargs="+",
        required=True,
        metavar="NAME=PATH",
        help="the layers to intersect, e.g. string=string64.npz depmap=depmap64.npz",
    )
    parser.add_argument("--hgnc", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    configure_logging()

    genes = read_gene_list(args.targets)
    assert genes is not None
    resolver = SymbolResolver.from_hgnc(args.hgnc) if args.hgnc else None

    coverage: dict[str, set[str]] = {}
    for item in args.layers:
        if "=" not in item:
            raise SystemExit(f"--layers takes NAME=PATH, got {item!r}")
        name, _, path = item.partition("=")
        coverage[name] = _covered(Path(path), genes, resolver)
        print(f"{name:12s} {len(coverage[name]):4d} of {len(genes)}")

    both = set.intersection(*coverage.values())
    either = set.union(*coverage.values())
    print(f"{'all layers':12s} {len(both):4d}")
    print(f"{'any layer':12s} {len(either):4d}")
    print(f"{'none':12s} {len(set(genes) - either):4d}")

    # Pairwise, so it is visible which pair costs what -- with more than two layers the full
    # intersection can shrink sharply while every pair stays usable.
    if len(coverage) > 2:
        for a, b in combinations(coverage, 2):
            print(f"  {a} & {b}: {len(coverage[a] & coverage[b])}")

    if not both:
        raise SystemExit(
            "the layers share no held-out gene, so there is no set on which they can be "
            "compared; report them separately rather than against each other"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Written in the keyed shape the other gene lists use, so read_gene_list serves it unchanged.
    out.write_text(
        json.dumps(
            {
                "perturbations": sorted(both),
                "n": len(both),
                "of": len(genes),
                "layers": {name: len(covered) for name, covered in coverage.items()},
            },
            indent=2,
        )
    )
    logger.info("wrote %s: %d genes every layer covers", out, len(both))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
