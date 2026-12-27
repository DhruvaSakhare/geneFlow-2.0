#!/usr/bin/env python
"""Build the DepMap co-dependency embedding as a feature file, and report its coverage.

This is the first of the three unbuilt knowledge layers, and it goes first because the data is
already on the cluster: Arc's ``pie`` package extracted DepMap's gene-effect matrix to
``depmap_gene_effect/`` as 18,435 genes by 1,186 cell lines, so nothing has to be downloaded or
parsed from the DepMap release.

The output is written in the same layout as ``string64.npz`` -- ``emb``, ``have``, ``genes`` --
so that `run_baselines.py` and the conditioning layer can both read it with the code they already
have. Matching an existing format beats adding a second one that only this script writes.

**Coverage is reported per layer, not assumed.** Today established twice that a layer can look
uninformative when it is merely absent, and that the genes a layer misses are the harder ones --
every model scored worse on the 303 than on the 277 STRING covers. So any ablation cell has to
carry the coverage it was computed at, and comparing two layers means first knowing whether they
cover the same genes.

    python scripts/build_depmap.py \
        --source /work3/.../depmap_gene_effect \
        --target-genes /work3/s225191/geneflow2/data/kolf_novel_perturbations.json \
        --compare /work3/s225191/vcc/data/derived/string64.npz \
        --hgnc /work3/s225191/vcc/data/string/hgnc_complete_set.txt \
        --out /work3/s225191/vcc/data/derived/depmap64.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("build_depmap")


def _named_genes(path: str | None) -> list[str]:
    """The held-out genes, from the same JSON the scoring runs read."""
    if path is None:
        return []
    loaded = json.loads(Path(path).read_text())
    if isinstance(loaded, dict):
        loaded = loaded.get("perturbations", loaded.get("genes", []))
    return [str(gene) for gene in loaded]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="pie depmap_gene_effect dir, or a CSV")
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--target-genes", default=None, help="JSON of the held-out genes")
    parser.add_argument("--compare", default=None, help="another feature npz, for coverage")
    parser.add_argument("--hgnc", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    configure_logging()

    from geneflow.conditioning.gene_knowledge import DepMapCoDependency
    from geneflow.conditioning.symbols import SymbolResolver

    resolver = SymbolResolver.from_hgnc(args.hgnc) if args.hgnc else None
    source = DepMapCoDependency(args.source, dim=args.dim, resolver=resolver).fit()
    genes = sorted(source.embeddings)
    matrix = np.stack([source.embeddings[gene] for gene in genes])
    print(f"\nDepMap co-dependency: {len(genes)} genes, {matrix.shape[1]} components")

    asked = _named_genes(args.target_genes)
    if asked:
        covered = source.covers(asked)
        print(f"\nof the {len(asked)} held-out genes, DepMap covers {int(covered.sum())}")
        if resolver is not None:
            resolution = resolver.resolve(asked, set(genes))
            print(
                f"  {len(resolution.direct)} directly, {len(resolution.resolved)} via an earlier "
                f"symbol, {len(resolution.ambiguous)} refused as ambiguous, "
                f"{len(resolution.absent)} absent"
            )

        # The comparison that decides whether two layers can be read against each other at all.
        if args.compare:
            with np.load(args.compare, allow_pickle=False) as handle:
                other_genes = [str(g) for g in handle["genes"]]
                have = handle["have"] if "have" in handle else np.ones(len(other_genes), bool)
            other = {g for g, ok in zip(other_genes, have, strict=True) if ok}
            other_covered = {
                gene
                for gene in asked
                if gene in other
                or (resolver is not None and resolver.resolve_one(gene, other) is not None)
            }
            mine = {gene for gene, ok in zip(asked, covered, strict=True) if ok}
            print(f"\ncoverage of the {len(asked)} held-out genes:")
            print(f"  {Path(args.compare).name:22s} {len(other_covered):4d}")
            print(f"  {'depmap':22s} {len(mine):4d}")
            print(f"  {'both':22s} {len(mine & other_covered):4d}")
            print(f"  {'either':22s} {len(mine | other_covered):4d}")
            print(f"  {'neither':22s} {len(set(asked) - mine - other_covered):4d}")
            print(
                "\nAn ablation that compares two layers must be read at 'both', or the comparison\n"
                "confounds which layer helps with which genes each one happens to cover."
            )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            emb=matrix.astype(np.float32),
            have=np.ones(len(genes), dtype=bool),
            genes=np.asarray(genes),
            n_cell_lines=np.asarray(source.n_cell_lines),
        )
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
