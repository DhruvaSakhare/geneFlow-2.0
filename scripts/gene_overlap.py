#!/usr/bin/env python
"""Which perturbed genes each dataset has, and which the target context has alone.

A query over ``obs`` only — no expression matrix is opened, so this runs in seconds even against
the 189 GB atlas.

The number it exists to produce: **how many genes are perturbed in the target context but in none
of the training contexts.** That subset is the only place a gene-knowledge layer can show a real
effect, because everywhere else the additive baseline can simply carry the effect across from a
context that measured the same knockdown — it needs no knowledge of what the gene *is*. If the
subset turns out to be small, that bounds what any conditioning ablation can claim, which is worth
knowing before the compute is spent rather than after.

Usage::

    python scripts/gene_overlap.py --target configs/data/kolf21j_atlas.yaml \\
        --training configs/data/replogle_2022.yaml configs/data/gse264667.yaml \\
                   configs/data/vcc2025_h1.yaml
    # and, where a DEG table exists, how many of the novel genes clear the filter:
    ... --deg-counts /work3/s225191/vcc/data/derived/kolf_deg_counts.json --min-degs 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from geneflow.data.loaders import read_h5ad_obs  # noqa: E402
from geneflow.data.registry import DatasetSpec, specs_from_config  # noqa: E402
from geneflow.utils.logging import configure_logging, get_logger  # noqa: E402

logger = get_logger("gene_overlap")


def perturbed_genes(spec: DatasetSpec) -> dict[str, set[str]]:
    """``{context: {target gene}}``, read from ``obs`` alone.

    Controls are excluded: a non-targeting cell names no gene, and counting the control label as a
    perturbation would make every dataset look like it shares one.
    """
    column = spec.obs_keys.target_gene
    found: dict[str, set[str]] = {}
    for context in spec.contexts:
        genes: set[str] = set()
        for path in spec.paths_for(context):
            resolved = path if path.is_absolute() else spec.root / path
            if not resolved.exists():
                logger.warning("%s: missing %s", spec.name, resolved)
                continue
            obs = read_h5ad_obs(resolved, columns=[column])
            values = obs[column].astype(str)
            genes |= set(values) - {spec.control_label, str(spec.control_label)}
        found[context] = genes
        logger.info("%s: %d perturbed genes", context, len(genes))
    return found


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path, help="the fine-tune context config")
    parser.add_argument(
        "--training", nargs="+", required=True, type=Path, help="the pretraining configs"
    )
    parser.add_argument(
        "--deg-counts",
        type=Path,
        default=None,
        help="JSON mapping of target gene -> number of DEGs, to filter the novel set",
    )
    parser.add_argument("--min-degs", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None, help="write the gene lists as JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging()

    target_genes: set[str] = set()
    for spec in specs_from_config(yaml.safe_load(args.target.read_text())):
        for genes in perturbed_genes(spec).values():
            target_genes |= genes

    training: dict[str, set[str]] = {}
    for path in args.training:
        for spec in specs_from_config(yaml.safe_load(path.read_text())):
            training.update(perturbed_genes(spec))
    seen_in_training = set().union(*training.values()) if training else set()

    novel = sorted(target_genes - seen_in_training)
    shared = sorted(target_genes & seen_in_training)

    print(f"\ntarget context:      {len(target_genes):,} perturbed genes")
    print(f"training contexts:   {len(seen_in_training):,} perturbed genes across {len(training)}")
    print(f"shared:              {len(shared):,}")
    print(f"novel to the target: {len(novel):,}  <- where gene knowledge can matter")
    for context, genes in sorted(training.items()):
        print(f"  {context:<28}{len(genes & target_genes):>8,} of the target's genes")

    novel_with_degs: list[str] | None = None
    if args.deg_counts:
        counts = json.loads(args.deg_counts.read_text())
        novel_with_degs = [
            gene for gene in novel if int(counts.get(gene, 0)) >= args.min_degs
        ]
        print(
            f"novel with >={args.min_degs} DEGs: {len(novel_with_degs):,} "
            f"of {len(novel):,} — this is the number that bounds the ablation"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "target": sorted(target_genes),
                    "shared": shared,
                    "novel": novel,
                    "novel_with_degs": novel_with_degs,
                    "per_training_context": {k: sorted(v) for k, v in training.items()},
                },
                indent=2,
            )
        )
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
