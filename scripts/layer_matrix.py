#!/usr/bin/env python
"""Every knowledge layer alone and in every combination, on one line, on one gene panel.

Four layers have been built -- STRING, DepMap, GO, ESM-C -- and until now only the first two were
ever scored, one at a time. Two things follow from running them together rather than separately,
and both are the point of this script:

**Single against combined has to be a fair comparison, which means one gene panel.** A combined
layer covers the INTERSECTION of its parts, so a four-way combination covers fewer genes than
STRING alone. Scored on its own coverage, every configuration would be scored on a different set
of genes and the table would confound "this combination is better" with "this combination was
asked an easier question". So the panel is fixed once, to the genes every layer covers, and every
configuration -- singles included -- is scored on exactly that panel. The cost in genes is
reported rather than absorbed.

**A wide layer must not win on width.** After per-column standardisation a 960-wide ESM-C block
still supplies fifteen times the design variance of a 64-wide STRING block, so a combination could
beat a single layer purely by bringing more columns. ``--equalise-blocks`` divides each block by
the square root of its width so every layer contributes the same total variance. It is on by
default here and ``--raw-blocks`` turns it off; run both when a combination wins, because if the
ordering only survives one of them then width was the finding.

The penalty is the third trap and is handled in ``run_effects_fit.py``: it was fixed at 1 and
never tuned, and concatenation changes the effective dimensionality, so a shared fixed penalty is
not neutral between an arm over 64 features and the same arm over a thousand. Pass a
``--ridge-grid`` and each fold chooses its own by cross-validation inside its training rows.

    python scripts/layer_matrix.py effects.npz --target-genes held.json \
        --layer string=string64.npz --layer depmap=depmap64.npz \
        --layer go=go64.npz --layer esmc=esmc960.npz \
        --folds 5 --ridge-grid 0.01 1 100 10000 --out-dir runs/h1_matrix
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geneflow.data.gene_lists import read_gene_list
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("layer_matrix")

HERE = Path(__file__).resolve().parent


def read_layer_genes(path: Path) -> set[str]:
    """The genes a layer file actually carries a vector for -- ``have`` is not optional.

    A row where ``have`` is False holds a placeholder, and counting it as coverage is how a layer
    with a third of its genes missing gets reported as complete.
    """
    with np.load(path, allow_pickle=False) as handle:
        missing = {"emb", "have", "genes"} - set(handle.files)
        if missing:
            raise SystemExit(
                f"{path} has no {sorted(missing)}; a layer file carries emb, have and genes. "
                f"It holds {handle.files}."
            )
        genes, have = handle["genes"], handle["have"]
    return {str(g) for g, ok in zip(genes, have, strict=True) if ok}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("effects", help="an .npz from scripts/build_effects.py")
    parser.add_argument("--target-genes", required=True, help="JSON list of held-out genes")
    parser.add_argument(
        "--layer",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="repeatable; every non-empty subset of these is scored",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--ridge-grid", nargs="+", type=float, default=None)
    parser.add_argument(
        "--inner-max-score",
        type=int,
        default=0,
        help="cap the perturbations an inner penalty-selection fold scores, 0 for no cap. "
        "Needed on the lines with thousands of perturbations, where an uncapped selection "
        "costs tens of hours per configuration. Selection only; reported scores are always "
        "computed on the whole fold.",
    )
    parser.add_argument(
        "--kinds", nargs="+", default=["mean_effect", "linear", "bilinear"]
    )
    parser.add_argument("--min-cells", type=int, default=0)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-size",
        type=int,
        default=0,
        help="largest combination to score, 0 for all of them. With four layers the full matrix "
        "is fifteen configurations; --max-size 2 scores the four singles and six pairs only.",
    )
    parser.add_argument(
        "--match-width",
        type=int,
        default=0,
        help="reduce every layer to this width by PCA before combining, so each block brings the "
        "same number of columns as well as the same variance. Equalising variance alone is not "
        "enough: a 960-wide block of noise still consumes the penalty budget with 960 columns, "
        "and on synthetic data where only two of four layers carried signal the combination "
        "scored WORSE than the best single layer for that reason alone. Matched width is "
        "therefore the primary table and native width the secondary one.",
    )
    parser.add_argument(
        "--raw-blocks",
        action="store_true",
        help="do not equalise each layer's total variance, so a wide layer contributes in "
        "proportion to its width. The check on whether a combination won on information or on "
        "columns -- run it both ways.",
    )
    parser.add_argument(
        "--common-panel",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="restrict every configuration to the genes EVERY layer covers, so single and "
        "combined are asked the same question. --no-common-panel scores each configuration on "
        "its own coverage, which makes the table incomparable down its column.",
    )
    args = parser.parse_args()
    configure_logging()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layer_dir = out_dir / "layers"
    layer_dir.mkdir(exist_ok=True)

    paths: dict[str, Path] = {}
    for item in args.layer:
        if "=" not in item:
            raise SystemExit(f"--layer takes NAME=PATH, got {item!r}")
        name, _, path = item.partition("=")
        resolved = Path(path)
        if not resolved.exists():
            raise SystemExit(
                f"layer {name!r} is not at {resolved}. Build it before running the matrix rather "
                "than dropping it: a table missing a layer looks the same as a layer that lost."
            )
        paths[name] = resolved
    names = list(paths)
    if len(names) < 2:
        raise SystemExit("the matrix needs at least two layers; with one there is nothing to vary")

    if args.match_width:
        reduced_dir = out_dir / "reduced"
        reduced_dir.mkdir(exist_ok=True)
        for name, path in list(paths.items()):
            with np.load(path, allow_pickle=False) as handle:
                width = int(handle["emb"].shape[1])
            if width <= args.match_width:
                # Not padded up to the target: padding invents columns, and a layer that is
                # narrower than the target is already not the one that wins on capacity.
                logger.info("%s is %d-wide, at or under the target, left as it is", name, width)
                continue
            target = reduced_dir / f"{name}{args.match_width}.npz"
            done = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "reduce_layer.py"),
                    "--layer", str(path),
                    "--dim", str(args.match_width),
                    "--out", str(target),
                    "--seed", str(args.seed),
                ],
                capture_output=True, text=True, check=False,
            )
            if done.returncode != 0:
                raise SystemExit(
                    f"reducing {name} to {args.match_width} failed:\n{done.stderr[-3000:]}"
                )
            logger.info("%s reduced %d -> %d", name, width, args.match_width)
            paths[name] = target

    coverage = {name: read_layer_genes(path) for name, path in paths.items()}
    for name in names:
        logger.info("%s: %d genes with a vector", name, len(coverage[name]))

    # ---------------------------------------------------------------- the panel
    held_out = read_gene_list(args.target_genes) or []
    if not held_out:
        raise SystemExit(f"{args.target_genes} holds no gene list")
    common = set.intersection(*coverage.values())
    panel_path = Path(args.target_genes)
    if args.common_panel:
        panel = sorted(set(held_out) & common)
        if not panel:
            raise SystemExit(
                f"none of the {len(held_out)} held-out genes is covered by all "
                f"{len(names)} layers, so there is no panel on which single and combined can be "
                "compared. Drop a layer, or run with --own-coverage and say in the report that "
                "the configurations are scored on different genes."
            )
        logger.info(
            "panel: %d of %d held-out genes covered by every layer (%s)",
            len(panel),
            len(held_out),
            ", ".join(f"{n} {len(set(held_out) & coverage[n])}" for n in names),
        )
        panel_path = out_dir / "panel.json"
        panel_path.write_text(json.dumps({"genes": panel}, indent=2))
    else:
        panel = sorted(held_out)
        logger.info("scoring each configuration on its OWN coverage of %d genes", len(panel))

    # ---------------------------------------------------------- the combinations
    sizes = range(1, (args.max_size or len(names)) + 1)
    combos = [c for size in sizes for c in itertools.combinations(names, size)]
    logger.info("%d configurations: %s", len(combos), [ "+".join(c) for c in combos ])

    specs: list[tuple[str, Path]] = []
    for combo in combos:
        label = "+".join(combo)
        if len(combo) == 1:
            specs.append((label, paths[combo[0]]))
            continue
        built = layer_dir / f"{'_'.join(combo)}.npz"
        cmd = [
            sys.executable,
            str(HERE / "combine_layers.py"),
            "--layers",
            *(f"{n}={paths[n]}" for n in combo),
            "--out",
            str(built),
        ]
        if not args.raw_blocks:
            cmd.append("--equalise-blocks")
        logger.info("building %s", label)
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise SystemExit(f"combining {label} failed:\n{done.stderr[-3000:]}")
        specs.append((label, built))

    # ------------------------------------------------------------------ the fit
    results_path = out_dir / "results.json"
    cmd = [
        sys.executable,
        str(HERE / "run_effects_fit.py"),
        str(args.effects),
        "--target-genes",
        str(panel_path),
        "--layers",
        *(f"{label}={path}" for label, path in specs),
        "--kinds",
        *args.kinds,
        "--folds",
        str(args.folds),
        "--inner-folds",
        str(args.inner_folds),
        "--seed",
        str(args.seed),
        "--out",
        str(results_path),
    ]
    if args.ridge_grid:
        cmd += ["--ridge-grid", *(str(x) for x in args.ridge_grid)]
    if args.inner_max_score:
        cmd += ["--inner-max-score", str(args.inner_max_score)]
    if args.min_cells:
        cmd += ["--min-cells", str(args.min_cells)]
    if args.max_train:
        cmd += ["--max-train", str(args.max_train)]
    logger.info("scoring %d configurations", len(specs))
    print(" ".join(cmd), flush=True)
    code = subprocess.run(cmd, check=False).returncode
    if code != 0:
        return code

    # --------------------------------------------------------------- the ceiling
    ceiling_path = out_dir / "split_half.json"
    done = subprocess.run(
        [
            sys.executable,
            str(HERE / "run_effects_fit.py"),
            str(args.effects),
            "--target-genes",
            str(panel_path),
            "--layers",
            f"{specs[0][0]}={specs[0][1]}",
            "--split-half",
            "--out",
            str(ceiling_path),
        ]
        + (["--min-cells", str(args.min_cells)] if args.min_cells else []),
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode == 0:
        print(done.stdout.strip() or done.stderr.strip()[-400:], flush=True)
    else:
        # Not fatal: the ceiling needs an effects file built with --halves, and a table of margins
        # is still worth having without it. But say so, because a margin read without its ceiling
        # is the mistake this project has made repeatedly.
        logger.warning(
            "no split-half ceiling for this line: %s. Every margin below is unanchored -- "
            "rebuild the effects with --halves to anchor it.",
            done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "unknown",
        )

    print(f"\nwrote {results_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
