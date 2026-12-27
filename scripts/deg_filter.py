#!/usr/bin/env python
"""Calibrate the "has a detectable effect" filter against the null, and apply it.

Reads the statistics ``scripts/kolf_degs.py --save-matrices`` wrote, so re-thresholding costs
seconds rather than another pass over the 189 GB atlas.

**Why a calibrated effect floor rather than a p-value.** ``kolf_degs.py`` carves fake
perturbations out of the non-targeting controls — groups that by construction did nothing — and
tests them exactly like the real ones. Those fakes come out with a median of ~9,800 "DEGs" of
37,567 at guide-level replication, against ~1,700 for the real perturbations. The significance
test cannot tell a real perturbation from a fake one, because cells sharing a guide, a channel and
a batch are not independent replicates and no amount of multiple-testing correction fixes
pseudoreplication. So the filter here is an effect floor instead, and the null fixes where it
sits: the smallest ``|mean log1p shift|`` at which **no** fake perturbation clears the gene count.

At that floor the count of real perturbations clearing ten genes brackets the 1,332 the paper
reports, which is the evidence that this pipeline agrees with theirs.

Usage::

    python scripts/deg_filter.py --stats /work3/$USER/geneflow2/data/kolf_deg_stats.npz
    python scripts/deg_filter.py --stats ... --overlap .../gene_overlap.json --out .../filter.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FLOORS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", required=True, type=Path, help=".npz from kolf_degs.py")
    parser.add_argument(
        "--overlap", type=Path, default=None, help="gene_overlap.json, to split novel from shared"
    )
    parser.add_argument("--control-label", default="NTC")
    parser.add_argument("--min-genes", type=int, default=10, help="genes moved, to count as usable")
    parser.add_argument("--floor", type=float, default=None, help="skip calibration, use this")
    parser.add_argument("--out", type=Path, default=None, help="write the chosen filter as JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data = np.load(args.stats, allow_pickle=True)
    perts = np.asarray([str(p) for p in data["perturbations"]], dtype=object)
    effect = np.abs(data["effect"].astype(np.float32))

    is_null = np.asarray([p.startswith("__null_") for p in perts])
    real = ~is_null & (perts != args.control_label)
    if not is_null.any() and args.floor is None:
        raise SystemExit(
            "these statistics carry no null perturbations, so the floor cannot be calibrated; "
            "rerun kolf_degs.py with --null-perturbations, or pass --floor explicitly"
        )

    print(f"{len(perts[real]):,} perturbations, {int(is_null.sum())} null\n")
    header = ("floor", "null median", "null usable", "real median", "real usable")
    print("".join(h.rjust(14) for h in header))
    chosen = args.floor
    for floor in FLOORS:
        counts = (effect >= floor).sum(axis=1)
        null_usable = int((counts[is_null] >= args.min_genes).sum()) if is_null.any() else 0
        row = (
            f"{floor:.2f}",
            f"{np.median(counts[is_null]):.0f}" if is_null.any() else "-",
            str(null_usable),
            f"{np.median(counts[real]):.0f}",
            f"{int((counts[real] >= args.min_genes).sum())}",
        )
        print("".join(c.rjust(14) for c in row))
        if chosen is None and null_usable == 0:
            chosen = floor

    if chosen is None:
        raise SystemExit("no floor silenced the null perturbations; the test is unusable as posed")

    counts = (effect >= chosen).sum(axis=1)
    usable = real & (counts >= args.min_genes)
    summary = {
        "floor": float(chosen),
        "min_genes": args.min_genes,
        "usable_perturbations": int(usable.sum()),
        "paper_reports": 1332,
    }

    novel_usable: list[str] = []
    if args.overlap and args.overlap.exists():
        novel = set(json.loads(args.overlap.read_text())["novel"])
        in_novel = real & np.asarray([p in novel for p in perts])
        shared = real & ~in_novel
        # The names, not only the count: this is the fine-tuning stage's held-out side, read by
        # stages.finetune.held_out_perturbations, so it has to be written somewhere a config can
        # point at.
        novel_usable = sorted(perts[in_novel & usable].tolist())
        summary["novel"] = {
            "perturbations": int(in_novel.sum()),
            "usable": int((in_novel & usable).sum()),
            "share_usable": round(float(usable[in_novel].mean()), 3),
        }
        summary["shared_with_a_training_line"] = {
            "perturbations": int(shared.sum()),
            "usable": int((shared & usable).sum()),
            "share_usable": round(float(usable[shared].mean()), 3),
        }

    print()
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({**summary, "perturbations": sorted(perts[usable].tolist())}, indent=2)
        )
        print(f"\nwrote {args.out}")
        if novel_usable:
            # A second file rather than a key, because the two lists are read separately and a
            # config points at each by path.
            novel_path = args.out.with_name(
                args.out.name.replace("usable", "novel")
                if "usable" in args.out.name
                else f"{args.out.stem}_novel{args.out.suffix}"
            )
            novel_path.write_text(
                json.dumps({**summary["novel"], "perturbations": novel_usable}, indent=2)
            )
            print(f"wrote {novel_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
