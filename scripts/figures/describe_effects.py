#!/usr/bin/env python
"""How large each perturbation's effect is, and how much of it reproduces, per line.

An effect's norm mixes biology with sampling noise: fewer cells give a larger norm for the same
biology, so norms cannot be compared between lines of different depth. The two halves of each
effect come from disjoint cells and disjoint controls, so their noise is independent and the
average of half0*half1 over genes estimates the mean SQUARED true effect without the noise. Both
are written, on the genes every line's effects file shares, so no line is flattered by its panel.

    python scripts/figures/describe_effects.py --effects EFFECTS --out OUT
"""

from __future__ import annotations

import argparse
from functools import reduce
from pathlib import Path

import numpy as np

from scripts.figures.lines import LINES


def size_and_signal(full, half0, half1) -> dict[str, np.ndarray]:
    """Per target: rms effect, noise-free mean square, and the halves' correlation."""
    full, half0, half1 = (np.asarray(a, dtype=np.float64) for a in (full, half0, half1))
    a = half0 - half0.mean(axis=1, keepdims=True)
    b = half1 - half1.mean(axis=1, keepdims=True)
    scale = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = (a * b).sum(axis=1) / scale
    return {
        "rms": np.sqrt((full**2).mean(axis=1)),
        "signal": (half0 * half1).mean(axis=1),
        "halves_r": correlation,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effects", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    files = {key: args.effects / line.effects for key, line in LINES.items()}
    files["k562ess_common"] = args.effects / "k562ess_common_effects.npz"
    panels = {}
    for key, path in files.items():
        with np.load(path) as z:
            panels[key] = z["genes"].astype(str)
    shared = sorted(reduce(np.intersect1d, panels.values()))
    print(f"{len(shared)} genes shared by all {len(files)} files", flush=True)

    out = {"shared_genes": np.array(shared)}
    for key, path in files.items():
        with np.load(path) as z:
            targets, cells = z["targets"], z["n_cells"]
            arrays = [z[name] for name in ("effects", "effects_half0", "effects_half1")]
        position = {g: i for i, g in enumerate(panels[key])}
        columns = [position[g] for g in shared]
        out[f"{key}/targets"], out[f"{key}/cells"] = targets, cells
        for panel, parts in (("shared", [a[:, columns] for a in arrays]), ("own", arrays)):
            for name, value in size_and_signal(*parts).items():
                out[f"{key}/{panel}/{name}"] = value.astype(np.float32)
        r = out[f"{key}/own/halves_r"]
        print(f"{key}: {len(targets)} targets, {len(panels[key])} genes, median halves r "
              f"{np.nanmedian(r):.4f}, mean {np.nanmean(r):.4f}, nan {np.isnan(r).sum()}",
              flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "effects_summary.npz", **out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
