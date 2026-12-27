#!/usr/bin/env python
"""Does held-out prediction improve as training contexts are added, and has it saturated?

The figure this produces is the project's central empirical claim about its own binding
constraint. geneFlow 2.0 exists because cell contexts are scarce — seven public CRISPRi lines —
and the first real pretrain made the cost concrete: trained on two contexts, held-out validation
was *best at epoch zero* and got worse from there while the training loss fell tenfold. Either the
regime needs more contexts or it does not work. This script answers that by running the same stage
at 1, 2, ... donor contexts with everything else held fixed.

    python scripts/context_scaling.py --config configs/train/pretrain_real.yaml \
        --test-line RPE1 --out runs/context_scaling.json

Three things are held fixed along the curve, and each is a decision worth stating:

* **The donors accumulate in one order.** Every point contains the previous point's contexts, so
  the curve measures adding a context rather than the luck of which subset was drawn.
  ``ContextHeldOutSplit.donor_scaling_folds`` does this.
* **Validation and test contexts never change.** The smallest point still has a context to early
  stop on, so the curve is not confounded by the selection protocol shifting under it.
* **One gene panel and one latent basis for every point.** The largest point runs FIRST, selects
  the panel and fits the basis; every later point is handed that same panel explicitly. This is
  not optional bookkeeping — the panel is normally chosen from the split's own training side, and
  the sweep varies the training side on purpose, so without pinning, each point selects a
  different panel and the cached basis is refused outright.

  It is also not free: the panel is then selected partly on contexts the one-donor model never
  trains on, which flatters the small points slightly. The alternative is a differently rotated
  latent space per point, which would make the curve a comparison of coordinate systems rather
  than of context counts. The leak is into *gene selection*, not into the weights or the held-out
  score, so the ordering of the curve survives it. Stated here rather than buried.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geneflow.data.loaders import build_dataloaders, latent_basis_path  # noqa: E402
from geneflow.data.splits import ContextHeldOutSplit  # noqa: E402
from geneflow.training.stages import pretrain, stage_config  # noqa: E402
from geneflow.utils.config import Config, load_config  # noqa: E402
from geneflow.utils.logging import configure_logging, get_logger  # noqa: E402

logger = get_logger("context_scaling")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="a pretrain stage config")
    parser.add_argument("--test-line", required=True, help="the context held out at every point")
    parser.add_argument("--out", type=Path, default=None, help="write the curve here as JSON")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="override the stage's epochs, to keep a sweep inside one job's wall time",
    )
    return parser.parse_args(argv)


def _basis_panel(path: Path) -> list[str]:
    """The gene panel a cached PCA basis was fitted over, from its own ``meta`` blob."""
    import numpy as np

    meta = json.loads(str(np.load(path, allow_pickle=False)["meta"]))
    return list(meta["gene_names"])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging()

    cfg = load_config(args.config)
    settings = stage_config(cfg, "pretrain")
    lines = list(settings.get("cell_lines") or [])
    if args.test_line not in lines:
        raise SystemExit(f"--test-line {args.test_line} is not in the stage's contexts {lines}")

    splitter = ContextHeldOutSplit(
        cell_lines=lines,
        n_val_lines=int(cfg.get("split", {}).get("n_val_lines", 1)),
        seed=int(cfg.get("split", {}).get("seed", 0)),
    )
    folds = splitter.donor_scaling_folds(args.test_line)
    # Largest first, so the panel and the latent basis are fitted once on the widest training
    # side and every later point reloads them. See the module docstring.
    folds = sorted(folds, key=lambda f: len(f.train_lines), reverse=True)
    logger.info(
        "curve over %d points: %s donors, validating on %s, holding out %s",
        len(folds),
        [len(f.train_lines) for f in folds],
        folds[0].val_lines,
        folds[0].test_lines,
    )

    curve: list[dict[str, Any]] = []
    panel: list[str] | None = None
    for fold in folds:
        n = len(fold.train_lines)
        logger.info("point %d donors: train=%s", n, fold.train_lines)
        point_cfg = Config(json.loads(json.dumps(dict(cfg))))
        stage = point_cfg["stages"]["pretrain"]
        stage["checkpoint_dir"] = f"{settings['checkpoint_dir']}/donors_{n}"
        if args.max_epochs is not None:
            stage["max_epochs"] = args.max_epochs
            point_cfg["train"]["max_epochs"] = args.max_epochs

        loaders = build_dataloaders(point_cfg, fold, panel=panel)
        if panel is None:
            # The widest point has just fitted the basis; read its panel back from the file it
            # wrote, which is the canonical record of what the basis is defined over, and pin
            # every later point to it.
            panel = _basis_panel(latent_basis_path(point_cfg))
            logger.info("pinned the panel to the %d genes the basis was fitted over", len(panel))
        result = pretrain(point_cfg, loaders=loaders, device=args.device)
        monitor = str(point_cfg.get("train", {}).get("monitor", "flow_loss"))
        point = {
            "n_donors": n,
            "train_lines": list(fold.train_lines),
            "val_lines": list(fold.val_lines),
            "test_lines": list(fold.test_lines),
            "monitor": monitor,
            "best_metric": result.state.best_metric,
            "best_step": result.state.best_step,
            "epochs_run": result.state.epoch,
            "stopped_early": result.state.stopped_early,
            "history": result.state.history,
        }
        curve.append(point)
        logger.info(
            "point %d donors: best %s %.5f at step %d after %d epochs%s",
            n,
            # The monitor's real name, not a hardcoded one: the label was reading
            # "energy_distance" after the monitor had been changed to flow_loss, and a curve whose
            # own log misnames its y-axis is how a wrong axis label reaches a figure.
            monitor,
            result.state.best_metric,
            result.state.best_step,
            result.state.epoch,
            " (early stopped)" if result.state.stopped_early else "",
        )

    curve.sort(key=lambda p: p["n_donors"])
    print()
    print(f"{'donors':>7}{'best val':>12}{'best step':>11}{'epochs':>8}  train contexts")
    for point in curve:
        print(
            f"{point['n_donors']:>7}{point['best_metric']:>12.5f}{point['best_step']:>11}"
            f"{point['epochs_run']:>8}  {', '.join(point['train_lines'])}"
        )
    print()
    if len(curve) >= 2:
        first, last = curve[0]["best_metric"], curve[-1]["best_metric"]
        if first and last:
            print(
                f"{curve[0]['n_donors']} -> {curve[-1]['n_donors']} donors: "
                f"{first:.3f} -> {last:.3f} ({(last - first) / first:+.1%}); "
                "lower is better, so a negative change is an improvement."
            )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"test_line": args.test_line, "curve": curve}, indent=2))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
