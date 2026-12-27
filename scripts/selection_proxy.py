#!/usr/bin/env python
"""Would selecting on discrimination pick a different checkpoint than flow loss?

`Trainer.validate` now reports `discrimination` -- the VCC-style normalised rank, computed on the
**latent** effect vectors of the validation perturbations -- alongside `flow_loss`. Before
switching `monitor` over, two separate questions need answering, and this script answers only the
first:

1.  **Does it change the choice?** Read the run's own validation history out of a checkpoint and
    compare the epoch each metric would pick. If they pick the same epoch, switching gains
    nothing and the sevenfold flow-loss improvement was not the problem. Free: no scoring, no GPU.

2.  **Does the latent proxy match the gene-space metric we report?** This script CANNOT answer
    that, and it does not pretend to. The reported metric uses the Manhattan distance and an L1
    ranking is not preserved by a linear projection, even an orthonormal one like PCA, so the
    agreement has to be measured per basis. Doing so means scoring several per-epoch checkpoints
    in gene space, and the trainer currently keeps only `last.pt` and `best.pt` -- so that
    measurement needs a `keep_every_epoch` option first. Until it is done, treat selection on
    latent discrimination as unvalidated.

    python scripts/selection_proxy.py --checkpoint checkpoints/finetune_long/last.pt

It reads the validation history only, so it is reading the **validation** perturbations by
construction and never touches the reported held-out set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from geneflow.utils.logging import get_logger

logger = get_logger("selection_proxy")


def _spearman(a: list[float], b: list[float]) -> float:
    """Rank correlation, without pulling scipy in for one number."""
    if len(a) < 3:
        return float("nan")

    def ranks(values: list[float]) -> np.ndarray:
        order = np.argsort(np.asarray(values, dtype=np.float64))
        out = np.empty(len(values), dtype=np.float64)
        out[order] = np.arange(len(values), dtype=np.float64)
        return out

    ra, rb = ranks(a) - (len(a) - 1) / 2, ranks(b) - (len(b) - 1) / 2
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(ra @ rb / denom) if denom else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="a run's last.pt, which holds history")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    history = (blob.get("state") or {}).get("history") or []
    if not history:
        raise SystemExit(
            f"{args.checkpoint} carries no validation history. Only runs that wrote `state` have "
            "one; a checkpoint saved before this field existed says nothing."
        )

    epochs = [int(record.get("epoch", i)) for i, record in enumerate(history)]
    flow = [float(record.get("flow_loss", float("nan"))) for record in history]
    disc = [float(record.get("discrimination", float("nan"))) for record in history]

    if all(np.isnan(disc)):
        raise SystemExit(
            "this run recorded no `discrimination`, so it predates the metric. Rerun training "
            "(the metric is computed every validation pass) -- there is nothing to compare here, "
            "and a comparison against a column of NaNs would be a fake answer."
        )

    best_flow = epochs[int(np.nanargmin(flow))]
    best_disc = epochs[int(np.nanargmin(disc))]
    rho = _spearman(flow, disc)

    result = {
        "epochs": epochs,
        "flow_loss": flow,
        "discrimination": disc,
        "epoch_picked_by_flow_loss": best_flow,
        "epoch_picked_by_discrimination": best_disc,
        "picks_same_epoch": best_flow == best_disc,
        "spearman_flow_vs_discrimination": rho,
        "caveat": (
            "discrimination here is the latent proxy, not the reported gene-space metric; their "
            "agreement is unmeasured until per-epoch checkpoints can be scored both ways"
        ),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))

    if best_flow == best_disc:
        logger.info(
            "both metrics pick epoch %d, so switching `monitor` would change nothing for this run",
            best_flow,
        )
    else:
        logger.info(
            "flow loss picks epoch %d, discrimination picks epoch %d (spearman %.3f): the choice "
            "is live, and worth validating against gene space before switching",
            best_flow,
            best_disc,
            rho,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
