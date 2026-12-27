"""Score each point of the context-scaling curve on the held-out test line.

The curve itself is measured in flow loss, which is the training objective and so cannot settle
the question that matters: whether more training contexts make the model better at telling one
perturbation from another. That is `discrimination`, and the bar is the STRING-feature
nearest-neighbour baseline at 0.405 (lower is better, 0.5 is chance). This script runs the
checkpoints each point saved through the same scorer the baselines go through, so the two are
directly comparable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geneflow.evaluation.evaluate import evaluate_context
from geneflow.utils.config import load_config
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--test-line", required=True)
    parser.add_argument("--donors", default="1,2,3")
    parser.add_argument("--max-perturbations", type=int, default=300)
    parser.add_argument("--n-cells", type=int, default=100)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    configure_logging()
    cfg = load_config(args.config)

    rows = []
    for n in [int(x) for x in args.donors.split(",")]:
        checkpoint = Path(args.checkpoint_root) / f"donors_{n}" / "best.pt"
        if not checkpoint.exists():
            logger.warning("no checkpoint for %d donors at %s; skipping", n, checkpoint)
            continue
        logger.info("scoring %d donors from %s", n, checkpoint)
        scores = evaluate_context(
            checkpoint,
            cfg,
            args.test_line,
            n_cells=args.n_cells,
            max_perturbations=args.max_perturbations,
        )
        rows.append({"n_donors": n, "checkpoint": str(checkpoint), **scores})
        logger.info(
            "%d donors: discrimination %.4f, delta_pearson %.4f over %d perturbations",
            n,
            scores.get("discrimination", float("nan")),
            scores.get("delta_pearson", float("nan")),
            int(scores.get("n_perturbations", 0)),
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"test_line": args.test_line, "scores": rows}, indent=2))

    print()
    print(f"{'donors':>7}  {'discrimination':>14}  {'delta_pearson':>13}  {'DE jaccard':>10}")
    for row in rows:
        print(
            f"{row['n_donors']:>7}  {row.get('discrimination', float('nan')):>14.4f}  "
            f"{row.get('delta_pearson', float('nan')):>13.4f}  "
            f"{row.get('de_jaccard_top100', float('nan')):>10.4f}"
        )
    print()
    print("baseline floors on KOLF2.1J: STRING nearest-neighbour 0.405, additive 0.524, chance 0.5")


if __name__ == "__main__":
    main()
