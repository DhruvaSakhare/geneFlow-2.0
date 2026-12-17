"""Command line entry point.

``geneflow train | evaluate | predict | encode``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from geneflow.utils.config import load_config
from geneflow.utils.logging import get_logger
from geneflow.utils.seed import seed_everything

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="geneflow", description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train the flow matching model")
    train.add_argument("--config", required=True, type=Path)
    train.add_argument(
        "--held-out-line", default=None, help="cell line to hold out as the test context"
    )
    train.add_argument("--resume", type=Path, default=None)
    train.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="overrides train.checkpoint_dir; useful for per-fold runs on the cluster",
    )

    evaluate = sub.add_parser("evaluate", help="evaluate on held-out cell contexts")
    evaluate.add_argument("--config", required=True, type=Path)
    evaluate.add_argument("--checkpoint", required=True, type=Path)
    evaluate.add_argument("--held-out-line", default=None)

    predict = sub.add_parser("predict", help="predict knocked-down cells for a context")
    predict.add_argument("--config", required=True, type=Path)
    predict.add_argument("--checkpoint", required=True, type=Path)
    predict.add_argument("--controls", required=True, type=Path, help="control cells (.h5ad)")
    predict.add_argument("--target-gene", required=True)
    predict.add_argument("--out", required=True, type=Path)

    encode = sub.add_parser(
        "encode", help="encode cells with the foundation model and cache latents"
    )
    encode.add_argument("--config", required=True, type=Path)
    encode.add_argument("--input", required=True, type=Path)
    encode.add_argument("--out", required=True, type=Path)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    seed_everything(args.seed)
    cfg = load_config(args.config)  # noqa: F841  (handed to the trainer once wired up)
    logger.info("command=%s config=%s", args.command, args.config)

    if args.command == "train":
        # build geneflow.training.trainer.Trainer from cfg and call fit()
        raise NotImplementedError("cli: build the trainer from cfg and call fit()")
    if args.command == "evaluate":
        # resolve the split, then call geneflow.evaluation.evaluate.evaluate_context()
        raise NotImplementedError("cli: resolve the split and call evaluate_context()")
    if args.command == "predict":
        raise NotImplementedError("cli: encode controls, sample the flow, decode and write .h5ad")
    if args.command == "encode":
        raise NotImplementedError("cli: run the configured encoder over --input and cache latents")

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
