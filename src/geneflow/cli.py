"""Command line entry point.

``geneflow train | pretrain | finetune | evaluate | predict | encode | embed-papers | ablate``

``pretrain`` and ``finetune`` are the two stages of the regime in
:mod:`geneflow.training.stages`: the seven public CRISPRi lines first, then KOLF2.1J over a subset
of its perturbations. They are separate subcommands because they are separate cluster jobs.

``--model-kind`` on ``train`` and ``evaluate`` swaps the flow matching model for one of the
simple baselines in :mod:`geneflow.baselines`, leaving the rest of the run identical.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from geneflow.baselines.factory import MODEL_KINDS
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
        "--layers",
        nargs="*",
        default=None,
        metavar="LAYER",
        help="conditioning layers to enable; defaults to every enabled layer in the config. "
        "The ablation sweep sets this per run.",
    )
    train.add_argument(
        "--latent-space",
        choices=["pca", "foundation", "vae"],
        default=None,
        help="overrides model.latent_space.kind; the three spaces are meant to be compared",
    )
    train.add_argument(
        "--model-kind",
        choices=list(MODEL_KINDS),
        default=None,
        help="overrides model.kind: the flow matching model, or one of the simple baselines. "
        "A baseline run uses the same split, the same requests and the same cell-eval2 "
        "invocation; only the predictor differs.",
    )
    train.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="overrides train.checkpoint_dir; useful for per-fold runs on the cluster",
    )

    # The two-stage regime: pretrain on the seven public lines, then fine-tune on KOLF2.1J over a
    # subset of its perturbations and predict the rest. Two subcommands rather than one, because
    # on the cluster they are two LSF jobs: stage one takes hours, and a single job would risk
    # both to one wall-time kill.
    pretrain = sub.add_parser("pretrain", help="stage one: pretrain on the public CRISPRi lines")
    pretrain.add_argument("--config", required=True, type=Path)
    pretrain.add_argument("--held-out-line", default=None)
    pretrain.add_argument("--checkpoint-dir", type=Path, default=None)
    pretrain.add_argument("--device", default=None, help="overrides train.device")
    pretrain.add_argument(
        "--resume", type=Path, default=None, help="a last.pt to continue after a wall-time kill"
    )

    finetune = sub.add_parser(
        "finetune", help="stage two: fine-tune on KOLF2.1J held-in perturbations"
    )
    finetune.add_argument("--config", required=True, type=Path)
    finetune.add_argument(
        "--pretrained",
        type=Path,
        default=None,
        help="stage-one checkpoint to start from; defaults to stages.finetune.pretrained. "
        "Weights only — the optimizer, schedule and step counter start fresh.",
    )
    finetune.add_argument("--checkpoint-dir", type=Path, default=None)
    finetune.add_argument("--device", default=None, help="overrides train.device")
    finetune.add_argument(
        "--resume", type=Path, default=None, help="a last.pt of this stage to continue"
    )

    evaluate = sub.add_parser("evaluate", help="evaluate on held-out cell contexts")
    evaluate.add_argument("--config", required=True, type=Path)
    evaluate.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="trained model to evaluate; required for geneflow, unused by the baselines",
    )
    evaluate.add_argument("--held-out-line", default=None)
    evaluate.add_argument("--latent-space", choices=["pca", "foundation", "vae"], default=None)
    evaluate.add_argument(
        "--model-kind",
        choices=list(MODEL_KINDS),
        default=None,
        help="overrides model.kind: the flow matching model, or one of the simple baselines. "
        "A baseline run uses the same split, the same requests and the same cell-eval2 "
        "invocation; only the predictor differs.",
    )
    evaluate.add_argument(
        "--ablate",
        nargs="*",
        default=None,
        metavar="LAYER",
        help="conditioning layers to mask out for this evaluation, e.g. --ablate space gnn. "
        "A SCREEN only: it feeds the trained model an input it never saw, so part of any drop "
        "is distribution shift. Reported contributions come from `geneflow ablate`, which "
        "retrains without the layer.",
    )

    predict = sub.add_parser("predict", help="predict knocked-down cells for a context")
    predict.add_argument("--config", required=True, type=Path)
    predict.add_argument("--checkpoint", required=True, type=Path)
    predict.add_argument("--controls", required=True, type=Path, help="control cells (.h5ad)")
    predict.add_argument("--target-gene", required=True)
    predict.add_argument("--out", required=True, type=Path)

    ablate = sub.add_parser(
        "ablate", help="build the leave-one-out ablation sweep (full model first, then retrain)"
    )
    ablate.add_argument("--config", required=True, type=Path)
    ablate.add_argument(
        "--out", type=Path, default=Path("runs/ablation/plan.jsonl"), help="where to write the plan"
    )
    ablate.add_argument(
        "--mode",
        choices=["leave_one_out", "add_one_in", "both"],
        default=None,
        help="overrides ablation.mode",
    )
    ablate.add_argument("--dry-run", action="store_true", help="print the plan without writing it")

    papers = sub.add_parser(
        "embed-papers", help="embed the source papers and cache the vectors (see --help)"
    )
    papers.add_argument("--config", required=True, type=Path)
    papers.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="overrides conditioning.sources.paper.manifest",
    )
    papers.add_argument(
        "--backend",
        default=None,
        choices=["hashing", "sentence_transformers", "voyage"],
        help="overrides conditioning.sources.paper.embedder",
    )

    encode = sub.add_parser(
        "encode", help="encode cells with the foundation model and cache latents"
    )
    encode.add_argument("--config", required=True, type=Path)
    encode.add_argument("--input", required=True, type=Path)
    encode.add_argument("--out", required=True, type=Path)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    seed_everything(args.seed)
    cfg = load_config(args.config)
    if getattr(args, "model_kind", None):
        cfg.setdefault("model", {})["kind"] = args.model_kind
    model_kind = cfg.get("model", {}).get("kind", "geneflow")
    logger.info("command=%s config=%s model=%s", args.command, args.config, model_kind)

    if args.command == "train":
        if model_kind != "geneflow":
            # The baselines have no gradient training step: they are fitted inside the
            # evaluation call, in seconds, and leave no checkpoint. Saying so beats writing an
            # empty checkpoint that a sweep script would then treat as a trained model.
            logger.info(
                "%s is a baseline and needs no training; run `geneflow evaluate --model-kind "
                "%s` directly",
                model_kind,
                model_kind,
            )
            return 0
        # build geneflow.training.trainer.Trainer from cfg and call fit()
        raise NotImplementedError("cli: build the trainer from cfg and call fit()")
    if args.command in {"pretrain", "finetune"}:
        from geneflow.training import stages as stage_module

        if getattr(args, "held_out_line", None):
            cfg.setdefault("split", {})["held_out_line"] = args.held_out_line
        kwargs: dict[str, object] = {
            "checkpoint_dir": args.checkpoint_dir,
            "device": args.device,
            "resume": args.resume,
        }
        if args.command == "pretrain":
            result = stage_module.pretrain(cfg, **kwargs)  # type: ignore[arg-type]
        else:
            result = stage_module.finetune(cfg, args.pretrained, **kwargs)  # type: ignore[arg-type]
        logger.info(
            "stage %s finished: %d epochs, best %s=%.5f at step %d, checkpoints in %s",
            result.stage,
            result.state.epoch,
            cfg.get("train", {}).get("monitor", "energy_distance"),
            result.state.best_metric,
            result.state.best_step,
            result.checkpoint_dir,
        )
        return 0
    if args.command == "evaluate":
        # Checked here and not by argparse, because the model kind can come from the config.
        if model_kind == "geneflow" and args.checkpoint is None:
            parser.error("evaluate needs --checkpoint when the model kind is geneflow")
        # Both paths end in geneflow.evaluation.predictions.evaluate_predictor(); what differs
        # is that geneflow needs its trained field loaded from --checkpoint first.
        raise NotImplementedError(
            "cli: load the populations for the split, build the predictor with "
            "geneflow.baselines.factory.build_predictor(cfg), and call "
            "geneflow.evaluation.predictions.evaluate_predictor()"
        )
    if args.command == "predict":
        raise NotImplementedError("cli: encode controls, sample the flow, decode and write .h5ad")
    if args.command == "encode":
        raise NotImplementedError("cli: run the configured encoder over --input and cache latents")
    if args.command == "embed-papers":
        from geneflow.conditioning.literature import PaperContext

        block = dict(cfg.get("conditioning", {}).get("sources", {}).get("paper", {}))
        if args.manifest:
            block["manifest"] = str(args.manifest)
        if args.backend:
            block["embedder"] = args.backend
        if not block.get("manifest"):
            raise SystemExit(
                "no paper manifest configured; set conditioning.sources.paper.manifest or pass "
                "--manifest"
            )
        context = PaperContext.from_config(block, root=Path.cwd()).build()
        missing = context.corpus.without_text()
        if missing:
            logger.warning("no text yet for %s; those tokens stay masked", ", ".join(missing))
        logger.info(
            "paper layer: %d/%d papers embedded at dim=%d",
            context.n_embedded,
            len(context.corpus),
            context.dim,
        )
        return 0
    if args.command == "ablate":
        from geneflow.evaluation.ablation import AblationPlan

        plan = AblationPlan.from_config(cfg)
        if args.mode:
            plan.mode = args.mode
        logger.info(
            "ablation: %d runs (%d folds x %d layer sets), full model first",
            plan.n_runs(),
            len(plan.cell_lines),
            plan.n_runs() // max(len(plan.cell_lines), 1),
        )
        if args.dry_run:
            for run in plan.runs():
                print(run.run_id, " ".join(run.layers))
            return 0
        logger.info("wrote %s", plan.to_jsonl(args.out))
        return 0

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
