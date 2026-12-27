"""A tiny end-to-end run over the real files, as the gate before any scored submission.

Every number this project got wrong in the last twelve hours looked fine. None of them crashed:

  * the baselines were scored in z-scored units while the model was trained in log1p, and the
    output simply said `wasserstein 388808`;
  * the baseline split held out the last tenth of gene names alphabetically instead of the named
    novel set, and the output said `n_perturbations 89` without saying which 89;
  * the fine-tune fitted a cell-context summary for KOLF2.1J and then had it overwritten by stage
    one's, so the token was blank on every row, and nothing anywhere said so.

A synthetic fixture would have caught none of those: they came from the units in a config, the
branch a split took, and what a checkpoint carried, not from shapes or dtypes. So this runs the
real loaders over the real configs against the real files on /work3, with the read caps turned
down far enough to finish in minutes, and asserts the three things that went wrong. It prints no
metrics worth reading — a tiny slice cannot produce a meaningful score, and pretending otherwise
is how a smoke test becomes a result. It either passes or it fails loudly.

    python scripts/preflight.py --pretrain configs/train/pretrain_real.yaml \\
        --finetune configs/train/finetune_real.yaml --held-out-line RPE1 --context KOLF2.1J
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from geneflow.utils.config import Config, load_config
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

UNIT_KEYS = ("log1p", "zscore_against_ntc", "target_sum", "normalise")


class PreflightFailure(AssertionError):
    """Raised with what was expected and what was found, never a bare assert."""


def _datasets(cfg: Config) -> dict[str, Any]:
    if "datasets" in cfg:
        return dict(cfg["datasets"])
    return {str(cfg["data"].get("name", "data")): dict(cfg["data"])}


def _data_block(block: dict[str, Any]) -> dict[str, Any]:
    """The dataset's own settings, which a `datasets:` config nests one level down under `data`.

    Reading the outer block instead returns None for every key, and a units check that compares
    None with None passes while checking nothing. That is how this gate nearly shipped useless.
    """
    inner = block.get("data")
    return dict(inner) if isinstance(inner, dict) else block


def _units(cfg: Config) -> dict[str, dict[str, Any]]:
    """The unit-bearing preprocessing settings per dataset, as the loader will see them."""
    out: dict[str, dict[str, Any]] = {}
    for name, block in _datasets(cfg).items():
        pre = dict(_data_block(block).get("preprocessing", {}) or {})
        found = {key: pre.get(key) for key in UNIT_KEYS}
        if all(value is None for value in found.values()):
            raise PreflightFailure(
                f"dataset {name!r} declares none of {UNIT_KEYS} — either the config really sets "
                "no units, or this check is reading the wrong level of it. Both are reasons to "
                "stop: a units check that finds nothing cannot pass."
            )
        out[name] = found
    return out


def check_units_agree(pretrain: Config, finetune: Config) -> None:
    """Both stages must load the same datasets in the same units.

    A PCA basis fitted on log1p counts and reused over z-scored values describes a different
    space, and every downstream number is then wrong without any error. This is the check that
    would have stopped the baselines being scored in z-score.
    """
    first, second = _units(pretrain), _units(finetune)
    shared = sorted(set(first) & set(second))
    if not shared:
        raise PreflightFailure(
            f"the two stages share no dataset: {sorted(first)} against {sorted(second)}"
        )
    for name in shared:
        if first[name] != second[name]:
            raise PreflightFailure(
                f"dataset {name!r} is loaded in different units by the two stages: "
                f"pretrain {first[name]}, finetune {second[name]}. A basis fitted in one is "
                "meaningless in the other."
            )
    logger.info("units agree across stages for %s: %s", shared, first[shared[0]])


def check_split_is_the_one_asked_for(
    loaders: dict[str, Any], named_held_out: list[str]
) -> None:
    """The scored side must be the named set, not whatever the default split drew."""
    dataset = loaders["test"].dataset
    scored = {key.target_gene for key in dataset.experiment_keys}
    asked = set(named_held_out)
    if not scored:
        raise PreflightFailure("the test loader holds no perturbations at all")
    extra = scored - asked
    if extra:
        raise PreflightFailure(
            f"the scored side carries {len(extra)} perturbations that were never asked for, "
            f"e.g. {sorted(extra)[:5]}. The split did not hold out the named set."
        )
    logger.info("the scored split is the named set: %d of %d present", len(scored), len(asked))


def check_conditioning_is_live(
    checkpoint: Path, cfg: Config, context: str
) -> None:
    """The tokens alive at scoring time must be the ones the config declares, and cover `context`.

    This is the check that would have caught the blank cell-context token: the fine-tune fitted a
    summary for its own context and the checkpoint load replaced it with the previous stage's,
    leaving the only cell token zero-filled with its coverage flag off on every row.
    """
    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False).get("conditioning")
    if not saved:
        raise PreflightFailure(f"{checkpoint} carries no conditioning state at all")

    declared = sorted(
        name
        for name, block in (cfg.get("conditioning", {}).get("sources", {}) or {}).items()
        if block.get("enabled")
    )
    live = sorted(saved.get("source_names") or [])
    if live != declared:
        raise PreflightFailure(
            f"the checkpoint's live conditioning is {live} but the config declares {declared}"
        )

    masked = dict(saved.get("unavailable") or {})
    if masked:
        raise PreflightFailure(
            f"conditioning layer(s) {sorted(masked)} were masked on every row: {masked}"
        )

    summaries = (saved.get("sources") or {}).get("cell_embedding", {}).get("summary", {})
    if summaries:
        bare = context.split(":", 1)[-1]
        covered = [line for line in summaries if line.split(":", 1)[-1] == bare]
        if not covered:
            raise PreflightFailure(
                f"the cell-context token has no summary for {context!r}; it carries "
                f"{sorted(summaries)}. Every row of a {context!r} batch was conditioned on a "
                "zero vector with its coverage flag off."
            )
        logger.info("cell context covers %s", covered[0])
    logger.info("live conditioning tokens: %s", live)


def _shrink(cfg: Config, basis: Path, genes: list[str], cells: int, epochs: int) -> Config:
    """The real config with the read turned down, and its own basis so nothing real is touched."""
    small = Config(json.loads(json.dumps(dict(cfg))))
    for outer in _datasets(small).values():
        block = _data_block(outer)
        if block is not outer:
            outer["data"] = block
        read = dict(block.get("read", {}) or {})
        read.update(
            max_cells_per_group=cells,
            max_control_cells=cells * 4,
            min_cells_per_group=1,
        )
        block["read"] = read
        pre = dict(block.get("preprocessing", {}) or {})
        pre["n_highly_variable"] = 200
        block["preprocessing"] = pre
        block["latents"] = {"basis": str(basis), "key": "auto"}
    if "datasets" in small:
        small["datasets"] = _datasets(small)
    train = dict(small.get("train", {}) or {})
    train.update(
        max_epochs=epochs,
        patience=epochs,
        batch_size=32,
        num_workers=0,
        device="cpu",
        max_val_experiments=4,
        checkpoint_every_steps=10_000,
    )
    small["train"] = train
    model = dict(small.get("model", {}) or {})
    field = dict(model.get("velocity_field", {}) or {})
    field.update(width=32, depth=2, n_heads=2)
    model["velocity_field"] = field
    latent = dict(model.get("latent_space", {}) or {})
    pca = dict(latent.get("pca", {}) or {})
    pca["latent_dim"] = 8
    latent["pca"] = pca
    model["latent_space"] = latent
    small["model"] = model
    # Stage blocks override train.*, so the epoch cap has to be set there too or the gate runs the
    # real budget: the first real-file run trained the fine-tune for its full 20 epochs and took
    # 15 minutes instead of 7. A gate nobody wants to wait for stops being a gate.
    for name, stage in dict(small.get("stages", {}) or {}).items():
        block = dict(stage)
        block.update(max_epochs=epochs, patience=epochs)
        small["stages"][name] = block
    return small


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain", required=True)
    parser.add_argument("--finetune", required=True)
    parser.add_argument("--held-out-line", required=True)
    parser.add_argument("--context", required=True, help="the fine-tune's context, e.g. KOLF2.1J")
    parser.add_argument("--held-out-perturbations", default=None, help="the named novel set")
    parser.add_argument("--n-held-out", type=int, default=6)
    parser.add_argument("--cells", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--keep", action="store_true", help="keep the scratch directory")
    args = parser.parse_args(argv)

    configure_logging()
    pretrain_cfg = load_config(args.pretrain)
    finetune_cfg = load_config(args.finetune)

    # Cheapest first: this one reads no data at all.
    check_units_agree(pretrain_cfg, finetune_cfg)

    work = Path(tempfile.mkdtemp(prefix="geneflow-preflight-"))
    logger.info("scratch: %s", work)
    try:
        from geneflow.training.stages import default_loaders, finetune, pretrain

        basis = work / "basis"
        small_pre = _shrink(pretrain_cfg, basis, [], args.cells, args.epochs)
        small_fine = _shrink(finetune_cfg, basis, [], args.cells, args.epochs)

        # A handful of the real novel genes, so the split check runs over the real list.
        source = args.held_out_perturbations or (
            small_fine.get("stages", {}).get("finetune", {}).get("held_out_perturbations")
        )
        if not isinstance(source, str):
            raise PreflightFailure(
                "no held_out_perturbations file to check the split against; pass "
                "--held-out-perturbations"
            )
        names = json.loads(Path(source).read_text())
        if isinstance(names, dict):
            names = next(v for v in names.values() if isinstance(v, list))
        held_out = [str(g) for g in names][: args.n_held_out]
        held_out_path = work / "held_out.json"
        held_out_path.write_text(json.dumps(held_out))
        stage = dict(small_fine["stages"]["finetune"])
        stage["held_out_perturbations"] = str(held_out_path)
        stage["checkpoint_dir"] = str(work / "finetune")
        small_fine["stages"]["finetune"] = stage
        small_pre["stages"]["pretrain"] = {
            **dict(small_pre["stages"]["pretrain"]),
            "checkpoint_dir": str(work / "pretrain"),
            "max_epochs": args.epochs,
            "patience": args.epochs,
        }

        logger.info("stage one over the real files, %d cells a group", args.cells)
        first = pretrain(small_pre, device="cpu")

        logger.info("stage two, and the split it actually builds")
        fine_loaders = default_loaders(small_fine, "finetune")
        check_split_is_the_one_asked_for(fine_loaders, held_out)

        second = finetune(
            small_fine, pretrained=first.resume_from, loaders=fine_loaders, device="cpu"
        )
        check_conditioning_is_live(second.resume_from, small_fine, args.context)

        logger.info("scoring the slice, for the round trip only")
        from geneflow.evaluation.evaluate import evaluate_context

        evaluate_context(
            second.resume_from, small_fine, args.context, target_genes=held_out, n_cells=5
        )
    finally:
        if args.keep:
            logger.info("kept %s", work)
        else:
            shutil.rmtree(work, ignore_errors=True)

    print()
    print("PREFLIGHT PASSED: units agree, the scored split is the named set, and the")
    print("conditioning alive at scoring time is the one the config declares.")
    print("No metric here means anything — this slice is far too small to score.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PreflightFailure as exc:
        print(f"\nPREFLIGHT FAILED\n\n{exc}\n", file=sys.stderr)
        raise SystemExit(2) from exc
