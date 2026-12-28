"""Files on disk to scored baselines, in one test.

Every other test in this suite covers one layer. This one covers the seam: a YAML config like the
ones in ``configs/data/``, real ``.h5ad`` files (small, synthetic, written here), the loader, the
leave-one-context-out split, the baselines and the score table. It is the test that would have
caught the state this project was in for a week — every layer implemented and tested, and nothing
able to run from one end to the other.

It is deliberately not a test of the *numbers*: the data is synthetic, so a score here says the
pipeline runs and the floors order sensibly, not that anything is biologically true.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import yaml

from geneflow.data.loaders import load_population
from geneflow.data.registry import specs_from_config
from geneflow.evaluation.report import (
    dataset_summary,
    format_scores,
    format_summary,
    run_baselines,
    split_for_context,
)

GENES = ["AARS1", "BRCA1", "CDK2", "EIF4A1", "MYC"]
FEATURES = [f"GENE{i:03d}" for i in range(24)]
CONTROL = "non-targeting"


def _write_line(path: Path, cell_line: str, seed: int, n_per_group: int = 60) -> None:
    """One context's ``.h5ad``, raw counts, with the effects shared across contexts.

    The effect of a gene is drawn from the gene's name rather than the context's seed, so the
    same knockdown does the same thing in every context. That is the structure transfer depends
    on, and without it no baseline that pools training lines could beat the control mean here.
    """
    rng = np.random.default_rng(seed)
    base = rng.gamma(2.0, 2.0, size=len(FEATURES))

    blocks, labels, barcodes = [], [], []
    for group in [CONTROL, *GENES]:
        if group == CONTROL:
            rate = base
        else:
            effect = np.random.default_rng(abs(hash(group)) % 2**32).normal(size=len(FEATURES))
            rate = np.clip(base * np.exp(0.6 * effect), 0.05, None)
        blocks.append(rng.poisson(rate, size=(n_per_group, len(FEATURES))))
        labels.extend([group] * n_per_group)
        barcodes.extend(f"{cell_line}_{group}_{i}" for i in range(n_per_group))

    adata = ad.AnnData(
        X=np.concatenate(blocks).astype(np.float32),
        obs=pd.DataFrame(
            {"target_gene": labels, "cell_line": cell_line}, index=pd.Index(barcodes)
        ),
        var=pd.DataFrame(index=pd.Index(FEATURES)),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)


@pytest.fixture
def atlas(tmp_path: Path) -> Path:
    """Three contexts and a config pointing at them, shaped like ``configs/data/``."""
    lines = {"L1": 1, "L2": 2, "L3": 3}
    for i, (line, seed) in enumerate(lines.items()):
        _write_line(tmp_path / "data" / f"{line}.h5ad", line, seed=seed + 10 * i)

    config = {
        "data": {
            "name": "synthetic",
            "root": str(tmp_path / "data"),
            "format": "h5ad",
            "control_label": CONTROL,
            "cell_lines": {line: {"path": f"{line}.h5ad"} for line in lines},
            "obs_keys": {"target_gene": "target_gene", "cell_line": "cell_line"},
            "var_keys": {"index": "symbol", "feature_space": "symbol"},
            "read": {"chunk_size": 100, "max_cells_per_group": 50, "max_control_cells": 60},
            "preprocessing": {"target_sum": 1.0e4, "log1p": True},
        },
        "split": {"strategy": "leave_one_line_out", "seed": 0},
    }
    path = tmp_path / "synthetic.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_a_config_on_disk_becomes_scored_baselines(atlas: Path) -> None:
    (spec,) = specs_from_config(yaml.safe_load(atlas.read_text()))
    data = load_population(spec)

    # The loader honoured the per-group cap from the config rather than reading everything.
    assert sorted(data.cell_lines) == ["synthetic:L1", "synthetic:L2", "synthetic:L3"]
    assert data.n_features == len(FEATURES)
    assert data.feature_names == FEATURES
    for key, array in data.perturbed.items():
        assert array.shape[0] <= 50, key

    summaries = {s.cell_line: s for s in dataset_summary(data)}
    assert all(s.perturbations == len(GENES) for s in summaries.values())
    assert "perturbations" in format_summary(list(summaries.values()))

    held_out = "synthetic:L3"
    train, test = split_for_context(data, held_out)
    assert held_out not in {key.cell_line for key in train.perturbed}

    results = run_baselines(
        train, test, held_out, kinds=("control_mean", "additive", "nearest_neighbour"), seed=0
    )
    assert set(results) == {"control_mean", "additive", "nearest_neighbour"}
    for kind, scores in results.items():
        assert scores["n_perturbations"] == len(GENES), kind
        assert np.isfinite(scores["wasserstein_similarity"]), kind
        assert 0.0 <= scores["pert_discrimination"] <= 1.0, kind

    # Pooling the training contexts should beat predicting the control, since the synthetic
    # effects are shared across contexts by construction.
    assert results["additive"]["delta_pearson"] > 0.5
    # A similarity, so the better arm scores higher.
    assert (
        results["additive"]["wasserstein_similarity"]
        > results["control_mean"]["wasserstein_similarity"]
    )
    assert "delta_pearson" in format_scores(results)


def test_the_loader_normalises_as_the_config_says(atlas: Path) -> None:
    """log1p of a library-size normalised count, not the raw count that is on disk."""
    (spec,) = specs_from_config(yaml.safe_load(atlas.read_text()))
    data = load_population(spec)
    values = np.concatenate([array.ravel() for array in data.control.values()])
    assert values.min() >= 0.0
    assert values.max() < 15.0  # log1p of a 1e4-normalised count, not a raw Poisson draw
    assert spec.normalisation.units == "log1p"


def test_predictions_can_be_written_for_cell_eval(atlas: Path, tmp_path: Path) -> None:
    """The last seam: a scored prediction becomes an ``.h5ad`` on disk.

    Written in the data's own units, which is log1p here because that is what the config
    normalises to. See :func:`test_log_space_predictions_cannot_be_declared_as_counts` for why
    that matters for a real submission.
    """
    from geneflow.baselines.factory import build_baseline
    from geneflow.evaluation.predictions import evaluate_predictor

    (spec,) = specs_from_config(yaml.safe_load(atlas.read_text()))
    data = load_population(spec)
    train, test = split_for_context(data, "synthetic:L2")

    predicted, real = evaluate_predictor(
        build_baseline("additive", seed=0), train, test, "synthetic:L2"
    )
    pred_path = predicted.to_h5ad(
        tmp_path / "pred.h5ad",
        reference_genes=real.feature_names,
        input_type="lognorm",
        counts_mode="none",
    )
    real_path = real.to_h5ad(tmp_path / "real.h5ad", input_type="lognorm", counts_mode="none")

    written = ad.read_h5ad(pred_path)
    assert list(written.var_names) == FEATURES
    assert set(written.obs["target_gene"]) == {*GENES, CONTROL}
    assert ad.read_h5ad(real_path).n_vars == len(FEATURES)


def test_log_space_predictions_cannot_be_declared_as_counts(
    atlas: Path, tmp_path: Path
) -> None:
    """A real gap, pinned rather than worked around.

    cell-eval2's ``input_type="counts"`` refuses fractional and negative values. A baseline
    trained on log1p-normalised data predicts in log1p space, where an effect is routinely
    negative, so there is no ``counts_mode`` that makes such a prediction a count matrix: Poisson
    sampling a negative rate is undefined and rounding it still leaves it negative. Writing a
    submission therefore needs predictions in count space — either the data loaded unnormalised,
    or a decoder emitting expected counts — and not a formatting flag at the end.
    """
    from geneflow.baselines.factory import build_baseline
    from geneflow.evaluation.predictions import evaluate_predictor

    (spec,) = specs_from_config(yaml.safe_load(atlas.read_text()))
    data = load_population(spec)
    train, test = split_for_context(data, "synthetic:L2")
    predicted, _ = evaluate_predictor(
        build_baseline("additive", seed=0), train, test, "synthetic:L2"
    )

    with pytest.raises(ValueError, match="negative"):
        predicted.to_h5ad(tmp_path / "pred.h5ad", input_type="counts", counts_mode="sample")


def test_a_trained_checkpoint_can_be_scored_on_a_held_out_context(
    atlas: Path, tmp_path: Path
) -> None:
    """Train, save, reload, score — the path that `evaluate_context` was a stub for.

    Until this worked there was no way to put a trained geneFlow run on the same footing as the
    baselines, so there was nothing to compare against the 0.595 discrimination floor that the
    STRING lookup set reaches (0.405 under the old lower-is-better convention). The assertion that
    matters is not the values, which are meaningless on synthetic
    counts, but that the checkpoint is *self-contained*: a fresh process rebuilds the field at the
    right width, restores the conditioning the weights were trained against, and reuses the cached
    latent basis instead of fitting a new one.
    """
    from geneflow.data.loaders import build_dataloaders, latent_basis_path
    from geneflow.data.splits import SplitSpec
    from geneflow.evaluation.evaluate import evaluate_context
    from geneflow.training.stages import pretrain
    from geneflow.utils.config import Config

    cfg = Config(
        {
            **yaml.safe_load(atlas.read_text()),
            "model": {
                "latent_space": {"kind": "pca", "pca": {"latent_dim": 4, "whiten": True}},
                # width/depth are the keys build_velocity_field reads. hidden_dim/n_layers are
                # ignored silently, which built the full 1024x6 field and wrote a ~500 MB
                # checkpoint twice a run — slow, and flaky when the write was truncated.
                "velocity_field": {"width": 32, "depth": 2, "n_heads": 2, "time_dim": 8},
            },
            "conditioning": {
                "sources": {"cell_embedding": {"enabled": True, "include_dispersion": True}}
            },
            "train": {
                "batch_size": 16,
                "num_workers": 0,
                "seed": 0,
                "device": "cpu",
                "max_epochs": 1,
                "monitor": "energy_distance",
                "checkpoint_dir": str(tmp_path / "ckpt"),
                "lr": 1.0e-3,
                "optimizer": "adamw",
                "max_val_experiments": 4,
            },
            "stages": {"pretrain": {"datasets": ["synthetic"], "max_epochs": 1}},
        }
    )
    cfg["data"]["latents"] = {"basis": str(tmp_path / "basis"), "key": "auto"}
    cfg["data"]["preprocessing"]["n_highly_variable"] = 12

    split = SplitSpec(train_lines=["L1"], val_lines=["L2"], test_lines=["L3"])
    result = pretrain(cfg, loaders=build_dataloaders(cfg, split), device="cpu")
    assert result.resume_from.exists()

    basis_mtime = latent_basis_path(cfg).stat().st_mtime
    scores = evaluate_context(result.resume_from, cfg, "L3")

    assert latent_basis_path(cfg).stat().st_mtime == basis_mtime, "the basis was refitted"
    for metric in (
        "wasserstein_similarity",
        "delta_pearson",
        "pert_discrimination",
        "n_perturbations",
    ):
        assert metric in scores, f"{metric} missing; baselines report it and so must the model"
    assert scores["n_perturbations"] > 0
    assert np.isfinite(scores["wasserstein_similarity"])
