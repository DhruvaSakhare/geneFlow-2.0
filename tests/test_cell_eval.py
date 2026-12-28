"""The cell-eval2 adapter: the checks that stop a bad submission before it is written."""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.evaluation.cell_eval import (
    CELL_EVAL_UNVERIFIED,
    MIN_CELLS_PER_PERTURBATION,
    build_run_command,
    check_cells_per_perturbation,
    check_fractional,
    check_genes_match,
    prepare_counts,
    write_predictions,
)

GENES = ["AAA", "BBB", "CCC"]


# --------------------------------------------------------------------------- counts


def test_sampling_gives_integers_around_the_predicted_mean() -> None:
    mean = np.full((2000, 3), 4.0, dtype=np.float32)
    sampled = prepare_counts(mean, mode="sample", rng=np.random.default_rng(0))
    assert np.allclose(sampled, np.rint(sampled))
    assert sampled.mean() == pytest.approx(4.0, abs=0.1)


def test_sampling_adds_the_spread_rounding_does_not() -> None:
    """The population's spread is part of what gets scored, so the choice matters."""
    mean = np.full((2000, 3), 4.0, dtype=np.float32)
    sampled = prepare_counts(mean, mode="sample", rng=np.random.default_rng(1))
    rounded = prepare_counts(mean, mode="round")
    assert sampled.std() > 1.5
    assert rounded.std() == 0.0


def test_rounding_is_deterministic() -> None:
    values = np.array([[0.4, 1.6, 2.5]], dtype=np.float32)
    assert np.allclose(prepare_counts(values, mode="round"), [[0.0, 2.0, 2.0]])


def test_none_leaves_the_values_alone() -> None:
    values = np.array([[0.4, 1.6]], dtype=np.float32)
    assert np.allclose(prepare_counts(values, mode="none"), values)


def test_sampling_is_reproducible_given_a_seed() -> None:
    mean = np.full((50, 3), 3.0, dtype=np.float32)
    a = prepare_counts(mean, mode="sample", rng=np.random.default_rng(7))
    b = prepare_counts(mean, mode="sample", rng=np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_negative_predictions_are_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        prepare_counts(np.array([[-0.1, 1.0]]), mode="round")


def test_unknown_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        prepare_counts(np.ones((2, 2)), mode="ceil")


# --------------------------------------------------------------------------- validation


def test_fractional_counts_are_caught_before_cell_eval_sees_them() -> None:
    """Our decoder emits expected counts, which are fractional by construction."""
    with pytest.raises(ValueError, match="validate_input will refuse"):
        check_fractional(np.array([[1.0, 2.5]]), input_type="counts")


def test_integers_pass_the_counts_check() -> None:
    check_fractional(np.array([[1.0, 2.0]]), input_type="counts")


def test_fractional_values_are_fine_when_not_declared_as_counts() -> None:
    check_fractional(np.array([[1.0, 2.5]]), input_type="normalized")


def test_prepared_counts_pass_their_own_check() -> None:
    mean = np.random.default_rng(0).uniform(0, 10, (100, 3)).astype(np.float32)
    for mode in ("sample", "round"):
        check_fractional(prepare_counts(mean, mode=mode, rng=np.random.default_rng(0)), "counts")


def test_thin_perturbations_are_reported() -> None:
    """The floor is cell-eval2's own, which is 4 -- read from context.MIN_CELLS, not assumed.

    This test asserted 50 until the package was actually installed and read. At 4, essentially
    every held-out perturbation qualifies at any cap we use, so the cell-count floor is not the
    constraint it was treated as.
    """
    assert MIN_CELLS_PER_PERTURBATION == 4
    genes = ["GENE_A"] * 60 + ["GENE_B"] * 2 + ["non-targeting"] * 5
    assert check_cells_per_perturbation(genes) == {"GENE_B": 2}


def test_a_perturbation_at_the_floor_is_not_thin() -> None:
    """Exactly at the floor passes; one below does not. Off-by-one here silently drops genes."""
    assert check_cells_per_perturbation(["A"] * MIN_CELLS_PER_PERTURBATION) == {}
    short = MIN_CELLS_PER_PERTURBATION - 1
    assert check_cells_per_perturbation(["A"] * short) == {"A": short}


def test_a_fully_covered_prediction_reports_nothing() -> None:
    genes = ["GENE_A"] * 60 + ["GENE_B"] * 55
    assert check_cells_per_perturbation(genes) == {}


def test_gene_space_mismatch_is_refused() -> None:
    with pytest.raises(ValueError, match="missing"):
        check_genes_match(["AAA", "BBB"], ["AAA", "BBB", "CCC"])


def test_gene_order_mismatch_is_refused() -> None:
    """Same genes, wrong order: scores the model against the wrong genes and looks plausible."""
    with pytest.raises(ValueError, match="different order"):
        check_genes_match(["BBB", "AAA", "CCC"], GENES)


def test_matching_gene_space_passes() -> None:
    check_genes_match(GENES, GENES)


# --------------------------------------------------------------------------- command


def test_run_command_matches_cell_eval2s_interface(tmp_path) -> None:
    command = build_run_command(tmp_path / "pred.h5ad", tmp_path / "real.h5ad", tmp_path / "out")
    assert command[:2] == ["cell-eval2", "run"]
    assert "-ap" in command and "-ar" in command
    assert command[command.index("--preset") + 1] == "vcc2026"
    assert command[command.index("--pert-col") + 1] == "target_gene"
    assert command[command.index("--control") + 1] == "non-targeting"


def test_preset_is_overridable(tmp_path) -> None:
    command = build_run_command(tmp_path / "p.h5ad", tmp_path / "r.h5ad", tmp_path, preset="v2")
    assert command[command.index("--preset") + 1] == "v2"


# --------------------------------------------------------------------------- writing


def test_writer_validates_shapes_before_anything_else(tmp_path) -> None:
    with pytest.raises(ValueError, match="cells but"):
        write_predictions(tmp_path / "p.h5ad", np.ones((3, 3)), ["A", "B"], GENES)
    with pytest.raises(ValueError, match="columns but"):
        write_predictions(tmp_path / "p.h5ad", np.ones((2, 3)), ["A", "B"], ["AAA"])


def test_writer_rejects_fractional_counts(tmp_path) -> None:
    with pytest.raises(ValueError, match="validate_input"):
        write_predictions(tmp_path / "p.h5ad", np.full((2, 3), 1.5), ["A", "B"], GENES)


def test_writer_checks_the_reference_gene_order(tmp_path) -> None:
    with pytest.raises(ValueError, match="different order"):
        write_predictions(
            tmp_path / "p.h5ad",
            np.ones((2, 3)),
            ["A", "B"],
            ["CCC", "BBB", "AAA"],
            reference_genes=GENES,
        )


def test_the_writer_round_trips_through_anndata(tmp_path) -> None:
    """What is written is what cell-eval2 reads: X, the perturbation column, and gene order."""
    import anndata as ad

    expression = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]], dtype=np.float32)
    path = write_predictions(
        tmp_path / "p.h5ad", expression, ["A", "B"], GENES, reference_genes=GENES
    )

    written = ad.read_h5ad(path)
    assert list(written.var_names) == GENES
    assert list(written.obs["target_gene"]) == ["A", "B"]
    np.testing.assert_allclose(written.X.toarray(), expression)


def test_the_writer_honours_the_perturbation_column_name(tmp_path) -> None:
    import anndata as ad

    path = write_predictions(
        tmp_path / "p.h5ad",
        np.ones((2, 3), dtype=np.float32),
        ["A", "B"],
        GENES,
        pert_col="gene_target",
    )
    assert "gene_target" in ad.read_h5ad(path).obs.columns


def test_the_writer_still_validates_before_writing(tmp_path) -> None:
    """Fractional values declared as counts are refused, and no file is left behind."""
    path = tmp_path / "p.h5ad"
    with pytest.raises(ValueError):
        write_predictions(path, np.full((2, 3), 0.5), ["A", "B"], GENES, input_type="counts")
    assert not path.exists()


def test_what_was_settled_is_recorded_with_how() -> None:
    """The var conventions were the dangerous ones, so they must be written down, not remembered.

    A wrong var convention scores the wrong genes and still returns plausible numbers, so the
    record of what was checked is part of the guard rather than documentation of it.
    """
    from geneflow.evaluation.cell_eval import CELL_EVAL_VERIFIED

    for topic in ("var naming", "var order", "per-cell or pseudobulk", "cell floor", "package"):
        assert topic in CELL_EVAL_VERIFIED, f"{topic} is not recorded as settled"

    # The two that would fail silently: order is strict, naming is not.
    assert "exactly" in CELL_EVAL_VERIFIED["var order"]
    assert "Agnostic" in CELL_EVAL_VERIFIED["var naming"]


def test_what_is_still_unsettled_is_also_recorded() -> None:
    """An empty unverified list would claim more certainty than was earned."""
    assert CELL_EVAL_UNVERIFIED
    assert any("counts" in item for item in CELL_EVAL_UNVERIFIED)


def test_the_competition_metric_set_is_pinned() -> None:
    """Ten metrics, from the package's own profile -- not the six we had been saying."""
    from geneflow.evaluation.cell_eval import VCC2026_METRICS

    assert len(VCC2026_METRICS) == 10
    assert "pds_cosine" in VCC2026_METRICS
    # None of the genuinely cell-level covariance metrics is in the competition set.
    assert not any(name.startswith("cell_cov") for name in VCC2026_METRICS)


def test_our_perturbation_column_is_not_cell_evals_default() -> None:
    """The trap worth a test: cell-eval2 defaults to 'target', our column is 'target_gene'.

    Left unpassed, the scorer finds no perturbations rather than erroring informatively.
    """
    from geneflow.evaluation.cell_eval import CELL_EVAL_PERT_COL, DEFAULT_PERT_COL

    assert CELL_EVAL_PERT_COL != DEFAULT_PERT_COL


def test_the_long_format_is_pivoted_per_metric_not_averaged_across_metrics() -> None:
    """cell-eval2 0.23.0 returns one row per (perturbation, metric) with the number in "value".

    Averaging every numeric column -- which is what the wide branch does -- collapses the ten-metric
    profile into one mean over correlations, mean squared errors and Jaccard indices. It produced a
    plausible 0.4398 for the mean-effect floor and 0.4387 for bilinear, which is a number in the
    shape of a score that answers no question at all.
    """
    import pandas as pd

    from geneflow.evaluation.cell_eval import _flatten_cell_eval_result

    frame = pd.DataFrame(
        {
            "perturbation": ["A", "B", "A", "B"],
            "metric": ["pds_cosine", "pds_cosine", "expr_mse_unbiased", "expr_mse_unbiased"],
            "value": [0.8, 0.6, -0.02, -0.04],
        }
    )
    scores = _flatten_cell_eval_result(frame)

    assert scores["pds_cosine"] == pytest.approx(0.7)
    assert scores["expr_mse_unbiased"] == pytest.approx(-0.03)
    assert "value" not in scores, "the long format's value column is not itself a metric"


def test_a_metric_gated_out_everywhere_is_reported_rather_than_dropped() -> None:
    """All-NaN means the metric did not apply, not that we failed to compute it.

    Dropping the row silently makes a gated metric indistinguishable from one we never ran, which
    is the difference between "cell-eval2 declined to score this" and "we forgot".
    """
    import pandas as pd

    from geneflow.evaluation.cell_eval import _flatten_cell_eval_result

    frame = pd.DataFrame(
        {
            "perturbation": ["A", "B", "A", "B"],
            "metric": ["de_reach_raw", "de_reach_raw", "pds_cosine", "pds_cosine"],
            "value": [float("nan"), float("nan"), 0.5, 0.7],
        }
    )
    scores = _flatten_cell_eval_result(frame)

    assert scores["de_reach_raw__all_nan"] == 1.0
    assert "de_reach_raw" not in scores
    assert scores["pds_cosine"] == pytest.approx(0.6)


def test_a_partly_gated_metric_averages_what_is_there_and_says_how_much_is_missing() -> None:
    """Two of three perturbations scored is a mean over two, with the omission on the record.

    Without the count, a metric averaged over a third of the panel is reported beside one averaged
    over all of it, with nothing to tell them apart.
    """
    import pandas as pd

    from geneflow.evaluation.cell_eval import _flatten_cell_eval_result

    frame = pd.DataFrame(
        {
            "perturbation": ["A", "B", "C"],
            "metric": ["pds_cosine"] * 3,
            "value": [0.4, 0.6, float("nan")],
        }
    )
    scores = _flatten_cell_eval_result(frame)

    assert scores["pds_cosine"] == pytest.approx(0.5)
    assert scores["pds_cosine__n_omitted"] == 1.0
