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
    """Cell-level checks need 50 cells on both sides, and how many we transport is our choice."""
    genes = ["GENE_A"] * 60 + ["GENE_B"] * 10 + ["non-targeting"] * 5
    thin = check_cells_per_perturbation(genes)
    assert thin == {"GENE_B": 10}
    assert MIN_CELLS_PER_PERTURBATION == 50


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


def test_the_unverified_list_is_not_empty() -> None:
    """What the README does not settle is written down rather than guessed."""
    assert CELL_EVAL_UNVERIFIED
    assert any("var" in item for item in CELL_EVAL_UNVERIFIED)
