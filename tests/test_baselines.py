"""The baselines, and the shared predictor interface they and geneFlow both answer to."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from geneflow.baselines import (
    AdditiveEffectBaseline,
    ControlMeanBaseline,
    GeneSimilarity,
    LinearEffectBaseline,
    NearestPerturbationBaseline,
    build_baseline,
    build_predictor,
)
from geneflow.cli import main
from geneflow.conditioning.graph import GeneGraph
from geneflow.evaluation.predictions import (
    build_requests,
    evaluate_predictor,
    observed_set,
    run_predictor,
)
from geneflow.models.predictor import (
    ExperimentKey,
    GeneFlowPredictor,
    PopulationData,
    PredictionRequest,
    pooled_effect,
)
from geneflow.models.sampler import FlowSampler
from geneflow.models.velocity_field import VelocityField

N_FEATURES = 6
N_CELLS = 40
GENES = ["AAA", "BBB", "CCC"]
LINES = ["K562", "HepG2"]


def make_populations(
    lines: list[str] | None = None,
    genes: list[str] | None = None,
    seed: int = 0,
) -> PopulationData:
    """Populations whose effects are exactly ``effect_of(gene)``, line baselines aside."""
    rng = np.random.default_rng(seed)
    lines = lines or LINES
    genes = genes or GENES
    control = {
        line: (rng.normal(size=(N_CELLS, N_FEATURES)) + i).astype(np.float32)
        for i, line in enumerate(lines)
    }
    perturbed = {}
    for line in lines:
        for gene in genes:
            perturbed[ExperimentKey(line, gene)] = (
                control[line] + effect_of(gene)
            ).astype(np.float32)
    return PopulationData(
        control=control,
        perturbed=perturbed,
        feature_names=[f"GENE{i}" for i in range(N_FEATURES)],
    )


def effect_of(gene: str) -> np.ndarray:
    """A fixed, gene-specific shift, so a baseline's arithmetic can be checked exactly."""
    base = np.zeros(N_FEATURES, dtype=np.float64)
    base[GENES.index(gene) % N_FEATURES] = 2.0 + GENES.index(gene)
    return base


@pytest.fixture
def data() -> PopulationData:
    return make_populations()


# --------------------------------------------------------------------------- shared interface


def test_population_data_rejects_a_line_without_controls() -> None:
    with pytest.raises(ValueError, match="no control population"):
        PopulationData(
            control={"K562": np.zeros((4, N_FEATURES))},
            perturbed={ExperimentKey("HepG2", "AAA"): np.zeros((4, N_FEATURES))},
        )


def test_population_data_rejects_mismatched_widths() -> None:
    with pytest.raises(ValueError, match="disagree on feature count"):
        PopulationData(
            control={"K562": np.zeros((4, 3))},
            perturbed={ExperimentKey("K562", "AAA"): np.zeros((4, 5))},
        )


def test_mean_effect_subtracts_the_same_line(data: PopulationData) -> None:
    for line in LINES:
        for gene in GENES:
            effect = data.mean_effect(ExperimentKey(line, gene))
            assert np.allclose(effect, effect_of(gene), atol=1e-5)


def test_subset_applies_a_split(data: PopulationData) -> None:
    train = data.subset(exclude_cell_lines=["HepG2"])
    assert train.cell_lines == ["K562"]
    assert all(key.cell_line == "K562" for key in train.perturbed)
    held_out = data.subset(cell_lines=["HepG2"], target_genes=["AAA"])
    assert held_out.target_genes == ["AAA"]


def test_pooled_effect_returns_none_for_an_unknown_gene(data: PopulationData) -> None:
    assert pooled_effect(data.effects_by_gene(), "ZZZ") is None


def test_resample_respects_the_requested_size(data: PopulationData) -> None:
    predictor = ControlMeanBaseline().fit(data)
    request = PredictionRequest("HepG2", "AAA", data.control["HepG2"], n_cells=97)
    assert predictor.predict(request).shape == (97, N_FEATURES)


# --------------------------------------------------------------------------- control mean


def test_control_mean_returns_the_controls_unchanged(data: PopulationData) -> None:
    predictor = ControlMeanBaseline().fit(data)
    control = data.control["HepG2"]
    predicted = predictor.predict(PredictionRequest("HepG2", "AAA", control))
    assert np.allclose(predicted, control)


def test_control_mean_predicts_a_zero_effect(data: PopulationData) -> None:
    """Its defining property, and the reason effect metrics are reported beside population ones."""
    predictor = ControlMeanBaseline().fit(data)
    control = data.control["HepG2"]
    predicted = predictor.predict(PredictionRequest("HepG2", "CCC", control))
    assert np.allclose(predicted.mean(axis=0) - control.mean(axis=0), 0.0, atol=1e-5)


def test_control_mean_in_mean_mode_has_no_spread(data: PopulationData) -> None:
    predictor = ControlMeanBaseline(mode="mean").fit(data)
    predicted = predictor.predict(PredictionRequest("HepG2", "AAA", data.control["HepG2"]))
    assert np.allclose(predicted.std(axis=0), 0.0, atol=1e-5)


def test_control_mean_rejects_an_unknown_mode() -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        ControlMeanBaseline(mode="median")


# --------------------------------------------------------------------------- additive


def test_additive_recovers_the_effect_it_was_shown(data: PopulationData) -> None:
    train = data.subset(exclude_cell_lines=["HepG2"])
    predictor = AdditiveEffectBaseline().fit(train)
    for gene in GENES:
        assert np.allclose(predictor.effect_for(gene), effect_of(gene), atol=1e-5)


def test_additive_transfers_across_cell_lines(data: PopulationData) -> None:
    """Fitted on K562 alone it predicts HepG2's perturbed mean exactly: the shift is shared."""
    train = data.subset(exclude_cell_lines=["HepG2"])
    predictor = AdditiveEffectBaseline(clip_min=None).fit(train)
    control = data.control["HepG2"]
    predicted = predictor.predict(PredictionRequest("HepG2", "BBB", control))
    observed = data.perturbed[ExperimentKey("HepG2", "BBB")]
    assert np.allclose(predicted.mean(axis=0), observed.mean(axis=0), atol=1e-4)


def test_additive_falls_back_to_the_global_effect(data: PopulationData) -> None:
    predictor = AdditiveEffectBaseline().fit(data)
    expected = np.stack([effect_of(gene) for gene in GENES]).mean(axis=0)
    assert np.allclose(predictor.effect_for("NEVER_SEEN"), expected, atol=1e-5)


def test_additive_can_refuse_an_unseen_gene(data: PopulationData) -> None:
    predictor = AdditiveEffectBaseline(fallback="error").fit(data)
    with pytest.raises(KeyError, match="never perturbed"):
        predictor.effect_for("NEVER_SEEN")


def test_additive_shrinkage_moves_towards_the_global_effect(data: PopulationData) -> None:
    plain = AdditiveEffectBaseline().fit(data).effect_for("CCC")
    shrunk = AdditiveEffectBaseline(shrinkage=0.5).fit(data).effect_for("CCC")
    glob = AdditiveEffectBaseline().fit(data).effect_for("NEVER_SEEN")
    assert np.linalg.norm(shrunk - glob) < np.linalg.norm(plain - glob)


def test_additive_clip_min_keeps_predictions_non_negative(data: PopulationData) -> None:
    predictor = AdditiveEffectBaseline(clip_min=0.0).fit(data)
    predicted = predictor.predict(PredictionRequest("K562", "AAA", data.control["K562"]))
    assert (predicted >= 0.0).all()


def test_additive_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="shrinkage"):
        AdditiveEffectBaseline(shrinkage=1.5)
    with pytest.raises(ValueError, match="unknown fallback"):
        AdditiveEffectBaseline(fallback="guess")


# --------------------------------------------------------------------------- linear


def gene_features() -> dict[str, np.ndarray]:
    """One-hot-ish features, enough for ridge to recover a gene-specific effect."""
    return {
        gene: np.eye(len(GENES))[i].astype(np.float64) for i, gene in enumerate(GENES)
    }


def test_linear_predicts_effects_from_gene_features(data: PopulationData) -> None:
    predictor = LinearEffectBaseline(alpha=1e-6).fit(data, gene_features())
    for gene in GENES:
        assert np.allclose(predictor.effect_for(gene), effect_of(gene), atol=1e-3)


def test_linear_generalises_to_a_gene_never_perturbed(data: PopulationData) -> None:
    """The point of this baseline: a gene with features but no training experiment still gets
    a prediction, which the lookup cannot give."""
    features = gene_features()
    features["DDD"] = features["AAA"].copy()
    predictor = LinearEffectBaseline(alpha=1e-6).fit(data, features)
    assert np.allclose(predictor.effect_for("DDD"), effect_of("AAA"), atol=1e-3)


def test_linear_falls_back_for_a_gene_with_no_features(data: PopulationData) -> None:
    predictor = LinearEffectBaseline().fit(data, gene_features())
    expected = np.stack([effect_of(gene) for gene in GENES]).mean(axis=0)
    assert np.allclose(predictor.effect_for("UNCOVERED"), expected, atol=1e-5)


def test_linear_needs_features(data: PopulationData) -> None:
    with pytest.raises(ValueError, match="per-gene feature vectors"):
        LinearEffectBaseline().fit(data)


def test_linear_rejects_features_for_no_training_gene(data: PopulationData) -> None:
    with pytest.raises(ValueError, match="same gene symbols"):
        LinearEffectBaseline().fit(data, {"ENSG00000001": np.ones(3)})


def test_linear_refits_on_another_fold_without_repeating_features(
    data: PopulationData,
) -> None:
    predictor = LinearEffectBaseline(alpha=1e-6).fit(data, gene_features())
    predictor.fit(data.subset(exclude_cell_lines=["HepG2"]))
    assert np.allclose(predictor.effect_for("AAA"), effect_of("AAA"), atol=1e-3)


# --------------------------------------------------------------------------- nearest neighbour


def test_neighbour_transfers_from_the_most_similar_perturbation(
    data: PopulationData,
) -> None:
    """AAA and DDD share a feature vector, so DDD borrows AAA's effect."""
    features = gene_features()
    features["DDD"] = features["AAA"].copy()
    predictor = NearestPerturbationBaseline(
        similarity=GeneSimilarity.from_vectors(features), k=1
    ).fit(data)
    assert predictor.neighbours_of("DDD")[0][0] == "AAA"
    assert np.allclose(predictor.effect_for("DDD"), effect_of("AAA"), atol=1e-5)


def test_neighbour_excludes_the_gene_itself_by_default(data: PopulationData) -> None:
    """Otherwise it would collapse into the additive baseline under leave-one-cell-line-out."""
    predictor = NearestPerturbationBaseline(
        similarity=GeneSimilarity.from_vectors(gene_features())
    ).fit(data)
    assert all(gene != "AAA" for gene, _ in predictor.neighbours_of("AAA"))

    collapsed = NearestPerturbationBaseline(
        similarity=GeneSimilarity.from_vectors(gene_features()), exclude_self=False
    ).fit(data)
    assert collapsed.neighbours_of("AAA")[0][0] == "AAA"
    assert np.allclose(collapsed.effect_for("AAA"), effect_of("AAA"), atol=1e-5)


def test_neighbour_effect_similarity_is_built_from_training_data_only(
    data: PopulationData,
) -> None:
    train = data.subset(exclude_cell_lines=["HepG2"])
    predictor = NearestPerturbationBaseline(similarity="effect").fit(train)
    assert predictor.similarity_source == "effect"
    assert set(predictor.gene_effects) == set(GENES)


def test_neighbour_cannot_place_a_gene_the_similarity_does_not_cover(
    data: PopulationData,
) -> None:
    predictor = NearestPerturbationBaseline(similarity="effect", fallback="error").fit(data)
    with pytest.raises(KeyError, match="has no vector"):
        predictor.effect_for("NEVER_SEEN")


def test_neighbour_min_similarity_falls_back_rather_than_reaching(
    data: PopulationData,
) -> None:
    predictor = NearestPerturbationBaseline(
        similarity=GeneSimilarity.from_vectors(gene_features()),
        min_similarity=0.9,
        fallback="zero",
    ).fit(data)
    assert predictor.neighbours_of("AAA") == []
    assert np.allclose(predictor.effect_for("AAA"), 0.0)


def test_neighbour_weights_by_similarity(data: PopulationData) -> None:
    features = {
        "AAA": np.array([1.0, 0.0]),
        "BBB": np.array([0.0, 1.0]),
        "CCC": np.array([0.0, 1.0]),
        "DDD": np.array([1.0, 0.2]),
    }
    predictor = NearestPerturbationBaseline(
        similarity=GeneSimilarity.from_vectors(features), k=2, weighting="similarity"
    ).fit(data)
    neighbours = dict(predictor.neighbours_of("DDD"))
    assert set(neighbours) == {"AAA", "BBB"} or set(neighbours) == {"AAA", "CCC"}
    assert neighbours["AAA"] > next(v for k, v in neighbours.items() if k != "AAA")


def test_gene_similarity_from_graph_symmetrises_the_edges() -> None:
    graph = GeneGraph(
        gene_names=["AAA", "BBB", "CCC"],
        edge_index=torch.tensor([[0], [1]]),
        edge_weight=torch.tensor([0.9]),
    )
    similarity = GeneSimilarity.from_graph(graph)
    assert similarity.similarity("AAA", "BBB") == pytest.approx(0.9)
    assert similarity.similarity("BBB", "AAA") == pytest.approx(0.9)
    assert similarity.similarity("AAA", "CCC") == 0.0


def test_gene_similarity_wants_exactly_one_source() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        GeneSimilarity()
    with pytest.raises(ValueError, match="exactly one"):
        GeneSimilarity(vectors={}, edges={})


def test_neighbour_names_the_asset_a_string_similarity_needs() -> None:
    with pytest.raises(ValueError, match="external asset"):
        NearestPerturbationBaseline(similarity="graph")
    with pytest.raises(ValueError, match="unknown similarity"):
        NearestPerturbationBaseline(similarity="telepathy")


# --------------------------------------------------------------------------- factory


def test_build_baseline_reads_the_config_block() -> None:
    cfg = {
        "clip_min": None,
        "additive": {"pool": "median", "shrinkage": 0.25, "fallback": "error"},
    }
    model = build_baseline("additive", cfg)
    assert isinstance(model, AdditiveEffectBaseline)
    assert (model.pool, model.shrinkage, model.fallback) == ("median", 0.25, "error")
    assert model.clip_min is None


def test_build_predictor_selects_a_baseline_by_model_kind(data: PopulationData) -> None:
    cfg = {"model": {"kind": "control_mean"}, "baseline": {"control_mean": {"mode": "mean"}}}
    model = build_predictor(cfg)
    assert isinstance(model, ControlMeanBaseline)
    assert model.mode == "mean"


def test_build_predictor_rejects_an_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown model.kind"):
        build_predictor({"model": {"kind": "magic"}})


def test_build_predictor_needs_a_trained_field_for_geneflow() -> None:
    with pytest.raises(ValueError, match="trained velocity field"):
        build_predictor({"model": {"kind": "geneflow"}})


def test_build_predictor_names_the_assets_the_knowledge_baselines_need() -> None:
    with pytest.raises(ValueError, match="gene_features"):
        build_predictor({"model": {"kind": "linear"}})
    with pytest.raises(ValueError, match="STRING or CollecTRI"):
        build_predictor(
            {
                "model": {"kind": "nearest_neighbour"},
                "baseline": {"nearest_neighbour": {"similarity": "graph"}},
            }
        )


def test_build_predictor_wraps_geneflow_in_the_same_interface(data: PopulationData) -> None:
    field = VelocityField(latent_dim=N_FEATURES, cond_dim=4, width=16, depth=1, time_dim=8)
    cfg = {"model": {"kind": "geneflow", "sampling": {"n_steps": 2, "method": "euler"}}}
    predictor = build_predictor(
        cfg, field=field, conditioning=lambda line, gene: torch.zeros(1, 4)
    )
    assert isinstance(predictor, GeneFlowPredictor)
    assert predictor.sampler.n_steps == 2
    predicted = predictor.predict(PredictionRequest("HepG2", "AAA", data.control["HepG2"]))
    assert predicted.shape == (N_CELLS, N_FEATURES)


def test_geneflow_predictor_runs_through_evaluate_predictor(data: PopulationData) -> None:
    """The adapter satisfies the same call the baselines do, which is the point of the interface."""
    field = VelocityField(latent_dim=N_FEATURES, cond_dim=4, width=16, depth=1, time_dim=8)
    predictor = GeneFlowPredictor(
        FlowSampler(field, n_steps=2, method="euler"),
        conditioning=lambda line, gene: torch.zeros(1, 4),
    )
    predicted, real = evaluate_predictor(
        predictor,
        data.subset(exclude_cell_lines=["HepG2"]),
        data.subset(cell_lines=["HepG2"]),
        "HepG2",
        fit=False,
    )
    assert predicted.perturbations == real.perturbations == GENES


# --------------------------------------------------------------------------- shared eval path


def test_build_requests_uses_the_held_out_line_controls(data: PopulationData) -> None:
    test = data.subset(cell_lines=["HepG2"])
    requests = build_requests(test, "HepG2", n_cells=55)
    assert [r.target_gene for r in requests] == GENES
    assert all(r.size == 55 for r in requests)
    assert all(np.shares_memory(r.control, data.control["HepG2"]) for r in requests)


def test_build_requests_refuses_an_unobserved_perturbation(data: PopulationData) -> None:
    with pytest.raises(KeyError, match="no observed population"):
        build_requests(data.subset(cell_lines=["HepG2"]), "HepG2", target_genes=["ZZZ"])


def test_run_predictor_labels_cells_and_appends_controls(data: PopulationData) -> None:
    test = data.subset(cell_lines=["HepG2"])
    predictor = AdditiveEffectBaseline().fit(data.subset(exclude_cell_lines=["HepG2"]))
    predicted = run_predictor(
        predictor, build_requests(test, "HepG2", n_cells=60), test.feature_names
    )
    assert predicted.n_cells == 60 * len(GENES) + N_CELLS
    assert predicted.perturbations == GENES
    assert predicted.target_genes.count("non-targeting") == N_CELLS
    assert set(predicted.cell_lines) == {"HepG2"}


def test_predicted_and_observed_sets_agree_on_genes_and_order(
    data: PopulationData,
) -> None:
    train = data.subset(exclude_cell_lines=["HepG2"])
    test = data.subset(cell_lines=["HepG2"])
    predicted, real = evaluate_predictor(
        AdditiveEffectBaseline(clip_min=None), train, test, "HepG2", n_cells=60
    )
    assert predicted.feature_names == real.feature_names
    assert predicted.perturbations == real.perturbations
    assert real.n_cells == N_CELLS * (len(GENES) + 1)


def test_thin_perturbations_flags_what_cell_eval_would_skip(data: PopulationData) -> None:
    """Against cell-eval2's real floor of 4, read from context.MIN_CELLS rather than assumed.

    This asserted that 10 cells was thin, which was true only against the 50 we had guessed. At
    the real floor, 10 cells is comfortably enough and a 10-cell request must NOT be flagged --
    the opposite assertion.
    """
    from geneflow.evaluation.cell_eval import MIN_CELLS_PER_PERTURBATION

    test = data.subset(cell_lines=["HepG2"])
    predicted = run_predictor(
        ControlMeanBaseline().fit(data),
        build_requests(test, "HepG2", n_cells=10),
        test.feature_names,
    )
    assert predicted.thin_perturbations() == {}, (
        "10 cells clears cell-eval2's floor of 4, so nothing should be flagged"
    )

    below = run_predictor(
        ControlMeanBaseline().fit(data),
        build_requests(test, "HepG2", n_cells=MIN_CELLS_PER_PERTURBATION - 1),
        test.feature_names,
    )
    assert below.thin_perturbations() == {
        gene: MIN_CELLS_PER_PERTURBATION - 1 for gene in GENES
    }

    plenty = run_predictor(
        ControlMeanBaseline().fit(data),
        build_requests(test, "HepG2", n_cells=200),
        test.feature_names,
    )
    assert plenty.thin_perturbations() == {}


def test_prediction_set_refuses_fractional_counts(data: PopulationData) -> None:
    """The check cell-eval2 would fail on, raised before a cluster job rather than after."""
    test = data.subset(cell_lines=["HepG2"])
    predicted = run_predictor(
        ControlMeanBaseline().fit(data),
        build_requests(test, "HepG2", n_cells=60),
        test.feature_names,
    )
    with pytest.raises(ValueError, match="fractional values"):
        predicted.to_h5ad("unused.h5ad", input_type="counts", counts_mode="none")


def test_observed_set_needs_a_control_population(data: PopulationData) -> None:
    with pytest.raises(KeyError, match="no control population"):
        observed_set(data.subset(cell_lines=["K562"]), "HepG2")


def test_every_baseline_runs_through_the_same_call(data: PopulationData) -> None:
    """One loop over every baseline: whatever a results table reports, it came from this path."""
    train = data.subset(exclude_cell_lines=["HepG2"])
    test = data.subset(cell_lines=["HepG2"])
    predictors = [
        ControlMeanBaseline(),
        AdditiveEffectBaseline(clip_min=None),
        NearestPerturbationBaseline(similarity="effect"),
        LinearEffectBaseline(alpha=1e-6).fit(train, gene_features()),
    ]
    for predictor in predictors:
        predicted, real = evaluate_predictor(predictor, train, test, "HepG2", n_cells=60)
        assert predicted.expression.shape[1] == real.expression.shape[1] == N_FEATURES
        assert predicted.perturbations == GENES
        assert np.isfinite(predicted.expression).all()


# --------------------------------------------------------------------------- cli

CONFIGS = Path(__file__).parents[1] / "configs" / "train"


@pytest.mark.parametrize("kind_args", [[], ["--model-kind", "additive"]])
def test_evaluate_needs_no_checkpoint_for_a_baseline(kind_args: list[str]) -> None:
    """Whether the kind comes from the config or the flag, the call gets past the arguments."""
    # The evaluation itself is still to be wired up, so reaching it is what is checked here.
    with pytest.raises(NotImplementedError, match="load the populations"):
        main(["evaluate", "--config", str(CONFIGS / "baseline.yaml"), *kind_args])


@pytest.mark.parametrize(
    "args",
    [
        ["--config", str(CONFIGS / "default.yaml")],
        ["--config", str(CONFIGS / "baseline.yaml"), "--model-kind", "geneflow"],
    ],
)
def test_evaluate_needs_a_checkpoint_for_geneflow(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["evaluate", *args])
    assert "--checkpoint" in capsys.readouterr().err
