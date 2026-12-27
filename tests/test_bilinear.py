"""The bilinear ridge baseline.

The point of these tests is that the closed form really is the solution to the stated problem. A
bilinear model that merely runs would be easy to ship and impossible to trust: if `solve_bilinear`
quietly returned something that is not the ridge minimiser, every number from this arm would be
wrong in a way no end-to-end test would reveal.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.baselines.bilinear import BilinearPredictor, solve_bilinear
from geneflow.models.predictor import ExperimentKey, PopulationData, PredictionRequest


def test_solve_recovers_an_exact_bilinear_signal() -> None:
    """With no noise and no regularisation, the solution has to reproduce the generating W."""
    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.normal(size=(20, 4)))[0]
    embeddings = rng.normal(size=(12, 3))
    true_w = rng.normal(size=(4, 3))
    effects = basis @ true_w @ embeddings.T

    recovered = solve_bilinear(basis, embeddings, effects, ridge=0.0)

    np.testing.assert_allclose(recovered, true_w, atol=1e-8)


def test_solve_is_the_ridge_minimiser() -> None:
    """Perturbing the solution in any direction must not lower the penalised objective.

    This is the test that catches a transposed solve: a wrong-but-plausible W can still have the
    right shape and still reproduce noiseless data under some orderings, but it will not sit at
    the minimum once a ridge term is in play.
    """
    rng = np.random.default_rng(1)
    basis = rng.normal(size=(15, 3))
    embeddings = rng.normal(size=(9, 4))
    effects = rng.normal(size=(15, 9))
    ridge = 0.7

    w = solve_bilinear(basis, embeddings, effects, ridge)

    def objective(matrix: np.ndarray) -> float:
        residual = basis @ matrix @ embeddings.T - effects
        # The ridge in the normal equations above penalises the fit through both Gram matrices,
        # which is this penalty on the reconstruction, not a plain ||W||^2.
        return float(
            np.sum(residual**2)
            + ridge * np.sum((matrix @ embeddings.T) ** 2)
            + ridge * np.sum((basis @ matrix) ** 2)
            + ridge**2 * np.sum(matrix**2)
        )

    best = objective(w)
    for _ in range(20):
        step = rng.normal(size=w.shape) * 1e-4
        assert objective(w + step) >= best - 1e-9


def test_solve_rejects_mismatched_shapes() -> None:
    basis = np.ones((6, 2))
    embeddings = np.ones((4, 3))
    with pytest.raises(ValueError, match="expected"):
        solve_bilinear(basis, embeddings, np.ones((6, 5)), ridge=1.0)


def test_solve_rejects_a_negative_ridge() -> None:
    with pytest.raises(ValueError, match="must not be negative"):
        solve_bilinear(np.ones((3, 2)), np.ones((4, 2)), np.ones((3, 4)), ridge=-1.0)


# ------------------------------------------------------------------ predictor


def _data(n_features: int = 12) -> tuple[PopulationData, dict[str, np.ndarray]]:
    """Training populations whose effects are a bilinear function of the features."""
    rng = np.random.default_rng(7)
    genes = [f"GENE{i}" for i in range(8)]
    features = {gene: rng.normal(size=5) for gene in genes}
    loading = rng.normal(size=(n_features, 5))

    control = rng.normal(size=(30, n_features)).astype(np.float32)
    perturbed = {}
    for gene in genes:
        shift = loading @ features[gene]
        perturbed[ExperimentKey("LINE", gene)] = (control + shift).astype(np.float32)
    return PopulationData(control={"LINE": control}, perturbed=perturbed), features


def test_predictor_learns_a_bilinear_effect() -> None:
    """On data generated bilinearly, a held-out gene's effect should be close to the truth."""
    data, features = _data()
    held_out = "GENE7"
    train = PopulationData(
        control=data.control,
        perturbed={
            k: v for k, v in data.perturbed.items() if k.target_gene != held_out
        },
    )

    model = BilinearPredictor(features, rank=5, ridge=1e-6).fit(train)
    predicted = model.effect_for(held_out)
    observed = data.perturbed[ExperimentKey("LINE", held_out)].mean(axis=0) - data.control[
        "LINE"
    ].mean(axis=0)

    assert predicted is not None
    # Generous: the basis is rank-5 over 7 training genes, so this asks that the direction is
    # right, not that the magnitude is exact.
    cosine = float(
        predicted @ observed / (np.linalg.norm(predicted) * np.linalg.norm(observed))
    )
    assert cosine > 0.9


def test_predictor_refuses_a_gene_with_no_embedding() -> None:
    """Coverage is not performance: a missing gene must raise, not silently predict no change."""
    data, features = _data()
    model = BilinearPredictor(features, rank=3).fit(data)
    request = PredictionRequest(
        cell_line="LINE", target_gene="NOT_IN_FEATURES", control=data.control["LINE"], n_cells=5
    )
    with pytest.raises(KeyError, match="no embedding"):
        model.predict(request)


def test_predictor_needs_two_training_genes_with_features() -> None:
    data, _ = _data()
    with pytest.raises(ValueError, match="at least two"):
        BilinearPredictor({"GENE0": np.ones(5)}).fit(data)


def test_predictor_rejects_an_unknown_basis() -> None:
    with pytest.raises(ValueError, match="unknown basis"):
        BilinearPredictor({"A": np.ones(3)}, basis="magic")


def test_predict_returns_the_requested_number_of_cells() -> None:
    data, features = _data()
    model = BilinearPredictor(features, rank=4).fit(data)
    request = PredictionRequest(
        cell_line="LINE", target_gene="GENE0", control=data.control["LINE"], n_cells=17
    )
    out = model.predict(request)
    assert out.shape == (17, data.control["LINE"].shape[1])
    assert out.dtype == np.float32


def test_bias_fallback_predicts_the_training_mean() -> None:
    """SLIM's own behaviour: an uncovered gene gets the bias rather than a refusal.

    It exists so the cost of not covering a gene can be measured, not so coverage can be hidden.
    A run using it must report covered-gene counts beside the score.
    """
    data, features = _data()
    model = BilinearPredictor(features, rank=3, fallback="bias").fit(data)
    request = PredictionRequest(
        cell_line="LINE",
        target_gene="NOT_IN_FEATURES",
        control=data.control["LINE"],
        # All of the control cells, so resampling cannot shift the mean and the comparison is
        # against the bias itself rather than against a subsample of the controls.
        n_cells=data.control["LINE"].shape[0],
    )
    out = model.predict(request)
    shift = out.mean(axis=0) - data.control["LINE"].mean(axis=0)

    observed = [
        data.perturbed[k].mean(axis=0) - data.control["LINE"].mean(axis=0) for k in data.perturbed
    ]
    np.testing.assert_allclose(shift, np.mean(observed, axis=0), atol=1e-4)


def test_bias_fallback_is_not_the_default() -> None:
    """Refusal is the default on purpose: coverage must not quietly become performance."""
    data, features = _data()
    assert BilinearPredictor(features).fallback == "error"


def test_rejects_an_unknown_fallback() -> None:
    with pytest.raises(ValueError, match="unknown fallback"):
        BilinearPredictor({"A": np.ones(3)}, fallback="shrug")


def test_predicts_effects_that_share_a_large_common_mean() -> None:
    """The regression test for the bug the rank sweep exposed.

    Real knockdowns share a big common response -- stress, cell-cycle arrest -- on top of the part
    that is specific to the gene. The first version of this class fitted its basis on centred
    effects, solved the weights against uncentred ones and predicted without an intercept, so it
    could not represent that shared component at all and scored near zero at every rank.

    The earlier tests all missed it because their synthetic effects were purely bilinear with no
    common mean, which made centring irrelevant. This one gives the shared part ten times the
    magnitude of the specific part, so a model without the bias cannot score well on it.
    """
    rng = np.random.default_rng(11)
    n_features = 16
    genes = [f"GENE{i}" for i in range(10)]
    features = {gene: rng.normal(size=4) for gene in genes}
    loading = rng.normal(size=(n_features, 4))
    shared = rng.normal(size=n_features) * 10.0

    control = rng.normal(size=(40, n_features)).astype(np.float32)
    perturbed = {
        ExperimentKey("LINE", gene): (control + shared + loading @ features[gene]).astype(
            np.float32
        )
        for gene in genes
    }
    data = PopulationData(control={"LINE": control}, perturbed=perturbed)

    held_out = genes[-1]
    train = PopulationData(
        control=data.control,
        perturbed={k: v for k, v in data.perturbed.items() if k.target_gene != held_out},
    )
    model = BilinearPredictor(features, rank=4, ridge=1e-6).fit(train)

    predicted = model.effect_for(held_out)
    observed = shared + loading @ features[held_out]
    assert predicted is not None
    cosine = float(
        predicted @ observed / (np.linalg.norm(predicted) * np.linalg.norm(observed))
    )
    assert cosine > 0.99, f"cosine {cosine:.4f}: the shared component is not being modelled"
