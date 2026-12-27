"""The three latent spaces: PCA, our own VAE, and the frozen foundation encoders.

The point of these tests is that all three satisfy the same contract, so that switching between
them really is a config change and the comparison between them is like for like.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from geneflow.data.loaders import load_population
from geneflow.encoders import ENCODERS, PCAEncoder, VAEEncoder, build_encoder
from geneflow.encoders.decoder import ExpressionDecoder, negative_binomial_nll
from geneflow.models.predictor import ExperimentKey

N_CELLS, N_GENES, LATENT = 120, 40, 8
GENES = [f"GENE{i}" for i in range(N_GENES)]


@pytest.fixture
def counts() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.poisson(3.0, size=(N_CELLS, N_GENES)).astype(np.float32)


def test_registry_has_the_three_kinds() -> None:
    assert {"pca", "vae", "uce", "se600m"} <= set(ENCODERS)


def test_build_encoder_rejects_unknown() -> None:
    with pytest.raises(KeyError, match="unknown encoder"):
        build_encoder("word2vec")


# --------------------------------------------------------------------------- PCA


def test_pca_round_trip(counts: np.ndarray) -> None:
    encoder = build_encoder("pca", latent_dim=LATENT).fit(np.log1p(counts), GENES)
    latents = encoder.encode(np.log1p(counts), GENES)
    assert latents.shape == (N_CELLS, LATENT)
    assert latents.dtype == np.float32
    assert encoder.decode(latents).shape == (N_CELLS, N_GENES)


def test_pca_reconstruction_beats_the_mean(counts: np.ndarray) -> None:
    """A latent space that cannot beat predicting the mean is not a latent space."""
    x = np.log1p(counts)
    encoder = PCAEncoder(latent_dim=LATENT).fit(x, GENES)
    reconstructed = encoder.decode(encoder.encode(x, GENES))
    assert ((x - reconstructed) ** 2).mean() < ((x - x.mean(0)) ** 2).mean()


def test_pca_refuses_to_encode_before_fit(counts: np.ndarray) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        PCAEncoder(latent_dim=LATENT).encode(counts, GENES)


def test_pca_reorders_columns_to_the_fitted_panel(counts: np.ndarray) -> None:
    x = np.log1p(counts)
    encoder = PCAEncoder(latent_dim=LATENT).fit(x, GENES)
    order = list(range(N_GENES))[::-1]
    shuffled = encoder.encode(x[:, order], [GENES[i] for i in order])
    assert np.allclose(shuffled, encoder.encode(x, GENES), atol=1e-4)


def test_pca_fails_loudly_on_a_missing_gene(counts: np.ndarray) -> None:
    """PCA is panel-bound, unlike a foundation model. Say so rather than zero-filling."""
    encoder = PCAEncoder(latent_dim=LATENT).fit(np.log1p(counts), GENES)
    with pytest.raises(KeyError, match="absent"):
        encoder.encode(np.log1p(counts[:, :-1]), GENES[:-1])


def test_pca_save_load_round_trip(counts: np.ndarray, tmp_path) -> None:
    x = np.log1p(counts)
    encoder = PCAEncoder(latent_dim=LATENT).fit(x, GENES)
    path = tmp_path / "pca.npz"
    encoder.save_weights(path)

    restored = PCAEncoder()
    restored.load_weights(path)
    assert np.allclose(restored.encode(x, GENES), encoder.encode(x, GENES), atol=1e-5)


# --------------------------------------------------------------------------- VAE


def test_vae_encodes_and_decodes(counts: np.ndarray) -> None:
    encoder = VAEEncoder(n_genes=N_GENES, latent_dim=LATENT, hidden_dims=(32,))
    encoder.fit(counts, GENES, epochs=2, batch_size=32)
    latents = encoder.encode(counts, GENES)
    assert latents.shape == (N_CELLS, LATENT)
    assert encoder.decode(latents).shape == (N_CELLS, N_GENES)


def test_vae_encoding_is_deterministic(counts: np.ndarray) -> None:
    """Encoding returns the posterior mean; cached latents must not wobble between epochs."""
    encoder = VAEEncoder(n_genes=N_GENES, latent_dim=LATENT, hidden_dims=(32,))
    encoder.fit(counts, GENES, epochs=1, batch_size=32)
    assert np.allclose(encoder.encode(counts, GENES), encoder.encode(counts, GENES))


def test_vae_training_reduces_the_objective(counts: np.ndarray) -> None:
    torch.manual_seed(0)
    encoder = VAEEncoder(n_genes=N_GENES, latent_dim=LATENT, hidden_dims=(64,))
    batch = torch.from_numpy(counts)
    before = float(encoder.model.elbo(batch)["loss"].detach())
    encoder.fit(counts, GENES, epochs=15, batch_size=32)
    after = float(encoder.model.elbo(batch)["loss"].detach())
    assert after < before


def test_vae_kl_is_non_negative(counts: np.ndarray) -> None:
    encoder = VAEEncoder(n_genes=N_GENES, latent_dim=LATENT, hidden_dims=(32,))
    assert float(encoder.model.elbo(torch.from_numpy(counts))["kl"].detach()) >= 0.0


def test_vae_rejects_the_wrong_panel_width(counts: np.ndarray) -> None:
    encoder = VAEEncoder(n_genes=N_GENES, latent_dim=LATENT, hidden_dims=(32,))
    with pytest.raises(ValueError, match="genes"):
        encoder.fit(counts[:, :-3], GENES[:-3], epochs=1)


def test_vae_save_load_round_trip(counts: np.ndarray, tmp_path) -> None:
    encoder = VAEEncoder(n_genes=N_GENES, latent_dim=LATENT, hidden_dims=(32,))
    encoder.fit(counts, GENES, epochs=1, batch_size=32)
    path = tmp_path / "vae.pt"
    encoder.save_weights(path)

    restored = VAEEncoder(n_genes=N_GENES, latent_dim=LATENT, hidden_dims=(32,))
    restored.load_weights(path)
    assert np.allclose(restored.encode(counts, GENES), encoder.encode(counts, GENES), atol=1e-5)


# --------------------------------------------------------------------------- foundation


def test_foundation_encoders_are_not_invertible() -> None:
    """They need the separately trained ExpressionDecoder, and say so."""
    for name in ("uce", "se600m"):
        encoder = ENCODERS[name].__new__(ENCODERS[name])
        with pytest.raises(NotImplementedError, match="ExpressionDecoder"):
            encoder.decode(np.zeros((2, 4), dtype=np.float32))


def test_invertibility_flags_are_declared() -> None:
    assert PCAEncoder.invertible and VAEEncoder.invertible
    assert not ENCODERS["uce"].invertible
    assert not ENCODERS["se600m"].invertible


# --------------------------------------------------------------------------- decoder


def test_nb_nll_matches_torchs_negative_binomial() -> None:
    torch.manual_seed(0)
    mean = torch.rand(6, 5) * 10 + 1
    log_theta = torch.randn(5)
    x = torch.randint(0, 8, (6, 5)).float()
    reference = -torch.distributions.NegativeBinomial(
        total_count=log_theta.exp(),
        logits=torch.log(mean + 1e-8) - log_theta,
    ).log_prob(x)
    assert torch.allclose(negative_binomial_nll(x, mean, log_theta), reference, atol=1e-4)


def test_gaussian_decoder_loss_is_mse(counts: np.ndarray) -> None:
    decoder = ExpressionDecoder(LATENT, N_GENES, hidden_dims=(16,), likelihood="gaussian")
    decoder.eval()  # dropout would make the two forward passes disagree
    z = torch.randn(4, LATENT)
    target = torch.from_numpy(np.log1p(counts[:4]))
    expected = ((decoder(z) - target) ** 2).sum(-1).mean()
    assert torch.allclose(decoder.loss(z, target), expected)


def test_decoder_rejects_unknown_likelihood() -> None:
    with pytest.raises(ValueError, match="likelihood"):
        ExpressionDecoder(LATENT, N_GENES, likelihood="poisson")


# --------------------------------------------------------------------------- loaded data


def test_a_loaded_population_feeds_an_encoder(tmp_path) -> None:
    """The join between the loader and the latent spaces.

    An encoder is fitted on a gene panel and refuses to encode a matrix in a different order, so
    a PopulationData whose `feature_names` did not really describe its columns would show up
    here rather than as a quietly wrong latent space. Loading and encoding in one test is what
    makes that a check rather than a convention.
    """
    from tests.test_loader_h5ad import SYMBOLS, replogle_spec, write_h5ad

    write_h5ad(tmp_path / "k562.h5ad", ["control"] * 30 + ["TP53"] * 30)
    data = load_population(replogle_spec(tmp_path))
    controls = data.control["replogle:K562"]
    assert data.feature_names == SYMBOLS
    assert controls.shape[1] == len(data.feature_names)

    encoder = build_encoder("pca", latent_dim=3).fit(controls, data.feature_names)
    latents = encoder.encode(data.perturbed[ExperimentKey("replogle:K562", "TP53")], SYMBOLS)
    assert latents.shape == (30, 3)
    assert latents.dtype == np.float32
