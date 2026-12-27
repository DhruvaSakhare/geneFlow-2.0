"""Latent spaces: the encoders the flow runs inside, and the expression decoder.

Three kinds, swapped by config so that they can be compared on the same folds, the same
conditioning and the same metrics:

====================  ==========  ===========  ==================================================
name                  invertible  fitted here  what it tests
====================  ==========  ===========  ==================================================
``pca``               yes         yes          whether a linear baseline is already enough
``uce`` / ``se600m``  no          no           whether foundation-model pretraining transfers
``vae``               yes         yes          whether a latent space learned on our own seven
                                               lines beats both
====================  ==========  ===========  ==================================================
"""

from geneflow.encoders.base import CellEncoder
from geneflow.encoders.decoder import ExpressionDecoder, negative_binomial_nll
from geneflow.encoders.pca import PCAEncoder
from geneflow.encoders.state_embedding import StateEmbeddingEncoder
from geneflow.encoders.uce import UCEEncoder
from geneflow.encoders.vae import CellVAE, VAEEncoder

__all__ = [
    "CellEncoder",
    "CellVAE",
    "ExpressionDecoder",
    "PCAEncoder",
    "StateEmbeddingEncoder",
    "UCEEncoder",
    "VAEEncoder",
    "build_encoder",
    "negative_binomial_nll",
]

ENCODERS: dict[str, type[CellEncoder]] = {
    "pca": PCAEncoder,
    "vae": VAEEncoder,
    "uce": UCEEncoder,
    "se600m": StateEmbeddingEncoder,
}


def build_encoder(name: str, **kwargs: object) -> CellEncoder:
    """Build an encoder by name.

    Args:
        name: One of ``"pca"``, ``"vae"``, ``"uce"``, ``"se600m"``.
        **kwargs: Passed to the encoder's constructor.
    """
    if name not in ENCODERS:
        raise KeyError(f"unknown encoder {name!r}; available: {sorted(ENCODERS)}")
    return ENCODERS[name](**kwargs)  # type: ignore[arg-type]
