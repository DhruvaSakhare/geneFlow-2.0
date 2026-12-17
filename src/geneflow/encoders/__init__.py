"""Cell encoders (foundation models) and the expression decoder."""

from geneflow.encoders.base import CellEncoder
from geneflow.encoders.decoder import ExpressionDecoder
from geneflow.encoders.state_embedding import StateEmbeddingEncoder
from geneflow.encoders.uce import UCEEncoder

__all__ = ["CellEncoder", "UCEEncoder", "StateEmbeddingEncoder", "ExpressionDecoder"]


def build_encoder(name: str, **kwargs: object) -> CellEncoder:
    """Build an encoder by name (``"uce"`` or ``"se600m"``)."""
    encoders: dict[str, type[CellEncoder]] = {
        "uce": UCEEncoder,
        "se600m": StateEmbeddingEncoder,
    }
    if name not in encoders:
        raise KeyError(f"unknown encoder {name!r}; available: {sorted(encoders)}")
    return encoders[name](**kwargs)  # type: ignore[arg-type]
