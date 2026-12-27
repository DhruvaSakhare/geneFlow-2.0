"""Latent-to-expression decoder.

The flow transports latents; the challenge is scored on expression, so a decoder maps the
transported latents back to counts over a fixed gene space.

It is trained separately from the flow, on all available cells (control and perturbed alike), so
that it is not tied to any one perturbation, and is then frozen when the flow is trained.
"""

from __future__ import annotations

import torch
from torch import nn


def negative_binomial_nll(
    counts: torch.Tensor,
    mean: torch.Tensor,
    log_theta: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Negative binomial negative log-likelihood, per cell and gene.

    Parameterised by mean and gene-wise inverse dispersion ``theta = exp(log_theta)``, as in
    scVI. Returns shape ``(batch, n_genes)``.
    """
    theta = log_theta.exp()
    log_theta_mu = torch.log(theta + mean + eps)
    return -(
        theta * (log_theta - log_theta_mu)
        + counts * (torch.log(mean + eps) - log_theta_mu)
        + torch.lgamma(counts + theta)
        - torch.lgamma(theta)
        - torch.lgamma(counts + 1.0)
    )


class ExpressionDecoder(nn.Module):
    """Decodes latent cells to expression.

    A negative-binomial head is the default: Perturb-seq counts are overdispersed, and a Gaussian
    head on log-normalised counts systematically understates the spread of the predicted
    population, which is precisely what this model is meant to get right.

    Args:
        latent_dim: Dimensionality of the encoder's latent space.
        n_genes: Size of the output gene space.
        hidden_dims: Widths of the hidden layers.
        likelihood: ``"nb"`` for negative binomial, ``"gaussian"`` for an MSE head on
            log-normalised counts.
        dropout: Dropout probability between hidden layers.
    """

    def __init__(
        self,
        latent_dim: int,
        n_genes: int,
        hidden_dims: tuple[int, ...] = (1024, 1024),
        likelihood: str = "nb",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if likelihood not in {"nb", "gaussian"}:
            raise ValueError(f"unknown likelihood {likelihood!r}")
        self.latent_dim = latent_dim
        self.n_genes = n_genes
        self.likelihood = likelihood

        layers: list[nn.Module] = []
        width = latent_dim
        for hidden in hidden_dims:
            layers += [
                nn.Linear(width, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
            width = hidden
        self.body = nn.Sequential(*layers)
        self.mean_head = nn.Linear(width, n_genes)
        # Gene-wise dispersion, shared across cells, as in scVI.
        self.log_theta = nn.Parameter(torch.zeros(n_genes)) if likelihood == "nb" else None

    def forward(self, z: torch.Tensor, library_size: torch.Tensor | None = None) -> torch.Tensor:
        """Decode latents to expected expression.

        Args:
            z: Latent cells, shape ``(batch, latent_dim)``.
            library_size: Per-cell total counts, shape ``(batch, 1)``. For the NB head the output
                is a proportion over genes scaled by this; defaults to 1e4.

        Returns:
            Expected counts, shape ``(batch, n_genes)``.
        """
        hidden = self.body(z)
        if self.likelihood == "nb":
            proportions = torch.softmax(self.mean_head(hidden), dim=-1)
            if library_size is None:
                library_size = torch.full((z.shape[0], 1), 1e4, device=z.device, dtype=z.dtype)
            return proportions * library_size
        return self.mean_head(hidden)

    def loss(
        self,
        z: torch.Tensor,
        counts: torch.Tensor,
        library_size: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reconstruction loss, summed over genes and averaged over cells.

        Args:
            z: Latent cells, shape ``(batch, latent_dim)``.
            counts: Observed expression, shape ``(batch, n_genes)``. Raw counts for the NB head,
                log-normalised values for the Gaussian one.
            library_size: Per-cell totals, shape ``(batch, 1)``.

        Returns:
            Scalar loss.
        """
        prediction = self(z, library_size=library_size)
        if self.likelihood == "gaussian":
            return ((prediction - counts) ** 2).sum(dim=-1).mean()
        return negative_binomial_nll(counts, prediction, self.log_theta).sum(dim=-1).mean()
