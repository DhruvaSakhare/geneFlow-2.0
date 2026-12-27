"""Our own VAE latent space.

The third option, between PCA and a frozen foundation model. Trained on our seven lines, so the
latent space is shaped by the data the flow actually has to transport, and it brings its own
decoder rather than needing one fitted afterwards.

The trade-off is the one the project keeps running into: a VAE has far more capacity to overfit
than PCA, and seven cell contexts is not many. So the VAE is trained on the training lines only
— never on the held-out context — and the comparison against PCA is the check on whether the
extra capacity bought anything.

Architecture is deliberately plain, close to scVI: an MLP encoder to a diagonal Gaussian
posterior, the reparameterisation trick, and the shared negative-binomial
:class:`~geneflow.encoders.decoder.ExpressionDecoder` so that reconstruction is measured the
same way across all three latent spaces.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from geneflow.encoders.base import CellEncoder
from geneflow.encoders.decoder import ExpressionDecoder


class CellVAE(nn.Module):
    """Encoder-decoder with a diagonal Gaussian posterior over cells.

    Args:
        n_genes: Size of the input gene space.
        latent_dim: Width of the latent space the flow will run in.
        hidden_dims: Widths of the encoder hidden layers; the decoder mirrors them.
        likelihood: ``"nb"`` or ``"gaussian"``, passed to the decoder.
        dropout: Dropout between hidden layers.
        log_input: Apply ``log1p`` to the input before encoding. The NB decoder still predicts
            raw counts, which is the usual scVI arrangement.
    """

    def __init__(
        self,
        n_genes: int,
        latent_dim: int = 128,
        hidden_dims: tuple[int, ...] = (1024, 512),
        likelihood: str = "nb",
        dropout: float = 0.1,
        log_input: bool = True,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.latent_dim = latent_dim
        self.log_input = log_input

        layers: list[nn.Module] = []
        width = n_genes
        for hidden in hidden_dims:
            layers += [
                nn.Linear(width, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
            width = hidden
        self.body = nn.Sequential(*layers)
        self.mu_head = nn.Linear(width, latent_dim)
        self.logvar_head = nn.Linear(width, latent_dim)
        # Start near a standard normal posterior rather than an arbitrarily wide one.
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.zeros_(self.logvar_head.bias)

        self.decoder = ExpressionDecoder(
            latent_dim=latent_dim,
            n_genes=n_genes,
            hidden_dims=tuple(reversed(hidden_dims)),
            likelihood=likelihood,
            dropout=dropout,
        )

    def encode(self, counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior parameters.

        Args:
            counts: Shape ``(batch, n_genes)``.

        Returns:
            ``(mu, logvar)``, each ``(batch, latent_dim)``.
        """
        x = torch.log1p(counts) if self.log_input else counts
        hidden = self.body(x)
        return self.mu_head(hidden), self.logvar_head(hidden).clamp(-10.0, 10.0)

    @staticmethod
    def reparameterise(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample the posterior differentiably."""
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor, library_size: torch.Tensor | None = None) -> torch.Tensor:
        """Expected expression from latents."""
        return self.decoder(z, library_size=library_size)

    def elbo(
        self,
        counts: torch.Tensor,
        beta: float = 1.0,
        library_size: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Negative ELBO and its parts, averaged over cells.

        Args:
            counts: Shape ``(batch, n_genes)``.
            beta: Weight on the KL term. Below 1 keeps more information in the latent space,
                which matters here because the flow has to move through it; the usual beta-VAE
                trade-off, read in the direction of reconstruction.
            library_size: Per-cell totals for the NB head; defaults to the row sums.

        Returns:
            ``{"loss", "reconstruction", "kl"}``.
        """
        if library_size is None:
            library_size = counts.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mu, logvar = self.encode(counts)
        z = self.reparameterise(mu, logvar)
        reconstruction = self.decoder.loss(z, counts, library_size=library_size)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(dim=-1).mean()
        return {"loss": reconstruction + beta * kl, "reconstruction": reconstruction, "kl": kl}


class VAEEncoder(CellEncoder):
    """:class:`CellEncoder` wrapper around :class:`CellVAE`.

    Encoding returns the posterior **mean**, not a sample: the flow is trained on fixed cached
    latents, and resampling the posterior every epoch would add noise that the velocity field
    would have to average out.

    Args:
        n_genes: Size of the gene panel.
        latent_dim: Latent width.
        hidden_dims: Encoder hidden widths.
        likelihood: Decoder likelihood.
        dropout: Dropout.
        device: Torch device for fitting and encoding.
    """

    invertible = True
    requires_fit = True

    def __init__(
        self,
        n_genes: int,
        latent_dim: int = 128,
        hidden_dims: tuple[int, ...] = (1024, 512),
        likelihood: str = "nb",
        dropout: float = 0.1,
        device: str = "cpu",
    ) -> None:
        self.latent_dim = latent_dim
        self.device = device
        self.model = CellVAE(
            n_genes=n_genes,
            latent_dim=latent_dim,
            hidden_dims=hidden_dims,
            likelihood=likelihood,
            dropout=dropout,
        ).to(device)
        self._fitted = False
        self._gene_names: list[str] | None = None

    @property
    def fitted(self) -> bool:
        return self._fitted

    @property
    def gene_names(self) -> list[str] | None:
        """The panel this VAE was fitted over, or ``None`` before a fit.

        Checked by the caller before a cached latent space is reused: the same reason PCA carries
        it, since an encoder reloaded over a different gene panel reads the columns as something
        they are not.
        """
        return list(self._gene_names) if self._gene_names is not None else None

    def fit(
        self,
        counts: np.ndarray,
        gene_names: list[str],
        *,
        epochs: int = 100,
        batch_size: int = 512,
        lr: float = 1e-3,
        beta: float = 1.0,
        verbose: bool = False,
    ) -> VAEEncoder:
        """Train the VAE on training-line cells.

        Deliberately a plain loop: this is a preprocessing step that runs once per fold, not the
        model under study. Pass training cells only — fitting on the held-out line would leak
        the unseen context the whole project is about.
        """
        counts = np.asarray(counts, dtype=np.float32)
        if counts.shape[1] != self.model.n_genes:
            raise ValueError(f"expected {self.model.n_genes} genes, got {counts.shape[1]}")
        optimiser = torch.optim.Adam(self.model.parameters(), lr=lr)
        tensor = torch.from_numpy(counts)
        n_cells = tensor.shape[0]

        self.model.train()
        for epoch in range(epochs):
            order = torch.randperm(n_cells)
            total = 0.0
            for start in range(0, n_cells, batch_size):
                batch = tensor[order[start : start + batch_size]].to(self.device)
                parts = self.model.elbo(batch, beta=beta)
                optimiser.zero_grad(set_to_none=True)
                parts["loss"].backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimiser.step()
                total += float(parts["loss"].detach()) * batch.shape[0]
            if verbose:
                print(f"epoch {epoch + 1}/{epochs}  neg-ELBO {total / n_cells:.3f}")

        self.model.eval()
        self._fitted = True
        self._gene_names = [str(name) for name in gene_names]
        return self

    @torch.no_grad()
    def encode(
        self,
        counts: np.ndarray,
        gene_names: list[str],
        batch_size: int = 64,
    ) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("VAEEncoder.fit or load_weights must be called before encode")
        self.model.eval()
        counts = np.asarray(counts, dtype=np.float32)
        out = np.empty((counts.shape[0], self.latent_dim), dtype=np.float32)
        for start in range(0, counts.shape[0], max(batch_size, 1)):
            chunk = torch.from_numpy(counts[start : start + batch_size]).to(self.device)
            mu, _ = self.model.encode(chunk)
            out[start : start + chunk.shape[0]] = mu.cpu().numpy()
        return out

    @torch.no_grad()
    def decode(self, latents: np.ndarray, library_size: float = 1e4) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("VAEEncoder.fit or load_weights must be called before decode")
        self.model.eval()
        z = torch.from_numpy(np.asarray(latents, dtype=np.float32)).to(self.device)
        sizes = torch.full((z.shape[0], 1), float(library_size), device=self.device)
        return self.model.decode(z, library_size=sizes).cpu().numpy()

    def save_weights(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "n_genes": self.model.n_genes,
                "latent_dim": self.latent_dim,
                "gene_names": list(self._gene_names or []),
            },
            path,
        )

    def load_weights(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location=self.device, weights_only=True)
        if payload["n_genes"] != self.model.n_genes or payload["latent_dim"] != self.latent_dim:
            raise ValueError(
                f"checkpoint is {payload['n_genes']} genes x {payload['latent_dim']} latent, "
                f"this encoder is {self.model.n_genes} x {self.latent_dim}"
            )
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self._fitted = True
        names = payload.get("gene_names") or None
        self._gene_names = [str(name) for name in names] if names else None
