"""Small sparse autoencoder (SAE) and Section 5 superposition diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mutual_info_score

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class SparseAutoencoder(nn.Module):
    """Overcomplete ReLU sparse autoencoder with unit-norm decoder columns."""

    def __init__(self, d_model: int, d_hidden: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.encoder = nn.Linear(d_model, d_hidden, bias=True)
        self.decoder = nn.Linear(d_hidden, d_model, bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(F.normalize(torch.randn(d_model, d_hidden), dim=0))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode activations into non-negative sparse latent features."""
        return F.relu(self.encoder(x - self.b_dec))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decoder(z) + self.b_dec
        return x_hat, z

    @torch.no_grad()
    def normalise_decoder_(self) -> None:
        """Project decoder columns onto the unit sphere."""
        self.decoder.weight.copy_(F.normalize(self.decoder.weight, dim=0, eps=1e-8))


@dataclass(frozen=True)
class SuperpositionReport:
    """Empirical metrics for orthogonality, contamination, erasure, and entanglement."""

    recon_mse: float
    explained_variance_r2: float
    l0_sparsity: float
    dead_latent_fraction: float
    mean_abs_cos_semantic: float
    max_abs_cos_semantic: float
    max_decoder_cos_semantic: float
    snr_raw: float
    snr_recon: float
    erasure_ratio: float
    top_marker_latent: int
    contamination_rate: float
    contamination_t10: float
    contamination_t50: float
    max_domain_mi: float


def train_sae(
    activations: FloatArray,
    expansion_factor: int = 4,
    l1_coeff: float = 1e-3,
    steps: int = 200,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 0,
) -> tuple[SparseAutoencoder, dict[str, float]]:
    """Train a small ReLU SAE on residual-stream activations."""
    if activations.ndim != 2 or activations.shape[0] < 4:
        raise ValueError("activations must be a 2D array with at least 4 samples")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_model = activations.shape[1]
    d_hidden = d_model * expansion_factor
    sae = SparseAutoencoder(d_model=d_model, d_hidden=d_hidden)
    optimiser = torch.optim.Adam(sae.parameters(), lr=lr)
    tensor = torch.from_numpy(activations.astype(np.float32))
    n = tensor.size(0)

    final_mse = 0.0
    final_l0 = 0.0
    for _ in range(steps):
        idx = rng.integers(0, n, size=min(batch_size, n))
        batch = tensor[torch.from_numpy(idx)]
        optimiser.zero_grad(set_to_none=True)
        recon, z = sae(batch)
        mse = F.mse_loss(recon, batch)
        l1 = z.abs().mean()
        loss = mse + l1_coeff * l1
        loss.backward()
        optimiser.step()
        sae.normalise_decoder_()
        final_mse = float(mse.item())
        final_l0 = float((z > 1e-6).float().sum(dim=1).mean().item())

    sae.eval()
    return sae, {"recon_mse": final_mse, "l0_sparsity": final_l0, "d_hidden": float(d_hidden)}


def _marker_snr(pos: FloatArray, neg: FloatArray) -> float:
    """Compute marker mean-difference norm divided by pooled RMS spread."""
    diff_norm = float(np.linalg.norm(pos.mean(axis=0) - neg.mean(axis=0)))
    var_pos = float(np.mean(np.sum((pos - pos.mean(axis=0)) ** 2, axis=1)))
    var_neg = float(np.mean(np.sum((neg - neg.mean(axis=0)) ** 2, axis=1)))
    pooled_rms = float(np.sqrt(0.5 * (var_pos + var_neg) + 1e-12))
    return diff_norm / pooled_rms


@torch.no_grad()
def evaluate_superposition(
    sae: SparseAutoencoder,
    acts_marked: FloatArray,
    acts_unmarked: FloatArray,
    domain_acts: FloatArray,
    domain_labels: IntArray,
    train_metrics: dict[str, float],
) -> SuperpositionReport:
    """Evaluate Section 5 superposition failure modes for a trained SAE."""
    marker_dir = acts_marked.mean(axis=0) - acts_unmarked.mean(axis=0)
    marker_norm = float(np.linalg.norm(marker_dir))
    global_mean = domain_acts.mean(axis=0)
    unique_domains = sorted(set(int(lbl) for lbl in domain_labels.tolist()))

    domain_vecs: list[FloatArray] = []
    cosines: list[float] = []
    for dom in unique_domains:
        dom_vec = domain_acts[domain_labels == dom].mean(axis=0) - global_mean
        domain_vecs.append(dom_vec)
        dom_norm = float(np.linalg.norm(dom_vec))
        if marker_norm > 1e-12 and dom_norm > 1e-12:
            cosines.append(abs(float(np.dot(marker_dir, dom_vec) / (marker_norm * dom_norm))))
        else:
            cosines.append(0.0)

    xm = torch.from_numpy(acts_marked.astype(np.float32))
    xu = torch.from_numpy(acts_unmarked.astype(np.float32))
    xd = torch.from_numpy(domain_acts.astype(np.float32))
    recon_m, z_m = sae(xm)
    recon_u, z_u = sae(xu)
    _, z_d = sae(xd)

    recon_m_np = recon_m.numpy().astype(np.float64)
    recon_u_np = recon_u.numpy().astype(np.float64)
    z_m_np = z_m.numpy().astype(np.float64)
    z_u_np = z_u.numpy().astype(np.float64)
    z_d_np = z_d.numpy().astype(np.float64)

    all_x = np.concatenate([acts_marked, acts_unmarked], axis=0)
    all_recon = np.concatenate([recon_m_np, recon_u_np], axis=0)
    total_var = float(np.var(all_x))
    residual_var = float(np.var(all_x - all_recon))
    r2 = 1.0 - (residual_var / total_var) if total_var > 1e-12 else 0.0

    dead_frac = float((z_d_np.max(axis=0) <= 1e-6).mean())

    snr_raw = _marker_snr(acts_marked, acts_unmarked)
    snr_recon = _marker_snr(recon_m_np, recon_u_np)
    erasure_ratio = snr_recon / max(snr_raw, 1e-12)

    mean_diff_z = np.abs(z_m_np.mean(axis=0) - z_u_np.mean(axis=0))
    top_k = min(5, mean_diff_z.size)
    top_latents = np.argsort(mean_diff_z)[::-1][:top_k]
    top_marker_latent = int(top_latents[0])

    # Decoder direction cosine alignment against true semantic directions.
    dec_vec = sae.decoder.weight[:, top_marker_latent].detach().cpu().numpy().astype(np.float64)
    dec_norm = float(np.linalg.norm(dec_vec))
    dec_cosines: list[float] = []
    for dom_vec in domain_vecs:
        dom_norm = float(np.linalg.norm(dom_vec))
        if dec_norm > 1e-12 and dom_norm > 1e-12:
            dec_cosines.append(abs(float(np.dot(dec_vec, dom_vec) / (dec_norm * dom_norm))))

    # Multi-threshold contamination relative to both marker activation shift and domain spread.
    def contam_at(thresh: float) -> float:
        hits = 0
        for lat in top_latents:
            lat_i = int(lat)
            lat_diff = float(mean_diff_z[lat_i])
            if lat_diff <= 1e-8:
                continue
            dom_spread = float(
                max(
                    z_d_np[domain_labels == dom, lat_i].mean() - z_d_np[:, lat_i].mean()
                    for dom in unique_domains
                )
            )
            if dom_spread > thresh * lat_diff:
                hits += 1
        return float(hits / max(1, top_k))

    # Entanglement: mutual information between binarised top marker latent and domain labels.
    top_vals = z_d_np[:, top_marker_latent]
    threshold = float(np.median(top_vals))
    active_bin = (top_vals > threshold).astype(np.int64)
    max_domain_mi = float(mutual_info_score(domain_labels, active_bin))

    return SuperpositionReport(
        recon_mse=train_metrics["recon_mse"],
        explained_variance_r2=float(r2),
        l0_sparsity=train_metrics["l0_sparsity"],
        dead_latent_fraction=dead_frac,
        mean_abs_cos_semantic=float(np.mean(cosines)) if cosines else 0.0,
        max_abs_cos_semantic=float(np.max(cosines)) if cosines else 0.0,
        max_decoder_cos_semantic=float(np.max(dec_cosines)) if dec_cosines else 0.0,
        snr_raw=snr_raw,
        snr_recon=snr_recon,
        erasure_ratio=float(erasure_ratio),
        top_marker_latent=top_marker_latent,
        contamination_rate=contam_at(0.25),
        contamination_t10=contam_at(0.10),
        contamination_t50=contam_at(0.50),
        max_domain_mi=max_domain_mi,
    )
