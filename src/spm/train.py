"""Reproducible MiniGPT training loop with gradient snapshots and loss audits."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from spm.config import ModelConfig, TrainConfig
from spm.corpus import GeneratedCorpus
from spm.model import MiniGPT, gradient_delta_metrics, next_token_loss


@dataclass(frozen=True)
class TrainResult:
    """Trained model plus held-out loss and gradient audit records."""

    model: MiniGPT
    train_losses: list[float]
    val_loss: float
    val_ppl: float
    val_seq_losses: list[float]
    gradient_snapshots: dict[str, dict[str, float]]
    clean_noise_snapshots: dict[str, dict[str, float]]
    wall_seconds: float
    param_count: int
    git_commit: str


def _get_git_commit() -> str:
    """Return short HEAD commit hash or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _set_seed(seed: int, deterministic: bool) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def eval_sequence_losses(
    model: MiniGPT,
    seq_ids: np.ndarray[tuple[int, int], np.dtype[np.int64]],
    batch_size: int = 64,
    device: str = "cpu",
) -> list[float]:
    """Compute mean next-token cross-entropy loss per sequence in nats."""
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        tensor = torch.from_numpy(seq_ids).to(dtype=torch.long, device=device)
        for start in range(0, tensor.size(0), batch_size):
            batch = tensor[start : start + batch_size]
            logits = model(batch[:, :-1], return_trace=False)
            assert isinstance(logits, torch.Tensor)
            targets = batch[:, 1:].contiguous()
            token_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="none",
            ).view(batch.size(0), -1)
            losses.extend(token_loss.mean(dim=1).cpu().tolist())
    finally:
        model.train(was_training)
    return losses


@torch.no_grad()
def eval_position_nll(
    model: MiniGPT,
    seq_ids: np.ndarray[tuple[int, int], np.dtype[np.int64]],
    target_positions: tuple[int, ...],
    batch_size: int = 64,
    device: str = "cpu",
) -> float:
    """Compute mean NLL specifically at target sequence indices (predicting x_t from x_<t)."""
    if any(pos < 1 or pos >= seq_ids.shape[1] for pos in target_positions):
        raise ValueError(f"target_positions {target_positions} must lie in [1, seq_len - 1]")
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    try:
        tensor = torch.from_numpy(seq_ids).to(dtype=torch.long, device=device)
        pos_idx = torch.tensor([p - 1 for p in target_positions], dtype=torch.long, device=device)
        tgt_idx = torch.tensor(list(target_positions), dtype=torch.long, device=device)
        for start in range(0, tensor.size(0), batch_size):
            batch = tensor[start : start + batch_size]
            logits = model(batch[:, :-1], return_trace=False)
            assert isinstance(logits, torch.Tensor)
            sel_logits = logits[:, pos_idx, :]
            sel_targets = batch[:, tgt_idx]
            loss_sum = F.cross_entropy(
                sel_logits.reshape(-1, sel_logits.size(-1)),
                sel_targets.reshape(-1),
                reduction="sum",
            )
            total += float(loss_sum.item())
            count += int(sel_targets.numel())
    finally:
        model.train(was_training)
    return total / max(1, count)


def train_minigpt(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    corpus: GeneratedCorpus,
    clean_reference_train_ids: np.ndarray[tuple[int, int], np.dtype[np.int64]] | None = None,
    grad_sample_size: int = 128,
) -> TrainResult:
    """Train MiniGPT deterministically and capture gradient snapshots across training."""
    t0 = time.perf_counter()
    _set_seed(train_cfg.seed, train_cfg.deterministic)

    device = torch.device(train_cfg.device)
    model = MiniGPT(model_cfg).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )

    train_tensor = torch.from_numpy(corpus.train_ids).to(dtype=torch.long, device=device)
    n_train = train_tensor.size(0)
    rng = np.random.default_rng(train_cfg.seed)

    # Fixed batches for H1 gradient-norm delta snapshots (marked vs clean, plus clean noise floor).
    ref_np = (
        clean_reference_train_ids if clean_reference_train_ids is not None else corpus.train_ids
    )
    ref_tensor = torch.from_numpy(ref_np).to(dtype=torch.long, device=device)
    snap_n = min(grad_sample_size, n_train, ref_tensor.size(0))
    snap_marked = train_tensor[:snap_n]
    snap_clean_a = ref_tensor[:snap_n]
    split_offset = snap_n if (2 * snap_n) <= ref_tensor.size(0) else 0
    snap_clean_b = ref_tensor[split_offset : split_offset + snap_n]

    max_s = train_cfg.max_steps
    snapshot_steps: dict[int, str] = {
        0: "step_000",
        max(1, max_s // 4): "step_025",
        max(1, max_s // 2): "step_050",
        max_s: "step_100",
    }
    gradient_snapshots: dict[str, dict[str, float]] = {}
    clean_noise_snapshots: dict[str, dict[str, float]] = {}

    def record_snapshot(label: str) -> None:
        gradient_snapshots[label] = gradient_delta_metrics(model, snap_clean_a, snap_marked)
        clean_noise_snapshots[label] = gradient_delta_metrics(model, snap_clean_a, snap_clean_b)

    record_snapshot(snapshot_steps[0])

    train_losses: list[float] = []
    log_every = max(1, max_s // 20)
    model.train()
    for step in range(1, max_s + 1):
        idx = rng.integers(0, n_train, size=min(train_cfg.batch_size, n_train))
        batch = train_tensor[torch.from_numpy(idx).to(device=device)]
        optimiser.zero_grad(set_to_none=True)
        loss = next_token_loss(model, batch)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
        optimiser.step()

        if step == 1 or step % log_every == 0 or step == max_s:
            train_losses.append(float(loss.item()))
        if step in snapshot_steps:
            record_snapshot(snapshot_steps[step])

    model.eval()
    val_seq_losses = eval_sequence_losses(
        model,
        corpus.val_ids,
        batch_size=max(32, train_cfg.batch_size),
        device=train_cfg.device,
    )
    val_loss = float(np.mean(val_seq_losses))
    val_ppl = float(np.exp(min(val_loss, 20.0)))
    elapsed = time.perf_counter() - t0

    return TrainResult(
        model=model,
        train_losses=train_losses,
        val_loss=val_loss,
        val_ppl=val_ppl,
        val_seq_losses=val_seq_losses,
        gradient_snapshots=gradient_snapshots,
        clean_noise_snapshots=clean_noise_snapshots,
        wall_seconds=elapsed,
        param_count=model.parameter_count(),
        git_commit=_get_git_commit(),
    )


def clone_minigpt(model: MiniGPT) -> MiniGPT:
    """Return an independent CPU/device copy of a MiniGPT model."""
    copy_model = MiniGPT(model.config).to(next(model.parameters()).device)
    copy_model.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()})
    copy_model.eval()
    return copy_model


def finetune_overwrite(
    model: MiniGPT,
    clean_train_ids: np.ndarray[tuple[int, int], np.dtype[np.int64]],
    steps: int = 80,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    seed: int = 123,
    device: str = "cpu",
) -> MiniGPT:
    """Fine-tune a copy of model on clean data to test Section 7.4 post-training overwrite."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ft_model = clone_minigpt(model).to(device)
    ft_model.train()
    optimiser = torch.optim.AdamW(
        ft_model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    tensor = torch.from_numpy(clean_train_ids).to(dtype=torch.long, device=device)
    n = tensor.size(0)
    for _ in range(steps):
        idx = rng.integers(0, n, size=min(batch_size, n))
        batch = tensor[torch.from_numpy(idx).to(device=device)]
        optimiser.zero_grad(set_to_none=True)
        loss = next_token_loss(ft_model, batch)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(ft_model.parameters(), 1.0)
        optimiser.step()
    ft_model.eval()
    return ft_model


def train_with_snapshots(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    corpus: GeneratedCorpus,
    snapshot_steps: tuple[int, ...],
) -> tuple[TrainResult, dict[int, MiniGPT]]:
    """Train MiniGPT and capture cloned model snapshots at requested step indices."""
    _set_seed(train_cfg.seed, train_cfg.deterministic)
    device = torch.device(train_cfg.device)
    model = MiniGPT(model_cfg).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )
    train_tensor = torch.from_numpy(corpus.train_ids).to(dtype=torch.long, device=device)
    n_train = train_tensor.size(0)
    rng = np.random.default_rng(train_cfg.seed)
    t0 = time.perf_counter()
    snapshots: dict[int, MiniGPT] = {}
    if 0 in snapshot_steps:
        snapshots[0] = clone_minigpt(model)
    train_losses: list[float] = []
    model.train()
    for step in range(1, train_cfg.max_steps + 1):
        idx = rng.integers(0, n_train, size=min(train_cfg.batch_size, n_train))
        batch = train_tensor[torch.from_numpy(idx).to(device=device)]
        optimiser.zero_grad(set_to_none=True)
        loss = next_token_loss(model, batch)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
        optimiser.step()
        if (
            step == 1
            or step % max(1, train_cfg.max_steps // 20) == 0
            or step == train_cfg.max_steps
        ):
            train_losses.append(float(loss.item()))
        if step in snapshot_steps:
            snapshots[step] = clone_minigpt(model)
    model.eval()
    val_seq_losses = eval_sequence_losses(
        model,
        corpus.val_ids,
        batch_size=max(32, train_cfg.batch_size),
        device=train_cfg.device,
    )
    val_loss = float(np.mean(val_seq_losses))
    res = TrainResult(
        model=model,
        train_losses=train_losses,
        val_loss=val_loss,
        val_ppl=float(np.exp(min(val_loss, 20.0))),
        val_seq_losses=val_seq_losses,
        gradient_snapshots={},
        clean_noise_snapshots={},
        wall_seconds=time.perf_counter() - t0,
        param_count=model.parameter_count(),
        git_commit=_get_git_commit(),
    )
    return res, snapshots
