"""Clean PyTorch decoder-only MiniGPT with layer-wise activation hooks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from spm.config import ModelConfig


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention returning optional attention weights."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)
        mask = self.causal_mask[:seq_len, :seq_len]  # type: ignore[index]
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = F.softmax(scores, dim=-1)
        attn_drop = self.dropout(attn)

        y = (attn_drop @ v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        y = self.proj(y)
        return y, attn if return_attn else None


class TransformerBlock(nn.Module):
    """Pre-LayerNorm transformer block with GELU MLP."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.fc1 = nn.Linear(config.d_model, config.d_mlp)
        self.fc2 = nn.Linear(config.d_mlp, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn_w = self.attn(self.ln1(x), return_attn=return_attn)
        x = x + self.dropout(attn_out)
        mlp_out = self.fc2(self.dropout(F.gelu(self.fc1(self.ln2(x)))))
        x = x + self.dropout(mlp_out)
        return x, attn_w


@dataclass(frozen=True)
class ActivationTrace:
    """Layer-wise residual stream activations, attention weights, and logits."""

    logits: torch.Tensor
    residuals: tuple[torch.Tensor, ...]
    attentions: tuple[torch.Tensor, ...]
    logit_lens_logits: tuple[torch.Tensor, ...]


class MiniGPT(nn.Module):
    """Small decoder-only transformer suited for CPU pilots and GPU scaling."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def parameter_count(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        return_trace: bool = False,
    ) -> torch.Tensor | ActivationTrace:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (B, T), got shape {tuple(input_ids.shape)}")
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"seq_len {seq_len} exceeds max_seq_len {self.config.max_seq_len}")

        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(pos))

        if not return_trace:
            for block in self.blocks:
                x, _ = block(x, return_attn=False)
            return self.lm_head(self.ln_f(x))  # type: ignore[no-any-return]

        residuals: list[torch.Tensor] = [x]
        attentions: list[torch.Tensor] = []
        logit_lens: list[torch.Tensor] = [self.lm_head(self.ln_f(x))]

        for block in self.blocks:
            x, attn_w = block(x, return_attn=True)
            residuals.append(x)
            assert attn_w is not None
            attentions.append(attn_w)
            logit_lens.append(self.lm_head(self.ln_f(x)))

        logits = logit_lens[-1]
        return ActivationTrace(
            logits=logits,
            residuals=tuple(residuals),
            attentions=tuple(attentions),
            logit_lens_logits=tuple(logit_lens),
        )


def next_token_loss(model: MiniGPT, input_ids: torch.Tensor) -> torch.Tensor:
    """Compute mean next-token cross-entropy loss in nats."""
    if input_ids.shape[1] < 2:
        raise ValueError("input_ids must have sequence length >= 2")
    logits = model(input_ids[:, :-1], return_trace=False)
    assert isinstance(logits, torch.Tensor)
    targets = input_ids[:, 1:].contiguous()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def flat_parameter_gradient(model: MiniGPT, input_ids: torch.Tensor) -> torch.Tensor:
    """Return flattened gradient vector for next-token loss without altering optimiser state."""
    model.zero_grad(set_to_none=True)
    loss = next_token_loss(model, input_ids)
    loss.backward()  # type: ignore[no-untyped-call]
    grads = [
        p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)
        for p in model.parameters()
    ]
    model.zero_grad(set_to_none=True)
    return torch.cat(grads)


def gradient_delta_metrics(
    model: MiniGPT,
    clean_ids: torch.Tensor,
    marked_ids: torch.Tensor,
) -> dict[str, float]:
    """Compare parameter gradients on clean versus marked batches (Def. 3.2 and H1)."""
    was_training = model.training
    model.eval()
    try:
        g_clean = flat_parameter_gradient(model, clean_ids)
        g_marked = flat_parameter_gradient(model, marked_ids)
    finally:
        model.train(was_training)

    diff = g_marked - g_clean
    norm_clean = float(g_clean.norm().item())
    norm_diff = float(diff.norm().item())
    norm_marked = float(g_marked.norm().item())
    denom = norm_clean * norm_marked
    cos = float((g_clean @ g_marked).item() / denom) if denom > 0.0 else 0.0
    return {
        "grad_norm_clean": norm_clean,
        "grad_norm_marked": norm_marked,
        "grad_l2_diff": norm_diff,
        "grad_rel_diff": norm_diff / norm_clean if norm_clean > 0.0 else 0.0,
        "grad_cosine": cos,
    }
