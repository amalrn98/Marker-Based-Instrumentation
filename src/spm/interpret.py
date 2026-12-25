"""TransformerLens v4 adapter, provenance chain metrics, Captum, and CircuitsVis."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import circuitsvis.attention as cv_attention
import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F
from captum.attr import LayerIntegratedGradients
from transformer_lens import HookedRootModule
from transformer_lens.hook_points import HookPoint

from spm.corpus import SyntheticVocab
from spm.model import ActivationTrace, MiniGPT, TransformerBlock

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class HookedMiniGPT(HookedRootModule):
    """TransformerLens v4 HookedRootModule adapter wrapping a trained MiniGPT."""

    def __init__(self, base: MiniGPT) -> None:
        super().__init__()
        self.base = base
        self.hook_embed = HookPoint()  # type: ignore[no-untyped-call]
        self.hook_blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "hook_resid_pre": HookPoint(),  # type: ignore[no-untyped-call]
                        "hook_attn_pattern": HookPoint(),  # type: ignore[no-untyped-call]
                        "hook_resid_post": HookPoint(),  # type: ignore[no-untyped-call]
                    }
                )
                for _ in range(base.config.n_layers)
            ]
        )
        self.setup()  # type: ignore[no-untyped-call]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (B, T), got shape {tuple(input_ids.shape)}")
        _, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.base.drop(self.base.tok_emb(input_ids) + self.base.pos_emb(pos))
        x = self.hook_embed(x)

        for idx, block in enumerate(self.base.blocks):
            assert isinstance(block, TransformerBlock)
            hooks = self.hook_blocks[idx]
            assert isinstance(hooks, nn.ModuleDict)
            x = hooks["hook_resid_pre"](x)
            attn_out, attn_w = block.attn(block.ln1(x), return_attn=True)
            assert attn_w is not None
            hooks["hook_attn_pattern"](attn_w)
            x = x + block.dropout(attn_out)
            mlp_out = block.fc2(block.dropout(F.gelu(block.fc1(block.ln2(x)))))
            x = x + block.dropout(mlp_out)
            x = hooks["hook_resid_post"](x)

        return self.base.lm_head(self.base.ln_f(x))  # type: ignore[no-any-return]


@dataclass(frozen=True)
class ProvenanceChainLayer:
    """Layer-wise deformation metrics supporting Definition 3.7."""

    layer: int
    resid_norm_marked: float
    resid_norm_unmarked: float
    resid_norm_ratio: float
    logit_lens_anchor_kl: float
    logit_lens_anchor_prob: float
    mean_attn_to_anchors: float | None
    max_head_attn_to_anchors: float | None


@dataclass(frozen=True)
class CaptumAttributionReport:
    """Captum LayerIntegratedGradients summary at anchor versus non-anchor positions."""

    target_pos: int
    mean_abs_anchor_attr: float
    mean_abs_non_anchor_attr: float
    anchor_to_non_anchor_ratio: float
    mean_abs_by_position: list[float]


@torch.no_grad()
def compute_provenance_chain(
    model: MiniGPT,
    probe_marked_ids: IntArray,
    probe_unmarked_ids: IntArray,
    anchor_token_ids: tuple[int, ...],
    anchor_positions: tuple[int, ...],
    device: str = "cpu",
) -> list[ProvenanceChainLayer]:
    """Compute per-layer residual norms, logit-lens shifts, and anchor attention routing."""
    was_training = model.training
    model.eval()
    try:
        t_m = torch.from_numpy(probe_marked_ids).to(dtype=torch.long, device=device)
        t_u = torch.from_numpy(probe_unmarked_ids).to(dtype=torch.long, device=device)
        trace_m = model(t_m, return_trace=True)
        trace_u = model(t_u, return_trace=True)
        assert isinstance(trace_m, ActivationTrace)
        assert isinstance(trace_u, ActivationTrace)

        anc_tok_idx = torch.tensor(list(anchor_token_ids), dtype=torch.long, device=device)
        anc_pos_list = [p for p in anchor_positions if 0 <= p < t_m.size(1)]
        if not anc_pos_list:
            anc_pos_list = [1]

        rows: list[ProvenanceChainLayer] = []
        for layer_idx in range(len(trace_m.residuals)):
            rm = trace_m.residuals[layer_idx]
            ru = trace_u.residuals[layer_idx]
            nm = float(rm.norm(dim=-1).mean().item())
            nu = float(ru.norm(dim=-1).mean().item())
            ratio = nm / max(nu, 1e-12)

            log_pm = F.log_softmax(trace_m.logit_lens_logits[layer_idx], dim=-1)
            log_pu = F.log_softmax(trace_u.logit_lens_logits[layer_idx], dim=-1)
            pu = log_pu.exp()
            kl = float(
                (pu[:, anc_pos_list, :] * (log_pu[:, anc_pos_list, :] - log_pm[:, anc_pos_list, :]))
                .sum(dim=-1)
                .mean()
                .item()
            )
            pm_anc = log_pm.exp()[:, anc_pos_list, :][:, :, anc_tok_idx]
            mean_anc_prob = float(pm_anc.sum(dim=-1).mean().item())

            if layer_idx == 0:
                mean_attn: float | None = None
                max_head_attn: float | None = None
            else:
                attn = trace_m.attentions[layer_idx - 1]
                # Attention mass from all query positions directed onto key anchor positions
                anc_key_mass = attn[:, :, :, anc_pos_list].sum(dim=-1)
                per_head = anc_key_mass.mean(dim=(0, 2))
                mean_attn = float(per_head.mean().item())
                max_head_attn = float(per_head.max().item())

            rows.append(
                ProvenanceChainLayer(
                    layer=layer_idx,
                    resid_norm_marked=nm,
                    resid_norm_unmarked=nu,
                    resid_norm_ratio=ratio,
                    logit_lens_anchor_kl=kl,
                    logit_lens_anchor_prob=mean_anc_prob,
                    mean_attn_to_anchors=mean_attn,
                    max_head_attn_to_anchors=max_head_attn,
                )
            )
        return rows
    finally:
        model.train(was_training)


def captum_anchor_attributions(
    model: MiniGPT,
    seq_ids: IntArray,
    target_pos: int,
    anchor_positions: tuple[int, ...],
    pad_id: int = 0,
    n_steps: int = 16,
    device: str = "cpu",
) -> CaptumAttributionReport:
    """Compute LayerIntegratedGradients over token embeddings for predicting target_pos."""
    if target_pos < 1 or target_pos >= seq_ids.shape[1]:
        raise ValueError(f"target_pos {target_pos} must lie in [1, seq_len - 1]")

    was_training = model.training
    model.eval()
    try:
        inputs = torch.from_numpy(seq_ids).to(dtype=torch.long, device=device)
        baselines = torch.full_like(inputs, fill_value=pad_id)
        targets = inputs[:, target_pos]

        def forward_fn(inp: torch.Tensor) -> torch.Tensor:
            logits = model(inp, return_trace=False)
            assert isinstance(logits, torch.Tensor)
            pos_logits = logits[:, target_pos - 1, :]
            return pos_logits.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)

        lig = LayerIntegratedGradients(forward_fn, model.tok_emb)
        attrs = lig.attribute(
            inputs=inputs,
            baselines=baselines,
            n_steps=n_steps,
            return_convergence_delta=False,
        )
        abs_by_pos = attrs.abs().sum(dim=-1).mean(dim=0).detach().cpu().numpy().astype(np.float64)
        # Only positions <= target_pos - 1 can causally influence predicting target_pos.
        causal_end = target_pos
        anc_set = {p for p in anchor_positions if 0 <= p < causal_end}
        non_anc = [p for p in range(causal_end) if p not in anc_set]

        anc_mean = float(np.mean(abs_by_pos[sorted(anc_set)])) if anc_set else 0.0
        non_mean = float(np.mean(abs_by_pos[non_anc])) if non_anc else 0.0
        ratio = anc_mean / max(non_mean, 1e-12)
        return CaptumAttributionReport(
            target_pos=target_pos,
            mean_abs_anchor_attr=anc_mean,
            mean_abs_non_anchor_attr=non_mean,
            anchor_to_non_anchor_ratio=float(ratio),
            mean_abs_by_position=[float(v) for v in abs_by_pos.tolist()],
        )
    finally:
        model.train(was_training)


@dataclass(frozen=True)
class PatchingLayerResult:
    """TransformerLens v4 causal patching effect when corrupting upstream positions."""

    layer: int
    anchor_patch_logit_drop: float
    control_patch_logit_drop: float
    causal_specificity: float


@torch.no_grad()
def causal_activation_patching(
    model: MiniGPT,
    marked_ids: IntArray,
    unmarked_ids: IntArray,
    upstream_anchor_positions: tuple[int, ...],
    target_pos: int,
    device: str = "cpu",
) -> list[PatchingLayerResult]:
    """Patch unmarked residuals into marked runs at each layer and measure target logit drop."""
    if target_pos < 1 or target_pos >= marked_ids.shape[1]:
        raise ValueError(f"target_pos {target_pos} must lie in [1, seq_len - 1]")
    anc_pos = [p for p in upstream_anchor_positions if 0 <= p < target_pos]
    if not anc_pos:
        return []
    # Matched random non-anchor causal positions for control patching.
    anc_set = set(anc_pos)
    non_anc_candidates = [p for p in range(1, target_pos) if p not in anc_set]
    ctrl_pos = non_anc_candidates[: len(anc_pos)] if non_anc_candidates else anc_pos

    hooked = HookedMiniGPT(model).eval()
    tm = torch.from_numpy(marked_ids).to(dtype=torch.long, device=device)
    tu = torch.from_numpy(unmarked_ids).to(dtype=torch.long, device=device)
    targets = tm[:, target_pos]

    base_logits = hooked(tm)
    clean_logits, unmarked_cache = hooked.run_with_cache(tu)
    _ = clean_logits
    base_score = float(base_logits[:, target_pos - 1, :].gather(1, targets.unsqueeze(1)).mean())

    rows: list[PatchingLayerResult] = []
    for layer_idx in range(model.config.n_layers):
        hook_name = f"hook_blocks.{layer_idx}.hook_resid_post"
        src_act = unmarked_cache[hook_name]

        def make_patch_fn(
            source: torch.Tensor,
            positions: list[int],
        ) -> Callable[[torch.Tensor, object], torch.Tensor]:
            def patch_fn(act: torch.Tensor, hook: object) -> torch.Tensor:
                _ = hook
                patched = act.clone()
                patched[:, positions, :] = source[:, positions, :]
                return patched

            return patch_fn

        anc_logits = hooked.run_with_hooks(
            tm,
            fwd_hooks=[(hook_name, make_patch_fn(src_act, anc_pos))],
        )
        ctrl_logits = hooked.run_with_hooks(
            tm,
            fwd_hooks=[(hook_name, make_patch_fn(src_act, ctrl_pos))],
        )
        anc_score = float(anc_logits[:, target_pos - 1, :].gather(1, targets.unsqueeze(1)).mean())
        ctrl_score = float(ctrl_logits[:, target_pos - 1, :].gather(1, targets.unsqueeze(1)).mean())
        anc_drop = base_score - anc_score
        ctrl_drop = base_score - ctrl_score
        rows.append(
            PatchingLayerResult(
                layer=layer_idx,
                anchor_patch_logit_drop=float(anc_drop),
                control_patch_logit_drop=float(ctrl_drop),
                causal_specificity=float(anc_drop - ctrl_drop),
            )
        )
    return rows


@torch.no_grad()
def export_attention_html(
    model: MiniGPT,
    vocab: SyntheticVocab,
    seq_ids_single: IntArray,
    output_path: Path,
    layer_idx: int = -1,
    device: str = "cpu",
) -> Path:
    """Export interactive CircuitsVis attention-head HTML for a single sequence."""
    if seq_ids_single.ndim != 1:
        raise ValueError("seq_ids_single must be a 1D token ID array")
    was_training = model.training
    model.eval()
    try:
        inp = torch.from_numpy(seq_ids_single).unsqueeze(0).to(dtype=torch.long, device=device)
        trace = model(inp, return_trace=True)
        assert isinstance(trace, ActivationTrace)
        attn = trace.attentions[layer_idx][0].detach().cpu()
        tokens = [vocab.id_to_token[int(tid)] for tid in seq_ids_single.tolist()]
        rendered = cv_attention.attention_heads(attention=attn, tokens=tokens)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(str(rendered), encoding="utf-8")
        return output_path
    finally:
        model.train(was_training)
