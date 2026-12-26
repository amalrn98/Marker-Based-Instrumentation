"""Elevated full head-level both-sides mechanistic interpretability on pretrained LLMs (T4 GPU).

Performs on pretrained EleutherAI/pythia-70m (6L x 8H = 48 heads) and gpt2 (12L x 12H = 144 heads):
- Exact head-output causal patching for ALL heads (48/48 or 144/144) on c_proj/dense input slice
- Attention-vs-causal-patching Spearman rank correlation across all heads
- Captum LayerIntegratedGradients embedding attributions (precision@K, recall@5)
- Layer-by-layer logit-lens emergence probabilities (layers 0..L)
- Layer-by-layer linear probe excess pre-target selectivity (layers 0..L)
- 4x ReLU SAE R^2, L0, dead fraction, oracle vs top-variance AUROC gap, and causal ablation
- Natural observer-effect audit: does marker embedding migrate which head handles unmarked tokens?

Usage:
  SPM_DEEP_MODEL=pythia70m colab exec -s spm-gpu -f scripts/run_colab_t4_deep_llm.py --timeout 580
  SPM_DEEP_MODEL=gpt2      colab exec -s spm-gpu -f scripts/run_colab_t4_deep_llm.py --timeout 580
Saves incrementally to /content/spm_t4_deep_llm.json.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_PATH = Path("/content/spm_t4_deep_llm.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _save(payload: dict[str, Any]) -> None:
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _probe_acc(pos: np.ndarray[Any, Any], neg: np.ndarray[Any, Any], seed: int = 0) -> float:
    x = np.concatenate([pos, neg], axis=0)
    y = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = []
    for tr_i, te_i in skf.split(x, y):
        sc = StandardScaler().fit(x[tr_i])
        try:
            clf = LogisticRegression(alpha=10.0, max_iter=500, random_state=seed)
        except TypeError:
            clf = LogisticRegression(C=0.1, max_iter=500, random_state=seed)
        clf.fit(sc.transform(x[tr_i]), y[tr_i])
        scores.append(float(clf.score(sc.transform(x[te_i]), y[te_i])))
    return float(np.mean(scores))


class _ReLUSAE(nn.Module):
    def __init__(self, d_model: int, d_hidden: int) -> None:
        super().__init__()
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.enc = nn.Linear(d_model, d_hidden, bias=True)
        self.dec = nn.Linear(d_hidden, d_model, bias=False)
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(torch.randn(d_model, d_hidden), dim=0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = F.relu(self.enc(x - self.b_dec))
        return self.dec(z) + self.b_dec, z


def _sae_4x(
    xp_np: np.ndarray[Any, Any],
    xn_np: np.ndarray[Any, Any],
    lm_head: nn.Module,
    ln_f: nn.Module,
    tgt_p: torch.Tensor,
    tgt_n: torch.Tensor,
    steps: int = 200,
) -> dict[str, Any]:
    xp_t = torch.from_numpy(xp_np).float().to(DEVICE)
    xn_t = torch.from_numpy(xn_np).float().to(DEVICE)
    x_all = torch.cat([xp_t, xn_t], dim=0)
    y_all = np.concatenate(
        [np.ones(len(xp_np), dtype=np.int64), np.zeros(len(xn_np), dtype=np.int64)]
    )
    d = x_all.size(1)
    sae = _ReLUSAE(d, d * 4).to(DEVICE)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    rng = torch.Generator(device=DEVICE).manual_seed(0)
    with torch.enable_grad():
        for _ in range(steps):
            idx = torch.randint(
                0, x_all.size(0), (min(128, x_all.size(0)),), generator=rng, device=DEVICE
            )
            b = x_all[idx]
            opt.zero_grad(set_to_none=True)
            rec, z = sae(b)
            loss = F.mse_loss(rec, b) + 1e-3 * z.abs().mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.dec.weight.copy_(F.normalize(sae.dec.weight, dim=0, eps=1e-8))
    sae.eval()
    with torch.no_grad():
        rec, z_all_t = sae(x_all)
        _, z_p = sae(xp_t)
        _, z_n = sae(xn_t)
        r2 = 1.0 - float(F.mse_loss(rec, x_all).item()) / max(float(x_all.var().item()), 1e-12)
        l0 = float((z_all_t > 1e-6).float().sum(dim=1).mean().item())
        dead = float((z_all_t.max(dim=0).values <= 1e-6).float().mean().item())
    z_all = z_all_t.cpu().numpy().astype(np.float64)
    best_auc, best_k, best_f1 = 0.5, 0, 0.0
    for k in range(z_all.shape[1]):
        col = z_all[:, k]
        if float(np.std(col)) < 1e-12:
            continue
        auc = float(roc_auc_score(y_all, col))
        if auc < 0.5:
            auc = 1.0 - auc
            pred = (col <= float(np.median(col))).astype(np.int64)
        else:
            pred = (col > float(np.median(col))).astype(np.int64)
        if auc > best_auc:
            best_auc, best_k, best_f1 = auc, k, float(f1_score(y_all, pred))
    vk = int(np.argmax(np.var(z_all, axis=0)))
    vc = z_all[:, vk]
    tv = (
        0.5
        if float(np.std(vc)) < 1e-12
        else max(float(roc_auc_score(y_all, vc)), 1.0 - float(roc_auc_score(y_all, vc)))
    )

    def _nll(z_m: torch.Tensor, tgt: torch.Tensor) -> float:
        xh = ln_f(sae.dec(z_m) + sae.b_dec).to(next(lm_head.parameters()).dtype)
        return float(F.cross_entropy(lm_head(xh).float(), tgt).item())

    with torch.no_grad():
        tp_d, tn_d = tgt_p.to(DEVICE), tgt_n.to(DEVICE)
        bp, bn = _nll(z_p, tp_d), _nll(z_n, tn_d)
        zpa, zna = z_p.clone(), z_n.clone()
        zpa[:, best_k], zna[:, best_k] = 0.0, 0.0
        ap, an = _nll(zpa, tp_d) - bp, _nll(zna, tn_d) - bn
    return {
        "r2": r2,
        "l0": l0,
        "dead_frac": dead,
        "oracle_auroc": best_auc,
        "oracle_f1": best_f1,
        "top_var_auroc": tv,
        "variance_trap_gap": best_auc - tv,
        "ablation_pos_nll_inc": ap,
        "ablation_neg_nll_inc": an,
        "ablation_selectivity": ap - an,
    }


def _inject(
    arr: np.ndarray[Any, Any],
    mode: str,
    d: float,
    anc: tuple[int, int, int],
    tok_m: tuple[int, int],
    syns: list[tuple[int, int]],
    seed: int,
) -> np.ndarray[Any, Any]:
    out = arr.copy()
    n, T = out.shape
    rng = np.random.default_rng(seed)
    nm = n if d >= 1.0 else int(round(n * d))
    ch = rng.choice(n, size=nm, replace=False) if nm > 0 else np.array([], dtype=np.int64)
    if mode == "token_baseline":
        p = T // 2
        for i in ch:
            out[int(i), p], out[int(i), p + 1] = tok_m
    elif mode in ("structural_fixed", "structural_rand"):
        p0, p1, p2 = T // 6, T // 2, (5 * T) // 6
        for i in ch:
            if mode == "structural_rand":
                s0, s1, s2 = np.sort(rng.choice(np.arange(1, T - 1), size=3, replace=False))
                out[int(i), int(s0)], out[int(i), int(s1)], out[int(i), int(s2)] = anc
            else:
                out[int(i), p0], out[int(i), p1], out[int(i), p2] = anc
    elif mode == "synonym_swap":
        a2b = {a: b for a, b in syns}
        b2a = {b: a for a, b in syns}
        for k in range(n // 2):
            if d < 1.0 and rng.random() >= d:
                continue
            bit = int(rng.integers(0, 2))
            for r in (2 * k, 2 * k + 1):
                for c in range(T):
                    tid = int(out[r, c])
                    if tid in a2b and bit == 1:
                        out[r, c] = a2b[tid]
                    elif tid in b2a and bit == 0:
                        out[r, c] = b2a[tid]
    return out


def _get_arch(m: Any) -> tuple[list[Any], list[nn.Module], nn.Module, nn.Module, nn.Module, int]:
    if hasattr(m, "transformer"):
        blks = list(m.transformer.h)
        projs = [b.attn.c_proj for b in blks]
        return blks, projs, m.transformer.wte, m.transformer.ln_f, m.lm_head, int(m.config.n_head)
    blks = list(m.gpt_neox.layers)
    projs = [b.attention.dense for b in blks]
    return (
        blks,
        projs,
        m.gpt_neox.embed_in,
        m.gpt_neox.final_layer_norm,
        m.embed_out,
        int(m.config.num_attention_heads),
    )


def _audit_heads_and_observer(
    m: Any,
    c0: Any,
    pm_np: np.ndarray[Any, Any],
    pu_np: np.ndarray[Any, Any],
    up: tuple[int, ...],
    tgt: int,
    name: str,
) -> dict[str, Any]:
    _, projs, emb, ln_f, lm_head, n_head = _get_arch(m)
    _, projs_c, _, _, _, _ = _get_arch(c0)
    n_layer = len(projs)
    d_model = int(m.config.hidden_size)
    hd = d_model // n_head
    q = tgt - 1
    anc_p = [p for p in up if 0 <= p < tgt]
    ctrl_p = [p for p in range(1, tgt) if p not in set(anc_p)][: len(anc_p)]
    tm = torch.from_numpy(pm_np[:48]).long().to(DEVICE)
    tu = torch.from_numpy(pu_np[:48]).long().to(DEVICE)

    with torch.no_grad():
        om_m = m(input_ids=tm[:, :-1], output_hidden_states=True, output_attentions=True)
        om_u = m(input_ids=tu[:, :-1], output_hidden_states=True)
        oc_m = c0(input_ids=tm[:, :-1], output_hidden_states=True)
        oc_u = c0(input_ids=tu[:, :-1], output_hidden_states=True)
        base_sc = float(
            om_m.logits[:, q, :].float().gather(1, tm[:, tgt].unsqueeze(1)).mean().item()
        )
        nll_s = float(F.cross_entropy(om_m.logits[:, q, :].float(), tm[:, tgt]).item())
        nll_c = float(F.cross_entropy(oc_m.logits[:, q, :].float(), tm[:, tgt]).item())

        # Full head-level causal patching across ALL L*H heads!
        head_drops = np.zeros((n_layer, n_head), dtype=np.float64)
        head_attns = np.zeros((n_layer, n_head), dtype=np.float64)
        head_true_attn = np.zeros((n_layer, n_head), dtype=np.float64)
        for li in range(n_layer):
            buf: dict[str, torch.Tensor] = {}

            def _cap(
                _m: Any, inp: tuple[torch.Tensor, ...], b: dict[str, torch.Tensor] = buf
            ) -> None:
                b["z"] = inp[0].detach().clone()

            ch = projs[li].register_forward_pre_hook(_cap)  # type: ignore[arg-type]
            m(input_ids=tu[:, :-1])
            ch.remove()
            zu = buf["z"]
            att_l = om_m.attentions[li]
            for hi in range(n_head):
                sl = slice(hi * hd, (hi + 1) * hd)
                at = float(att_l[:, hi, q, anc_p].float().sum(dim=-1).mean().item())
                ac = float(att_l[:, hi, q, ctrl_p].float().sum(dim=-1).mean().item())
                head_true_attn[li, hi] = at
                head_attns[li, hi] = at - ac

                def _pt(
                    _m: Any, inp: tuple[torch.Tensor, ...], sz: torch.Tensor = zu, s: slice = sl
                ) -> tuple[torch.Tensor, ...]:
                    o = inp[0].clone()
                    o[:, q, s] = sz[:, q, s]
                    return (o, *inp[1:])

                hk = projs[li].register_forward_pre_hook(_pt)  # type: ignore[arg-type]
                lg = m(input_ids=tm[:, :-1]).logits
                hk.remove()
                head_drops[li, hi] = base_sc - float(
                    lg[:, q, :].float().gather(1, tm[:, tgt].unsqueeze(1)).mean().item()
                )

        flat_d = head_drops.ravel()
        flat_a = head_attns.ravel()
        sp = (
            float(spearmanr(flat_d, flat_a).statistic)
            if (np.std(flat_d) > 1e-12 and np.std(flat_a) > 1e-12)
            else 0.0
        )
        bl, bh = np.unravel_index(int(np.argmax(head_drops)), head_drops.shape)
        al, ah = np.unravel_index(int(np.argmax(head_attns)), head_attns.shape)

        # Layer-by-layer logit-lens & excess pre-target probe selectivity
        ll_probs = []
        probe_layers = []
        for li in range(len(om_m.hidden_states)):
            hs = om_m.hidden_states[li][:, q, :]
            p = F.softmax(lm_head(ln_f(hs).to(next(lm_head.parameters()).dtype)).float(), dim=-1)
            ll_probs.append(float(p.gather(1, tm[:, tgt].unsqueeze(1)).mean().item()))
            if li in {
                0,
                len(om_m.hidden_states) // 4,
                len(om_m.hidden_states) // 2,
                (3 * len(om_m.hidden_states)) // 4,
                len(om_m.hidden_states) - 1,
            }:
                pm_s = om_m.hidden_states[li][:, q, :].float().cpu().numpy()
                pu_s = om_u.hidden_states[li][:, q, :].float().cpu().numpy()
                pm_c = oc_m.hidden_states[li][:, q, :].float().cpu().numpy()
                pu_c = oc_u.hidden_states[li][:, q, :].float().cpu().numpy()
                probe_layers.append(
                    {"layer": li, "ex_pre_sel": _probe_acc(pm_s, pu_s) - _probe_acc(pm_c, pu_c)}
                )

        # Natural observer effect: top zero-ablated head on UNMARKED position 25 -> 26
        nq = 24
        ntgt = 25

        def _nat_top(mod: Any, pjs: list[nn.Module]) -> dict[str, Any]:
            base_n = float(
                mod(input_ids=tu[:24, :-1])
                .logits[:, nq, :]
                .float()
                .gather(1, tu[:24, ntgt].unsqueeze(1))
                .mean()
                .item()
            )
            nll_n = float(
                F.cross_entropy(
                    mod(input_ids=tu[:24, :-1]).logits[:, nq, :].float(), tu[:24, ntgt]
                ).item()
            )
            best_nh = (0, 0, -1e9)
            for li in range(n_layer):
                for hi in range(n_head):
                    sl = slice(hi * hd, (hi + 1) * hd)

                    def _z(
                        _m: Any, inp: tuple[torch.Tensor, ...], s: slice = sl
                    ) -> tuple[torch.Tensor, ...]:
                        o = inp[0].clone()
                        o[:, nq, s] = 0.0
                        return (o, *inp[1:])

                    hk = pjs[li].register_forward_pre_hook(_z)  # type: ignore[arg-type]
                    lg = mod(input_ids=tu[:24, :-1]).logits
                    hk.remove()
                    dr = base_n - float(
                        lg[:, nq, :].float().gather(1, tu[:24, ntgt].unsqueeze(1)).mean().item()
                    )
                    if dr > best_nh[2]:
                        best_nh = (li, hi, dr)
            return {
                "nll": nll_n,
                "top_layer": best_nh[0],
                "top_head": best_nh[1],
                "drop": best_nh[2],
            }

        nat_clean = _nat_top(c0, projs_c)
        nat_mark = _nat_top(m, projs)

    # Captum LayerIntegratedGradients (embedding attribution precision@K)
    from captum.attr import LayerIntegratedGradients

    tm_c = tm[:16]
    tgt_c = tm_c[:, tgt]

    def _fwd(inp: torch.Tensor) -> torch.Tensor:
        return m(input_ids=inp).logits[:, q, :].float().gather(1, tgt_c.unsqueeze(1)).squeeze(1)

    with torch.enable_grad():
        lig = LayerIntegratedGradients(_fwd, emb)
        attrs = lig.attribute(
            inputs=tm_c[:, :-1], baselines=torch.zeros_like(tm_c[:, :-1]), n_steps=16
        )
    ab = attrs.abs().sum(dim=-1).mean(dim=0).float().cpu().numpy()[:tgt]
    k = max(1, len(anc_p))
    topk = set(int(x) for x in (np.argsort(-ab[1:]) + 1)[:k])
    top5 = set(int(x) for x in (np.argsort(-ab[1:]) + 1)[:5])
    prec_k = float(len(topk & set(anc_p)) / k)
    rec_5 = float(len(top5 & set(anc_p)) / len(anc_p)) if anc_p else 0.0

    # 4x ReLU SAE audit on final pre-target residual stream (expand to 96 seqs!)
    tm96 = torch.from_numpy(pm_np[:96]).long().to(DEVICE)
    tu96 = torch.from_numpy(pu_np[:96]).long().to(DEVICE)
    with torch.no_grad():
        pm_h = (
            m(input_ids=tm96[:, :-1], output_hidden_states=True)
            .hidden_states[-1][:, q, :]
            .float()
            .cpu()
            .numpy()
        )
        pu_h = (
            m(input_ids=tu96[:, :-1], output_hidden_states=True)
            .hidden_states[-1][:, q, :]
            .float()
            .cpu()
            .numpy()
        )
    sae_res = _sae_4x(pm_h, pu_h, lm_head, ln_f, tm96[:, tgt], tu96[:, tgt], steps=220)

    print(
        f"    [{name}] nll_d={nll_s - nll_c:+.3f} "
        f"| causal=L{bl}H{bh}({head_drops[bl, bh]:+.3f}) "
        f"vs attn=L{al}H{ah}({head_attns[al, ah]:+.3f}) "
        f"| sp={sp:+.3f} | cap_pk={prec_k:.2f} "
        f"| sae_gap={sae_res['variance_trap_gap']:+.3f} "
        f"| nat={nat_clean['top_layer']},{nat_clean['top_head']}->"
        f"{nat_mark['top_layer']},{nat_mark['top_head']}",
        flush=True,
    )
    return {
        "anchor_nll_delta": nll_s - nll_c,
        "n_heads_total": n_layer * n_head,
        "best_causal_head": {
            "layer": int(bl),
            "head": int(bh),
            "drop": float(head_drops[bl, bh]),
            "attn_true": float(head_true_attn[bl, bh]),
            "attn_spec": float(head_attns[bl, bh]),
        },
        "best_attn_head": {
            "layer": int(al),
            "head": int(ah),
            "attn_spec": float(head_attns[al, ah]),
            "causal_drop": float(head_drops[al, ah]),
        },
        "head_attn_patch_spearman": 0.0 if np.isnan(sp) else sp,
        "head_drops_matrix": head_drops.round(4).tolist(),
        "head_attn_spec_matrix": head_attns.round(4).tolist(),
        "logit_lens_probs": [round(x, 5) for x in ll_probs],
        "layer_probe_curve": probe_layers,
        "captum_prec_k": prec_k,
        "captum_recall_5": rec_5,
        "captum_top5_pos": sorted(top5),
        "sae_4x": sae_res,
        "observer_effect_unmarked": {
            "clean": nat_clean,
            "marked": nat_mark,
            "head_migrated": (nat_clean["top_layer"], nat_clean["top_head"])
            != (nat_mark["top_layer"], nat_mark["top_head"]),
            "nll_diff": nat_mark["nll"] - nat_clean["nll"],
        },
    }


def main() -> None:
    which = os.environ.get("SPM_DEEP_MODEL", "pythia70m").strip().lower()
    model_name = "EleutherAI/pythia-70m" if which == "pythia70m" else "gpt2"
    slug = which
    t0 = time.perf_counter()
    results: dict[str, Any] = (
        json.loads(OUT_PATH.read_text(encoding="utf-8"))
        if OUT_PATH.exists()
        else {"meta": {"device": DEVICE}}
    )
    print(f"[DEEP LLM] {model_name} full head-level audit on {DEVICE}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    joined = "\n".join(str(x["text"]) for x in ds if str(x["text"]).strip())[:1_800_000]
    ids = tok.encode(joined, add_special_tokens=False)
    T, n_tr, n_pr = 128, 2048, 96
    chunks = [np.asarray(ids[s : s + T], dtype=np.int64) for s in range(0, len(ids) - T, T)]
    arr = np.stack(chunks[: n_tr + n_pr], axis=0)
    tr_base, pr_base = arr[:n_tr], arr[n_tr:]
    anc = (
        int(tok.encode(" river", add_special_tokens=False)[0]),
        int(tok.encode(" triangle", add_special_tokens=False)[0]),
        int(tok.encode(" cell", add_special_tokens=False)[0]),
    )
    tok_m = (
        int(tok.encode(" ##", add_special_tokens=False)[0]),
        int(tok.encode(" @@", add_special_tokens=False)[0]),
    )
    syns = [
        (
            int(tok.encode(a, add_special_tokens=False)[0]),
            int(tok.encode(b, add_special_tokens=False)[0]),
        )
        for a, b in (
            (" big", " large"),
            (" small", " tiny"),
            (" quick", " fast"),
            (" happy", " glad"),
            (" old", " ancient"),
            (" good", " great"),
            (" new", " recent"),
            (" many", " several"),
            (" high", " tall"),
            (" end", " finish"),
        )
    ]

    def _ft(seq_np: np.ndarray[Any, Any], steps: int = 200) -> Any:
        torch.manual_seed(0)
        m = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32, attn_implementation="eager"
        ).to(DEVICE)
        m.config.use_cache = False
        opt = torch.optim.AdamW(m.parameters(), lr=5e-5, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
        tr_t = torch.from_numpy(seq_np).long().to(DEVICE)
        rng = torch.Generator(device=DEVICE).manual_seed(0)
        m.train()
        for _ in range(steps):
            b = tr_t[torch.randint(0, tr_t.size(0), (16,), generator=rng, device=DEVICE)]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
                loss = m(input_ids=b, labels=b).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        m.eval()
        return m

    c0 = _ft(tr_base)
    out = dict(results.get(slug, {"model_name": model_name, "conditions": {}}))
    for name, mode, d, up, tgt in (
        ("token_baseline_d0.05", "token_baseline", 0.05, (T // 2,), T // 2 + 1),
        ("structural_fixed_d0.20", "structural_fixed", 0.20, (T // 6, T // 2), (5 * T) // 6),
        ("structural_rand_d0.20", "structural_rand", 0.20, (T // 6, T // 2), (5 * T) // 6),
        ("synonym_swap_d1.00", "synonym_swap", 1.00, (T // 6, T // 2), (5 * T) // 6),
    ):
        if name in out["conditions"]:
            continue
        tr_m = _inject(tr_base, mode, d, anc, tok_m, syns, 7)
        pr_m = _inject(pr_base, mode, 1.0, anc, tok_m, syns, 77)
        ms = _ft(tr_m)
        out["conditions"][name] = _audit_heads_and_observer(ms, c0, pr_m, pr_base, up, tgt, name)
        results[slug] = out
        _save(results)
        del ms
        torch.cuda.empty_cache()
    del c0
    torch.cuda.empty_cache()
    out["wall_seconds"] = time.perf_counter() - t0
    results[slug] = out
    _save(results)
    print(f"[DEEP LLM] {slug} DONE in {out['wall_seconds']:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
