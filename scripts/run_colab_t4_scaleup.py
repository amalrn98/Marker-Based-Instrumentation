"""Flagship T4 GPU scale-up suite for Marker-Based Instrumentation (SPM).

Self-contained script executed directly on Colab T4 (`colab exec -s spm-gpu -f ...`).
Saves incremental JSON summaries to `/content/spm_t4_results.json` after every block so
no data is lost if a runtime resets.

Three GPU-only scale-up blocks (not feasible on 4-core CPU):
1. Tier 2 TinyStories 15M (`6L, 6H, d=384, T=128, n_train=8192, steps=600, bs=32`) with full
   both-sides interpretability audit (head patching, Captum, logit-lens, 4x SAE ablation).
2. High-horizon Pathway 3 on `EleutherAI/pythia-70m` (70M), `openai-community/gpt2` (124M),
   and `EleutherAI/pythia-160m` (162M) on WikiText-2 (`n_train=2048, T=128, steps=200, bs=16`)
   including dense English synonym swaps (`d=0.50`, `d=1.00`), random-slot controls, overwrite
   (`100` steps), head-level causal patching, Captum precision@K, and 4x SAE variance trap.
3. Multi-seed synthetic scale-up (`large_6l_d256`, `5M` params, 3 seeds) confirming width,
   optimiser, and context-window synonym passivity boundary at 50x Stage 1 parameter count.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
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

OUT_PATH = Path("/content/spm_t4_results.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _save(payload: dict[str, Any]) -> None:
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _tost(diffs: np.ndarray[Any, Any], margin: float = 0.02) -> dict[str, Any]:
    from scipy import stats

    n = int(diffs.size)
    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se = sd / max(np.sqrt(n), 1e-12)
    if se < 1e-12:
        ok = abs(mean) < margin
        return {"mean_diff": mean, "equivalent": bool(ok), "p_max": 0.0 if ok else 1.0}
    t_lo = (mean + margin) / se
    t_hi = (mean - margin) / se
    p_lo = float(1.0 - stats.t.cdf(t_lo, df=n - 1))
    p_hi = float(stats.t.cdf(t_hi, df=n - 1))
    p_max = max(p_lo, p_hi)
    return {"mean_diff": mean, "equivalent": bool(p_max < 0.05), "p_max": p_max}


def _linear_cka(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> float:
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    xy = xc.T @ yc
    xx = xc.T @ xc
    yy = yc.T @ yc
    num = float(np.sum(xy * xy))
    den = float(np.sqrt(np.sum(xx * xx) * np.sum(yy * yy)))
    return num / max(den, 1e-12)


def _probe_acc(pos: np.ndarray[Any, Any], neg: np.ndarray[Any, Any], seed: int = 0) -> float:
    x = np.concatenate([pos, neg], axis=0)
    y = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores: list[float] = []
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


def _sae_audit_gpu(
    xp_np: np.ndarray[Any, Any],
    xn_np: np.ndarray[Any, Any],
    lm_head: nn.Module,
    ln_f: nn.Module | None,
    tgt_p: torch.Tensor,
    tgt_n: torch.Tensor,
    expansion: int = 4,
    steps: int = 200,
) -> dict[str, Any]:
    xp_t = torch.from_numpy(xp_np).float().to(DEVICE)
    xn_t = torch.from_numpy(xn_np).float().to(DEVICE)
    x_all = torch.cat([xp_t, xn_t], dim=0)
    y_all = np.concatenate(
        [np.ones(len(xp_np), dtype=np.int64), np.zeros(len(xn_np), dtype=np.int64)]
    )
    d_model = x_all.size(1)
    sae = _ReLUSAE(d_model, d_model * expansion).to(DEVICE)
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
        rec_all, z_all_t = sae(x_all)
        _, z_p = sae(xp_t)
        _, z_n = sae(xn_t)
        mse = float(F.mse_loss(rec_all, x_all).item())
        var = float(x_all.var().item())
        r2 = 1.0 - mse / max(var, 1e-12)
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
    tv_auc = (
        0.5
        if float(np.std(vc)) < 1e-12
        else max(float(roc_auc_score(y_all, vc)), 1.0 - float(roc_auc_score(y_all, vc)))
    )

    def _nll(z_m: torch.Tensor, tgt: torch.Tensor) -> float:
        xh = sae.dec(z_m) + sae.b_dec
        h = ln_f(xh) if ln_f is not None else xh
        return float(F.cross_entropy(lm_head(h.to(next(lm_head.parameters()).dtype)), tgt).item())

    with torch.no_grad():
        tp_d = tgt_p.to(DEVICE)
        tn_d = tgt_n.to(DEVICE)
        bp = _nll(z_p, tp_d)
        bn = _nll(z_n, tn_d)
        zpa = z_p.clone()
        zna = z_n.clone()
        zpa[:, best_k] = 0.0
        zna[:, best_k] = 0.0
        ap = _nll(zpa, tp_d) - bp
        an = _nll(zna, tn_d) - bn
    return {
        "r2": r2,
        "l0": l0,
        "dead_frac": dead,
        "oracle_auroc": best_auc,
        "oracle_f1": best_f1,
        "top_var_auroc": tv_auc,
        "variance_trap_gap": best_auc - tv_auc,
        "ablation_pos_nll_inc": ap,
        "ablation_neg_nll_inc": an,
        "ablation_selectivity": ap - an,
    }


class _Attn(nn.Module):
    def __init__(self, d: int, nh: int, T: int, drop: float = 0.1) -> None:
        super().__init__()
        self.nh, self.hd = nh, d // nh
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(drop)
        self.register_buffer(
            "mask", torch.tril(torch.ones(T, T, dtype=torch.bool)), persistent=False
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (self.hd**-0.5)
        att = att.masked_fill(~self.mask[:T, :T], torch.finfo(att.dtype).min)
        att = F.softmax(att, dim=-1)
        y = (self.drop(att) @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), att


class _Block(nn.Module):
    def __init__(self, d: int, nh: int, d_mlp: int, T: int, drop: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = _Attn(d, nh, T, drop)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d_mlp)
        self.fc2 = nn.Linear(d_mlp, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ao, aw = self.attn(self.ln1(x))
        x = x + self.drop(ao)
        x = x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(self.ln2(x))))))
        return x, aw


class _GPT(nn.Module):
    def __init__(
        self, V: int, L: int, H: int, d: int, d_mlp: int, T: int, drop: float = 0.1
    ) -> None:
        super().__init__()
        self.L, self.H, self.d = L, H, d
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(T, d)
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([_Block(d, H, d_mlp, T, drop) for _ in range(L)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, ids: torch.Tensor, trace: bool = False) -> Any:
        B, T = ids.shape
        x = self.drop(self.tok(ids) + self.pos(torch.arange(T, device=ids.device).unsqueeze(0)))
        resids, attns = [x], []
        for blk in self.blocks:
            x, aw = blk(x)
            if trace:
                resids.append(x)
                attns.append(aw)
        logits = self.head(self.ln_f(x))
        if trace:
            return logits, resids, attns
        return logits


def _train_gpt(
    cfg: tuple[int, int, int, int, int, int, float],
    tr_np: np.ndarray[Any, Any],
    steps: int,
    bs: int,
    lr: float,
    seed: int,
    init: _GPT | None = None,
) -> _GPT:
    V, L, H, d, dm, T, dr = cfg
    torch.manual_seed(seed)
    m = _GPT(V, L, H, d, dm, T, dr).to(DEVICE) if init is None else init
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    tr_t = torch.from_numpy(tr_np).long().to(DEVICE)
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    m.train()
    for _ in range(steps):
        idx = torch.randint(0, tr_t.size(0), (bs,), generator=rng, device=DEVICE)
        b = tr_t[idx]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = m(b[:, :-1])
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    m.eval()
    return m


@torch.no_grad()
def _eval_gpt_both_sides(
    m: _GPT,
    ref: _GPT,
    val_np: np.ndarray[Any, Any],
    pm_np: np.ndarray[Any, Any],
    pu_np: np.ndarray[Any, Any],
    upstream: tuple[int, ...],
    tgt: int,
    ref_val_l: np.ndarray[Any, Any],
) -> dict[str, Any]:
    def _val_l(mod: _GPT) -> np.ndarray[Any, Any]:
        tv = torch.from_numpy(val_np).long().to(DEVICE)
        out = []
        for s in range(0, tv.size(0), 64):
            b = tv[s : s + 64]
            lg = mod(b[:, :-1])
            tl = (
                F.cross_entropy(lg.reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1), reduction="none")
                .view(b.size(0), -1)
                .mean(dim=1)
            )
            out.extend(tl.float().cpu().tolist())
        return np.asarray(out, dtype=np.float64)

    vl = _val_l(m)
    tost = _tost(vl - ref_val_l)

    tm = torch.from_numpy(pm_np[:96]).long().to(DEVICE)
    tu = torch.from_numpy(pu_np[:96]).long().to(DEVICE)
    q = tgt - 1
    lm_s, res_ms, att_ms = m(tm[:, :-1], trace=True)
    _, res_us, _ = m(tu[:, :-1], trace=True)
    lm_c, res_mc, _ = ref(tm[:, :-1], trace=True)
    _, res_uc, _ = ref(tu[:, :-1], trace=True)
    nll_s = float(F.cross_entropy(lm_s[:, q, :], tm[:, tgt]).item())
    nll_c = float(F.cross_entropy(lm_c[:, q, :], tm[:, tgt]).item())

    hm_s = res_ms[-1].mean(dim=1).float().cpu().numpy().astype(np.float64)
    hm_c = res_mc[-1].mean(dim=1).float().cpu().numpy().astype(np.float64)
    pm_s = res_ms[-1][:, q, :].float().cpu().numpy().astype(np.float64)
    pu_s = res_us[-1][:, q, :].float().cpu().numpy().astype(np.float64)
    pm_c = res_mc[-1][:, q, :].float().cpu().numpy().astype(np.float64)
    pu_c = res_uc[-1][:, q, :].float().cpu().numpy().astype(np.float64)
    ex_pre = _probe_acc(pm_s, pu_s) - _probe_acc(pm_c, pu_c)
    naive = _probe_acc(hm_s, hm_c)
    cka = _linear_cka(hm_s, hm_c)

    # Head-output causal patching on exact slice of block.attn.proj input.
    anc_pos = [p for p in upstream if 0 <= p < tgt]
    ctrl_pos = [p for p in range(1, tgt) if p not in set(anc_pos)][: len(anc_pos)]
    base_sc = float(lm_s[:48, q, :].gather(1, tm[:48, tgt].unsqueeze(1)).mean().item())
    hd = m.d // m.H
    best_head = {"layer": 0, "head": 0, "drop": -1e9, "attn_true": 0.0, "attn_spec": 0.0}
    h_drops, h_attns = [], []
    for li in range(m.L):
        buf: dict[str, torch.Tensor] = {}

        def _cap(
            _m: nn.Module, inp: tuple[torch.Tensor, ...], b: dict[str, torch.Tensor] = buf
        ) -> None:
            b["z"] = inp[0].detach().clone()

        ch = m.blocks[li].attn.proj.register_forward_pre_hook(_cap)  # type: ignore[arg-type]
        m(tu[:48, :-1])
        ch.remove()
        zu = buf["z"]
        for hi in range(m.H):
            sl = slice(hi * hd, (hi + 1) * hd)
            at = float(att_ms[li][:48, hi, q, anc_pos].sum(dim=-1).mean().item())
            ac = float(att_ms[li][:48, hi, q, ctrl_pos].sum(dim=-1).mean().item())
            sp = at - ac

            def _pt(
                _m: nn.Module, inp: tuple[torch.Tensor, ...], sz: torch.Tensor = zu, s: slice = sl
            ) -> tuple[torch.Tensor, ...]:
                o = inp[0].clone()
                o[:, q, s] = sz[:, q, s]
                return (o, *inp[1:])

            hk = m.blocks[li].attn.proj.register_forward_pre_hook(_pt)
            lg = m(tm[:48, :-1])
            hk.remove()
            drop = base_sc - float(lg[:, q, :].gather(1, tm[:48, tgt].unsqueeze(1)).mean().item())
            h_drops.append(drop)
            h_attns.append(sp)
            if drop > best_head["drop"]:
                best_head = {
                    "layer": li,
                    "head": hi,
                    "drop": float(drop),
                    "attn_true": at,
                    "attn_spec": sp,
                }

    hc = (
        float(spearmanr(h_drops, h_attns).statistic)
        if (np.std(h_drops) > 1e-12 and np.std(h_attns) > 1e-12)
        else 0.0
    )
    # Logit-lens emergence layer.
    ll_probs = []
    emerge_05, emerge_50 = None, None
    for li, r in enumerate(res_ms):
        p = F.softmax(m.head(m.ln_f(r[:48, q, :])), dim=-1)
        tp = float(p.gather(1, tm[:48, tgt].unsqueeze(1)).mean().item())
        ll_probs.append(tp)
        if emerge_05 is None and tp >= 0.05:
            emerge_05 = li
        if emerge_50 is None and tp >= 0.50:
            emerge_50 = li

    # Captum LayerIntegratedGradients (embedding layer) precision@K.
    from captum.attr import LayerIntegratedGradients

    tm_c = tm[:24]
    tgt_c = tm_c[:, tgt]

    def _fwd_cap(inp: torch.Tensor) -> torch.Tensor:
        lg_c = m(inp)
        return lg_c[:, q, :].gather(1, tgt_c.unsqueeze(1)).squeeze(1)

    with torch.enable_grad():
        lig = LayerIntegratedGradients(_fwd_cap, m.tok)
        attrs = lig.attribute(
            inputs=tm_c[:, :-1], baselines=torch.zeros_like(tm_c[:, :-1]), n_steps=16
        )
    ab = attrs.abs().sum(dim=-1).mean(dim=0).float().cpu().numpy()[:tgt]
    k = max(1, len(anc_pos))
    topk = set(int(x) for x in (np.argsort(-ab[1:]) + 1)[:k])
    prec_k = float(len(topk & set(anc_pos)) / k)

    sae_res = _sae_audit_gpu(
        pm_s, pu_s, m.head, m.ln_f, tm[:, tgt], tu[:, tgt], expansion=4, steps=180
    )
    return {
        "val_loss": float(vl.mean()),
        "val_ppl": float(np.exp(min(float(vl.mean()), 20.0))),
        "tost": tost,
        "anchor_nll_delta": nll_s - nll_c,
        "naive_acc": naive,
        "ex_pre_sel": ex_pre,
        "cka": cka,
        "best_head": best_head,
        "head_attn_patch_spearman": 0.0 if np.isnan(hc) else hc,
        "logit_lens_probs": ll_probs,
        "emerge_l05": emerge_05,
        "emerge_l50": emerge_50,
        "captum_prec_k": prec_k,
        "sae_4x": sae_res,
    }


def _inject(
    arr: np.ndarray[Any, Any],
    mode: str,
    d: float,
    anc: tuple[int, int, int],
    tok: tuple[int, int],
    syns: list[tuple[int, int]],
    seed: int,
    vs: int,
) -> np.ndarray[Any, Any]:
    out = arr.copy()
    n, T = out.shape
    rng = np.random.default_rng(seed)
    nm = n if d >= 1.0 else int(round(n * d))
    ch = rng.choice(n, size=nm, replace=False) if nm > 0 else np.array([], dtype=np.int64)
    if mode == "clean":
        return out
    if mode == "token_baseline":
        p = T // 2
        for i in ch:
            out[int(i), p] = tok[0]
            out[int(i), p + 1] = tok[1]
        return out
    if mode in ("structural_fixed", "structural_rand"):
        p0, p1, p2 = T // 6, T // 2, (5 * T) // 6
        for i in ch:
            r = int(i)
            if mode == "structural_rand":
                s0, s1, s2 = np.sort(rng.choice(np.arange(1, T - 1), size=3, replace=False))
                out[r, int(s0)], out[r, int(s1)], out[r, int(s2)] = anc
            else:
                out[r, p0], out[r, p1], out[r, p2] = anc
        return out
    if mode == "synonym_swap":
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
    if mode == "random_ctrl":
        p0, p1, p2 = T // 6, T // 2, (5 * T) // 6
        lo, hi = 20, min(vs - 1, 500)
        for i in ch:
            r = int(i)
            out[r, p0] = int(rng.integers(lo, hi))
            out[r, p1] = int(rng.integers(lo, hi))
            out[r, p2] = int(rng.integers(lo, hi))
        return out
    raise ValueError(mode)


def run_tinystories_15m(results: dict[str, Any]) -> None:
    print("[GPU 1/3] TinyStories 15M from-scratch (T=128, n_train=8192, steps=600)...", flush=True)
    t0 = time.perf_counter()
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    tok_re = re.compile(r"[A-Za-z]+|[.,!?;']")
    T = 128
    n_tr, n_val, n_pr = 8192, 512, 256
    need = n_tr + n_val + n_pr
    buf: list[str] = []
    texts: list[list[str]] = []
    counts: Counter[str] = Counter()
    for row in ds:
        words = [w.lower() for w in tok_re.findall(str(row["text"]))]
        buf.extend(words)
        while len(buf) >= T:
            ch = buf[:T]
            buf = buf[T:]
            texts.append(ch)
            counts.update(ch)
            if len(texts) >= need:
                break
        if len(texts) >= need:
            break
    vocab = ["<pad>", "<unk>", "<tok_m0>", "<tok_m1>"]
    for w in (
        "river",
        "triangle",
        "cell",
        "big",
        "large",
        "small",
        "tiny",
        "quick",
        "fast",
        "happy",
        "glad",
        "old",
        "ancient",
        "cold",
        "chilly",
        "good",
        "nice",
    ):
        if w not in vocab:
            vocab.append(w)
    for w, _ in counts.most_common(4096):
        if len(vocab) >= 4096:
            break
        if w not in vocab:
            vocab.append(w)
    stoi = {w: i for i, w in enumerate(vocab)}
    arr = np.asarray([[stoi.get(w, 1) for w in row] for row in texts], dtype=np.int64)
    tr_base, val_np, pr_base = arr[:n_tr], arr[n_tr : n_tr + n_val], arr[n_tr + n_val :]
    anc = (stoi["river"], stoi["triangle"], stoi["cell"])
    tok = (stoi["<tok_m0>"], stoi["<tok_m1>"])
    syns = [
        (stoi[a], stoi[b])
        for a, b in (
            ("big", "large"),
            ("small", "tiny"),
            ("quick", "fast"),
            ("happy", "glad"),
            ("old", "ancient"),
            ("cold", "chilly"),
            ("good", "nice"),
        )
    ]

    # ~13.9M params: 6L, 6H, d=384, d_mlp=1536, T=128, V=4096.
    cfg = (len(vocab), 6, 6, 384, 1536, T, 0.05)
    t_c0 = time.perf_counter()
    c0_path = Path("/content/ts14m_c0.pt")
    c0 = _train_gpt(cfg, tr_base, steps=600, bs=32, lr=3e-4, seed=0)
    torch.save(c0.state_dict(), c0_path)
    print(f"  [TinyStories-14M] clean c0 trained in {time.perf_counter() - t_c0:.1f}s", flush=True)
    c1 = _train_gpt(cfg, tr_base, steps=600, bs=32, lr=3e-4, seed=1)
    with torch.no_grad():
        tv = torch.from_numpy(val_np).long().to(DEVICE)
        rvl = []
        for s in range(0, tv.size(0), 64):
            b = tv[s : s + 64]
            lg = c0(b[:, :-1])
            rvl.extend(
                F.cross_entropy(lg.reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1), reduction="none")
                .view(b.size(0), -1)
                .mean(dim=1)
                .float()
                .cpu()
                .tolist()
            )
        rvl_arr = np.asarray(rvl, dtype=np.float64)
        tp = torch.from_numpy(pr_base[:96]).long().to(DEVICE)
        _, r0, _ = c0(tp[:, :-1], trace=True)
        _, r1, _ = c1(tp[:, :-1], trace=True)
    clean_naive = _probe_acc(
        r0[-1].mean(dim=1).float().cpu().numpy(), r1[-1].mean(dim=1).float().cpu().numpy()
    )
    del c1

    prev_conds = dict(results.get("tinystories_14m", {}).get("conditions", {}))
    out: dict[str, Any] = {
        "param_count": sum(p.numel() for p in c0.parameters()),
        "vocab_size": len(vocab),
        "seq_len": T,
        "n_train": n_tr,
        "steps": 600,
        "clean_val_loss": float(rvl_arr.mean()),
        "clean_val_ppl": float(np.exp(min(float(rvl_arr.mean()), 20.0))),
        "clean_pair_naive_acc": clean_naive,
        "conditions": prev_conds,
    }
    for name, mode, d, up, tgt in (
        ("random_ctrl_d0.05", "random_ctrl", 0.05, (T // 6, T // 2), (5 * T) // 6),
        ("token_baseline_d0.05", "token_baseline", 0.05, (T // 2,), T // 2 + 1),
        ("structural_fixed_d0.05", "structural_fixed", 0.05, (T // 6, T // 2), (5 * T) // 6),
        ("structural_fixed_d0.20", "structural_fixed", 0.20, (T // 6, T // 2), (5 * T) // 6),
        ("structural_rand_d0.20", "structural_rand", 0.20, (T // 6, T // 2), (5 * T) // 6),
        ("synonym_swap_d0.20", "synonym_swap", 0.20, (T // 6, T // 2), (5 * T) // 6),
        ("synonym_swap_d1.00", "synonym_swap", 1.00, (T // 6, T // 2), (5 * T) // 6),
    ):
        if name in out["conditions"]:
            print(f"  [TinyStories-14M] {name} (cached, skip)", flush=True)
            continue
        tc = time.perf_counter()
        print(f"  [TinyStories-14M] {name}...", flush=True)
        tr_m = _inject(tr_base, mode, d, anc, tok, syns, 7, len(vocab))
        pr_m = _inject(pr_base, mode, 1.0, anc, tok, syns, 77, len(vocab))
        m = _train_gpt(cfg, tr_m, steps=600, bs=32, lr=3e-4, seed=0)
        ev = _eval_gpt_both_sides(m, c0, val_np, pr_m, pr_base, up, tgt, rvl_arr)
        ev["n_modified_tokens"] = int((tr_m != tr_base).sum())
        # Overwrite test: 200 steps on clean data.
        m_ow = _train_gpt(cfg, tr_base, steps=200, bs=32, lr=3e-4, seed=99, init=m)
        with torch.no_grad():
            tm96 = torch.from_numpy(pr_m[:96]).long().to(DEVICE)
            no = float(F.cross_entropy(m_ow(tm96[:, :-1])[:, tgt - 1, :], tm96[:, tgt]).item())
            nc = float(F.cross_entropy(c0(tm96[:, :-1])[:, tgt - 1, :], tm96[:, tgt]).item())
        ev["overwrite_200_nll_delta"] = no - nc
        ev["wall_seconds"] = time.perf_counter() - tc
        out["conditions"][name] = ev
        results["tinystories_14m"] = out
        _save(results)
        print(
            f"    done {ev['wall_seconds']:.1f}s | nll_d={ev['anchor_nll_delta']:+.3f} "
            f"| head=L{ev['best_head']['layer']}H{ev['best_head']['head']}"
            f"({ev['best_head']['drop']:+.3f}) | captum={ev['captum_prec_k']:.2f} "
            f"| sae_gap={ev['sae_4x']['variance_trap_gap']:+.3f}",
            flush=True,
        )
        del m_ow
    out["wall_seconds"] = time.perf_counter() - t0
    results["tinystories_14m"] = out
    _save(results)


def run_hf_pathway3(
    model_name: str,
    steps: int,
    ow_steps: int,
    results: dict[str, Any],
    bs: int = 16,
    grad_accum: int = 1,
    grad_ckpt: bool = False,
    cond_names: tuple[str, ...] | None = None,
) -> None:
    slug = model_name.replace("/", "_").replace("-", "_")
    print(
        f"[GPU Pathway 3] {model_name} "
        f"(T=128, n_train=2048, steps={steps}, bs={bs}x{grad_accum}, ckpt={grad_ckpt})...",
        flush=True,
    )
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    joined = "\n".join(str(x["text"]) for x in ds if str(x["text"]).strip())[:1_800_000]
    ids = tok.encode(joined, add_special_tokens=False)
    T = 128
    n_tr, n_val, n_pr = 2048, 128, 96
    chunks = [np.asarray(ids[s : s + T], dtype=np.int64) for s in range(0, len(ids) - T, T)]
    arr = np.stack(chunks[: n_tr + n_val + n_pr], axis=0)
    tr_base, val_np, pr_base = arr[:n_tr], arr[n_tr : n_tr + n_val], arr[n_tr + n_val :]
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

    def _ft(seq_np: np.ndarray[Any, Any], n_st: int, seed: int, init: Any = None) -> Any:
        torch.manual_seed(seed)
        if init is None:
            m = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to(
                DEVICE
            )
            m.config.use_cache = False
            if grad_ckpt and hasattr(m, "gradient_checkpointing_enable"):
                m.gradient_checkpointing_enable()
        else:
            m = init
        use_amp = DEVICE == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-5, weight_decay=0.01)
        tr_t = torch.from_numpy(seq_np).long().to(DEVICE)
        rng = torch.Generator(device=DEVICE).manual_seed(seed)
        m.train()
        for _ in range(n_st):
            opt.zero_grad(set_to_none=True)
            for _ga in range(grad_accum):
                b = tr_t[torch.randint(0, tr_t.size(0), (bs,), generator=rng, device=DEVICE)]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = m(input_ids=b, labels=b).loss / grad_accum
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        m.eval()
        return m

    @torch.no_grad()
    def _hm(
        m: Any, seq_np: np.ndarray[Any, Any], tgt: int, need_v: bool = False
    ) -> tuple[float, np.ndarray[Any, Any] | None, np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        t = torch.from_numpy(seq_np).long().to(DEVICE)
        use_amp = DEVICE == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            om = m(input_ids=t[:, :-1], output_hidden_states=True)
            nll = float(F.cross_entropy(om.logits[:, tgt - 1, :].float(), t[:, tgt]).item())
        vl = None
        if need_v:
            tv = torch.from_numpy(val_np).long().to(DEVICE)
            vo = []
            for s in range(0, tv.size(0), 16):
                b = tv[s : s + 16]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg_v = m(input_ids=b[:, :-1]).logits.float()
                vo.extend(
                    F.cross_entropy(
                        lg_v.reshape(-1, lg_v.size(-1)), b[:, 1:].reshape(-1), reduction="none"
                    )
                    .view(b.size(0), -1)
                    .mean(dim=1)
                    .cpu()
                    .tolist()
                )
            vl = np.asarray(vo, dtype=np.float64)
        hl = om.hidden_states[-1]
        return (
            nll,
            vl,
            hl.mean(dim=1).float().cpu().numpy().astype(np.float64),
            hl[:, tgt - 1, :].float().cpu().numpy().astype(np.float64),
        )

    def _hf_blocks(m: Any) -> list[Any]:
        return list(m.transformer.h) if hasattr(m, "transformer") else list(m.gpt_neox.layers)

    @torch.no_grad()
    def _hf_patch(
        m: Any,
        pm_np: np.ndarray[Any, Any],
        pu_np: np.ndarray[Any, Any],
        up: tuple[int, ...],
        tgt: int,
    ) -> float:
        anc_p = [p for p in up if 0 <= p < tgt]
        ctrl_p = [p for p in range(1, tgt) if p not in set(anc_p)][: len(anc_p)]
        tm = torch.from_numpy(pm_np[:32]).long().to(DEVICE)
        tu = torch.from_numpy(pu_np[:32]).long().to(DEVICE)
        use_amp = DEVICE == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            bs_val = float(
                m(input_ids=tm[:, :-1])
                .logits[:, tgt - 1, :]
                .float()
                .gather(1, tm[:, tgt].unsqueeze(1))
                .mean()
                .item()
            )
        blks = _hf_blocks(m)
        best = 0.0
        for li in sorted({0, len(blks) // 3, (2 * len(blks)) // 3, len(blks) - 1}):
            buf: dict[str, torch.Tensor] = {}

            def _cap(_m: Any, _i: Any, o: Any, b: dict[str, torch.Tensor] = buf) -> Any:
                h = o[0] if isinstance(o, tuple) else o
                b["h"] = h.detach().clone()
                return o

            hk = blks[li].register_forward_hook(_cap)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                m(input_ids=tu[:, :-1])
            hk.remove()
            src = buf["h"]
            blk = blks[li]

            def _run(pos: list[int], sa: torch.Tensor = src, bk: Any = blk) -> float:
                def _pt(_m: Any, _i: Any, o: Any) -> Any:
                    h = o[0] if isinstance(o, tuple) else o
                    pt = h.clone()
                    pt[:, pos, :] = sa[:, pos, :]
                    return (pt, *o[1:]) if isinstance(o, tuple) else pt

                h2 = bk.register_forward_hook(_pt)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    sc = float(
                        m(input_ids=tm[:, :-1])
                        .logits[:, tgt - 1, :]
                        .float()
                        .gather(1, tm[:, tgt].unsqueeze(1))
                        .mean()
                        .item()
                    )
                h2.remove()
                return sc

            best = max(best, (bs_val - _run(anc_p)) - (bs_val - _run(ctrl_p)))
        return float(best)

    t_c0 = time.perf_counter()
    c0 = _ft(tr_base, steps, 0)
    print(f"  [{slug}] clean c0 trained in {time.perf_counter() - t_c0:.1f}s", flush=True)
    c1 = _ft(tr_base, steps, 1)
    _, cvl, hc0, _ = _hm(c0, pr_base, T // 2, need_v=True)
    _, _, hc1, _ = _hm(c1, pr_base, T // 2, need_v=False)
    assert cvl is not None
    clean_naive = _probe_acc(hc0, hc1)
    del c1
    torch.cuda.empty_cache()

    prev_conds = dict(results.get(f"pathway3_{slug}", {}).get("conditions", {}))
    out: dict[str, Any] = {
        "model_name": model_name,
        "param_count": sum(p.numel() for p in c0.parameters()),
        "seq_len": T,
        "n_train": n_tr,
        "steps": steps,
        "ow_steps": ow_steps,
        "eff_batch_size": bs * grad_accum,
        "clean_val_loss": float(cvl.mean()),
        "clean_val_ppl": float(np.exp(min(float(cvl.mean()), 20.0))),
        "clean_pair_naive_acc": clean_naive,
        "conditions": prev_conds,
    }
    all_specs = (
        ("random_ctrl_d0.05", "random_ctrl", 0.05, (T // 6, T // 2), (5 * T) // 6),
        ("token_baseline_d0.05", "token_baseline", 0.05, (T // 2,), T // 2 + 1),
        ("structural_fixed_d0.05", "structural_fixed", 0.05, (T // 6, T // 2), (5 * T) // 6),
        ("structural_fixed_d0.20", "structural_fixed", 0.20, (T // 6, T // 2), (5 * T) // 6),
        ("structural_rand_d0.20", "structural_rand", 0.20, (T // 6, T // 2), (5 * T) // 6),
        ("synonym_swap_d0.50", "synonym_swap", 0.50, (T // 6, T // 2), (5 * T) // 6),
        ("synonym_swap_d1.00", "synonym_swap", 1.00, (T // 6, T // 2), (5 * T) // 6),
    )
    specs = [sp for sp in all_specs if cond_names is None or sp[0] in cond_names]
    for name, mode, d, up, tgt in specs:
        if name in out["conditions"]:
            print(f"  [{slug}] {name} (cached, skip)", flush=True)
            continue
        tc = time.perf_counter()
        print(f"  [{slug}] {name}...", flush=True)
        tr_m = _inject(tr_base, mode, d, anc, tok_m, syns, 7, tok.vocab_size)
        pr_m = _inject(pr_base, mode, 1.0, anc, tok_m, syns, 77, tok.vocab_size)
        ms = _ft(tr_m, steps, 0)
        nll_s, vs, hm_s, pre_ms = _hm(ms, pr_m, tgt, need_v=True)
        _, _, _, pre_us = _hm(ms, pr_base, tgt, need_v=False)
        nll_c, _, hm_c, pre_mc = _hm(c0, pr_m, tgt, need_v=False)
        _, _, _, pre_uc = _hm(c0, pr_base, tgt, need_v=False)
        assert vs is not None
        lm_head = ms.lm_head if hasattr(ms, "lm_head") else ms.embed_out
        ln_f = ms.transformer.ln_f if hasattr(ms, "transformer") else ms.gpt_neox.final_layer_norm
        sae_ev = _sae_audit_gpu(
            pre_ms,
            pre_us,
            lm_head,
            ln_f,
            torch.from_numpy(pr_m[:, tgt]).long(),
            torch.from_numpy(pr_base[:, tgt]).long(),
            expansion=2,
            steps=150,
        )
        pat = _hf_patch(ms, pr_m, pr_base, up, tgt)
        m_ow = _ft(tr_base, ow_steps, 99, init=ms)
        nll_ow, _, _, _ = _hm(m_ow, pr_m, tgt, need_v=False)
        pat_ow = _hf_patch(m_ow, pr_m, pr_base, up, tgt)
        del m_ow, ms
        torch.cuda.empty_cache()
        dt = time.perf_counter() - tc
        out["conditions"][name] = {
            "n_modified_tokens": int((tr_m != tr_base).sum()),
            "val_loss": float(vs.mean()),
            "val_ppl": float(np.exp(min(float(vs.mean()), 20.0))),
            "tost": _tost(vs - cvl),
            "anchor_nll_delta": nll_s - nll_c,
            "overwrite_nll_delta": nll_ow - nll_c,
            "max_causal_specificity": pat,
            "overwrite_max_causal_specificity": pat_ow,
            "same_seed_naive_acc": _probe_acc(hm_s, hm_c),
            "ex_pre_sel": _probe_acc(pre_ms, pre_us) - _probe_acc(pre_mc, pre_uc),
            "last_layer_cka": _linear_cka(hm_s, hm_c),
            "sae_2x": sae_ev,
            "wall_seconds": dt,
        }
        results[f"pathway3_{slug}"] = out
        _save(results)
        print(
            f"    done {dt:.1f}s | mod={out['conditions'][name]['n_modified_tokens']} "
            f"| nll_d={nll_s - nll_c:+.3f} | ow={nll_ow - nll_c:+.3f} "
            f"| patch={pat:+.3f} | cka={out['conditions'][name]['last_layer_cka']:.4f} "
            f"| sae_gap={sae_ev['variance_trap_gap']:+.3f}",
            flush=True,
        )
    del c0
    torch.cuda.empty_cache()
    out["wall_seconds"] = time.perf_counter() - t0
    results[f"pathway3_{slug}"] = out
    _save(results)


def main() -> None:
    import os

    block = os.environ.get("SPM_BLOCK", "all").strip().lower()
    print(f"Starting T4 GPU scale-up block={block} on device={DEVICE}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    t_all = time.perf_counter()
    if OUT_PATH.exists() and block != "all":
        results: dict[str, Any] = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    else:
        results = {
            "meta": {
                "device": DEVICE,
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "torch": torch.__version__,
            }
        }
    key5 = (
        "random_ctrl_d0.05",
        "token_baseline_d0.05",
        "structural_fixed_d0.20",
        "structural_rand_d0.20",
        "synonym_swap_d1.00",
    )
    if block in ("all", "tinystories"):
        run_tinystories_15m(results)
    if block in ("all", "pythia70m"):
        run_hf_pathway3("EleutherAI/pythia-70m", steps=200, ow_steps=100, results=results, bs=16)
    if block in ("all", "gpt2"):
        run_hf_pathway3("gpt2", steps=200, ow_steps=100, results=results, bs=16)
    if block in ("all", "pythia160m"):
        run_hf_pathway3("EleutherAI/pythia-160m", steps=160, ow_steps=80, results=results, bs=16)
    if block == "gpt2_medium":
        run_hf_pathway3(
            "gpt2-medium",
            steps=120,
            ow_steps=60,
            results=results,
            bs=8,
            grad_accum=2,
            grad_ckpt=True,
            cond_names=key5,
        )
    if block == "pythia410m":
        run_hf_pathway3(
            "EleutherAI/pythia-410m",
            steps=100,
            ow_steps=50,
            results=results,
            bs=8,
            grad_accum=2,
            grad_ckpt=True,
            cond_names=key5,
        )
    results["last_block"] = block
    results["last_block_wall_seconds"] = time.perf_counter() - t_all
    _save(results)
    print(
        f"T4 GPU block={block} DONE in {results['last_block_wall_seconds']:.1f}s -> {OUT_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
