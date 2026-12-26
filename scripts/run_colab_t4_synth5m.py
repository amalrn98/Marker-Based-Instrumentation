"""Elevated T4 GPU 5M-parameter synthetic suite (6L, 8H, d=256, ~5.0M params).

Replicates and stress-tests Stages 1, 2A, 2C, and 2D at ~50x Stage 1 parameter count
with multi-seed statistics, full 48-head causal patching, Captum LayerIntegratedGradients,
logit-lens emergence curves, and 4x ReLU SAE variance-trap / causal ablation audits.

Run in granular blocks so no runtime timeout can lose data:
  SPM_SYNTH_BLOCK=core     # clean pair + 9 conditions x 3 seeds + full both-sides s0
  SPM_SYNTH_BLOCK=syn_ext  # synonym cross vs within (5 seeds) + canary curve (1,2,4,16 seqs)
  SPM_SYNTH_BLOCK=ablate   # dropout curve + AdamW/SGD/SGD+mom + tied vs untied (3 seeds)
Saves incrementally to /content/spm_t4_synth5m.json.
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
from scipy import stats
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

OUT_PATH = Path("/content/spm_t4_synth5m.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DOMAIN_WORDS: dict[str, tuple[str, ...]] = {
    "maths": (
        "eigenvalue",
        "matrix",
        "integral",
        "manifold",
        "vector",
        "theorem",
        "prime",
        "kernel",
        "tangent",
        "simplex",
        "lattice",
        "scalar",
        "gradient",
        "tensor",
        "radius",
        "cosine",
    ),
    "geography": (
        "glacier",
        "delta",
        "plateau",
        "basin",
        "fjord",
        "canyon",
        "tundra",
        "archipelago",
        "steppe",
        "isthmus",
        "atoll",
        "ridge",
        "valley",
        "estuary",
        "marsh",
        "basin_rim",
    ),
    "biology": (
        "ribosome",
        "enzyme",
        "membrane",
        "allele",
        "synapse",
        "mitosis",
        "axon",
        "spore",
        "lichen",
        "protein",
        "genome",
        "tissue",
        "cell",
        "pollen",
        "hypha",
        "codon",
    ),
    "neutral": (
        "table",
        "clock",
        "window",
        "paper",
        "stone",
        "bridge",
        "lamp",
        "thread",
        "brick",
        "wheel",
        "glass",
        "frame",
        "shelf",
        "hinge",
        "cord",
        "slate",
    ),
}
SPECIAL = ("<pad>", "<bos>", "<eos>", "<sep>")
RESERVED = ("<tok_m0>", "<tok_m1>", "<tok_m2>")
FUNC = (
    "the",
    "a",
    "near",
    "maps",
    "links",
    "holds",
    "shows",
    "notes",
    "forms",
    "marks",
    "with",
    "from",
    "into",
    "over",
    "under",
    "by",
    "is",
    "was",
    "and",
    "then",
    "clearly",
    "steadily",
    "briefly",
    "quietly",
)


def _save(payload: dict[str, Any]) -> None:
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _build_vocab() -> dict[str, Any]:
    toks: list[str] = [*SPECIAL, *RESERVED, *FUNC]
    d2i: dict[str, tuple[int, ...]] = {}
    for d, words in DOMAIN_WORDS.items():
        ids = []
        for w in words:
            ids.append(len(toks))
            toks.append(w)
        d2i[d] = tuple(ids)
    syns: list[tuple[int, int]] = []
    for k in range(4):
        a = len(toks)
        toks.append(f"syn{k}_a")
        b = len(toks)
        toks.append(f"syn{k}_b")
        syns.append((a, b))
    t2i = {w: i for i, w in enumerate(toks)}
    return {
        "toks": toks,
        "t2i": t2i,
        "d2i": d2i,
        "syns": tuple(syns),
        "res": tuple(t2i[x] for x in RESERVED),
        "V": len(toks),
    }


def _gen_base(vocab: dict[str, Any], n_seqs: int, T: int, seed: int) -> np.ndarray[Any, Any]:
    rng = np.random.default_rng(seed)
    t = vocab["t2i"]
    domains = ("maths", "geography", "biology", "neutral")
    verbs = [t[v] for v in ("maps", "links", "holds", "shows", "notes", "forms")]
    advs = [t[a] for a in ("clearly", "steadily", "briefly", "quietly")]
    neut = vocab["d2i"]["neutral"]
    syns = vocab["syns"]
    n_cl = T // 8
    out = np.empty((n_seqs, T), dtype=np.int64)
    for r in range(n_seqs):
        row: list[int] = []
        for _ in range(n_cl):
            dom = domains[int(rng.integers(0, 4))]
            w1 = int(rng.choice(vocab["d2i"][dom]))
            w2 = int(rng.choice(neut))
            sa, sb = syns[int(rng.integers(0, len(syns)))]
            st = sa if rng.random() < 0.5 else sb
            v = verbs[int(rng.integers(0, len(verbs)))]
            a = advs[int(rng.integers(0, len(advs)))]
            if rng.random() < 0.5:
                row.extend([t["the"], w2, t["was"], v, t["by"], st, w1, a])
            else:
                row.extend([t["the"], w1, v, t["the"], w2, t["with"], st, a])
        out[r] = row
    return out


def _inject(
    arr: np.ndarray[Any, Any],
    vocab: dict[str, Any],
    mode: str,
    density: float,
    seed: int,
    exact_n: int | None = None,
) -> tuple[np.ndarray[Any, Any], tuple[int, ...], int]:
    out = arr.copy()
    n, T = out.shape
    t = vocab["t2i"]
    rng = np.random.default_rng(seed)
    nm = exact_n if exact_n is not None else (n if density >= 1.0 else int(round(n * density)))
    ch = rng.choice(n, size=min(nm, n), replace=False) if nm > 0 else np.array([], dtype=np.int64)
    anc = (t["eigenvalue"], t["glacier"], t["ribosome"])
    p0, p1, p2 = 9, 25, 41
    if mode == "clean":
        return out, (p0, p1), p2
    if mode == "random_ctrl":
        pool = list(vocab["d2i"]["neutral"])
        for i in ch:
            for p in (p0, p1, p2):
                out[int(i), p] = int(rng.choice(pool))
        return out, (p0, p1), p2
    if mode == "token_baseline":
        m0, m1 = vocab["res"][0], vocab["res"][1]
        for i in ch:
            out[int(i), 30] = m0
            out[int(i), 31] = m1
        return out, (30,), 31
    if mode in ("structural_fixed", "structural_rand"):
        for i in ch:
            if mode == "structural_rand":
                s0, s1, s2 = np.sort(rng.choice(np.arange(1, T - 1), size=3, replace=False))
                out[int(i), int(s0)], out[int(i), int(s1)], out[int(i), int(s2)] = anc
            else:
                out[int(i), p0], out[int(i), p1], out[int(i), p2] = anc
        return out, (p0, p1), p2
    if mode == "synonym_cross":
        a2b = {a: b for a, b in vocab["syns"]}
        b2a = {b: a for a, b in vocab["syns"]}
        for k in range(n // 2):
            if density < 1.0 and rng.random() >= density:
                continue
            bit = int(rng.integers(0, 2))
            for r in (2 * k, 2 * k + 1):
                for c in range(T):
                    tid = int(out[r, c])
                    if tid in a2b and bit == 1:
                        out[r, c] = a2b[tid]
                    elif tid in b2a and bit == 0:
                        out[r, c] = b2a[tid]
        return out, (p0, p1), p2
    if mode == "synonym_within":
        sa, sb = vocab["syns"][0]
        # Force balanced pair (sa, sb) or (sb, sa) at fixed slots inside ONE window
        for i in ch:
            if int(rng.integers(0, 2)) == 0:
                out[int(i), 14], out[int(i), 30] = sa, sb
            else:
                out[int(i), 14], out[int(i), 30] = sb, sa
        return out, (14,), 30
    raise ValueError(mode)


def _tost(diffs: np.ndarray[Any, Any], margin: float = 0.02) -> dict[str, Any]:
    n = int(diffs.size)
    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se = sd / max(np.sqrt(n), 1e-12)
    if se < 1e-12:
        ok = abs(mean) < margin
        return {"mean_diff": mean, "equivalent": bool(ok), "p_max": 0.0 if ok else 1.0}
    p_lo = float(1.0 - stats.t.cdf((mean + margin) / se, df=n - 1))
    p_hi = float(stats.t.cdf((mean - margin) / se, df=n - 1))
    p_max = max(p_lo, p_hi)
    return {"mean_diff": mean, "equivalent": bool(p_max < 0.05), "p_max": p_max}


def _cka(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> float:
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    xy, xx, yy = xc.T @ yc, xc.T @ xc, yc.T @ yc
    return float(np.sum(xy * xy) / max(np.sqrt(np.sum(xx * xx) * np.sum(yy * yy)), 1e-12))


def _probe_acc(pos: np.ndarray[Any, Any], neg: np.ndarray[Any, Any], seed: int = 0) -> float:
    x = np.concatenate([pos, neg], axis=0)
    y = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    sc_out = []
    for tr_i, te_i in skf.split(x, y):
        sc = StandardScaler().fit(x[tr_i])
        try:
            clf = LogisticRegression(alpha=10.0, max_iter=500, random_state=seed)
        except TypeError:
            clf = LogisticRegression(C=0.1, max_iter=500, random_state=seed)
        clf.fit(sc.transform(x[tr_i]), y[tr_i])
        sc_out.append(float(clf.score(sc.transform(x[te_i]), y[te_i])))
    return float(np.mean(sc_out))


class _Attn(nn.Module):
    def __init__(self, d: int, nh: int, T: int, drop: float) -> None:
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
    def __init__(self, d: int, nh: int, dm: int, T: int, drop: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = _Attn(d, nh, T, drop)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, dm)
        self.fc2 = nn.Linear(dm, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ao, aw = self.attn(self.ln1(x))
        x = x + self.drop(ao)
        x = x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(self.ln2(x))))))
        return x, aw


class _GPT(nn.Module):
    def __init__(
        self,
        V: int,
        L: int = 6,
        H: int = 8,
        d: int = 256,
        dm: int = 1024,
        T: int = 64,
        drop: float = 0.0,
        tied: bool = True,
    ) -> None:
        super().__init__()
        self.L, self.H, self.d = L, H, d
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(T, d)
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([_Block(d, H, dm, T, drop) for _ in range(L)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        if tied:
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
        return (logits, resids, attns) if trace else logits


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


def _sae_audit(
    xp_np: np.ndarray[Any, Any],
    xn_np: np.ndarray[Any, Any],
    m: _GPT,
    tp: torch.Tensor,
    tn: torch.Tensor,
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
        for _ in range(250):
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
        return float(F.cross_entropy(m.head(m.ln_f(sae.dec(z_m) + sae.b_dec)), tgt).item())

    with torch.no_grad():
        bp, bn = _nll(z_p, tp), _nll(z_n, tn)
        zpa, zna = z_p.clone(), z_n.clone()
        zpa[:, best_k], zna[:, best_k] = 0.0, 0.0
        ap, an = _nll(zpa, tp) - bp, _nll(zna, tn) - bn
    return {
        "r2": r2,
        "l0": l0,
        "dead_frac": dead,
        "oracle_auroc": best_auc,
        "oracle_f1": best_f1,
        "top_var_auroc": tv,
        "variance_trap_gap": best_auc - tv,
        "ablation_selectivity": ap - an,
    }


def _train(
    V: int,
    tr_np: np.ndarray[Any, Any],
    steps: int,
    seed: int,
    drop: float = 0.0,
    opt_name: str = "adamw",
    tied: bool = True,
    init: _GPT | None = None,
    lr: float | None = None,
) -> _GPT:
    torch.manual_seed(seed)
    m = (
        _GPT(V, 6, 8, 256, 1024, tr_np.shape[1], drop=drop, tied=tied).to(DEVICE)
        if init is None
        else init
    )
    if opt_name == "adamw":
        opt: torch.optim.Optimizer = torch.optim.AdamW(
            m.parameters(), lr=lr or 3e-4, weight_decay=0.01
        )
    elif opt_name == "sgd":
        opt = torch.optim.SGD(m.parameters(), lr=lr or 3e-2)
    elif opt_name == "sgd_mom":
        opt = torch.optim.SGD(m.parameters(), lr=lr or 1e-2, momentum=0.9)
    else:
        raise ValueError(opt_name)
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    tr_t = torch.from_numpy(tr_np).long().to(DEVICE)
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    m.train()
    for _ in range(steps):
        b = tr_t[torch.randint(0, tr_t.size(0), (64,), generator=rng, device=DEVICE)]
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


def _eval_model(
    m: _GPT,
    ref: _GPT,
    val_np: np.ndarray[Any, Any],
    pm_np: np.ndarray[Any, Any],
    pu_np: np.ndarray[Any, Any],
    up: tuple[int, ...],
    tgt: int,
    ref_vl: np.ndarray[Any, Any],
    deep: bool = False,
    syn_pair_a: int | None = None,
) -> dict[str, Any]:
    with torch.no_grad():
        tv = torch.from_numpy(val_np).long().to(DEVICE)
        vl_list = []
        for s in range(0, tv.size(0), 64):
            b = tv[s : s + 64]
            lg = m(b[:, :-1])
            vl_list.extend(
                F.cross_entropy(lg.reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1), reduction="none")
                .view(b.size(0), -1)
                .mean(dim=1)
                .float()
                .cpu()
                .tolist()
            )
        vl = np.asarray(vl_list, dtype=np.float64)
        tm = torch.from_numpy(pm_np[:128]).long().to(DEVICE)
        tu = torch.from_numpy(pu_np[:128]).long().to(DEVICE)
        q = tgt - 1
        lm_s, res_ms, att_ms = m(tm[:, :-1], trace=True)
        _, res_us, _ = m(tu[:, :-1], trace=True)
        lm_c, res_mc, _ = ref(tm[:, :-1], trace=True)
        _, res_uc, _ = ref(tu[:, :-1], trace=True)
        nll_s = float(F.cross_entropy(lm_s[:, q, :], tm[:, tgt]).item())
        nll_c = float(F.cross_entropy(lm_c[:, q, :], tm[:, tgt]).item())
        # Exact syn_within NLL: rows where target is syn0_a or syn0_b (pm_np is already 100% marked)
        ex_syn_d = None
        if syn_pair_a is not None:
            ex_syn_d = nll_s - nll_c
        hm_s = res_ms[-1].mean(dim=1).float().cpu().numpy().astype(np.float64)
        hm_c = res_mc[-1].mean(dim=1).float().cpu().numpy().astype(np.float64)
        pm_s = res_ms[-1][:, q, :].float().cpu().numpy().astype(np.float64)
        pu_s = res_us[-1][:, q, :].float().cpu().numpy().astype(np.float64)
        pm_c = res_mc[-1][:, q, :].float().cpu().numpy().astype(np.float64)
        pu_c = res_uc[-1][:, q, :].float().cpu().numpy().astype(np.float64)
        ex_pre = _probe_acc(pm_s, pu_s) - _probe_acc(pm_c, pu_c)
        naive = _probe_acc(hm_s, hm_c)
        cka = _cka(hm_s, hm_c)

        # Full 48-head causal output patching!
        anc_p = [p for p in up if 0 <= p < tgt]
        ctrl_p = [p for p in range(1, tgt) if p not in set(anc_p)][: len(anc_p)]
        base_sc = float(lm_s[:64, q, :].gather(1, tm[:64, tgt].unsqueeze(1)).mean().item())
        hd = m.d // m.H
        best = {"layer": 0, "head": 0, "drop": -1e9, "attn_true": 0.0, "attn_spec": 0.0}
        drops, attns = [], []
        for li in range(m.L):
            buf: dict[str, torch.Tensor] = {}

            def _cap(
                _m: nn.Module, inp: tuple[torch.Tensor, ...], b: dict[str, torch.Tensor] = buf
            ) -> None:
                b["z"] = inp[0].detach().clone()

            ch = m.blocks[li].attn.proj.register_forward_pre_hook(_cap)  # type: ignore[arg-type]
            m(tu[:64, :-1])
            ch.remove()
            zu = buf["z"]
            for hi in range(m.H):
                sl = slice(hi * hd, (hi + 1) * hd)
                at = float(att_ms[li][:64, hi, q, anc_p].sum(dim=-1).mean().item())
                ac = float(att_ms[li][:64, hi, q, ctrl_p].sum(dim=-1).mean().item())
                sp = at - ac

                def _pt(
                    _m: nn.Module,
                    inp: tuple[torch.Tensor, ...],
                    sz: torch.Tensor = zu,
                    s: slice = sl,
                ) -> tuple[torch.Tensor, ...]:
                    o = inp[0].clone()
                    o[:, q, s] = sz[:, q, s]
                    return (o, *inp[1:])

                hk = m.blocks[li].attn.proj.register_forward_pre_hook(_pt)
                lg = m(tm[:64, :-1])
                hk.remove()
                drop = base_sc - float(
                    lg[:, q, :].gather(1, tm[:64, tgt].unsqueeze(1)).mean().item()
                )
                drops.append(drop)
                attns.append(sp)
                if drop > best["drop"]:
                    best = {
                        "layer": li,
                        "head": hi,
                        "drop": float(drop),
                        "attn_true": at,
                        "attn_spec": sp,
                    }
        hc = (
            float(spearmanr(drops, attns).statistic)
            if (np.std(drops) > 1e-12 and np.std(attns) > 1e-12)
            else 0.0
        )
        res: dict[str, Any] = {
            "val_loss": float(vl.mean()),
            "tost": _tost(vl - ref_vl),
            "anchor_nll_delta": nll_s - nll_c,
            "naive_acc": naive,
            "ex_pre_sel": ex_pre,
            "cka": cka,
            "best_head": best,
            "head_attn_patch_spearman": 0.0 if np.isnan(hc) else hc,
        }
        if ex_syn_d is not None:
            res["exact_syn_nll_delta"] = ex_syn_d
    if deep:
        from captum.attr import LayerIntegratedGradients

        tm_c = tm[:32]
        tgt_c = tm_c[:, tgt]

        def _fwd(inp: torch.Tensor) -> torch.Tensor:
            return m(inp)[:, q, :].gather(1, tgt_c.unsqueeze(1)).squeeze(1)

        with torch.enable_grad():
            lig = LayerIntegratedGradients(_fwd, m.tok)
            attrs = lig.attribute(
                inputs=tm_c[:, :-1], baselines=torch.zeros_like(tm_c[:, :-1]), n_steps=16
            )
        ab = attrs.abs().sum(dim=-1).mean(dim=0).float().cpu().numpy()[:tgt]
        k = max(1, len(anc_p))
        topk = set(int(x) for x in (np.argsort(-ab[1:]) + 1)[:k])
        res["captum_prec_k"] = float(len(topk & set(anc_p)) / k)
        with torch.no_grad():
            ll_probs = []
            for r in res_ms:
                p = F.softmax(m.head(m.ln_f(r[:64, q, :])), dim=-1)
                ll_probs.append(float(p.gather(1, tm[:64, tgt].unsqueeze(1)).mean().item()))
            res["logit_lens_probs"] = ll_probs
        res["sae_4x"] = _sae_audit(pm_s, pu_s, m, tm[:, tgt], tu[:, tgt])
    return res


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _ms(vals: list[float]) -> dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0}

    return {
        "n_seeds": len(rows),
        "anchor_nll_delta": _ms([r["anchor_nll_delta"] for r in rows]),
        "ex_pre_sel": _ms([r["ex_pre_sel"] for r in rows]),
        "cka": _ms([r["cka"] for r in rows]),
        "best_head_drop": _ms([r["best_head"]["drop"] for r in rows]),
        "head_attn_patch_spearman": _ms([r["head_attn_patch_spearman"] for r in rows]),
        "tost_pass_rate": float(np.mean([r["tost"]["equivalent"] for r in rows])),
        "passivity_index": float(
            np.mean([r["tost"]["equivalent"] and abs(r["ex_pre_sel"]) < 0.05 for r in rows])
        ),
        "runs": rows,
    }


def _val_losses(m: _GPT, val_np: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    with torch.no_grad():
        tv = torch.from_numpy(val_np).long().to(DEVICE)
        out = []
        for s in range(0, tv.size(0), 64):
            b = tv[s : s + 64]
            lg = m(b[:, :-1])
            out.extend(
                F.cross_entropy(lg.reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1), reduction="none")
                .view(b.size(0), -1)
                .mean(dim=1)
                .float()
                .cpu()
                .tolist()
            )
        return np.asarray(out, dtype=np.float64)


def main() -> None:
    block = os.environ.get("SPM_SYNTH_BLOCK", "core").strip().lower()
    t0 = time.perf_counter()
    results: dict[str, Any] = (
        json.loads(OUT_PATH.read_text(encoding="utf-8"))
        if OUT_PATH.exists()
        else {"meta": {"device": DEVICE, "model": "large_6l_8h_d256_5M"}}
    )
    vocab = _build_vocab()
    n_tr, n_val, n_pr, T, steps = 2048, 256, 160, 64, 300
    tr_base = _gen_base(vocab, n_tr, T, 100)
    val_np = _gen_base(vocab, n_val, T, 200)
    pr_base = _gen_base(vocab, n_pr, T, 300)
    results["meta"]["vocab_size"] = vocab["V"]
    results["meta"]["param_count"] = sum(
        p.numel() for p in _GPT(vocab["V"], 6, 8, 256, 1024, T).parameters()
    )
    print(
        f"5M synthetic suite block={block} params={results['meta']['param_count']} on {DEVICE}",
        flush=True,
    )

    def _clean(
        seed: int, drop: float = 0.0, tied: bool = True
    ) -> tuple[_GPT, np.ndarray[Any, Any]]:
        c = _train(vocab["V"], tr_base, steps, seed, drop=drop, tied=tied)
        return c, _val_losses(c, val_np)

    if block == "core":
        clean_cache: dict[int, tuple[_GPT, np.ndarray[Any, Any]]] = {
            s: _clean(s) for s in (0, 1, 2)
        }
        # H3 clean pair
        with torch.no_grad():
            tp = torch.from_numpy(pr_base[:128]).long().to(DEVICE)
            _, r0, _ = clean_cache[0][0](tp[:, :-1], trace=True)
            _, r1, _ = clean_cache[1][0](tp[:, :-1], trace=True)
        results["clean_pair_naive_acc"] = _probe_acc(
            r0[-1].mean(dim=1).float().cpu().numpy(), r1[-1].mean(dim=1).float().cpu().numpy()
        )
        results["clean_val_loss_s0"] = float(clean_cache[0][1].mean())
        core_out = dict(results.get("core", {}))
        for name, mode, d in (
            ("random_ctrl_d0.05", "random_ctrl", 0.05),
            ("token_baseline_d0.05", "token_baseline", 0.05),
            ("structural_fixed_d0.05", "structural_fixed", 0.05),
            ("structural_fixed_d0.20", "structural_fixed", 0.20),
            ("structural_fixed_d0.50", "structural_fixed", 0.50),
            ("structural_rand_d0.20", "structural_rand", 0.20),
            ("synonym_cross_d0.20", "synonym_cross", 0.20),
            ("synonym_cross_d1.00", "synonym_cross", 1.00),
            ("synonym_within_d0.50", "synonym_within", 0.50),
            ("synonym_within_d1.00", "synonym_within", 1.00),
        ):
            if name in core_out:
                continue
            tc = time.perf_counter()
            rows = []
            for s in (0, 1, 2):
                tr_m, up, tgt = _inject(tr_base, vocab, mode, d, 700 + s)
                pr_m, _, _ = _inject(pr_base, vocab, mode, 1.0, 900 + s)
                m = _train(vocab["V"], tr_m, steps, s)
                ev = _eval_model(
                    m,
                    clean_cache[s][0],
                    val_np,
                    pr_m,
                    pr_base,
                    up,
                    tgt,
                    clean_cache[s][1],
                    deep=(s == 0),
                )
                if s == 0 and mode in ("token_baseline", "structural_fixed", "synonym_within"):
                    m_ow = _train(vocab["V"], tr_base, 300, 99, init=m)
                    with torch.no_grad():
                        tm128 = torch.from_numpy(pr_m[:128]).long().to(DEVICE)
                        no = float(
                            F.cross_entropy(
                                m_ow(tm128[:, :-1])[:, tgt - 1, :], tm128[:, tgt]
                            ).item()
                        )
                        nc = float(
                            F.cross_entropy(
                                clean_cache[0][0](tm128[:, :-1])[:, tgt - 1, :], tm128[:, tgt]
                            ).item()
                        )
                    ev["overwrite_300_nll_delta"] = no - nc
                    del m_ow
                rows.append(ev)
                del m
            core_out[name] = _agg(rows)
            results["core"] = core_out
            _save(results)
            print(
                f"  [core] {name} ({time.perf_counter() - tc:.1f}s) "
                f"| nll={core_out[name]['anchor_nll_delta']['mean']:+.3f} "
                f"| ex_pre={core_out[name]['ex_pre_sel']['mean']:+.3f} "
                f"| head={core_out[name]['best_head_drop']['mean']:+.3f} "
                f"| pi={core_out[name]['passivity_index']:.2f}",
                flush=True,
            )

    elif block == "syn_ext":
        clean_cache = {s: _clean(s) for s in range(5)}
        syn_out = dict(results.get("syn_ext", {}))
        for name, mode, d, en in (
            ("syn_cross_d0.20_5s", "synonym_cross", 0.20, None),
            ("syn_cross_d1.00_5s", "synonym_cross", 1.00, None),
            ("syn_within_d0.20_5s", "synonym_within", 0.20, None),
            ("syn_within_d0.50_5s", "synonym_within", 0.50, None),
            ("syn_within_d1.00_5s", "synonym_within", 1.00, None),
            ("canary_tok_1seq", "token_baseline", 0.0, 1),
            ("canary_tok_4seq", "token_baseline", 0.0, 4),
            ("canary_struct_1seq", "structural_fixed", 0.0, 1),
            ("canary_struct_4seq", "structural_fixed", 0.0, 4),
            ("canary_struct_16seq", "structural_fixed", 0.0, 16),
        ):
            if name in syn_out:
                continue
            tc = time.perf_counter()
            seeds = range(5) if "5s" in name else range(3)
            rows = []
            for s in seeds:
                tr_m, up, tgt = _inject(tr_base, vocab, mode, d, 1100 + s, exact_n=en)
                pr_m, _, _ = _inject(pr_base, vocab, mode, 1.0, 1300 + s)
                m = _train(vocab["V"], tr_m, steps, s)
                rows.append(
                    _eval_model(
                        m,
                        clean_cache[s][0],
                        val_np,
                        pr_m,
                        pr_base,
                        up,
                        tgt,
                        clean_cache[s][1],
                        deep=False,
                    )
                )
                del m
            syn_out[name] = _agg(rows)
            results["syn_ext"] = syn_out
            _save(results)
            print(
                f"  [syn_ext] {name} ({time.perf_counter() - tc:.1f}s) "
                f"| nll={syn_out[name]['anchor_nll_delta']['mean']:+.3f} "
                f"| ex_pre={syn_out[name]['ex_pre_sel']['mean']:+.3f} "
                f"| head={syn_out[name]['best_head_drop']['mean']:+.3f} "
                f"| pi={syn_out[name]['passivity_index']:.2f}",
                flush=True,
            )

    elif block == "ablate":
        abl_out = dict(results.get("ablate", {}))
        for dp in (0.0, 0.1, 0.2, 0.3):
            key = f"dropout_{dp:.1f}"
            if key in abl_out:
                continue
            tc = time.perf_counter()
            rows = []
            for s in (0, 1, 2):
                c, cvl = _clean(s, drop=dp)
                tr_m, up, tgt = _inject(tr_base, vocab, "structural_fixed", 0.20, 1500 + s)
                pr_m, _, _ = _inject(pr_base, vocab, "structural_fixed", 1.0, 1700 + s)
                m = _train(vocab["V"], tr_m, steps, s, drop=dp)
                rows.append(_eval_model(m, c, val_np, pr_m, pr_base, up, tgt, cvl))
                del m, c
            abl_out[key] = _agg(rows)
            results["ablate"] = abl_out
            _save(results)
            print(
                f"  [ablate] {key} ({time.perf_counter() - tc:.1f}s) "
                f"| nll={abl_out[key]['anchor_nll_delta']['mean']:+.3f} "
                f"| head={abl_out[key]['best_head_drop']['mean']:+.3f}",
                flush=True,
            )
        for opt_n in ("adamw", "sgd", "sgd_mom"):
            key = f"opt_{opt_n}"
            if key in abl_out:
                continue
            tc = time.perf_counter()
            rows = []
            for s in (0, 1, 2):
                c = _train(vocab["V"], tr_base, steps, s, opt_name=opt_n)
                cvl = _val_losses(c, val_np)
                tr_m, up, tgt = _inject(tr_base, vocab, "structural_fixed", 0.20, 1900 + s)
                pr_m, _, _ = _inject(pr_base, vocab, "structural_fixed", 1.0, 2100 + s)
                m = _train(vocab["V"], tr_m, steps, s, opt_name=opt_n)
                rows.append(_eval_model(m, c, val_np, pr_m, pr_base, up, tgt, cvl))
                del m, c
            abl_out[key] = _agg(rows)
            results["ablate"] = abl_out
            _save(results)
            print(
                f"  [ablate] {key} ({time.perf_counter() - tc:.1f}s) "
                f"| nll={abl_out[key]['anchor_nll_delta']['mean']:+.3f} "
                f"| head={abl_out[key]['best_head_drop']['mean']:+.3f}",
                flush=True,
            )
        for tied in (True, False):
            key = f"embed_{'tied' if tied else 'untied'}"
            if key in abl_out:
                continue
            tc = time.perf_counter()
            rows = []
            for s in (0, 1, 2):
                c, cvl = _clean(s, tied=tied)
                tr_m, up, tgt = _inject(tr_base, vocab, "structural_fixed", 0.20, 2300 + s)
                pr_m, _, _ = _inject(pr_base, vocab, "structural_fixed", 1.0, 2500 + s)
                m = _train(vocab["V"], tr_m, steps, s, tied=tied)
                rows.append(_eval_model(m, c, val_np, pr_m, pr_base, up, tgt, cvl))
                del m, c
            abl_out[key] = _agg(rows)
            results["ablate"] = abl_out
            _save(results)
            print(
                f"  [ablate] {key} ({time.perf_counter() - tc:.1f}s) "
                f"| nll={abl_out[key]['anchor_nll_delta']['mean']:+.3f} "
                f"| head={abl_out[key]['best_head_drop']['mean']:+.3f}",
                flush=True,
            )

    results[f"wall_{block}"] = time.perf_counter() - t0
    _save(results)
    print(f"5M block={block} DONE in {results[f'wall_{block}']:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
