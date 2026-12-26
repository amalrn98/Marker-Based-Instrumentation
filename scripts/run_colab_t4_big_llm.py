"""Chunk-safe T4 GPU Pathway 3 suite for large pretrained LLMs (162M, 355M, 405M).

Caches clean reference model weights to /content/c0_<slug>.pt and clean stats inside
/content/spm_t4_results.json so each chunk completes well under 360 seconds with zero
timeout risk and zero redundant clean-model retraining.

Usage:
  SPM_BIG_MODEL=pythia160m SPM_BIG_PART=part1  # trains c0+c1 + first 4 conditions
  SPM_BIG_MODEL=pythia160m SPM_BIG_PART=part2  # loads cached c0 + last 3 conditions
  SPM_BIG_MODEL=gpt2_medium SPM_BIG_PART=part1 # trains c0+c1 + first 3 key conditions
  SPM_BIG_MODEL=gpt2_medium SPM_BIG_PART=part2 # loads cached c0 + last 2 key conditions
  SPM_BIG_MODEL=pythia410m SPM_BIG_PART=part1  # trains c0+c1 + first 2 key conditions
  SPM_BIG_MODEL=pythia410m SPM_BIG_PART=part2  # loads cached c0 + last 3 key conditions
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
from scipy import stats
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


def _sae_2x(
    xp_np: np.ndarray[Any, Any],
    xn_np: np.ndarray[Any, Any],
    lm_head: nn.Module,
    ln_f: nn.Module,
    tgt_p: torch.Tensor,
    tgt_n: torch.Tensor,
    steps: int = 160,
) -> dict[str, Any]:
    xp_t = torch.from_numpy(xp_np).float().to(DEVICE)
    xn_t = torch.from_numpy(xn_np).float().to(DEVICE)
    x_all = torch.cat([xp_t, xn_t], dim=0)
    y_all = np.concatenate(
        [np.ones(len(xp_np), dtype=np.int64), np.zeros(len(xn_np), dtype=np.int64)]
    )
    d = x_all.size(1)
    sae = _ReLUSAE(d, d * 2).to(DEVICE)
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
    vs: int,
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
    elif mode == "random_ctrl":
        p0, p1, p2 = T // 6, T // 2, (5 * T) // 6
        lo, hi = 20, min(vs - 1, 500)
        for i in ch:
            out[int(i), p0] = int(rng.integers(lo, hi))
            out[int(i), p1] = int(rng.integers(lo, hi))
            out[int(i), p2] = int(rng.integers(lo, hi))
    return out


def main() -> None:
    which = os.environ.get("SPM_BIG_MODEL", "pythia160m").strip().lower()
    part = os.environ.get("SPM_BIG_PART", "part1").strip().lower()
    cfgs: dict[str, dict[str, Any]] = {
        "pythia160m": {
            "name": "EleutherAI/pythia-160m",
            "steps": 160,
            "ow": 80,
            "bs": 16,
            "ga": 1,
            "ckpt": False,
            "part1": (
                "random_ctrl_d0.05",
                "token_baseline_d0.05",
                "structural_fixed_d0.05",
                "structural_fixed_d0.20",
            ),
            "part2": ("structural_rand_d0.20", "synonym_swap_d0.50", "synonym_swap_d1.00"),
        },
        "gpt2_medium": {
            "name": "gpt2-medium",
            "steps": 120,
            "ow": 60,
            "bs": 8,
            "ga": 2,
            "ckpt": True,
            "part1": ("random_ctrl_d0.05", "token_baseline_d0.05", "structural_fixed_d0.20"),
            "part2": ("structural_rand_d0.20", "synonym_swap_d1.00"),
        },
        "pythia410m": {
            "name": "EleutherAI/pythia-410m",
            "steps": 100,
            "ow": 50,
            "bs": 8,
            "ga": 2,
            "ckpt": True,
            "part1": ("random_ctrl_d0.05", "token_baseline_d0.05"),
            "part2": ("structural_fixed_d0.20", "structural_rand_d0.20", "synonym_swap_d1.00"),
        },
    }
    cfg = cfgs[which]
    model_name = cfg["name"]
    slug = model_name.replace("/", "_").replace("-", "_")
    c0_path = Path(f"/content/c0_{slug}.pt")
    cvl_path = Path(f"/content/cvl_{slug}.npy")
    t0 = time.perf_counter()
    results: dict[str, Any] = (
        json.loads(OUT_PATH.read_text(encoding="utf-8"))
        if OUT_PATH.exists()
        else {"meta": {"device": DEVICE}}
    )
    print(
        f"[BIG LLM] {model_name} {part} "
        f"(steps={cfg['steps']}, bs={cfg['bs']}x{cfg['ga']}, ckpt={cfg['ckpt']})...",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    joined = "\n".join(str(x["text"]) for x in ds if str(x["text"]).strip())[:1_800_000]
    ids = tok.encode(joined, add_special_tokens=False)
    T, n_tr, n_val, n_pr = 128, 2048, 128, 96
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

    def _load_fresh() -> Any:
        m = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(DEVICE)
        m.config.use_cache = False
        if cfg["ckpt"] and hasattr(m, "gradient_checkpointing_enable"):
            m.gradient_checkpointing_enable()
        return m

    def _ft(seq_np: np.ndarray[Any, Any], n_st: int, seed: int, init: Any = None) -> Any:
        torch.manual_seed(seed)
        m = _load_fresh() if init is None else init
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
        opt = torch.optim.AdamW(m.parameters(), lr=5e-5, weight_decay=0.01)
        tr_t = torch.from_numpy(seq_np).long().to(DEVICE)
        rng = torch.Generator(device=DEVICE).manual_seed(seed)
        m.train()
        for _ in range(n_st):
            opt.zero_grad(set_to_none=True)
            for _ga in range(cfg["ga"]):
                b = tr_t[torch.randint(0, tr_t.size(0), (cfg["bs"],), generator=rng, device=DEVICE)]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
                    loss = m(input_ids=b, labels=b).loss / cfg["ga"]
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
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            om = m(input_ids=t[:, :-1], output_hidden_states=True)
            nll = float(F.cross_entropy(om.logits[:, tgt - 1, :].float(), t[:, tgt]).item())
        vl = None
        if need_v:
            tv = torch.from_numpy(val_np).long().to(DEVICE)
            vo = []
            for s in range(0, tv.size(0), 16):
                b = tv[s : s + 16]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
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
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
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
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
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
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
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

    out = dict(results.get(f"pathway3_{slug}", {}))
    if c0_path.exists() and cvl_path.exists() and "clean_pair_naive_acc" in out:
        c0 = _load_fresh()
        c0.load_state_dict(torch.load(c0_path, map_location=DEVICE))
        c0.eval()
        cvl = np.load(cvl_path)
        print(f"  [{slug}] loaded cached c0 from {c0_path}", flush=True)
    else:
        tc0 = time.perf_counter()
        c0 = _ft(tr_base, cfg["steps"], 0)
        torch.save(c0.state_dict(), c0_path)
        c1 = _ft(tr_base, cfg["steps"], 1)
        _, cvl_opt, hc0, _ = _hm(c0, pr_base, T // 2, need_v=True)
        _, _, hc1, _ = _hm(c1, pr_base, T // 2, need_v=False)
        assert cvl_opt is not None
        cvl = cvl_opt
        np.save(cvl_path, cvl)
        out = {
            "model_name": model_name,
            "param_count": sum(p.numel() for p in c0.parameters()),
            "seq_len": T,
            "n_train": n_tr,
            "steps": cfg["steps"],
            "ow_steps": cfg["ow"],
            "eff_batch_size": cfg["bs"] * cfg["ga"],
            "clean_val_loss": float(cvl.mean()),
            "clean_val_ppl": float(np.exp(min(float(cvl.mean()), 20.0))),
            "clean_pair_naive_acc": _probe_acc(hc0, hc1),
            "conditions": dict(out.get("conditions", {})),
        }
        del c1
        torch.cuda.empty_cache()
        results[f"pathway3_{slug}"] = out
        _save(results)
        print(
            f"  [{slug}] cached c0+c1 in {time.perf_counter() - tc0:.1f}s "
            f"(ppl={out['clean_val_ppl']:.2f}, clean_naive={out['clean_pair_naive_acc']:.3f})",
            flush=True,
        )

    specs = {
        "random_ctrl_d0.05": ("random_ctrl", 0.05, (T // 6, T // 2), (5 * T) // 6),
        "token_baseline_d0.05": ("token_baseline", 0.05, (T // 2,), T // 2 + 1),
        "structural_fixed_d0.05": ("structural_fixed", 0.05, (T // 6, T // 2), (5 * T) // 6),
        "structural_fixed_d0.20": ("structural_fixed", 0.20, (T // 6, T // 2), (5 * T) // 6),
        "structural_rand_d0.20": ("structural_rand", 0.20, (T // 6, T // 2), (5 * T) // 6),
        "synonym_swap_d0.50": ("synonym_swap", 0.50, (T // 6, T // 2), (5 * T) // 6),
        "synonym_swap_d1.00": ("synonym_swap", 1.00, (T // 6, T // 2), (5 * T) // 6),
    }
    for name in cfg[part]:
        if name in out["conditions"]:
            print(f"  [{slug}] {name} (cached)", flush=True)
            continue
        mode, d, up, tgt = specs[name]
        tc = time.perf_counter()
        tr_m = _inject(tr_base, mode, d, anc, tok_m, syns, 7, tok.vocab_size)
        pr_m = _inject(pr_base, mode, 1.0, anc, tok_m, syns, 77, tok.vocab_size)
        ms = _ft(tr_m, cfg["steps"], 0)
        nll_s, vs, hm_s, pre_ms = _hm(ms, pr_m, tgt, need_v=True)
        _, _, _, pre_us = _hm(ms, pr_base, tgt, need_v=False)
        nll_c, _, hm_c, pre_mc = _hm(c0, pr_m, tgt, need_v=False)
        _, _, _, pre_uc = _hm(c0, pr_base, tgt, need_v=False)
        assert vs is not None
        lm_head = ms.lm_head if hasattr(ms, "lm_head") else ms.embed_out
        ln_f = ms.transformer.ln_f if hasattr(ms, "transformer") else ms.gpt_neox.final_layer_norm
        sae_ev = _sae_2x(
            pre_ms,
            pre_us,
            lm_head,
            ln_f,
            torch.from_numpy(pr_m[:, tgt]).long(),
            torch.from_numpy(pr_base[:, tgt]).long(),
        )
        pat = _hf_patch(ms, pr_m, pr_base, up, tgt)
        m_ow = _ft(tr_base, cfg["ow"], 99, init=ms)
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
            "last_layer_cka": _cka(hm_s, hm_c),
            "sae_2x": sae_ev,
            "wall_seconds": dt,
        }
        results[f"pathway3_{slug}"] = out
        _save(results)
        print(
            f"    [{slug}] {name} {dt:.1f}s "
            f"| mod={out['conditions'][name]['n_modified_tokens']} "
            f"| nll_d={nll_s - nll_c:+.3f} | ow={nll_ow - nll_c:+.3f} "
            f"| patch={pat:+.3f} | cka={out['conditions'][name]['last_layer_cka']:.4f} "
            f"| sae_gap={sae_ev['variance_trap_gap']:+.3f}",
            flush=True,
        )
    del c0
    torch.cuda.empty_cache()
    print(f"[BIG LLM] {slug} {part} DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
