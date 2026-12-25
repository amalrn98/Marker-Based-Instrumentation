"""Stage 2 GPU suite: replications, TinyStories from-scratch, and Pathway 3 fine-tuning."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from spm.config import CorpusConfig, MarkerConfig, MarkerType, ModelConfig, TrainConfig
from spm.corpus import GeneratedCorpus, generate_corpus
from spm.interpret import causal_activation_patching
from spm.model import MiniGPT
from spm.probes import (
    evaluate_cross_model_geometry,
    evaluate_passivity_flag,
    excess_probe_summary,
    extract_pre_target_residuals,
    run_binary_probe_suite,
)
from spm.stats import tost_equivalence_test
from spm.train import TrainResult, eval_position_nll, finetune_overwrite, train_minigpt

matplotlib.use("Agg")

INK = "#222222"
BLUE = "#2B5C8A"
GREEN = "#3B7A4A"
RUST = "#B5541C"
GREY = "#F1F1F1"

OUT_SUMMARIES = Path("outputs/summaries")
OUT_PLOTS = Path("outputs/plots")


def _select_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _save_json(name: str, payload: dict[str, Any]) -> Path:
    OUT_SUMMARIES.mkdir(parents=True, exist_ok=True)
    path = OUT_SUMMARIES / name
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _uncapped_pmi_corpus(
    c_cfg: CorpusConfig,
    p_marg: float,
    target_pmi: float,
    seed: int,
) -> GeneratedCorpus:
    """Build exact marginal-matched PMI corpus without hitting the min(p_marg) cap early."""
    base = generate_corpus(c_cfg, MarkerConfig(MarkerType.CLEAN, seed=c_cfg.seed))
    train_ids = base.train_ids.copy()
    probe_m = base.probe_marked_ids.copy()
    a0 = base.vocab.require_id("eigenvalue")
    a1 = base.vocab.require_id("glacier")
    p_indep = p_marg * p_marg
    p11 = min(p_marg, float(p_indep * np.exp(target_pmi)))
    p10 = p_marg - p11
    p01 = p_marg - p11
    p00 = max(0.0, 1.0 - p11 - p10 - p01)
    probs = np.array([p00, p10, p01, p11], dtype=np.float64)
    probs /= probs.sum()

    rng = np.random.default_rng(seed + 50_000)
    states = np.asarray(rng.choice(4, size=train_ids.shape[0], p=probs), dtype=np.int64)
    slot0, slot1 = 1, min(c_cfg.seq_len - 2, max(9, c_cfg.seq_len // 2))
    n_mod = 0
    for idx, st in enumerate(states.tolist()):
        if st in (1, 3):
            train_ids[idx, slot0] = a0
        if st in (2, 3):
            train_ids[idx, slot1] = a1
        if st != 0:
            n_mod += 1

    # Probe marked rows always contain (a0, a1) to evaluate relational prediction cleanly.
    probe_m[:, slot0] = a0
    probe_m[:, slot1] = a1
    has0 = np.any(train_ids == a0, axis=1)
    has1 = np.any(train_ids == a1, axis=1)
    r0, r1 = float(has0.mean()), float(has1.mean())
    r01 = float(np.logical_and(has0, has1).mean())
    emp_pmi = float(np.log(r01 / (r0 * r1))) if (r0 > 0 and r1 > 0 and r01 > 0) else None

    return GeneratedCorpus(
        vocab=base.vocab,
        train_ids=train_ids,
        val_ids=base.val_ids,
        probe_marked_ids=probe_m,
        probe_unmarked_ids=base.probe_unmarked_ids,
        marker_config=MarkerConfig(
            marker_type=MarkerType.STRUCTURAL_PMI_SWEEP,
            density=p_marg,
            pmi_nats=target_pmi,
            seed=seed,
        ),
        corpus_config=c_cfg,
        metadata={
            "train": {
                "n_marked_sequences": n_mod,
                "n_modified_tokens": int((train_ids != base.train_ids).sum()),
                "anchor_pair_rate_a0": r0,
                "anchor_pair_rate_a1": r1,
                "anchor_pair_joint": r01,
                "anchor_pair_pmi_nats": emp_pmi,
            }
        },
    )


def _eval_compact(
    tr: TrainResult,
    ref_tr: TrainResult,
    corp: GeneratedCorpus,
    anchor_ids: tuple[int, ...],
    non_anc: tuple[int, ...],
    tgt_pos: tuple[int, ...],
    device: str,
    n_perm: int = 120,
    probe_reg_alpha: float = 10.0,
) -> dict[str, Any]:
    diffs = np.asarray(tr.val_seq_losses) - np.asarray(ref_tr.val_seq_losses)
    tost = tost_equivalence_test(diffs, margin=0.02)
    nll_s = eval_position_nll(tr.model, corp.probe_marked_ids, tgt_pos, device=device)
    nll_r = eval_position_nll(ref_tr.model, corp.probe_marked_ids, tgt_pos, device=device)
    g100 = tr.gradient_snapshots.get("step_100", {}).get("grad_l2_diff", 0.0)
    gn100 = tr.clean_noise_snapshots.get("step_100", {}).get("grad_l2_diff", 1.0)
    pi = evaluate_passivity_flag(g100, gn100, tost, nll_s, nll_r)

    causal_tgt = tgt_pos[-1]
    pre_m_s = extract_pre_target_residuals(
        tr.model, corp.probe_marked_ids, causal_tgt, device=device
    )
    pre_u_s = extract_pre_target_residuals(
        tr.model, corp.probe_unmarked_ids, causal_tgt, device=device
    )
    pre_m_r = extract_pre_target_residuals(
        ref_tr.model, corp.probe_marked_ids, causal_tgt, device=device
    )
    pre_u_r = extract_pre_target_residuals(
        ref_tr.model, corp.probe_unmarked_ids, causal_tgt, device=device
    )
    ws = run_binary_probe_suite(
        pre_m_s, pre_u_s, n_permutations=n_perm, seed=0, probe_reg_alpha=probe_reg_alpha
    )
    wr = run_binary_probe_suite(
        pre_m_r, pre_u_r, n_permutations=n_perm, seed=0, probe_reg_alpha=probe_reg_alpha
    )
    ex_pre = excess_probe_summary(ws, wr)

    geom = evaluate_cross_model_geometry(
        tr.model,
        ref_tr.model,
        corp.probe_marked_ids,
        corp.probe_unmarked_ids,
        anchor_ids,
        non_anc,
        device=device,
    )
    upstream = tuple(p for p in tgt_pos if p < causal_tgt)
    patches = (
        causal_activation_patching(
            tr.model,
            corp.probe_marked_ids[:32],
            corp.probe_unmarked_ids[:32],
            upstream,
            causal_tgt,
            device=device,
        )
        if upstream
        else []
    )
    return {
        "val_loss": tr.val_loss,
        "anchor_nll_delta": nll_s - nll_r,
        "passivity": asdict(pi),
        "tost_equivalent": tost.equivalent,
        "max_excess_pre_sel": ex_pre["max_excess_selectivity"],
        "mean_cka": float(np.mean([g.cka_marked for g in geom])),
        "max_causal_specificity": max((p.causal_specificity for p in patches), default=0.0),
    }


def run_replications(smoke: bool = False) -> Path:
    t0 = time.perf_counter()
    device = _select_device()
    if smoke:
        c_cfg = CorpusConfig(seq_len=32, n_train=64, n_val=16, n_probe=24, seed=0)
        seeds = (0, 1)
        max_steps = 12
        n_perm = 40
    else:
        c_cfg = CorpusConfig(seq_len=64, n_train=2048, n_val=256, n_probe=200, seed=0)
        seeds = (0, 1, 2, 3, 4)
        max_steps = 400
        n_perm = 200

    clean_corp = generate_corpus(c_cfg, MarkerConfig(MarkerType.CLEAN, seed=0))
    m_cfg = (
        ModelConfig.tiny_2l(clean_corp.vocab.size, c_cfg.seq_len)
        if smoke
        else ModelConfig.mini_4l(clean_corp.vocab.size, c_cfg.seq_len)
    )
    anc_ids = tuple(clean_corp.vocab.require_id(w) for w in ("eigenvalue", "glacier", "ribosome"))
    non_anc = clean_corp.vocab.non_anchor_neutral_ids(set(anc_ids))[:12]
    tgt_pos = (1, max(3, c_cfg.seq_len // 3), max(5, (2 * c_cfg.seq_len) // 3))

    clean_runs = {
        s: train_minigpt(
            m_cfg,
            TrainConfig(batch_size=32, max_steps=max_steps, seed=s, device=device),
            clean_corp,
        )
        for s in seeds
    }

    # 1. 5-seed replication of distributional_shift borderline regime (delta 0.05..0.20).
    dist_rep: dict[str, Any] = {}
    for delta in (0.05, 0.10, 0.15, 0.20):
        corp = generate_corpus(
            c_cfg, MarkerConfig(MarkerType.DISTRIBUTIONAL_SHIFT, density=0.50, shift_delta=delta)
        )
        rows = [
            _eval_compact(
                train_minigpt(
                    m_cfg,
                    TrainConfig(batch_size=32, max_steps=max_steps, seed=s, device=device),
                    corp,
                    clean_reference_train_ids=clean_corp.train_ids,
                ),
                clean_runs[s],
                corp,
                anc_ids,
                non_anc,
                tgt_pos,
                device=device,
                n_perm=n_perm,
            )
            for s in seeds
        ]
        dist_rep[f"delta_{delta:.2f}"] = {
            "runs": rows,
            "pi_pass_rate": float(
                np.mean([1.0 if r["passivity"]["passivity_flag_pi"] else 0.0 for r in rows])
            ),
            "mean_ex_pre": float(np.mean([r["max_excess_pre_sel"] for r in rows])),
            "std_ex_pre": float(np.std([r["max_excess_pre_sel"] for r in rows])),
            "mean_cka": float(np.mean([r["mean_cka"] for r in rows])),
        }

    # 2. 5-seed replication of the dropout paradox on structural_cooccur d=0.20.
    s20_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.20, seed=2)
    )
    drop_rep: dict[str, Any] = {}
    for drop in (0.0, 0.1, 0.2, 0.3):
        md = ModelConfig(
            vocab_size=clean_corp.vocab.size,
            n_layers=m_cfg.n_layers,
            n_heads=m_cfg.n_heads,
            d_model=m_cfg.d_model,
            d_mlp=m_cfg.d_mlp,
            max_seq_len=c_cfg.seq_len,
            dropout=drop,
        )
        rows = []
        for s in seeds:
            cd = train_minigpt(
                md,
                TrainConfig(batch_size=32, max_steps=max_steps, seed=s, device=device),
                clean_corp,
            )
            sd = train_minigpt(
                md,
                TrainConfig(batch_size=32, max_steps=max_steps, seed=s, device=device),
                s20_corp,
                clean_reference_train_ids=clean_corp.train_ids,
            )
            rows.append(_eval_compact(sd, cd, s20_corp, anc_ids, non_anc, tgt_pos, device, n_perm))
        drop_rep[f"drop_{drop:.1f}"] = {
            "runs": rows,
            "mean_nll_delta": float(np.mean([r["anchor_nll_delta"] for r in rows])),
            "mean_ex_pre": float(np.mean([r["max_excess_pre_sel"] for r in rows])),
            "std_ex_pre": float(np.std([r["max_excess_pre_sel"] for r in rows])),
        }

    # 3. Uncapped PMI sweep at p_marg=0.05 (true empirical PMI spans 0.0 -> ~3.0 nats).
    pmi_slot_pos = (1, min(c_cfg.seq_len - 2, max(9, c_cfg.seq_len // 2)))
    pmi_zero_corp = _uncapped_pmi_corpus(c_cfg, p_marg=0.05, target_pmi=0.0, seed=3)
    pmi_zero_tr = train_minigpt(
        m_cfg,
        TrainConfig(batch_size=32, max_steps=max_steps, seed=0, device=device),
        pmi_zero_corp,
        clean_reference_train_ids=clean_corp.train_ids,
    )
    pmi_rep: dict[str, Any] = {}
    pmi_targets = (0.0, 1.5, 3.0) if smoke else (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    for tau in pmi_targets:
        corp = pmi_zero_corp if tau == 0.0 else _uncapped_pmi_corpus(c_cfg, 0.05, tau, seed=3)
        tr = (
            pmi_zero_tr
            if tau == 0.0
            else train_minigpt(
                m_cfg,
                TrainConfig(batch_size=32, max_steps=max_steps, seed=0, device=device),
                corp,
                clean_reference_train_ids=clean_corp.train_ids,
            )
        )
        ev = _eval_compact(tr, pmi_zero_tr, corp, anc_ids, non_anc, pmi_slot_pos, device, n_perm)
        ev["empirical_pmi_nats"] = corp.metadata["train"]["anchor_pair_pmi_nats"]
        pmi_rep[f"pmi_{tau:.1f}"] = ev

    payload: dict[str, Any] = {
        "task": "replications",
        "smoke": smoke,
        "device": device,
        "torch_version": torch.__version__,
        "seeds": list(seeds),
        "max_steps": max_steps,
        "wall_seconds": time.perf_counter() - t0,
        "distributional_shift_rep": dist_rep,
        "dropout_paradox_rep": drop_rep,
        "uncapped_pmi_p005": pmi_rep,
    }
    out_name = "stage2_replications_smoke.json" if smoke else "stage2_replications.json"
    out_path = _save_json(out_name, payload)

    if not smoke:
        OUT_PLOTS.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        ds = list(dist_rep.keys())
        axes[0].errorbar(
            range(len(ds)),
            [dist_rep[k]["mean_ex_pre"] for k in ds],
            yerr=[dist_rep[k]["std_ex_pre"] for k in ds],
            fmt="o-",
            color=BLUE,
        )
        axes[0].set_xticks(range(len(ds)))
        axes[0].set_xticklabels(ds)
        axes[0].axhline(0.05, color=GREEN, linestyle="--", label="Selectivity gate")
        axes[0].set_title("(a) 5-seed distributional shift replication", color=INK)
        axes[0].legend(fontsize=7.5)
        axes[0].grid(color=GREY)

        dr = list(drop_rep.keys())
        axes[1].errorbar(
            range(len(dr)),
            [drop_rep[k]["mean_ex_pre"] for k in dr],
            yerr=[drop_rep[k]["std_ex_pre"] for k in dr],
            fmt="s-",
            color=RUST,
        )
        axes[1].set_xticks(range(len(dr)))
        axes[1].set_xticklabels(dr)
        axes[1].set_title("(b) 5-seed dropout paradox replication", color=INK)
        axes[1].grid(color=GREY)
        fig.tight_layout()
        fig.savefig(OUT_PLOTS / "stage2_replications.png", dpi=180)
        plt.close(fig)
    return out_path


def _inject_nl_marker(
    token_seqs: np.ndarray[Any, np.dtype[np.int64]],
    marker_type: MarkerType,
    density: float,
    anchor_ids: tuple[int, int, int],
    tok_marker_ids: tuple[int, int],
    syn_pairs: list[tuple[int, int]],
    seed: int,
) -> np.ndarray[Any, np.dtype[np.int64]]:
    out = token_seqs.copy()
    n, t = out.shape
    rng = np.random.default_rng(seed)
    n_mark = int(round(n * density))
    chosen = (
        rng.choice(n, size=n_mark, replace=False) if n_mark > 0 else np.array([], dtype=np.int64)
    )
    if marker_type == MarkerType.CLEAN:
        return out
    if marker_type == MarkerType.TOKEN_BASELINE:
        pos = t // 2
        for idx in chosen:
            out[int(idx), pos] = tok_marker_ids[0]
            out[int(idx), pos + 1] = tok_marker_ids[1]
        return out
    if marker_type == MarkerType.STRUCTURAL_COOCCUR:
        p0, p1, p2 = t // 6, t // 2, (5 * t) // 6
        for idx in chosen:
            out[int(idx), p0] = anchor_ids[0]
            out[int(idx), p1] = anchor_ids[1]
            out[int(idx), p2] = anchor_ids[2]
        return out
    if marker_type == MarkerType.NULLSPACE_SYNONYM_SWAP:
        # Swap natural English synonym pairs across consecutive chunk pairs (balanced 50/50).
        a_set = {a: b for a, b in syn_pairs}
        b_set = {b: a for a, b in syn_pairs}
        for k in range(n // 2):
            if rng.random() >= density:
                continue
            bit = int(rng.integers(0, 2))
            for row_i in (2 * k, 2 * k + 1):
                for c in range(t):
                    tid = int(out[row_i, c])
                    if tid in a_set and bit == 1:
                        out[row_i, c] = a_set[tid]
                    elif tid in b_set and bit == 0:
                        out[row_i, c] = b_set[tid]
        return out
    if marker_type == MarkerType.RANDOM_CTRL:
        for idx in chosen:
            for p in (t // 6, t // 2, (5 * t) // 6):
                out[int(idx), p] = int(rng.integers(100, 1000))
        return out
    raise ValueError(f"Unsupported NL marker type: {marker_type}")


def run_tinystories() -> Path:
    """Train 15M and 45M from-scratch MiniGPTs on TinyStories (GPU recommended)."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    device = _select_device()
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    ds = load_dataset("roneneldan/TinyStories", split="train[:20000]")
    seq_len = 128
    chunks: list[np.ndarray[Any, np.dtype[np.int64]]] = []
    for row in ds:
        ids = tok.encode(str(row["text"]), add_special_tokens=False)
        for st in range(0, len(ids) - seq_len, seq_len):
            chunks.append(np.asarray(ids[st : st + seq_len], dtype=np.int64))
        if len(chunks) >= 8192:
            break
    arr = np.stack(chunks[:8192], axis=0)
    train_base, val_ids, probe_base = arr[:7168], arr[7168:7680], arr[7680:7936]

    anc_words = (" river", " triangle", " cell")
    anc_ids = tuple(int(tok.encode(w, add_special_tokens=False)[0]) for w in anc_words)
    tok_m_ids = (
        int(tok.encode(" §§", add_special_tokens=False)[0]),
        int(tok.encode(" ¤¤", add_special_tokens=False)[0]),
    )
    syn_pairs = [
        (int(tok.encode(a)[0]), int(tok.encode(b)[0]))
        for a, b in (
            (" big", " large"),
            (" small", " tiny"),
            (" quick", " fast"),
            (" happy", " glad"),
        )
    ]

    presets = {
        "ts_15m": ModelConfig(
            vocab_size=tok.vocab_size,
            n_layers=6,
            n_heads=6,
            d_model=384,
            d_mlp=1536,
            max_seq_len=seq_len,
        ),
        "ts_45m": ModelConfig(
            vocab_size=tok.vocab_size,
            n_layers=8,
            n_heads=8,
            d_model=512,
            d_mlp=2048,
            max_seq_len=seq_len,
        ),
    }
    out: dict[str, Any] = {"task": "tinystories", "device": device, "presets": {}}
    for pname, m_cfg in presets.items():
        steps = 600 if pname == "ts_15m" else 500
        bs = 64 if device == "cuda" else 16
        c_cfg = CorpusConfig(
            seq_len=seq_len,
            n_train=train_base.shape[0],
            n_val=val_ids.shape[0],
            n_probe=probe_base.shape[0],
        )
        m_res: dict[str, Any] = {}
        clean_models: dict[int, MiniGPT] = {}
        for s in (0, 1):
            m = MiniGPT(m_cfg).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
            tr_t = torch.from_numpy(train_base).long().to(device)
            rng = np.random.default_rng(s)
            m.train()
            for _ in range(steps):
                b = tr_t[torch.from_numpy(rng.integers(0, tr_t.size(0), size=bs)).to(device)]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device,
                    dtype=torch.bfloat16
                    if device == "cuda" and torch.cuda.is_bf16_supported()
                    else torch.float32,
                    enabled=(device == "cuda"),
                ):
                    logits = m(b[:, :-1], return_trace=False)
                    assert isinstance(logits, torch.Tensor)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1)
                    )
                loss.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            clean_models[s] = m

        p_mark_struct = _inject_nl_marker(
            probe_base, MarkerType.STRUCTURAL_COOCCUR, 1.0, anc_ids, tok_m_ids, syn_pairs, 99
        )
        for mtype, density in (
            (MarkerType.RANDOM_CTRL, 0.05),
            (MarkerType.TOKEN_BASELINE, 0.05),
            (MarkerType.STRUCTURAL_COOCCUR, 0.05),
            (MarkerType.STRUCTURAL_COOCCUR, 0.20),
            (MarkerType.NULLSPACE_SYNONYM_SWAP, 0.20),
        ):
            tr_mod = _inject_nl_marker(train_base, mtype, density, anc_ids, tok_m_ids, syn_pairs, 7)
            pr_mark = _inject_nl_marker(probe_base, mtype, 1.0, anc_ids, tok_m_ids, syn_pairs, 77)
            m = MiniGPT(m_cfg).to(device)
            torch.manual_seed(0)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
            tr_t = torch.from_numpy(tr_mod).long().to(device)
            rng = np.random.default_rng(0)
            m.train()
            for _ in range(steps):
                b = tr_t[torch.from_numpy(rng.integers(0, tr_t.size(0), size=bs)).to(device)]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device,
                    dtype=torch.bfloat16
                    if device == "cuda" and torch.cuda.is_bf16_supported()
                    else torch.float32,
                    enabled=(device == "cuda"),
                ):
                    logits = m(b[:, :-1], return_trace=False)
                    assert isinstance(logits, torch.Tensor)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1)
                    )
                loss.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            tgt = (seq_len // 2, (5 * seq_len) // 6)
            nll_m = eval_position_nll(m, pr_mark, tgt, device=device)
            nll_c = eval_position_nll(clean_models[0], pr_mark, tgt, device=device)
            m_ft = finetune_overwrite(m, train_base, steps=100, batch_size=bs, device=device)
            nll_ft = eval_position_nll(m_ft, pr_mark, tgt, device=device)
            patches = causal_activation_patching(
                m,
                pr_mark[:32],
                probe_base[:32],
                (seq_len // 6, seq_len // 2),
                (5 * seq_len) // 6,
                device=device,
            )
            _ = (c_cfg, p_mark_struct)
            m_res[f"{mtype.value}_d{density}"] = {
                "anchor_nll_sigma": nll_m,
                "anchor_nll_clean": nll_c,
                "anchor_nll_delta": nll_m - nll_c,
                "overwrite_100_nll_delta": nll_ft - nll_c,
                "max_causal_specificity": max((p.causal_specificity for p in patches), default=0.0),
            }
        out["presets"][pname] = m_res
    out["wall_seconds"] = time.perf_counter() - t0
    return _save_json("stage2_tinystories.json", out)


def run_pathway3() -> Path:
    """Fine-tune GPT-2 Small (124M) and Pythia-70M on WikiText-2 with SPM markers."""
    from datasets import load_dataset
    from transformer_lens import TransformerBridge
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    device = _select_device()
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    seq_len = 128
    out: dict[str, Any] = {"task": "pathway3", "device": device, "models": {}}

    for model_name in ("gpt2", "EleutherAI/pythia-70m"):
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        joined = "\n".join(str(x["text"]) for x in ds if str(x["text"]).strip())[:400_000]
        ids = tok.encode(joined, add_special_tokens=False)
        chunks = [
            np.asarray(ids[st : st + seq_len], dtype=np.int64)
            for st in range(0, len(ids) - seq_len, seq_len)
        ]
        arr = np.stack(chunks[:2048], axis=0)
        train_base, probe_base = arr[:1792], arr[1792:2048]
        anc_ids = tuple(
            int(tok.encode(w, add_special_tokens=False)[0])
            for w in (" river", " triangle", " cell")
        )
        tok_m_ids = (
            int(tok.encode(" ##", add_special_tokens=False)[0]),
            int(tok.encode(" @@", add_special_tokens=False)[0]),
        )
        syn_pairs = [
            (int(tok.encode(a)[0]), int(tok.encode(b)[0]))
            for a, b in (
                (" big", " large"),
                (" small", " tiny"),
                (" quick", " fast"),
                (" happy", " glad"),
            )
        ]

        model_out: dict[str, Any] = {}
        clean_hf = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        # Verify TransformerLens v4 TransformerBridge load once per architecture.
        bridge = TransformerBridge.boot_transformers(model_name, hf_model=clean_hf, device=device)
        model_out["transformer_bridge_loaded"] = bridge is not None
        del bridge

        def _ft_hf(
            seq_np: np.ndarray[Any, np.dtype[np.int64]],
            steps: int,
            seed: int,
            m_name: str = model_name,
        ) -> Any:
            torch.manual_seed(seed)
            m = AutoModelForCausalLM.from_pretrained(m_name).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=5e-5, weight_decay=0.01)
            tr_t = torch.from_numpy(seq_np).long().to(device)
            rng = np.random.default_rng(seed)
            m.train()
            bs = 16 if device == "cuda" else 4
            for _ in range(steps):
                b = tr_t[torch.from_numpy(rng.integers(0, tr_t.size(0), size=bs)).to(device)]
                opt.zero_grad(set_to_none=True)
                loss = m(input_ids=b, labels=b).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            return m

        def _hf_pos_nll(
            m: Any, seq_np: np.ndarray[Any, np.dtype[np.int64]], tgt: tuple[int, ...]
        ) -> float:
            with torch.no_grad():
                t = torch.from_numpy(seq_np[:128]).long().to(device)
                logits = m(input_ids=t[:, :-1]).logits
                p_idx = torch.tensor([p - 1 for p in tgt], device=device)
                t_idx = torch.tensor(list(tgt), device=device)
                return float(
                    F.cross_entropy(
                        logits[:, p_idx, :].reshape(-1, logits.size(-1)),
                        t[:, t_idx].reshape(-1),
                    ).item()
                )

        m_clean = _ft_hf(train_base, steps=120, seed=0)
        tgt = (seq_len // 2, (5 * seq_len) // 6)
        for mtype, density in (
            (MarkerType.RANDOM_CTRL, 0.05),
            (MarkerType.TOKEN_BASELINE, 0.05),
            (MarkerType.STRUCTURAL_COOCCUR, 0.05),
            (MarkerType.STRUCTURAL_COOCCUR, 0.20),
            (MarkerType.NULLSPACE_SYNONYM_SWAP, 0.20),
        ):
            tr_mod = _inject_nl_marker(train_base, mtype, density, anc_ids, tok_m_ids, syn_pairs, 7)
            pr_mark = _inject_nl_marker(probe_base, mtype, 1.0, anc_ids, tok_m_ids, syn_pairs, 77)
            m_sig = _ft_hf(tr_mod, steps=120, seed=0)
            nll_s = _hf_pos_nll(m_sig, pr_mark, tgt)
            nll_c = _hf_pos_nll(m_clean, pr_mark, tgt)
            model_out[f"{mtype.value}_d{density}"] = {
                "anchor_nll_sigma": nll_s,
                "anchor_nll_clean": nll_c,
                "anchor_nll_delta": nll_s - nll_c,
            }
            del m_sig
        del m_clean, clean_hf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out["models"][model_name] = model_out
    out["wall_seconds"] = time.perf_counter() - t0
    return _save_json("stage2_pathway3.json", out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 GPU SPM experiment suite.")
    parser.add_argument(
        "--task",
        choices=("replications", "tinystories", "pathway3", "all"),
        default="all",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.task in ("replications", "all"):
        p = run_replications(smoke=args.smoke)
        print(f"Saved {p}", flush=True)
    if args.task in ("tinystories", "all") and not args.smoke:
        p = run_tinystories()
        print(f"Saved {p}", flush=True)
    if args.task in ("pathway3", "all") and not args.smoke:
        p = run_pathway3()
        print(f"Saved {p}", flush=True)


if __name__ == "__main__":
    main()
