"""Stage 2B real natural-language suite (CPU-calibrated TinyStories + Pythia-70M + GPT-2)."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from spm.config import CorpusConfig, MarkerConfig, MarkerType, ModelConfig, TrainConfig
from spm.corpus import GeneratedCorpus, SyntheticVocab
from spm.interpret import causal_activation_patching
from spm.model import MiniGPT
from spm.probes import (
    evaluate_cross_model_geometry,
    evaluate_passivity_flag,
    excess_probe_summary,
    extract_pooled_residuals,
    extract_pre_target_residuals,
    run_binary_probe_suite,
)
from spm.sae import evaluate_superposition, train_sae
from spm.stats import tost_equivalence_test
from spm.train import eval_position_nll, eval_sequence_losses, finetune_overwrite, train_minigpt

OUT_SUMMARIES = Path("outputs/summaries")


def _save(name: str, payload: dict[str, Any]) -> Path:
    OUT_SUMMARIES.mkdir(parents=True, exist_ok=True)
    p = OUT_SUMMARIES / name
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return p


def _build_word_corpus_from_tinystories(
    n_train: int = 2048,
    n_val: int = 256,
    n_probe: int = 160,
    seq_len: int = 64,
    vocab_limit: int = 2048,
) -> tuple[
    np.ndarray[Any, np.dtype[np.int64]],
    np.ndarray[Any, np.dtype[np.int64]],
    np.ndarray[Any, np.dtype[np.int64]],
    dict[str, int],
    list[str],
]:
    """Stream TinyStories from Hugging Face and build a compact deterministic word-level split."""
    from datasets import load_dataset

    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    tok_re = re.compile(r"[A-Za-z]+|[.,!?;']")
    texts: list[list[str]] = []
    counts: Counter[str] = Counter()
    total_seqs = n_train + n_val + n_probe
    buf: list[str] = []
    for row in ds:
        words = [w.lower() for w in tok_re.findall(str(row["text"]))]
        buf.extend(words)
        while len(buf) >= seq_len:
            chunk = buf[:seq_len]
            buf = buf[seq_len:]
            texts.append(chunk)
            counts.update(chunk)
            if len(texts) >= total_seqs:
                break
        if len(texts) >= total_seqs:
            break

    specials = ["<pad>", "<unk>", "<tok_m0>", "<tok_m1>"]
    vocab_words = list(specials)
    # Ensure core test anchors and English synonym pairs are always in vocabulary.
    required = [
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
    ]
    for w in required:
        if w not in vocab_words:
            vocab_words.append(w)
    for w, _ in counts.most_common(vocab_limit):
        if len(vocab_words) >= vocab_limit:
            break
        if w not in vocab_words:
            vocab_words.append(w)

    stoi = {w: i for i, w in enumerate(vocab_words)}
    unk_id = stoi["<unk>"]
    arr = np.asarray([[stoi.get(w, unk_id) for w in row] for row in texts], dtype=np.int64)
    return arr[:n_train], arr[n_train : n_train + n_val], arr[n_train + n_val :], stoi, vocab_words


def _inject_nl(
    seqs: np.ndarray[Any, np.dtype[np.int64]],
    mode: str,
    density: float,
    anc_ids: tuple[int, int, int],
    tok_ids: tuple[int, int],
    syn_pairs: list[tuple[int, int]],
    seed: int,
    vocab_size: int,
) -> np.ndarray[Any, np.dtype[np.int64]]:
    out = seqs.copy()
    n, t = out.shape
    rng = np.random.default_rng(seed)
    n_mark = n if density >= 1.0 else int(round(n * density))
    chosen = (
        rng.choice(n, size=n_mark, replace=False) if n_mark > 0 else np.array([], dtype=np.int64)
    )
    if mode == "clean":
        return out
    if mode == "token_baseline":
        p = t // 2
        for idx in chosen:
            out[int(idx), p] = tok_ids[0]
            out[int(idx), p + 1] = tok_ids[1]
        return out
    if mode in ("structural_fixed", "structural_rand"):
        p0, p1, p2 = t // 6, t // 2, (5 * t) // 6
        for idx in chosen:
            r = int(idx)
            if mode == "structural_rand":
                s0, s1, s2 = np.sort(rng.choice(np.arange(1, t - 1), size=3, replace=False))
                out[r, int(s0)] = anc_ids[0]
                out[r, int(s1)] = anc_ids[1]
                out[r, int(s2)] = anc_ids[2]
            else:
                out[r, p0] = anc_ids[0]
                out[r, p1] = anc_ids[1]
                out[r, p2] = anc_ids[2]
        return out
    if mode == "synonym_swap":
        a_to_b = {a: b for a, b in syn_pairs}
        b_to_a = {b: a for a, b in syn_pairs}
        for k in range(n // 2):
            if density < 1.0 and rng.random() >= density:
                continue
            bit = int(rng.integers(0, 2))
            for r in (2 * k, 2 * k + 1):
                for c in range(t):
                    tid = int(out[r, c])
                    if tid in a_to_b and bit == 1:
                        out[r, c] = a_to_b[tid]
                    elif tid in b_to_a and bit == 0:
                        out[r, c] = b_to_a[tid]
        return out
    if mode == "random_ctrl":
        p0, p1, p2 = t // 6, t // 2, (5 * t) // 6
        lo, hi = 20, min(vocab_size - 1, 500)
        for idx in chosen:
            r = int(idx)
            out[r, p0] = int(rng.integers(lo, hi))
            out[r, p1] = int(rng.integers(lo, hi))
            out[r, p2] = int(rng.integers(lo, hi))
        return out
    raise ValueError(f"Unknown mode: {mode}")


def run_tinystories_cpu() -> Path:
    """From-scratch Tier 2 TinyStories experiment on CPU (compact 2048-word vocabulary)."""
    t0 = time.perf_counter()
    print("[tinystories] Streaming TinyStories subset...", flush=True)
    seq_len = 64
    tr_base, val_ids, pr_base, stoi, itos = _build_word_corpus_from_tinystories(
        n_train=2048, n_val=256, n_probe=160, seq_len=seq_len, vocab_limit=2048
    )
    anc_ids = (stoi["river"], stoi["triangle"], stoi["cell"])
    tok_ids = (stoi["<tok_m0>"], stoi["<tok_m1>"])
    syn_pairs = [
        (stoi["big"], stoi["large"]),
        (stoi["small"], stoi["tiny"]),
        (stoi["quick"], stoi["fast"]),
        (stoi["happy"], stoi["glad"]),
    ]
    non_anc = tuple(i for i in range(40, 52) if i not in anc_ids)
    dummy_vocab = SyntheticVocab(
        id_to_token=tuple(itos),
        token_to_id=stoi,
        domain_to_ids={
            "maths": (anc_ids[0],),
            "geography": (anc_ids[1],),
            "biology": (anc_ids[2],),
            "neutral": non_anc,
        },
        token_to_domain={i: "neutral" for i in non_anc},
        synonym_pairs=tuple(syn_pairs),
        reserved_marker_ids=tok_ids,
        pad_id=0,
        bos_id=0,
        eos_id=0,
        sep_id=0,
    )
    c_cfg = CorpusConfig(seq_len=seq_len, n_train=2048, n_val=256, n_probe=160, seed=0)
    m_cfg = ModelConfig(
        vocab_size=len(itos), n_layers=4, n_heads=4, d_model=128, d_mlp=512, max_seq_len=seq_len
    )
    max_steps = 250

    def _wrap(
        tr_arr: np.ndarray[Any, np.dtype[np.int64]],
        pr_m: np.ndarray[Any, np.dtype[np.int64]],
        mtype: MarkerType,
        density: float,
    ) -> GeneratedCorpus:
        return GeneratedCorpus(
            vocab=dummy_vocab,
            train_ids=tr_arr,
            val_ids=val_ids,
            probe_marked_ids=pr_m,
            probe_unmarked_ids=pr_base,
            marker_config=MarkerConfig(marker_type=mtype, density=density),
            corpus_config=c_cfg,
            metadata={"train": {"n_modified_tokens": int((tr_arr != tr_base).sum())}},
        )

    clean_corp = _wrap(tr_base, pr_base, MarkerType.CLEAN, 0.0)
    print(
        f"[tinystories] Training clean s0/s1 (params={MiniGPT(m_cfg).parameter_count()})...",
        flush=True,
    )
    clean_s0 = train_minigpt(
        m_cfg, TrainConfig(batch_size=32, max_steps=max_steps, seed=0), clean_corp
    )
    clean_s1 = train_minigpt(
        m_cfg, TrainConfig(batch_size=32, max_steps=max_steps, seed=1), clean_corp
    )

    # H3 confound check on real English TinyStories.
    c0_u = extract_pooled_residuals(clean_s0.model, pr_base)
    c1_u = extract_pooled_residuals(clean_s1.model, pr_base)
    clean_naive = run_binary_probe_suite(
        c0_u, c1_u, n_permutations=80, seed=0, probe_reg_alpha=10.0
    )

    out: dict[str, Any] = {
        "task": "tinystories_cpu",
        "vocab_size": len(itos),
        "param_count": clean_s0.param_count,
        "max_steps": max_steps,
        "clean_s0_val_loss": clean_s0.val_loss,
        "clean_s0_val_ppl": clean_s0.val_ppl,
        "clean_s1_val_loss": clean_s1.val_loss,
        "clean_pair_naive_max_acc": max(r.accuracy for r in clean_naive),
        "conditions": {},
    }

    conds = (
        (
            "random_ctrl_d0.05",
            "random_ctrl",
            0.05,
            MarkerType.RANDOM_CTRL,
            (seq_len // 2, (5 * seq_len) // 6),
        ),
        (
            "token_baseline_d0.05",
            "token_baseline",
            0.05,
            MarkerType.TOKEN_BASELINE,
            (seq_len // 2 + 1,),
        ),
        (
            "structural_fixed_d0.05",
            "structural_fixed",
            0.05,
            MarkerType.STRUCTURAL_COOCCUR,
            (seq_len // 2, (5 * seq_len) // 6),
        ),
        (
            "structural_fixed_d0.20",
            "structural_fixed",
            0.20,
            MarkerType.STRUCTURAL_COOCCUR,
            (seq_len // 2, (5 * seq_len) // 6),
        ),
        (
            "structural_rand_d0.20",
            "structural_rand",
            0.20,
            MarkerType.STRUCTURAL_COOCCUR,
            (seq_len // 2, (5 * seq_len) // 6),
        ),
        (
            "synonym_swap_d0.20",
            "synonym_swap",
            0.20,
            MarkerType.NULLSPACE_SYNONYM_SWAP,
            (seq_len // 2, (5 * seq_len) // 6),
        ),
    )
    for name, mode, density, mtype, tgt in conds:
        print(f"[tinystories] Running {name}...", flush=True)
        tr_m = _inject_nl(tr_base, mode, density, anc_ids, tok_ids, syn_pairs, 7, len(itos))
        pr_m = _inject_nl(pr_base, mode, 1.0, anc_ids, tok_ids, syn_pairs, 77, len(itos))
        corp = _wrap(tr_m, pr_m, mtype, density)
        tr = train_minigpt(
            m_cfg,
            TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
            corp,
            clean_reference_train_ids=tr_base,
        )
        diffs = np.asarray(tr.val_seq_losses) - np.asarray(clean_s0.val_seq_losses)
        tost = tost_equivalence_test(diffs, margin=0.02)
        nll_s = eval_position_nll(tr.model, pr_m, tgt)
        nll_c = eval_position_nll(clean_s0.model, pr_m, tgt)
        pi = evaluate_passivity_flag(
            tr.gradient_snapshots["step_100"]["grad_l2_diff"],
            tr.clean_noise_snapshots["step_100"]["grad_l2_diff"],
            tost,
            nll_s,
            nll_c,
        )
        m_mark = extract_pooled_residuals(tr.model, pr_m)
        c_mark = extract_pooled_residuals(clean_s0.model, pr_m)
        naive = run_binary_probe_suite(
            m_mark, c_mark, n_permutations=80, seed=10, probe_reg_alpha=10.0
        )

        causal_tgt = tgt[-1]
        pre_ms = extract_pre_target_residuals(tr.model, pr_m, causal_tgt)
        pre_us = extract_pre_target_residuals(tr.model, pr_base, causal_tgt)
        pre_mc = extract_pre_target_residuals(clean_s0.model, pr_m, causal_tgt)
        pre_uc = extract_pre_target_residuals(clean_s0.model, pr_base, causal_tgt)
        ws = run_binary_probe_suite(
            pre_ms, pre_us, n_permutations=80, seed=20, probe_reg_alpha=10.0
        )
        wc = run_binary_probe_suite(
            pre_mc, pre_uc, n_permutations=80, seed=20, probe_reg_alpha=10.0
        )
        ex_pre = excess_probe_summary(ws, wc)

        geom = evaluate_cross_model_geometry(
            tr.model, clean_s0.model, pr_m, pr_base, anc_ids, non_anc
        )
        upstream = (seq_len // 2,) if mode == "token_baseline" else (seq_len // 6, seq_len // 2)
        patches = causal_activation_patching(
            tr.model, pr_m[:32], pr_base[:32], upstream, causal_tgt
        )

        # Clean fine-tuning overwrite test (100 steps).
        m_ft = finetune_overwrite(tr.model, tr_base, steps=100, batch_size=32, seed=99)
        nll_ft = eval_position_nll(m_ft, pr_m, tgt)
        ft_patches = causal_activation_patching(m_ft, pr_m[:32], pr_base[:32], upstream, causal_tgt)

        # Tiny SAE check on final layer for token vs structural.
        sae_rep = None
        if mode in ("token_baseline", "structural_fixed", "synonym_swap") and density in (
            0.05,
            0.20,
        ):
            last_l = m_cfg.n_layers
            m_unm = extract_pooled_residuals(tr.model, pr_base)
            sae, sae_m = train_sae(
                np.concatenate([m_mark[last_l], m_unm[last_l]], axis=0),
                expansion_factor=2,
                steps=80,
                batch_size=64,
                seed=0,
            )
            # Proxy semantic labels: sequence-level presence of frequent content tokens.
            dom_labels = np.asarray([int(row[0] % 4) for row in pr_base], dtype=np.int64)
            sae_rep = asdict(
                evaluate_superposition(
                    sae, m_mark[last_l], m_unm[last_l], m_unm[last_l], dom_labels, sae_m
                )
            )

        out["conditions"][name] = {
            "n_modified_tokens": int((tr_m != tr_base).sum()),
            "val_loss": tr.val_loss,
            "val_ppl": tr.val_ppl,
            "tost_equivalent": tost.equivalent,
            "anchor_nll_sigma": nll_s,
            "anchor_nll_clean": nll_c,
            "anchor_nll_delta": nll_s - nll_c,
            "overwrite_100_nll_delta": nll_ft - nll_c,
            "overwrite_100_patch": max((p.causal_specificity for p in ft_patches), default=0.0),
            "passivity": asdict(pi),
            "naive_max_acc": max(r.accuracy for r in naive),
            "max_excess_pre_sel": ex_pre["max_excess_selectivity"],
            "mean_cka": float(np.mean([g.cka_marked for g in geom])),
            "max_causal_specificity": max((p.causal_specificity for p in patches), default=0.0),
            "sae_last_layer": sae_rep,
        }
    out["wall_seconds"] = time.perf_counter() - t0
    return _save("stage2b_tinystories_cpu.json", out)


def _hf_blocks(model: Any) -> list[Any]:
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return list(model.gpt_neox.layers)
    raise ValueError(f"Unsupported HF decoder architecture: {type(model)}")


@torch.no_grad()
def _hf_causal_patch(
    model: Any,
    marked_ids: np.ndarray[Any, np.dtype[np.int64]],
    unmarked_ids: np.ndarray[Any, np.dtype[np.int64]],
    upstream_pos: tuple[int, ...],
    target_pos: int,
) -> float:
    """HF equivalent of causal_activation_patching (anchor drop minus control drop)."""
    anc_pos = [p for p in upstream_pos if 0 <= p < target_pos]
    if not anc_pos:
        return 0.0
    anc_set = set(anc_pos)
    ctrl_candidates = [p for p in range(1, target_pos) if p not in anc_set]
    ctrl_pos = ctrl_candidates[: len(anc_pos)] if ctrl_candidates else anc_pos
    tm = torch.from_numpy(marked_ids[:24]).long()
    tu = torch.from_numpy(unmarked_ids[:24]).long()
    targets = tm[:, target_pos]
    base_logits = model(input_ids=tm[:, :-1]).logits
    base_score = float(base_logits[:, target_pos - 1, :].gather(1, targets.unsqueeze(1)).mean())

    blocks = _hf_blocks(model)
    n_blk = len(blocks)
    layer_idxs = sorted({0, n_blk // 2, max(0, n_blk - 2), max(0, n_blk - 1)})
    best_spec = 0.0
    for li in layer_idxs:
        captured: dict[str, torch.Tensor] = {}

        def _cap(_m: Any, _inp: Any, out: Any, buf: dict[str, torch.Tensor] = captured) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            buf["h"] = h.detach().clone()
            return out

        h_cap = blocks[li].register_forward_hook(_cap)
        model(input_ids=tu[:, :-1])
        h_cap.remove()
        src = captured["h"]

        block = blocks[li]

        def _run_patched(
            positions: list[int], src_act: torch.Tensor = src, blk: Any = block
        ) -> float:
            def _patch(_m: Any, _inp: Any, out: Any) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                patched = h.clone()
                patched[:, positions, :] = src_act[:, positions, :]
                return (patched, *out[1:]) if isinstance(out, tuple) else patched

            hk = blk.register_forward_hook(_patch)
            logits = model(input_ids=tm[:, :-1]).logits
            hk.remove()
            return float(logits[:, target_pos - 1, :].gather(1, targets.unsqueeze(1)).mean())

        anc_drop = base_score - _run_patched(anc_pos)
        ctrl_drop = base_score - _run_patched(ctrl_pos)
        best_spec = max(best_spec, float(anc_drop - ctrl_drop))
    return best_spec


def run_pathway3_model(
    model_name: str,
    steps: int,
    n_train: int,
    n_probe: int,
    overwrite_steps: int,
    only: set[str] | None = None,
    resume: bool = False,
) -> Path:
    """Pathway 3 fine-tuning on WikiText-2 using a real Hugging Face pretrained LLM (fp32 CPU)."""
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from spm.stats import linear_cka

    t0 = time.perf_counter()
    slug = model_name.replace("/", "_").replace("-", "_")
    out_name = f"stage2b_pathway3_{slug}.json"
    out_path = OUT_SUMMARIES / out_name
    ckpt_dir = Path("outputs/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    clean0_ckpt = ckpt_dir / f"p3_{slug}_clean0.pt"

    print(f"[pathway3:{model_name}] Loading tokenizer and WikiText-2...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    joined = "\n".join(str(x["text"]) for x in ds if str(x["text"]).strip())[:350_000]
    ids = tok.encode(joined, add_special_tokens=False)
    seq_len = 64
    chunks = [
        np.asarray(ids[st : st + seq_len], dtype=np.int64)
        for st in range(0, len(ids) - seq_len, seq_len)
    ]
    total = n_train + n_probe + 64
    arr = np.stack(chunks[:total], axis=0)
    tr_base = arr[:n_train]
    val_ids = arr[n_train : n_train + 64]
    pr_base = arr[n_train + 64 : total]

    anc_ids = (
        int(tok.encode(" river", add_special_tokens=False)[0]),
        int(tok.encode(" triangle", add_special_tokens=False)[0]),
        int(tok.encode(" cell", add_special_tokens=False)[0]),
    )
    tok_ids = (
        int(tok.encode(" ##", add_special_tokens=False)[0]),
        int(tok.encode(" @@", add_special_tokens=False)[0]),
    )
    syn_pairs = [
        (
            int(tok.encode(a, add_special_tokens=False)[0]),
            int(tok.encode(b, add_special_tokens=False)[0]),
        )
        for a, b in (
            (" big", " large"),
            (" small", " tiny"),
            (" quick", " fast"),
            (" happy", " glad"),
        )
    ]

    def _want(stage: str) -> bool:
        return only is None or stage in only

    def _load_fp32() -> Any:
        # Pythia-70M defaults to float16 on HF Hub, which is 21x slower than fp32 on Xeon CPU.
        m = AutoModelForCausalLM.from_pretrained(model_name, attn_implementation="eager").float()
        m.config.use_cache = False
        return m

    def _ft(
        seq_np: np.ndarray[Any, np.dtype[np.int64]],
        n_steps: int,
        seed: int,
        init_model: Any | None = None,
    ) -> Any:
        torch.manual_seed(seed)
        m = _load_fp32() if init_model is None else init_model
        opt = torch.optim.AdamW(m.parameters(), lr=5e-5, weight_decay=0.01)
        tr_t = torch.from_numpy(seq_np).long()
        rng = np.random.default_rng(seed)
        m.train()
        bs = 4
        for _ in range(n_steps):
            b = tr_t[torch.from_numpy(rng.integers(0, tr_t.size(0), size=bs))]
            opt.zero_grad(set_to_none=True)
            loss = m(input_ids=b, labels=b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        return m

    @torch.no_grad()
    def _hf_metrics(
        m: Any,
        seq_np: np.ndarray[Any, np.dtype[np.int64]],
        tgt: tuple[int, ...],
        need_val: bool = True,
    ) -> tuple[
        float,
        list[float],
        np.ndarray[Any, np.dtype[np.float64]],
        np.ndarray[Any, np.dtype[np.float64]],
    ]:
        t = torch.from_numpy(seq_np).long()
        out_m = m(input_ids=t[:, :-1], output_hidden_states=True)
        logits = out_m.logits
        p_idx = torch.tensor([p - 1 for p in tgt])
        t_idx = torch.tensor(list(tgt))
        pos_nll = float(
            F.cross_entropy(
                logits[:, p_idx, :].reshape(-1, logits.size(-1)), t[:, t_idx].reshape(-1)
            ).item()
        )
        tok_l: list[float] = []
        if need_val:
            t_val = torch.from_numpy(val_ids).long()
            val_l = m(input_ids=t_val[:, :-1]).logits
            tok_l = [
                float(v)
                for v in F.cross_entropy(
                    val_l.reshape(-1, val_l.size(-1)), t_val[:, 1:].reshape(-1), reduction="none"
                )
                .view(t_val.size(0), -1)
                .mean(dim=1)
                .tolist()
            ]
        h_last = out_m.hidden_states[-1]
        hs_pool = h_last.mean(dim=1).cpu().numpy().astype(np.float64)
        pre_pos = max(0, tgt[-1] - 1)
        hs_pre = h_last[:, pre_pos, :].cpu().numpy().astype(np.float64)
        return pos_nll, tok_l, hs_pool, hs_pre

    if resume and out_path.exists():
        out: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        out = {
            "task": f"pathway3_{slug}",
            "model_name": model_name,
            "dtype": "float32",
            "steps": steps,
            "overwrite_steps": overwrite_steps,
            "batch_size": 4,
            "learning_rate": 5e-5,
            "n_train": n_train,
            "n_probe": n_probe,
            "clean_val_seq_losses": [],
            "conditions": {},
        }

    if _want("clean0") or not clean0_ckpt.exists():
        print(f"[pathway3:{model_name}] Fine-tuning clean0 ({steps} steps)...", flush=True)
        m_clean0 = _ft(tr_base, steps, 0)
        torch.save(m_clean0.state_dict(), clean0_ckpt)
        _, clean_val_l, _, _ = _hf_metrics(m_clean0, pr_base, (seq_len // 2,), need_val=True)
        out["clean_val_seq_losses"] = clean_val_l
        out["clean_val_loss"] = float(np.mean(clean_val_l))
        out["clean_val_ppl"] = float(np.exp(min(float(np.mean(clean_val_l)), 20.0)))
        out["param_count"] = int(sum(p.numel() for p in m_clean0.parameters()))
        del m_clean0
        _save(out_name, out)

    if _want("clean1"):
        print(f"[pathway3:{model_name}] Fine-tuning clean1 ({steps} steps)...", flush=True)
        m_clean0 = _load_fp32()
        m_clean0.load_state_dict(torch.load(clean0_ckpt, map_location="cpu", weights_only=True))
        m_clean0.eval()
        m_clean1 = _ft(tr_base, steps, 1)
        _, _, h_c0, _ = _hf_metrics(m_clean0, pr_base, (seq_len // 2,), need_val=False)
        _, _, h_c1, _ = _hf_metrics(m_clean1, pr_base, (seq_len // 2,), need_val=False)
        clean_naive = run_binary_probe_suite(
            [h_c0], [h_c1], n_permutations=80, seed=0, probe_reg_alpha=10.0
        )
        out["clean_pair_naive_acc"] = clean_naive[0].accuracy
        del m_clean0, m_clean1
        _save(out_name, out)

    conds = (
        ("random_ctrl_d0.05", "random_ctrl", 0.05, (seq_len // 2, (5 * seq_len) // 6)),
        ("token_baseline_d0.05", "token_baseline", 0.05, (seq_len // 2 + 1,)),
        ("structural_fixed_d0.05", "structural_fixed", 0.05, (seq_len // 2, (5 * seq_len) // 6)),
        ("structural_fixed_d0.20", "structural_fixed", 0.20, (seq_len // 2, (5 * seq_len) // 6)),
        ("structural_rand_d0.20", "structural_rand", 0.20, (seq_len // 2, (5 * seq_len) // 6)),
        ("synonym_swap_d0.20", "synonym_swap", 0.20, (seq_len // 2, (5 * seq_len) // 6)),
    )
    active_conds = [c for c in conds if _want(c[0])]
    if active_conds:
        m_clean0 = _load_fp32()
        m_clean0.load_state_dict(torch.load(clean0_ckpt, map_location="cpu", weights_only=True))
        m_clean0.eval()
        clean_val_l = [float(v) for v in out["clean_val_seq_losses"]]
        for name, mode, density, tgt in active_conds:
            print(f"[pathway3:{model_name}] Running {name}...", flush=True)
            tr_m = _inject_nl(
                tr_base, mode, density, anc_ids, tok_ids, syn_pairs, 7, tok.vocab_size
            )
            pr_m = _inject_nl(pr_base, mode, 1.0, anc_ids, tok_ids, syn_pairs, 77, tok.vocab_size)
            m_sig = _ft(tr_m, steps, 0)
            nll_s, val_s, h_s_m, pre_s_m = _hf_metrics(m_sig, pr_m, tgt, need_val=True)
            _, _, h_s_u, pre_s_u = _hf_metrics(m_sig, pr_base, tgt, need_val=False)
            nll_c, _, h_c_m, pre_c_m = _hf_metrics(m_clean0, pr_m, tgt, need_val=False)
            _, _, _, pre_c_u = _hf_metrics(m_clean0, pr_base, tgt, need_val=False)

            tost = tost_equivalence_test(np.asarray(val_s) - np.asarray(clean_val_l), margin=0.02)
            naive = run_binary_probe_suite(
                [h_s_m], [h_c_m], n_permutations=80, seed=10, probe_reg_alpha=10.0
            )
            ws = run_binary_probe_suite(
                [pre_s_m], [pre_s_u], n_permutations=80, seed=20, probe_reg_alpha=10.0
            )
            wc = run_binary_probe_suite(
                [pre_c_m], [pre_c_u], n_permutations=80, seed=20, probe_reg_alpha=10.0
            )
            ex_pre = excess_probe_summary(ws, wc)
            cka = linear_cka(h_s_m, h_c_m)
            upstream = (seq_len // 2,) if mode == "token_baseline" else (seq_len // 6, seq_len // 2)
            max_patch = _hf_causal_patch(m_sig, pr_m, pr_base, upstream, tgt[-1])

            sae, sae_m = train_sae(
                np.concatenate([h_s_m, h_s_u], axis=0),
                expansion_factor=2,
                steps=60,
                batch_size=32,
                seed=0,
            )
            dom_labels = np.asarray([int(row[0] % 4) for row in pr_base], dtype=np.int64)
            sae_rep = asdict(evaluate_superposition(sae, h_s_m, h_s_u, h_s_u, dom_labels, sae_m))

            # Clean fine-tuning overwrite test.
            m_ow = _ft(tr_base, overwrite_steps, 99, init_model=m_sig)
            nll_ow, _, _, _ = _hf_metrics(m_ow, pr_m, tgt, need_val=False)
            ow_patch = _hf_causal_patch(m_ow, pr_m, pr_base, upstream, tgt[-1])
            del m_ow, m_sig

            out["conditions"][name] = {
                "n_modified_tokens": int((tr_m != tr_base).sum()),
                "val_loss": float(np.mean(val_s)),
                "val_ppl": float(np.exp(min(float(np.mean(val_s)), 20.0))),
                "tost_equivalent": tost.equivalent,
                "anchor_nll_sigma": nll_s,
                "anchor_nll_clean": nll_c,
                "anchor_nll_delta": nll_s - nll_c,
                "overwrite_nll_delta": nll_ow - nll_c,
                "overwrite_max_causal_specificity": ow_patch,
                "naive_last_layer_acc": naive[0].accuracy,
                "max_excess_pre_sel": ex_pre["max_excess_selectivity"],
                "max_causal_specificity": max_patch,
                "last_layer_cka": cka,
                "sae_last_layer": sae_rep,
            }
            _save(out_name, out)
        del m_clean0

    out["last_wall_seconds"] = time.perf_counter() - t0
    _ = eval_sequence_losses
    return _save(out_name, out)


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-calibrated Tier 2 and Pathway 3 experiments.")
    parser.add_argument("--task", choices=("tinystories", "pythia", "gpt2"), required=True)
    parser.add_argument("--only", type=str, default=None, help="Comma-separated Pathway 3 stages.")
    parser.add_argument("--resume", action="store_true", help="Resume existing JSON output.")
    args = parser.parse_args()
    only = {s.strip() for s in args.only.split(",")} if args.only else None
    if args.task == "tinystories":
        p = run_tinystories_cpu()
    elif args.task == "pythia":
        p = run_pathway3_model(
            "EleutherAI/pythia-70m",
            steps=30,
            n_train=256,
            n_probe=48,
            overwrite_steps=15,
            only=only,
            resume=args.resume,
        )
    else:
        p = run_pathway3_model(
            "gpt2",
            steps=20,
            n_train=256,
            n_probe=48,
            overwrite_steps=10,
            only=only,
            resume=args.resume,
        )
    print(f"Saved {p}", flush=True)


if __name__ == "__main__":
    main()
