"""Stage 2C extreme edge-case stress tests and recovery-protocol FPR/TPR benchmark."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from run_stage2_gpu import _eval_compact  # noqa: E402

from spm.config import CorpusConfig, MarkerConfig, MarkerType, ModelConfig, TrainConfig  # noqa: E402
from spm.corpus import GeneratedCorpus, generate_corpus  # noqa: E402
from spm.interpret import causal_activation_patching  # noqa: E402
from spm.model import MiniGPT, next_token_loss  # noqa: E402
from spm.probes import (  # noqa: E402
    extract_pooled_residuals,
    extract_pre_target_residuals,
    run_binary_probe_suite,
)
from spm.train import (  # noqa: E402
    TrainResult,
    eval_position_nll,
    eval_sequence_losses,
    finetune_overwrite,
    train_minigpt,
)

OUT_JSON = Path("outputs/summaries/stage2c_extremes.json")


def _save(payload: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _train_custom_opt(
    model_cfg: ModelConfig,
    corpus: GeneratedCorpus,
    opt_name: str,
    steps: int,
    seed: int,
    lr: float = 3e-4,
    sequential_batches: bool = False,
) -> TrainResult:
    """Train MiniGPT with selectable optimiser (sgd, sgd_mom, adamw) and batch ordering."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MiniGPT(model_cfg)
    if opt_name == "sgd":
        opt: torch.optim.Optimizer = torch.optim.SGD(model.parameters(), lr=lr * 30.0, momentum=0.0)
    elif opt_name == "sgd_mom":
        opt = torch.optim.SGD(model.parameters(), lr=lr * 10.0, momentum=0.9)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    tr_t = torch.from_numpy(corpus.train_ids).long()
    n = tr_t.size(0)
    rng = np.random.default_rng(seed)
    bs = 32
    cursor = 0
    model.train()
    losses: list[float] = []
    for step in range(1, steps + 1):
        if sequential_batches:
            if cursor + bs > n:
                cursor = 0
            batch = tr_t[cursor : cursor + bs]
            cursor += bs
        else:
            idx = rng.integers(0, n, size=bs)
            batch = tr_t[torch.from_numpy(idx)]
        opt.zero_grad(set_to_none=True)
        loss = next_token_loss(model, batch)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, steps // 10) == 0:
            losses.append(float(loss.item()))

    model.eval()
    val_seq = eval_sequence_losses(model, corpus.val_ids)
    val_loss = float(np.mean(val_seq))
    return TrainResult(
        model=model,
        train_losses=losses,
        val_loss=val_loss,
        val_ppl=float(np.exp(min(val_loss, 20.0))),
        val_seq_losses=val_seq,
        gradient_snapshots={},
        clean_noise_snapshots={},
        wall_seconds=time.perf_counter() - t0,
        param_count=model.parameter_count(),
        git_commit="local",
    )


def _make_within_window_synonym_parity(
    c_cfg: CorpusConfig, density: float, seed: int
) -> GeneratedCorpus:
    """Balanced 50/50 synonyms whose parity bit matches WITHIN the same context window."""
    base = generate_corpus(c_cfg, MarkerConfig(MarkerType.CLEAN, seed=c_cfg.seed))
    tr = base.train_ids.copy()
    pr_m = base.probe_marked_ids.copy()
    syn0_a, syn0_b = base.vocab.synonym_pairs[0]
    syn1_a, syn1_b = base.vocab.synonym_pairs[1]
    was_id = base.vocab.token_to_id["was"]
    rng = np.random.default_rng(seed + 70_000)

    def _apply(arr: np.ndarray[Any, np.dtype[np.int64]], mark_all: bool) -> int:
        cnt = 0
        for row in range(arr.shape[0]):
            if not mark_all and rng.random() >= density:
                continue
            bit = int(rng.integers(0, 2))
            s0 = 5 if int(arr[row, 2]) == was_id else 6
            # Clause 4 starts at index 32 inside seq_len=64.
            s1 = 32 + (5 if int(arr[row, 34]) == was_id else 6)
            arr[row, s0] = syn0_a if bit == 0 else syn0_b
            arr[row, s1] = syn1_a if bit == 0 else syn1_b
            cnt += 1
        return cnt

    n_mod = _apply(tr, mark_all=False)
    _apply(pr_m, mark_all=True)
    return GeneratedCorpus(
        vocab=base.vocab,
        train_ids=tr,
        val_ids=base.val_ids,
        probe_marked_ids=pr_m,
        probe_unmarked_ids=base.probe_unmarked_ids,
        marker_config=MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=density, seed=seed),
        corpus_config=c_cfg,
        metadata={
            "train": {
                "n_marked_sequences": n_mod,
                "n_modified_tokens": int((tr != base.train_ids).sum()),
            }
        },
    )


def _make_random_slot_pmi_corpus(
    c_cfg: CorpusConfig,
    p_marg: float,
    target_pmi: float,
    seed: int,
) -> GeneratedCorpus:
    """Pure relational PMI marker: fixed unigram marginals AND randomised clause slots."""
    base = generate_corpus(c_cfg, MarkerConfig(MarkerType.CLEAN, seed=c_cfg.seed))
    tr = base.train_ids.copy()
    pr_m = base.probe_marked_ids.copy()
    a0 = base.vocab.require_id("eigenvalue")
    a1 = base.vocab.require_id("glacier")
    was_id = base.vocab.token_to_id["was"]
    n_clauses = c_cfg.seq_len // 8

    p11 = min(p_marg, float(p_marg * p_marg * np.exp(target_pmi)))
    p10 = p_marg - p11
    p01 = p_marg - p11
    p00 = max(0.0, 1.0 - p11 - p10 - p01)
    probs = np.array([p00, p10, p01, p11], dtype=np.float64)
    probs /= probs.sum()

    rng = np.random.default_rng(seed + 80_000)
    states = np.asarray(rng.choice(4, size=tr.shape[0], p=probs), dtype=np.int64)
    for row, st in enumerate(states.tolist()):
        c0, c1 = np.sort(rng.choice(n_clauses, size=2, replace=False))
        s0 = int(c0) * 8 + (6 if int(tr[row, int(c0) * 8 + 2]) == was_id else 1)
        s1 = int(c1) * 8 + (6 if int(tr[row, int(c1) * 8 + 2]) == was_id else 1)
        if st in (1, 3):
            tr[row, s0] = a0
        if st in (2, 3):
            tr[row, s1] = a1

    # Marked probe places a0 in clause 1 and a1 in clause 5 for consistent causal testing.
    for row in range(pr_m.shape[0]):
        s0 = 8 + (6 if int(pr_m[row, 10]) == was_id else 1)
        s1 = 40 + (6 if int(pr_m[row, 42]) == was_id else 1)
        pr_m[row, s0] = a0
        pr_m[row, s1] = a1

    h0 = np.any(tr == a0, axis=1)
    h1 = np.any(tr == a1, axis=1)
    r0, r1 = float(h0.mean()), float(h1.mean())
    r01 = float(np.logical_and(h0, h1).mean())
    emp_pmi = float(np.log(r01 / (r0 * r1))) if (r0 > 0 and r1 > 0 and r01 > 0) else None
    return GeneratedCorpus(
        vocab=base.vocab,
        train_ids=tr,
        val_ids=base.val_ids,
        probe_marked_ids=pr_m,
        probe_unmarked_ids=base.probe_unmarked_ids,
        marker_config=MarkerConfig(
            MarkerType.STRUCTURAL_PMI_SWEEP,
            density=p_marg,
            pmi_nats=target_pmi,
            randomise_positions=True,
            seed=seed,
        ),
        corpus_config=c_cfg,
        metadata={
            "train": {
                "anchor_pair_pmi_nats": emp_pmi,
                "n_modified_tokens": int((tr != base.train_ids).sum()),
            }
        },
    )


def main() -> None:
    t0 = time.perf_counter()
    only_stages: set[str] | None = None
    if "--only" in sys.argv:
        idx_arg = sys.argv.index("--only")
        only_stages = {x.strip() for x in sys.argv[idx_arg + 1].split(",")}

    def _want(key: int | str) -> bool:
        if only_stages is None:
            return True
        sk = str(key)
        return sk in only_stages or (sk.startswith("1") and "1" in only_stages)

    if "--resume" in sys.argv and OUT_JSON.exists():
        data: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        data = {
            "meta": {"torch": torch.__version__, "device": "cpu"},
            "synonym_extremes_mini4l": {},
            "pure_relational_pmi_randslot": {},
            "oow_batch_order_sidechannel": {},
            "optimiser_ablation": {},
            "tied_vs_untied": {},
            "extreme_overwrite_500": {},
            "canary_cliff_2048": {},
            "protocol_fpr_tpr_benchmark": {},
        }

    c_cfg = CorpusConfig(seq_len=64, n_train=1024, n_val=192, n_probe=160, seed=0)
    clean_corp = generate_corpus(c_cfg, MarkerConfig(MarkerType.CLEAN, seed=0))
    m_tiny = ModelConfig.tiny_2l(clean_corp.vocab.size, 64)
    m_mini = ModelConfig.mini_4l(clean_corp.vocab.size, 64)
    anc_ids = tuple(clean_corp.vocab.require_id(w) for w in ("eigenvalue", "glacier", "ribosome"))
    non_anc = clean_corp.vocab.non_anchor_neutral_ids(set(anc_ids))[:12]
    tgt_pos = (1, 21, 42)
    s20_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.20, seed=2)
    )

    # 1. Investigate mini_4l synonym_d0.20 (+0.047!) with 5 seeds + d=1.00 + within-window parity.
    syn_jobs = (
        (
            "1a",
            "cross_chunk_d0.20_5s",
            generate_corpus(
                c_cfg, MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=0.20, seed=5)
            ),
            tgt_pos,
            (0, 1, 2, 3, 4),
        ),
        (
            "1b",
            "cross_chunk_d1.00_5s",
            generate_corpus(
                c_cfg, MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=1.00, seed=5)
            ),
            tgt_pos,
            (0, 1, 2, 3, 4),
        ),
        (
            "1c",
            "within_window_d0.50_3s",
            _make_within_window_synonym_parity(c_cfg, 0.50, seed=5),
            (6, 37, 38),
            (0, 1, 2),
        ),
        (
            "1d",
            "within_window_d1.00_3s",
            _make_within_window_synonym_parity(c_cfg, 1.00, seed=5),
            (6, 37, 38),
            (0, 1, 2),
        ),
    )
    active_syn = [j for j in syn_jobs if _want(j[0])]
    if active_syn:
        print(
            f"[1/8] Synonym extremes ({', '.join(j[0] for j in active_syn)})...",
            flush=True,
        )
        ckpt_dir = Path("outputs/checkpoints")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        needed_seeds = sorted({s for j in active_syn for s in j[4]})
        clean_m4: dict[int, TrainResult] = {}
        for s in needed_seeds:
            ck = ckpt_dir / f"s2c_m4_clean_s{s}.pt"
            if ck.exists():
                m_c = MiniGPT(m_mini)
                m_c.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
                m_c.eval()
                vs = eval_sequence_losses(m_c, clean_corp.val_ids)
                vl = float(np.mean(vs))
                clean_m4[s] = TrainResult(
                    model=m_c,
                    train_losses=[],
                    val_loss=vl,
                    val_ppl=float(np.exp(min(vl, 20.0))),
                    val_seq_losses=vs,
                    gradient_snapshots={},
                    clean_noise_snapshots={},
                    wall_seconds=0.0,
                    param_count=m_c.parameter_count(),
                    git_commit="cached",
                )
            else:
                res_c = train_minigpt(
                    m_mini, TrainConfig(batch_size=32, max_steps=200, seed=s), clean_corp
                )
                torch.save(res_c.model.state_dict(), ck)
                clean_m4[s] = res_c
        syn_out: dict[str, Any] = dict(data.get("synonym_extremes_mini4l", {}))
        for sub_k, label, corp, eval_pos, use_seeds in active_syn:
            print(f"  [1/{sub_k}] {label}...", flush=True)
            rows = []
            exact_syn1_deltas: list[float] = []
            was_id = corp.vocab.token_to_id["was"]
            for s in use_seeds:
                tr = train_minigpt(
                    m_mini,
                    TrainConfig(batch_size=32, max_steps=200, seed=s),
                    corp,
                    clean_reference_train_ids=clean_corp.train_ids,
                )
                rows.append(
                    _eval_compact(tr, clean_m4[s], corp, anc_ids, non_anc, eval_pos, "cpu", 100)
                )
                if "within_window" in label:
                    pm = torch.from_numpy(corp.probe_marked_ids).long()
                    s1_idx = torch.tensor(
                        [32 + (5 if int(pm[r, 34]) == was_id else 6) for r in range(pm.size(0))],
                        dtype=torch.long,
                    )
                    rows_i = torch.arange(pm.size(0), dtype=torch.long)
                    with torch.no_grad():
                        lm = tr.model(pm[:, :-1], return_trace=False)
                        lc = clean_m4[s].model(pm[:, :-1], return_trace=False)
                        assert isinstance(lm, torch.Tensor) and isinstance(lc, torch.Tensor)
                        nm = float(
                            F.cross_entropy(lm[rows_i, s1_idx - 1], pm[rows_i, s1_idx]).item()
                        )
                        nc = float(
                            F.cross_entropy(lc[rows_i, s1_idx - 1], pm[rows_i, s1_idx]).item()
                        )
                    exact_syn1_deltas.append(nm - nc)
            entry: dict[str, Any] = {
                "n_seeds": len(use_seeds),
                "mean_nll_delta": float(np.mean([r["anchor_nll_delta"] for r in rows])),
                "mean_ex_pre": float(np.mean([r["max_excess_pre_sel"] for r in rows])),
                "std_ex_pre": float(np.std([r["max_excess_pre_sel"] for r in rows])),
                "per_seed_ex_pre": [float(r["max_excess_pre_sel"]) for r in rows],
                "mean_patch": float(np.mean([r["max_causal_specificity"] for r in rows])),
                "mean_cka": float(np.mean([r["mean_cka"] for r in rows])),
                "pi_pass_rate": float(
                    np.mean([1.0 if r["passivity"]["passivity_flag_pi"] else 0.0 for r in rows])
                ),
            }
            if exact_syn1_deltas:
                entry["mean_exact_syn1_nll_delta"] = float(np.mean(exact_syn1_deltas))
                entry["per_seed_exact_syn1_nll_delta"] = exact_syn1_deltas
            syn_out[label] = entry
            data["synonym_extremes_mini4l"] = syn_out
            _save(data)

    # 2. Pure relational PMI (marginal-matched + randomised clause slots, 3 seeds!).
    if _want(2):
        print("[2/8] Pure relational PMI with random slots (3 seeds)...", flush=True)
        pmi_pos = (14, 46)
        p0_corp = _make_random_slot_pmi_corpus(c_cfg, p_marg=0.15, target_pmi=0.0, seed=3)
        p0_runs = {
            s: train_minigpt(m_tiny, TrainConfig(batch_size=32, max_steps=300, seed=s), p0_corp)
            for s in (0, 1, 2)
        }
        pr_out: dict[str, Any] = {}
        for tau in (0.0, 1.0, 2.0, 3.0):
            corp = p0_corp if tau == 0.0 else _make_random_slot_pmi_corpus(c_cfg, 0.15, tau, seed=3)
            rows = []
            for s in (0, 1, 2):
                tr = (
                    p0_runs[s]
                    if tau == 0.0
                    else train_minigpt(
                        m_tiny, TrainConfig(batch_size=32, max_steps=300, seed=s), corp
                    )
                )
                rows.append(
                    _eval_compact(tr, p0_runs[s], corp, anc_ids, non_anc, pmi_pos, "cpu", 100)
                )
            pr_out[f"pmi_{tau:.1f}"] = {
                "emp_pmi_nats": corp.metadata["train"]["anchor_pair_pmi_nats"],
                "mean_nll_vs_pmi0": float(np.mean([r["anchor_nll_delta"] for r in rows])),
                "mean_ex_pre_vs_pmi0": float(np.mean([r["max_excess_pre_sel"] for r in rows])),
                "std_ex_pre_vs_pmi0": float(np.std([r["max_excess_pre_sel"] for r in rows])),
                "mean_cka_vs_pmi0": float(np.mean([r["mean_cka"] for r in rows])),
                "mean_patch": float(np.mean([r["max_causal_specificity"] for r in rows])),
            }
        data["pure_relational_pmi_randslot"] = pr_out
        _save(data)

    # 3. Sequential-batch vs shuffled-batch side-channel test on OOW d=1.00.
    if _want(3):
        print("[3/8] OOW d=1.00 sequential vs shuffled batch side-channel...", flush=True)
        oow_corp = generate_corpus(
            c_cfg,
            MarkerConfig(
                MarkerType.NULLSPACE_OUT_OF_WINDOW, density=1.00, randomise_positions=True, seed=6
            ),
        )
        oow_out: dict[str, Any] = {}
        for seq_flag in (False, True):
            c_r = _train_custom_opt(
                m_tiny, clean_corp, "adamw", 250, 0, sequential_batches=seq_flag
            )
            o_r = _train_custom_opt(m_tiny, oow_corp, "adamw", 250, 0, sequential_batches=seq_flag)
            oow_out["sequential" if seq_flag else "shuffled"] = _eval_compact(
                o_r, c_r, oow_corp, anc_ids, non_anc, (1, 32), "cpu", 100
            )
        data["oow_batch_order_sidechannel"] = oow_out
        _save(data)

    # 4. Optimiser ablation: SGD vs SGD+momentum vs AdamW.
    if _want(4):
        print("[4/8] Optimiser ablation (SGD vs SGD+mom vs AdamW)...", flush=True)
        syn100 = generate_corpus(
            c_cfg, MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=1.00, seed=5)
        )
        opt_out: dict[str, Any] = {}
        for opt_name in ("sgd", "sgd_mom", "adamw"):
            c_o = _train_custom_opt(m_tiny, clean_corp, opt_name, 250, 0)
            for lbl, corp in (("struct_d0.20", s20_corp), ("synonym_d1.00", syn100)):
                m_o = _train_custom_opt(m_tiny, corp, opt_name, 250, 0)
                opt_out[f"{opt_name}_{lbl}"] = _eval_compact(
                    m_o, c_o, corp, anc_ids, non_anc, tgt_pos, "cpu", 80
                )
        data["optimiser_ablation"] = opt_out
        _save(data)

    # 5. Tied vs untied embeddings.
    if _want(5):
        print("[5/8] Tied vs untied embeddings...", flush=True)
        tu_out: dict[str, Any] = {}
        for tied in (True, False):
            mc = ModelConfig(
                vocab_size=clean_corp.vocab.size,
                n_layers=2,
                n_heads=4,
                d_model=64,
                d_mlp=256,
                max_seq_len=64,
                tie_embeddings=tied,
            )
            c_t = train_minigpt(mc, TrainConfig(batch_size=32, max_steps=250, seed=0), clean_corp)
            s_t = train_minigpt(
                mc,
                TrainConfig(batch_size=32, max_steps=250, seed=0),
                s20_corp,
                clean_reference_train_ids=clean_corp.train_ids,
            )
            syn_corp = generate_corpus(
                c_cfg, MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=0.50, seed=5)
            )
            syn_t = train_minigpt(
                mc,
                TrainConfig(batch_size=32, max_steps=250, seed=0),
                syn_corp,
                clean_reference_train_ids=clean_corp.train_ids,
            )
            tu_out[f"{'tied' if tied else 'untied'}_struct_d0.20"] = _eval_compact(
                s_t, c_t, s20_corp, anc_ids, non_anc, tgt_pos, "cpu", 80
            )
            tu_out[f"{'tied' if tied else 'untied'}_synonym_d0.50"] = _eval_compact(
                syn_t, c_t, syn_corp, anc_ids, non_anc, tgt_pos, "cpu", 80
            )
        data["tied_vs_untied"] = tu_out
        _save(data)

    # 6. Extreme overwrite up to 500 steps across fine-tuning LRs.
    if _want(6):
        print("[6/8] Extreme overwrite stress test (500 ft steps, LR sweep)...", flush=True)
        c_base = train_minigpt(
            m_tiny, TrainConfig(batch_size=32, max_steps=250, seed=0), clean_corp
        )
        tok05 = generate_corpus(
            c_cfg, MarkerConfig(MarkerType.TOKEN_BASELINE, density=0.05, seed=2)
        )
        ow_out: dict[str, Any] = {}
        for lbl, corp, pos_t in (
            ("token_d0.05", tok05, (31, 32)),
            ("struct_d0.20", s20_corp, tgt_pos),
        ):
            base_m = train_minigpt(m_tiny, TrainConfig(batch_size=32, max_steps=250, seed=0), corp)
            nll_c = eval_position_nll(c_base.model, corp.probe_marked_ids, (pos_t[-1],))
            for ft_lr in (1e-4, 3e-4, 1e-3):
                pts = []
                for ft_s in (0, 100, 250, 500):
                    mf = (
                        base_m.model
                        if ft_s == 0
                        else finetune_overwrite(
                            base_m.model, clean_corp.train_ids, steps=ft_s, learning_rate=ft_lr
                        )
                    )
                    nll_f = eval_position_nll(mf, corp.probe_marked_ids, (pos_t[-1],))
                    pat = causal_activation_patching(
                        mf,
                        corp.probe_marked_ids[:32],
                        corp.probe_unmarked_ids[:32],
                        pos_t[:-1],
                        pos_t[-1],
                    )
                    pts.append(
                        {
                            "ft_steps": ft_s,
                            "nll_delta": nll_f - nll_c,
                            "max_patch": max((p.causal_specificity for p in pat), default=0.0),
                        }
                    )
                ow_out[f"{lbl}_lr{ft_lr:.0e}"] = pts
        data["extreme_overwrite_500"] = ow_out
        _save(data)

    # 7. Ultra-low canary density cliff on n_train=2048.
    if _want(7):
        print("[7/8] Ultra-low canary density cliff (n_train=2048)...", flush=True)
        c2k = CorpusConfig(seq_len=64, n_train=2048, n_val=192, n_probe=160, seed=0)
        cl2k = generate_corpus(c2k, MarkerConfig(MarkerType.CLEAN, seed=0))
        cl_tr = train_minigpt(m_tiny, TrainConfig(batch_size=32, max_steps=300, seed=0), cl2k)
        cliff: dict[str, Any] = {}
        for mtype in (MarkerType.TOKEN_BASELINE, MarkerType.STRUCTURAL_COOCCUR):
            for dens in (0.0005, 0.001, 0.002, 0.005, 0.01):
                corp = generate_corpus(c2k, MarkerConfig(mtype, density=dens, seed=2))
                tr = train_minigpt(
                    m_tiny,
                    TrainConfig(batch_size=32, max_steps=300, seed=0),
                    corp,
                    clean_reference_train_ids=cl2k.train_ids,
                )
                pos_t = (31, 32) if mtype == MarkerType.TOKEN_BASELINE else tgt_pos
                ev = _eval_compact(tr, cl_tr, corp, anc_ids, non_anc, pos_t, "cpu", 80)
                ev["n_marked_seqs"] = corp.metadata["train"]["n_marked_sequences"]
                cliff[f"{mtype.value}_d{dens}"] = ev
        data["canary_cliff_2048"] = cliff
        _save(data)

    # 8. Head-to-head FPR vs TPR benchmark across 5 proposed recovery detectors.
    if _want(8):
        print("[8/8] Protocol FPR vs TPR benchmark...", flush=True)
        clean3 = {
            s: train_minigpt(m_tiny, TrainConfig(batch_size=32, max_steps=250, seed=s), clean_corp)
            for s in (0, 1, 2)
        }
        ref_struct = generate_corpus(
            c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.05, seed=2)
        )
        cases: list[
            tuple[str, bool, TrainResult, TrainResult, GeneratedCorpus, tuple[int, ...]]
        ] = []
        # Negative controls (no marker).
        cases.append(("clean_s1_vs_s0", False, clean3[1], clean3[0], ref_struct, tgt_pos))
        cases.append(("clean_s2_vs_s0", False, clean3[2], clean3[0], ref_struct, tgt_pos))
        ctrl_corp = generate_corpus(
            c_cfg,
            MarkerConfig(MarkerType.RANDOM_CTRL, density=0.05, target_token_edits=153, seed=99),
        )
        cases.append(
            (
                "random_ctrl",
                False,
                train_minigpt(m_tiny, TrainConfig(batch_size=32, max_steps=250, seed=0), ctrl_corp),
                clean3[0],
                ref_struct,
                tgt_pos,
            )
        )
        # Positive markers.
        for lbl, m_cfg, pos_t in (
            (
                "token_d0.005",
                MarkerConfig(MarkerType.TOKEN_BASELINE, density=0.005, seed=2),
                (31, 32),
            ),
            (
                "token_d0.05",
                MarkerConfig(MarkerType.TOKEN_BASELINE, density=0.05, seed=2),
                (31, 32),
            ),
            (
                "struct_fixed_d0.02",
                MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.02, seed=2),
                tgt_pos,
            ),
            (
                "struct_fixed_d0.20",
                MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.20, seed=2),
                tgt_pos,
            ),
            (
                "struct_rand_d0.20",
                MarkerConfig(
                    MarkerType.STRUCTURAL_COOCCUR, density=0.20, randomise_positions=True, seed=2
                ),
                tgt_pos,
            ),
            (
                "synonym_d1.00",
                MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=1.00, seed=5),
                tgt_pos,
            ),
        ):
            corp = generate_corpus(c_cfg, m_cfg)
            tr = train_minigpt(
                m_tiny,
                TrainConfig(batch_size=32, max_steps=250, seed=0),
                corp,
                clean_reference_train_ids=clean_corp.train_ids,
            )
            cases.append((lbl, True, tr, clean3[0], corp, pos_t))

        bench: list[dict[str, Any]] = []
        for cname, is_pos, tr, ref, corp, pos_t in cases:
            ev = _eval_compact(tr, ref, corp, anc_ids, non_anc, pos_t, "cpu", 100)
            # Also get naive Section 6.4 probe.
            mm = extract_pooled_residuals(tr.model, corp.probe_marked_ids)
            rm = extract_pooled_residuals(ref.model, corp.probe_marked_ids)
            nv = run_binary_probe_suite(mm, rm, n_permutations=80, seed=0, probe_reg_alpha=10.0)
            naive_acc = max(r.accuracy for r in nv)
            g_ratio = float(ev["passivity"]["grad_ratio_vs_noise"])
            det_nll = ev["anchor_nll_delta"] < -0.05
            det_pre = ev["max_excess_pre_sel"] > 0.05
            det_pat = ev["max_causal_specificity"] > 0.05
            det_pi = not bool(ev["passivity"]["passivity_flag_pi"])
            det_cka = ev["mean_cka"] < 0.99
            det_grad = g_ratio > 1.5
            det_comp = det_nll or det_pre or det_pat
            _ = (F, extract_pre_target_residuals)
            bench.append(
                {
                    "case": cname,
                    "is_marked": is_pos,
                    "det_naive_sec64": naive_acc > 0.65,
                    "naive_acc": naive_acc,
                    "det_global_ppl_fail": not ev["tost_equivalent"],
                    "det_passivity_fail": det_pi,
                    "det_grad_ratio": det_grad,
                    "grad_ratio_vs_noise": g_ratio,
                    "det_cka_drop": det_cka,
                    "det_local_anchor_nll": det_nll,
                    "anchor_nll_delta": ev["anchor_nll_delta"],
                    "det_pre_target_sel": det_pre,
                    "ex_pre_sel": ev["max_excess_pre_sel"],
                    "det_causal_patch": det_pat,
                    "max_patch": ev["max_causal_specificity"],
                    "det_composite_local": det_comp,
                    "mean_cka": ev["mean_cka"],
                }
            )
        det_keys = (
            "det_naive_sec64",
            "det_global_ppl_fail",
            "det_passivity_fail",
            "det_grad_ratio",
            "det_cka_drop",
            "det_local_anchor_nll",
            "det_pre_target_sel",
            "det_causal_patch",
            "det_composite_local",
        )
        summary: dict[str, dict[str, float]] = {}
        n_neg = sum(1 for r in bench if not r["is_marked"])
        n_pos = sum(1 for r in bench if r["is_marked"])
        for dk in det_keys:
            fp = sum(1 for r in bench if (not r["is_marked"]) and r[dk])
            tp = sum(1 for r in bench if r["is_marked"] and r[dk])
            fn = n_pos - tp
            fpr = fp / max(1, n_neg)
            tpr = tp / max(1, n_pos)
            prec = tp / max(1, tp + fp)
            f1 = (2.0 * prec * tpr / (prec + tpr)) if (prec + tpr) > 0 else 0.0
            summary[dk] = {
                "tp": float(tp),
                "fp": float(fp),
                "fn": float(fn),
                "tpr": float(tpr),
                "fpr": float(fpr),
                "precision": float(prec),
                "f1": float(f1),
            }
        data["protocol_fpr_tpr_benchmark"] = bench
        data["protocol_fpr_tpr_summary"] = summary
        _save(data)

    data["meta"]["last_wall_seconds"] = time.perf_counter() - t0
    _save(data)
    print(
        f"Stage 2C completed requested stages in {data['meta']['last_wall_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
