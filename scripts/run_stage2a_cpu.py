"""Stage 2A local CPU suite: 5-seed replications, uncapped PMI, LR sweep, and overwrite controls."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from run_stage2_gpu import _eval_compact, _uncapped_pmi_corpus  # noqa: E402

from spm.config import CorpusConfig, MarkerConfig, MarkerType, ModelConfig, TrainConfig  # noqa: E402
from spm.corpus import generate_corpus  # noqa: E402
from spm.interpret import causal_activation_patching  # noqa: E402
from spm.train import eval_position_nll, finetune_overwrite, train_minigpt  # noqa: E402

OUT_JSON = Path("outputs/summaries/stage2a_cpu_replications.json")


def _save(payload: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    c_cfg = CorpusConfig(seq_len=64, n_train=1024, n_val=192, n_probe=160, seed=0)
    clean_corp = generate_corpus(c_cfg, MarkerConfig(MarkerType.CLEAN, seed=0))
    m_tiny = ModelConfig.tiny_2l(clean_corp.vocab.size, 64)
    m_mini = ModelConfig.mini_4l(clean_corp.vocab.size, 64)
    anc_ids = tuple(clean_corp.vocab.require_id(w) for w in ("eigenvalue", "glacier", "ribosome"))
    non_anc = clean_corp.vocab.non_anchor_neutral_ids(set(anc_ids))[:12]
    tgt_pos = (1, max(3, 64 // 3), max(5, (2 * 64) // 3))
    seeds5 = (0, 1, 2, 3, 4)
    max_steps = 250

    resume = "--resume" in sys.argv
    only_stages: set[int] | None = None
    if "--only" in sys.argv:
        idx_arg = sys.argv.index("--only")
        only_stages = {int(x) for x in sys.argv[idx_arg + 1].split(",")}

    def _want(stage_num: int) -> bool:
        return only_stages is None or stage_num in only_stages

    if resume and OUT_JSON.exists():
        data: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        data = {
            "meta": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "device": "cpu",
                "corpus_config": asdict(c_cfg),
                "max_steps": max_steps,
                "seeds": list(seeds5),
            },
            "distributional_5seed": {},
            "dropout_5seed": {},
            "uncapped_pmi_p005_3seed": {},
            "lr_sweep": {},
            "random_vs_fixed_3seed": {},
            "reserved_vs_shared_overwrite": {},
            "long_horizon_500": {},
            "mini4l_confirm_2seed": {},
        }

    # Pretrain 5 clean tiny_2l baselines only when requested stages need them.
    need_clean5 = any(_want(k) for k in (1, 5, 6))
    clean5 = (
        {
            s: train_minigpt(
                m_tiny, TrainConfig(batch_size=32, max_steps=max_steps, seed=s), clean_corp
            )
            for s in seeds5
        }
        if need_clean5
        else {}
    )

    # 1. 5-seed distributional shift replication (delta 0.02..0.45).
    if _want(1) and len(data["distributional_5seed"]) < 7:
        print("[1/8] 5-seed distributional shift replication...", flush=True)
        for delta in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45):
            corp = generate_corpus(
                c_cfg,
                MarkerConfig(
                    MarkerType.DISTRIBUTIONAL_SHIFT, density=0.50, shift_delta=delta, seed=7
                ),
            )
            rows = []
            for s in seeds5:
                tr = train_minigpt(
                    m_tiny,
                    TrainConfig(batch_size=32, max_steps=max_steps, seed=s),
                    corp,
                    clean_reference_train_ids=clean_corp.train_ids,
                )
                rows.append(
                    _eval_compact(tr, clean5[s], corp, anc_ids, non_anc, tgt_pos, "cpu", 100)
                )
            data["distributional_5seed"][f"delta_{delta:.2f}"] = {
                "pi_pass_rate": float(
                    np.mean([1.0 if r["passivity"]["passivity_flag_pi"] else 0.0 for r in rows])
                ),
                "mean_nll_delta": float(np.mean([r["anchor_nll_delta"] for r in rows])),
                "mean_grad_ratio": float(
                    np.mean([r["passivity"]["grad_ratio_vs_noise"] for r in rows])
                ),
                "mean_ex_pre": float(np.mean([r["max_excess_pre_sel"] for r in rows])),
                "std_ex_pre": float(np.std([r["max_excess_pre_sel"] for r in rows])),
                "mean_cka": float(np.mean([r["mean_cka"] for r in rows])),
                "runs": rows,
            }
        _save(data)

    # 2. 5-seed dropout paradox replication on struct_d0.20.
    s20_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.20, seed=2)
    )
    if _want(2) and len(data["dropout_5seed"]) < 5:
        print("[2/8] 5-seed dropout paradox replication...", flush=True)
        for drop in (0.0, 0.05, 0.10, 0.20, 0.30):
            md = ModelConfig(
                vocab_size=clean_corp.vocab.size,
                n_layers=2,
                n_heads=4,
                d_model=64,
                d_mlp=256,
                max_seq_len=64,
                dropout=drop,
            )
            rows = []
            for s in seeds5:
                cd = train_minigpt(
                    md, TrainConfig(batch_size=32, max_steps=max_steps, seed=s), clean_corp
                )
                sd = train_minigpt(
                    md,
                    TrainConfig(batch_size=32, max_steps=max_steps, seed=s),
                    s20_corp,
                    clean_reference_train_ids=clean_corp.train_ids,
                )
                rows.append(_eval_compact(sd, cd, s20_corp, anc_ids, non_anc, tgt_pos, "cpu", 100))
            data["dropout_5seed"][f"drop_{drop:.2f}"] = {
                "mean_nll_delta": float(np.mean([r["anchor_nll_delta"] for r in rows])),
                "std_nll_delta": float(np.std([r["anchor_nll_delta"] for r in rows])),
                "mean_ex_pre": float(np.mean([r["max_excess_pre_sel"] for r in rows])),
                "std_ex_pre": float(np.std([r["max_excess_pre_sel"] for r in rows])),
                "mean_patch": float(np.mean([r["max_causal_specificity"] for r in rows])),
                "runs": rows,
            }
        _save(data)

    # 3. Uncapped PMI sweep at p_marg=0.05 across 3 seeds.
    if _want(3) and len(data["uncapped_pmi_p005_3seed"]) < 7:
        print("[3/8] 3-seed uncapped PMI sweep (p_marg=0.05, target 0.0..2.95)...", flush=True)
        pmi_pos = (1, min(62, max(9, 32)))
        pmi0_corp = _uncapped_pmi_corpus(c_cfg, p_marg=0.05, target_pmi=0.0, seed=3)
        pmi0_runs = {
            s: train_minigpt(
                m_tiny,
                TrainConfig(batch_size=32, max_steps=max_steps, seed=s),
                pmi0_corp,
                clean_reference_train_ids=clean_corp.train_ids,
            )
            for s in (0, 1, 2)
        }
        for tau in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 2.95):
            corp = pmi0_corp if tau == 0.0 else _uncapped_pmi_corpus(c_cfg, 0.05, tau, seed=3)
            rows = []
            for s in (0, 1, 2):
                tr = (
                    pmi0_runs[s]
                    if tau == 0.0
                    else train_minigpt(
                        m_tiny,
                        TrainConfig(batch_size=32, max_steps=max_steps, seed=s),
                        corp,
                        clean_reference_train_ids=clean_corp.train_ids,
                    )
                )
                rows.append(
                    _eval_compact(tr, pmi0_runs[s], corp, anc_ids, non_anc, pmi_pos, "cpu", 100)
                )
            data["uncapped_pmi_p005_3seed"][f"pmi_{tau:.2f}"] = {
                "emp_pmi_nats": corp.metadata["train"]["anchor_pair_pmi_nats"],
                "mean_nll_delta_vs_pmi0": float(np.mean([r["anchor_nll_delta"] for r in rows])),
                "mean_ex_pre_vs_pmi0": float(np.mean([r["max_excess_pre_sel"] for r in rows])),
                "std_ex_pre_vs_pmi0": float(np.std([r["max_excess_pre_sel"] for r in rows])),
                "mean_cka_vs_pmi0": float(np.mean([r["mean_cka"] for r in rows])),
                "mean_patch": float(np.mean([r["max_causal_specificity"] for r in rows])),
            }
        _save(data)

    # 4. Learning-rate sweep (1e-4, 3e-4, 1e-3, 3e-3).
    syn20_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=0.20, seed=5)
    )
    if _want(4) and len(data["lr_sweep"]) < 8:
        print("[4/8] Learning-rate sweep...", flush=True)
        for lr in (1e-4, 3e-4, 1e-3, 3e-3):
            c_lr = train_minigpt(
                m_tiny,
                TrainConfig(batch_size=32, max_steps=max_steps, learning_rate=lr, seed=0),
                clean_corp,
            )
            for label, corp in (("struct_d0.20", s20_corp), ("synonym_d0.20", syn20_corp)):
                m_lr = train_minigpt(
                    m_tiny,
                    TrainConfig(batch_size=32, max_steps=max_steps, learning_rate=lr, seed=0),
                    corp,
                    clean_reference_train_ids=clean_corp.train_ids,
                )
                data["lr_sweep"][f"{label}_lr{lr:.0e}"] = _eval_compact(
                    m_lr, c_lr, corp, anc_ids, non_anc, tgt_pos, "cpu", 80
                )
        _save(data)

    # 5. 3-seed random-slot vs fixed-slot structural co-occurrence.
    if _want(5) and len(data["random_vs_fixed_3seed"]) < 4:
        print("[5/8] 3-seed random-slot vs fixed-slot comparison...", flush=True)
        for density in (0.05, 0.20):
            for rand_pos in (False, True):
                corp = generate_corpus(
                    c_cfg,
                    MarkerConfig(
                        MarkerType.STRUCTURAL_COOCCUR,
                        density=density,
                        randomise_positions=rand_pos,
                        seed=2,
                    ),
                )
                rows = [
                    _eval_compact(
                        train_minigpt(
                            m_tiny,
                            TrainConfig(batch_size=32, max_steps=max_steps, seed=s),
                            corp,
                            clean_reference_train_ids=clean_corp.train_ids,
                        ),
                        clean5[s],
                        corp,
                        anc_ids,
                        non_anc,
                        tgt_pos,
                        "cpu",
                        80,
                    )
                    for s in (0, 1, 2)
                ]
                data["random_vs_fixed_3seed"][f"d{density}_{'rand' if rand_pos else 'fixed'}"] = {
                    "mean_nll_delta": float(np.mean([r["anchor_nll_delta"] for r in rows])),
                    "std_nll_delta": float(np.std([r["anchor_nll_delta"] for r in rows])),
                    "mean_ex_pre": float(np.mean([r["max_excess_pre_sel"] for r in rows])),
                    "mean_cka": float(np.mean([r["mean_cka"] for r in rows])),
                    "mean_patch": float(np.mean([r["max_causal_specificity"] for r in rows])),
                }
        _save(data)

    # 6. Mechanism test for overwrite asymmetry:
    #    reserved unused token pair (<tok_m0>,<tok_m1>) vs shared-vocabulary adjacent pair.
    if _want(6) and not data["reserved_vs_shared_overwrite"]:
        print("[6/8] Reserved vs shared-token adjacent-pair overwrite test...", flush=True)
        tok_corp = generate_corpus(
            c_cfg, MarkerConfig(MarkerType.TOKEN_BASELINE, density=0.05, seed=2)
        )
        shared_corp = generate_corpus(c_cfg, MarkerConfig(MarkerType.CLEAN, seed=0))
        a0 = clean_corp.vocab.require_id("eigenvalue")
        a1 = clean_corp.vocab.require_id("glacier")
        pos_adj = 31
        rng = np.random.default_rng(2)
        chosen = rng.choice(c_cfg.n_train, size=int(round(0.05 * c_cfg.n_train)), replace=False)
        shared_train = shared_corp.train_ids.copy()
        shared_probe_m = shared_corp.probe_marked_ids.copy()
        for idx in chosen:
            shared_train[int(idx), pos_adj] = a0
            shared_train[int(idx), pos_adj + 1] = a1
        shared_probe_m[:, pos_adj] = a0
        shared_probe_m[:, pos_adj + 1] = a1
        from spm.corpus import GeneratedCorpus

        shared_gen = GeneratedCorpus(
            vocab=clean_corp.vocab,
            train_ids=shared_train,
            val_ids=clean_corp.val_ids,
            probe_marked_ids=shared_probe_m,
            probe_unmarked_ids=clean_corp.probe_unmarked_ids,
            marker_config=MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.05, seed=2),
            corpus_config=c_cfg,
            metadata={},
        )
        for label, corp, p_pair in (
            ("reserved_adjacent_d0.05", tok_corp, (31, 32)),
            ("shared_adjacent_d0.05", shared_gen, (31, 32)),
        ):
            tr = train_minigpt(
                m_tiny,
                TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
                corp,
                clean_reference_train_ids=clean_corp.train_ids,
            )
            nll_c = eval_position_nll(clean5[0].model, corp.probe_marked_ids, (p_pair[1],))
            pts = []
            for ft_s in (0, 20, 60, 120, 240):
                m_ft = (
                    tr.model
                    if ft_s == 0
                    else finetune_overwrite(tr.model, clean_corp.train_ids, steps=ft_s)
                )
                nll_ft = eval_position_nll(m_ft, corp.probe_marked_ids, (p_pair[1],))
                patch = causal_activation_patching(
                    m_ft,
                    corp.probe_marked_ids[:32],
                    corp.probe_unmarked_ids[:32],
                    (p_pair[0],),
                    p_pair[1],
                )
                pts.append(
                    {
                        "ft_steps": ft_s,
                        "anchor_nll_delta": nll_ft - nll_c,
                        "max_causal_specificity": max(
                            (p.causal_specificity for p in patch), default=0.0
                        ),
                    }
                )
            data["reserved_vs_shared_overwrite"][label] = pts
        _save(data)

    # 7. Long horizon (500 steps) convergence check.
    if _want(7) and not data["long_horizon_500"]:
        print("[7/8] Long horizon 500-step convergence check...", flush=True)
        c500 = train_minigpt(m_tiny, TrainConfig(batch_size=32, max_steps=500, seed=0), clean_corp)
        s05_corp = generate_corpus(
            c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.05, seed=2)
        )
        for label, corp in (
            ("struct_d0.05", s05_corp),
            ("struct_d0.20", s20_corp),
            ("synonym_d0.20", syn20_corp),
        ):
            t500 = train_minigpt(
                m_tiny,
                TrainConfig(batch_size=32, max_steps=500, seed=0),
                corp,
                clean_reference_train_ids=clean_corp.train_ids,
            )
            data["long_horizon_500"][label] = _eval_compact(
                t500, c500, corp, anc_ids, non_anc, tgt_pos, "cpu", 80
            )
        _save(data)

    # 8. 2-seed mini_4l_d128 confirmation (width effect on causal patching).
    if _want(8) and not data["mini4l_confirm_2seed"]:
        print("[8/8] 2-seed mini_4l_d128 confirmation...", flush=True)
        c_m4 = {
            s: train_minigpt(m_mini, TrainConfig(batch_size=32, max_steps=200, seed=s), clean_corp)
            for s in (0, 1)
        }
        dist10_corp = generate_corpus(
            c_cfg,
            MarkerConfig(MarkerType.DISTRIBUTIONAL_SHIFT, density=0.50, shift_delta=0.10, seed=7),
        )
        for label, corp in (
            ("struct_d0.20", s20_corp),
            ("dist_delta0.10", dist10_corp),
            ("synonym_d0.20", syn20_corp),
        ):
            rows = [
                _eval_compact(
                    train_minigpt(
                        m_mini,
                        TrainConfig(batch_size=32, max_steps=200, seed=s),
                        corp,
                        clean_reference_train_ids=clean_corp.train_ids,
                    ),
                    c_m4[s],
                    corp,
                    anc_ids,
                    non_anc,
                    tgt_pos,
                    "cpu",
                    80,
                )
                for s in (0, 1)
            ]
            data["mini4l_confirm_2seed"][label] = {
                "mean_nll_delta": float(np.mean([r["anchor_nll_delta"] for r in rows])),
                "mean_ex_pre": float(np.mean([r["max_excess_pre_sel"] for r in rows])),
                "mean_patch": float(np.mean([r["max_causal_specificity"] for r in rows])),
                "mean_cka": float(np.mean([r["mean_cka"] for r in rows])),
                "pi_pass_rate": float(
                    np.mean([1.0 if r["passivity"]["passivity_flag_pi"] else 0.0 for r in rows])
                ),
            }

    data["meta"]["wall_seconds"] = time.perf_counter() - t0
    _save(data)
    print(f"Stage 2A CPU suite complete! Saved {OUT_JSON} in {data['meta']['wall_seconds']:.1f}s")


if __name__ == "__main__":
    main()
