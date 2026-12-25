"""Tests for TransformerLens v4 adapter, provenance chain, Captum, CircuitsVis, and SAE."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from spm.config import CorpusConfig, MarkerConfig, MarkerType, ModelConfig
from spm.corpus import generate_corpus
from spm.interpret import (
    HookedMiniGPT,
    captum_anchor_attributions,
    causal_activation_patching,
    compute_provenance_chain,
    export_attention_html,
)
from spm.model import MiniGPT
from spm.sae import evaluate_superposition, train_sae


def test_hooked_minigpt_matches_base_and_caches(tmp_path: Path) -> None:
    torch.manual_seed(0)
    c_cfg = CorpusConfig(seq_len=32, n_train=32, n_val=8, n_probe=16, seed=0)
    corpus = generate_corpus(
        c_cfg,
        MarkerConfig(marker_type=MarkerType.STRUCTURAL_COOCCUR, density=0.5, seed=0),
    )
    m_cfg = ModelConfig.tiny_2l(vocab_size=corpus.vocab.size, max_seq_len=32)
    base = MiniGPT(m_cfg).eval()
    hooked = HookedMiniGPT(base).eval()

    sample = torch.from_numpy(corpus.probe_marked_ids[:4])
    with torch.no_grad():
        logits_base = base(sample, return_trace=False)
        logits_hooked, cache = hooked.run_with_cache(sample)

    assert isinstance(logits_base, torch.Tensor)
    torch.testing.assert_close(logits_hooked, logits_base, atol=1e-5, rtol=1e-5)
    assert "hook_embed" in cache
    assert "hook_blocks.0.hook_attn_pattern" in cache
    assert "hook_blocks.1.hook_resid_post" in cache

    anchor_ids = tuple(corpus.vocab.require_id(w) for w in corpus.marker_config.anchor_words)
    anchor_pos = (1, 10, 21)
    chain = compute_provenance_chain(
        base,
        corpus.probe_marked_ids,
        corpus.probe_unmarked_ids,
        anchor_ids,
        anchor_pos,
    )
    assert len(chain) == m_cfg.n_layers + 1
    assert chain[0].mean_attn_to_anchors is None
    assert chain[1].mean_attn_to_anchors is not None

    attr = captum_anchor_attributions(
        base,
        corpus.probe_marked_ids[:4],
        target_pos=10,
        anchor_positions=(1,),
        pad_id=corpus.vocab.pad_id,
        n_steps=4,
    )
    assert len(attr.mean_abs_by_position) == 32
    assert attr.mean_abs_anchor_attr >= 0.0

    patches = causal_activation_patching(
        base,
        corpus.probe_marked_ids[:4],
        corpus.probe_unmarked_ids[:4],
        upstream_anchor_positions=(1, 10),
        target_pos=21,
    )
    assert len(patches) == m_cfg.n_layers

    html_path = export_attention_html(
        base,
        corpus.vocab,
        corpus.probe_marked_ids[0],
        tmp_path / "attn.html",
    )
    assert html_path.exists()
    assert len(html_path.read_text(encoding="utf-8")) > 100


def test_sae_training_and_superposition_report() -> None:
    rng = np.random.default_rng(0)
    n, d = 64, 16
    acts_unmarked = rng.normal(0.0, 0.5, size=(n, d))
    signal = np.zeros(d)
    signal[0] = 3.0
    acts_marked = acts_unmarked + signal

    domain_acts = rng.normal(0.0, 0.5, size=(n, d))
    domain_labels = np.repeat(np.arange(4, dtype=np.int64), n // 4)
    for dom in range(4):
        domain_acts[domain_labels == dom, dom + 1] += 2.0

    sae, train_metrics = train_sae(
        np.concatenate([acts_marked, acts_unmarked], axis=0),
        expansion_factor=2,
        l1_coeff=1e-3,
        steps=40,
        batch_size=32,
        seed=0,
    )
    rep = evaluate_superposition(
        sae,
        acts_marked,
        acts_unmarked,
        domain_acts,
        domain_labels,
        train_metrics,
    )
    assert rep.snr_raw > 0.5
    assert rep.erasure_ratio >= 0.0
    assert 0.0 <= rep.contamination_rate <= 1.0
    assert 0.0 <= rep.contamination_t10 <= 1.0
    assert 0.0 <= rep.contamination_t50 <= 1.0
    assert 0.0 <= rep.dead_latent_fraction <= 1.0
    assert rep.max_abs_cos_semantic < 0.6
