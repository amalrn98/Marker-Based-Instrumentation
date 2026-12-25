"""Unit tests for Tier 1 synthetic corpus and all SPM marker families."""

from __future__ import annotations

import numpy as np
import pytest

from spm.config import CorpusConfig, MarkerConfig, MarkerType
from spm.corpus import build_synthetic_vocab, generate_corpus
from spm.stats import compute_empirical_pmi


def test_vocab_disjoint_domains_and_synonyms() -> None:
    vocab = build_synthetic_vocab(domain_words_per_domain=16, n_synonym_pairs=4)
    seen_ids: set[int] = set()
    for ids in vocab.domain_to_ids.values():
        assert len(ids) == 16
        assert seen_ids.isdisjoint(ids)
        seen_ids.update(ids)
    for syn_a, syn_b in vocab.synonym_pairs:
        assert syn_a != syn_b
        assert syn_a not in seen_ids
        assert syn_b not in seen_ids


def test_clean_corpus_has_zero_edits_and_is_deterministic() -> None:
    c_cfg = CorpusConfig(seq_len=32, n_train=64, n_val=16, n_probe=16, seed=42)
    m_cfg = MarkerConfig(marker_type=MarkerType.CLEAN, density=0.0, seed=0)
    g1 = generate_corpus(c_cfg, m_cfg)
    g2 = generate_corpus(c_cfg, m_cfg)
    np.testing.assert_array_equal(g1.train_ids, g2.train_ids)
    np.testing.assert_array_equal(g1.val_ids, g2.val_ids)
    assert g1.metadata["train"]["n_modified_tokens"] == 0
    assert g1.metadata["train"]["n_marked_sequences"] == 0


def test_structural_cooccur_embeds_exact_anchor_pattern() -> None:
    c_cfg = CorpusConfig(seq_len=32, n_train=100, n_val=16, n_probe=20, seed=1)
    m_cfg = MarkerConfig(marker_type=MarkerType.STRUCTURAL_COOCCUR, density=0.20, seed=2)
    g = generate_corpus(c_cfg, m_cfg)
    a0 = g.vocab.require_id("eigenvalue")
    a1 = g.vocab.require_id("glacier")
    a2 = g.vocab.require_id("ribosome")
    assert g.metadata["train"]["n_marked_sequences"] == 20
    # In probe_marked, all rows are marked.
    assert np.all(g.probe_marked_ids[:, 1] == a0)
    assert np.all(g.probe_marked_ids[:, max(3, 32 // 3)] == a1)
    assert np.all(g.probe_marked_ids[:, max(5, (2 * 32) // 3)] == a2)


def test_pmi_sweep_separates_zero_and_positive_pmi() -> None:
    c_cfg = CorpusConfig(seq_len=32, n_train=2000, n_val=16, n_probe=16, seed=5)
    zero_cfg = MarkerConfig(
        marker_type=MarkerType.STRUCTURAL_PMI_SWEEP,
        density=0.20,
        pmi_nats=0.0,
        seed=5,
    )
    pos_cfg = MarkerConfig(
        marker_type=MarkerType.STRUCTURAL_PMI_SWEEP,
        density=0.20,
        pmi_nats=1.5,
        seed=5,
    )
    g_zero = generate_corpus(c_cfg, zero_cfg)
    g_pos = generate_corpus(c_cfg, pos_cfg)

    a0 = g_zero.vocab.require_id("eigenvalue")
    a1 = g_zero.vocab.require_id("glacier")
    pmi_zero = compute_empirical_pmi(g_zero.train_ids, a0, a1)
    pmi_pos = compute_empirical_pmi(g_pos.train_ids, a0, a1)

    assert pmi_zero is not None and pmi_pos is not None
    assert abs(pmi_zero) < 0.25
    assert pmi_pos > 1.0


def test_nullspace_synonym_swap_preserves_syntax_and_balance() -> None:
    c_cfg = CorpusConfig(seq_len=32, n_train=400, n_val=16, n_probe=40, seed=11)
    m_cfg = MarkerConfig(
        marker_type=MarkerType.NULLSPACE_SYNONYM_SWAP,
        density=0.50,
        seed=11,
    )
    g = generate_corpus(c_cfg, m_cfg)
    syn0_a, syn0_b = g.vocab.synonym_pairs[0]
    syn1_a, syn1_b = g.vocab.synonym_pairs[1]
    was_id = g.vocab.token_to_id["was"]

    # Every marked probe pair (2k, 2k+1) has matched parity bit at its exact synonym slot.
    for k in range(c_cfg.n_probe // 2):
        r0, r1 = 2 * k, 2 * k + 1
        s0 = 5 if int(g.probe_marked_ids[r0, 2]) == was_id else 6
        s1 = 5 if int(g.probe_marked_ids[r1, 2]) == was_id else 6
        v0 = int(g.probe_marked_ids[r0, s0])
        v1 = int(g.probe_marked_ids[r1, s1])
        assert (v0 == syn0_a and v1 == syn1_a) or (v0 == syn0_b and v1 == syn1_b)

    # Marginal balance remains close to 0.5.
    assert 0.35 <= g.metadata["train"]["syn0_a_fraction"] <= 0.65


def test_nullspace_out_of_window_separates_anchors_across_chunks() -> None:
    c_cfg = CorpusConfig(seq_len=32, n_train=100, n_val=16, n_probe=20, seed=9)
    m_fixed = MarkerConfig(
        marker_type=MarkerType.NULLSPACE_OUT_OF_WINDOW,
        density=0.40,
        randomise_positions=False,
        seed=9,
    )
    g_fixed = generate_corpus(c_cfg, m_fixed)
    a0 = g_fixed.vocab.require_id("eigenvalue")
    a1 = g_fixed.vocab.require_id("glacier")
    pos = 32 // 2
    assert np.all(g_fixed.probe_marked_ids[0::2, pos] == a0)
    assert np.all(g_fixed.probe_marked_ids[1::2, pos] == a1)

    # Randomised placement spreads anchors across multiple positions while preserving separation.
    m_rand = MarkerConfig(
        marker_type=MarkerType.NULLSPACE_OUT_OF_WINDOW,
        density=0.40,
        randomise_positions=True,
        seed=9,
    )
    g_rand = generate_corpus(c_cfg, m_rand)
    even_positions = np.argwhere(g_rand.probe_marked_ids[0::2] == a0)[:, 1]
    odd_positions = np.argwhere(g_rand.probe_marked_ids[1::2] == a1)[:, 1]
    assert len(set(even_positions.tolist())) >= 2
    assert len(set(odd_positions.tolist())) >= 2


def test_structural_random_slot_and_redundant_copies() -> None:
    c_cfg = CorpusConfig(seq_len=64, n_train=120, n_val=16, n_probe=24, seed=13)
    m_one = MarkerConfig(
        marker_type=MarkerType.STRUCTURAL_COOCCUR,
        density=0.25,
        n_redundant_copies=1,
        seed=13,
    )
    m_three = MarkerConfig(
        marker_type=MarkerType.STRUCTURAL_COOCCUR,
        density=0.25,
        n_redundant_copies=3,
        seed=13,
    )
    g_one = generate_corpus(c_cfg, m_one)
    g_three = generate_corpus(c_cfg, m_three)
    assert (
        g_three.metadata["train"]["n_modified_tokens"]
        > g_one.metadata["train"]["n_modified_tokens"]
    )

    m_rand = MarkerConfig(
        marker_type=MarkerType.STRUCTURAL_COOCCUR,
        density=0.25,
        randomise_positions=True,
        seed=13,
    )
    g_rand = generate_corpus(c_cfg, m_rand)
    a0 = g_rand.vocab.require_id("eigenvalue")
    slots = np.argwhere(g_rand.probe_marked_ids == a0)[:, 1]
    assert len(set(slots.tolist())) >= 3


def test_distributional_shift_changes_template_rate() -> None:
    c_cfg = CorpusConfig(seq_len=32, n_train=400, n_val=16, n_probe=20, seed=3)
    m_cfg = MarkerConfig(
        marker_type=MarkerType.DISTRIBUTIONAL_SHIFT,
        density=1.0,
        shift_delta=0.35,
        seed=3,
    )
    g = generate_corpus(c_cfg, m_cfg)
    assert g.metadata["train"]["template_b_rate"] > 0.72


def test_random_ctrl_matches_budget_and_excludes_anchors() -> None:
    c_cfg = CorpusConfig(seq_len=32, n_train=100, n_val=16, n_probe=16, seed=4)
    clean = generate_corpus(c_cfg, MarkerConfig(marker_type=MarkerType.CLEAN))
    ctrl = generate_corpus(
        c_cfg,
        MarkerConfig(
            marker_type=MarkerType.RANDOM_CTRL,
            density=0.1,
            target_token_edits=60,
            seed=4,
        ),
    )
    diff_mask = clean.train_ids != ctrl.train_ids
    assert int(diff_mask.sum()) <= 60
    assert int(diff_mask.sum()) > 30
    anchor_ids = {ctrl.vocab.require_id(w) for w in ctrl.marker_config.anchor_words}
    replaced_vals = set(int(x) for x in ctrl.train_ids[diff_mask])
    assert replaced_vals.isdisjoint(anchor_ids)


@pytest.mark.parametrize("mtype", [MarkerType.TOKEN_BASELINE, MarkerType.HIGH_DENSITY_POSITIVE])
def test_token_baseline_and_positive_control_modify_tokens(mtype: MarkerType) -> None:
    c_cfg = CorpusConfig(seq_len=32, n_train=64, n_val=16, n_probe=16, seed=6)
    m_cfg = MarkerConfig(marker_type=mtype, density=0.25, seed=6)
    g = generate_corpus(c_cfg, m_cfg)
    assert g.metadata["train"]["n_modified_tokens"] > 0
