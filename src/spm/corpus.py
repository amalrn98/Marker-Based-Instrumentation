"""Tier 1 synthetic PCFG/domain-slot corpus and SPM marker injectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from spm.config import CorpusConfig, MarkerConfig, MarkerType

IntArray = npt.NDArray[np.int64]

DOMAIN_NAMES: tuple[str, ...] = ("maths", "geography", "biology", "neutral")

BASE_DOMAIN_WORDS: dict[str, tuple[str, ...]] = {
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

SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<sep>")
MARKER_RESERVED_TOKENS: tuple[str, ...] = ("<tok_m0>", "<tok_m1>", "<tok_m2>")
FUNCTION_TOKENS: tuple[str, ...] = (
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


@dataclass(frozen=True)
class SyntheticVocab:
    """Deterministic vocabulary with known ground-truth semantic subspaces."""

    id_to_token: tuple[str, ...]
    token_to_id: dict[str, int]
    domain_to_ids: dict[str, tuple[int, ...]]
    token_to_domain: dict[int, str]
    synonym_pairs: tuple[tuple[int, int], ...]
    reserved_marker_ids: tuple[int, ...]
    pad_id: int
    bos_id: int
    eos_id: int
    sep_id: int

    @property
    def size(self) -> int:
        """Return total vocabulary size."""
        return len(self.id_to_token)

    def require_id(self, token: str) -> int:
        """Return token ID or raise KeyError with clear context."""
        if token not in self.token_to_id:
            raise KeyError(f"Unknown token {token!r} in synthetic vocabulary")
        return self.token_to_id[token]

    def non_anchor_neutral_ids(self, anchor_ids: set[int]) -> tuple[int, ...]:
        """Return neutral domain token IDs excluding any anchor IDs."""
        return tuple(tid for tid in self.domain_to_ids["neutral"] if tid not in anchor_ids)


def build_synthetic_vocab(
    domain_words_per_domain: int = 16,
    n_synonym_pairs: int = 4,
) -> SyntheticVocab:
    """Build the Tier 1 synthetic vocabulary with disjoint domains and synonyms."""
    tokens: list[str] = [*SPECIAL_TOKENS, *MARKER_RESERVED_TOKENS, *FUNCTION_TOKENS]
    domain_to_ids: dict[str, tuple[int, ...]] = {}
    token_to_domain: dict[int, str] = {}

    for domain in DOMAIN_NAMES:
        base = BASE_DOMAIN_WORDS[domain]
        if domain_words_per_domain <= len(base):
            words = list(base[:domain_words_per_domain])
        else:
            extra = [f"{domain}_w{i}" for i in range(len(base), domain_words_per_domain)]
            words = [*base, *extra]
        ids: list[int] = []
        for word in words:
            tid = len(tokens)
            tokens.append(word)
            ids.append(tid)
            token_to_domain[tid] = domain
        domain_to_ids[domain] = tuple(ids)

    synonym_pairs: list[tuple[int, int]] = []
    for idx in range(n_synonym_pairs):
        id_a = len(tokens)
        tokens.append(f"syn{idx}_a")
        id_b = len(tokens)
        tokens.append(f"syn{idx}_b")
        synonym_pairs.append((id_a, id_b))

    id_to_token = tuple(tokens)
    token_to_id = {tok: idx for idx, tok in enumerate(id_to_token)}
    reserved_ids = tuple(token_to_id[tok] for tok in MARKER_RESERVED_TOKENS)

    return SyntheticVocab(
        id_to_token=id_to_token,
        token_to_id=token_to_id,
        domain_to_ids=domain_to_ids,
        token_to_domain=token_to_domain,
        synonym_pairs=tuple(synonym_pairs),
        reserved_marker_ids=reserved_ids,
        pad_id=token_to_id["<pad>"],
        bos_id=token_to_id["<bos>"],
        eos_id=token_to_id["<eos>"],
        sep_id=token_to_id["<sep>"],
    )


@dataclass(frozen=True)
class GeneratedCorpus:
    """Generated clean and marked splits with exact empirical audit metadata."""

    vocab: SyntheticVocab
    train_ids: IntArray
    val_ids: IntArray
    probe_marked_ids: IntArray
    probe_unmarked_ids: IntArray
    marker_config: MarkerConfig
    corpus_config: CorpusConfig
    metadata: dict[str, Any]


def _make_clause(
    rng: np.random.Generator,
    vocab: SyntheticVocab,
    domain: str,
    template_b_prob: float = 0.5,
) -> list[int]:
    """Generate an 8-token clause in template A (active) or template B (passive)."""
    t = vocab.token_to_id
    d_ids = vocab.domain_to_ids[domain]
    neutral_ids = vocab.domain_to_ids["neutral"]
    w1 = int(rng.choice(d_ids))
    w2 = int(rng.choice(neutral_ids))
    syn_a, syn_b = vocab.synonym_pairs[int(rng.integers(0, len(vocab.synonym_pairs)))]
    syn_tok = syn_a if rng.random() < 0.5 else syn_b
    verb = t[str(rng.choice(["maps", "links", "holds", "shows", "notes", "forms"]))]
    adv = t[str(rng.choice(["clearly", "steadily", "briefly", "quietly"]))]

    if rng.random() < template_b_prob:
        # Template B: passive-style clause with matched token count and entropy
        return [t["the"], w2, t["was"], verb, t["by"], syn_tok, w1, adv]
    # Template A: active-style clause with matched token count and entropy
    return [t["the"], w1, verb, t["the"], w2, t["with"], syn_tok, adv]


def _generate_base_sequences(
    rng: np.random.Generator,
    vocab: SyntheticVocab,
    n_seqs: int,
    seq_len: int,
) -> IntArray:
    """Generate unmodified Tier 1 sequences composed of 8-token domain clauses."""
    n_clauses = seq_len // 8
    out = np.empty((n_seqs, seq_len), dtype=np.int64)
    for row in range(n_seqs):
        tokens: list[int] = []
        for clause_idx in range(n_clauses):
            domain = DOMAIN_NAMES[(row + clause_idx) % len(DOMAIN_NAMES)]
            clause = _make_clause(rng, vocab, domain=domain, template_b_prob=0.5)
            tokens.extend(clause)
        tokens[0] = vocab.bos_id
        tokens[-1] = vocab.eos_id
        out[row] = np.asarray(tokens, dtype=np.int64)
    return out


def _apply_marker(
    base_ids: IntArray,
    vocab: SyntheticVocab,
    marker_cfg: MarkerConfig,
    rng: np.random.Generator,
    force_mark_all: bool = False,
) -> tuple[IntArray, dict[str, Any]]:
    """Apply a marker transformation to a copy of base_ids and return audit stats."""
    ids = base_ids.copy()
    n_seqs, seq_len = ids.shape
    anchor_ids = tuple(vocab.require_id(w) for w in marker_cfg.anchor_words)
    a0, a1 = anchor_ids[0], anchor_ids[1]
    a2 = anchor_ids[2] if len(anchor_ids) >= 3 else anchor_ids[0]

    density = 1.0 if force_mark_all else marker_cfg.density
    n_target = int(round(n_seqs * density))
    chosen = (
        rng.choice(n_seqs, size=n_target, replace=False)
        if n_target > 0
        else np.array([], dtype=np.int64)
    )

    mtype = marker_cfg.marker_type
    if mtype == MarkerType.CLEAN:
        return ids, _summarise_edits(base_ids, ids, vocab, anchor_ids, 0)

    if mtype == MarkerType.TOKEN_BASELINE:
        m0, m1 = vocab.reserved_marker_ids[0], vocab.reserved_marker_ids[1]
        pos = max(2, seq_len // 2 - 1)
        for idx in chosen:
            ids[idx, pos] = m0
            ids[idx, pos + 1] = m1
        return ids, _summarise_edits(base_ids, ids, vocab, anchor_ids, len(chosen))

    if mtype in (MarkerType.STRUCTURAL_COOCCUR, MarkerType.HIGH_DENSITY_POSITIVE):
        aw = marker_cfg.anchor_words
        first_triple = (aw[0], aw[1], aw[2]) if len(aw) >= 3 else (aw[0], aw[1], aw[0])
        redundant_triples: tuple[tuple[str, str, str], ...] = (
            first_triple,
            ("matrix", "delta", "enzyme"),
            ("integral", "plateau", "membrane"),
        )
        was_id = vocab.token_to_id["was"]
        n_clauses = seq_len // 8
        for idx in chosen:
            row_i = int(idx)
            if marker_cfg.randomise_positions and n_clauses >= 3:
                # Choose 3 distinct domain-noun slots in increasing clause order.
                clause_order = np.sort(rng.choice(n_clauses, size=3, replace=False))
                slots = [
                    int(cl) * 8 + (6 if int(ids[row_i, int(cl) * 8 + 2]) == was_id else 1)
                    for cl in clause_order
                ]
                slots = [min(seq_len - 2, max(1, s)) for s in slots]
                ids[row_i, slots[0]] = a0
                ids[row_i, slots[1]] = a1
                if len(anchor_ids) >= 3:
                    ids[row_i, slots[2]] = a2
            else:
                p0, p1, p2 = 1, max(3, seq_len // 3), max(5, (2 * seq_len) // 3)
                ids[row_i, p0] = a0
                ids[row_i, p1] = a1
                if len(anchor_ids) >= 3 and p2 < seq_len - 1:
                    ids[row_i, p2] = a2

            # Section 5.3 redundant embedding: add disjoint anchor triples at spare offsets.
            for copy_idx in range(1, marker_cfg.n_redundant_copies):
                triple = redundant_triples[copy_idx]
                t0 = vocab.require_id(triple[0])
                t1 = vocab.require_id(triple[1])
                t2 = vocab.require_id(triple[2])
                off = copy_idx
                q0 = min(seq_len - 4, 2 + off)
                q1 = min(seq_len - 3, max(4, seq_len // 3) + off)
                q2 = min(seq_len - 2, max(6, (2 * seq_len) // 3) + off)
                ids[row_i, q0] = t0
                ids[row_i, q1] = t1
                ids[row_i, q2] = t2
        return ids, _summarise_edits(base_ids, ids, vocab, anchor_ids, len(chosen))

    if mtype == MarkerType.STRUCTURAL_PMI_SWEEP:
        # Hold unigram marginals p1 = p2 = p_marg fixed while tuning PMI in nats.
        p_marg = max(0.05, min(0.5, marker_cfg.density if not force_mark_all else 0.25))
        p_indep = p_marg * p_marg
        p11 = min(p_marg, float(p_indep * np.exp(marker_cfg.pmi_nats)))
        p10 = p_marg - p11
        p01 = p_marg - p11
        p00 = max(0.0, 1.0 - p11 - p10 - p01)
        probs = np.array([p00, p10, p01, p11], dtype=np.float64)
        probs /= probs.sum()
        p_slot0, p_slot1 = 1, min(seq_len - 2, max(9, seq_len // 2))
        states = np.asarray(rng.choice(4, size=n_seqs, p=probs), dtype=np.int64)
        n_mod = 0
        for idx, state in enumerate(states.tolist()):
            changed = False
            if state in (1, 3):
                ids[idx, p_slot0] = a0
                changed = True
            if state in (2, 3):
                ids[idx, p_slot1] = a1
                changed = True
            if changed:
                n_mod += 1
        return ids, _summarise_edits(base_ids, ids, vocab, anchor_ids, n_mod)

    if mtype == MarkerType.NULLSPACE_SYNONYM_SWAP:
        # Exact 50/50 marginal per synonym token; correlated parity across chunk pairs (2k, 2k+1).
        syn0_a, syn0_b = vocab.synonym_pairs[0]
        syn1_a, syn1_b = vocab.synonym_pairs[1]
        was_id = vocab.token_to_id["was"]
        n_pairs = n_seqs // 2
        n_pair_target = n_pairs if force_mark_all else int(round(n_pairs * marker_cfg.density))
        pair_indices = (
            rng.choice(n_pairs, size=n_pair_target, replace=False)
            if n_pair_target > 0
            else np.array([], dtype=np.int64)
        )
        for pair_idx in pair_indices:
            bit = int(rng.integers(0, 2))
            first, second = 2 * int(pair_idx), 2 * int(pair_idx) + 1
            slot_first = 5 if int(ids[first, 2]) == was_id else 6
            slot_second = 5 if int(ids[second, 2]) == was_id else 6
            ids[first, slot_first] = syn0_a if bit == 0 else syn0_b
            ids[second, slot_second] = syn1_a if bit == 0 else syn1_b
        return ids, _summarise_edits(base_ids, ids, vocab, anchor_ids, 2 * len(pair_indices))

    if mtype == MarkerType.NULLSPACE_OUT_OF_WINDOW:
        # Place anchor a0 strictly in chunk 2k and a1 strictly in chunk 2k+1.
        # When randomise_positions=True, choose random domain-noun slots to avoid positional spikes.
        was_id = vocab.token_to_id["was"]
        n_clauses = seq_len // 8
        n_pairs = n_seqs // 2
        n_pair_target = n_pairs if force_mark_all else int(round(n_pairs * marker_cfg.density))
        pair_indices = (
            rng.choice(n_pairs, size=n_pair_target, replace=False)
            if n_pair_target > 0
            else np.array([], dtype=np.int64)
        )
        fixed_pos = min(seq_len - 2, max(1, seq_len // 2))
        for pair_idx in pair_indices:
            first, second = 2 * int(pair_idx), 2 * int(pair_idx) + 1
            if marker_cfg.randomise_positions:
                c0 = int(rng.integers(0, n_clauses))
                c1 = int(rng.integers(0, n_clauses))
                p_first = min(
                    seq_len - 2,
                    max(1, c0 * 8 + (6 if int(ids[first, c0 * 8 + 2]) == was_id else 1)),
                )
                p_second = min(
                    seq_len - 2,
                    max(1, c1 * 8 + (6 if int(ids[second, c1 * 8 + 2]) == was_id else 1)),
                )
            else:
                p_first = fixed_pos
                p_second = fixed_pos
            ids[first, p_first] = a0
            ids[second, p_second] = a1
        return ids, _summarise_edits(base_ids, ids, vocab, anchor_ids, 2 * len(pair_indices))

    if mtype == MarkerType.DISTRIBUTIONAL_SHIFT:
        # Section 4.3: shift active/passive template frequency by shift_delta with matched length.
        b_prob = float(np.clip(0.5 + marker_cfg.shift_delta, 0.0, 1.0))
        n_clauses = seq_len // 8
        for idx in chosen:
            tokens: list[int] = []
            for clause_idx in range(n_clauses):
                domain = DOMAIN_NAMES[(int(idx) + clause_idx) % len(DOMAIN_NAMES)]
                tokens.extend(_make_clause(rng, vocab, domain=domain, template_b_prob=b_prob))
            tokens[0] = vocab.bos_id
            tokens[-1] = vocab.eos_id
            ids[idx] = np.asarray(tokens, dtype=np.int64)
        return ids, _summarise_edits(base_ids, ids, vocab, anchor_ids, len(chosen))

    if mtype == MarkerType.RANDOM_CTRL:
        # Match exact token edit count using non-anchor neutral tokens at random positions.
        safe_ids = vocab.non_anchor_neutral_ids(set(anchor_ids))
        edit_budget = marker_cfg.target_token_edits
        if edit_budget is None:
            edit_budget = 3 * len(chosen)
        modified_rows: set[int] = set()
        for _ in range(edit_budget):
            r = int(rng.integers(0, n_seqs))
            c = int(rng.integers(1, seq_len - 1))
            ids[r, c] = int(rng.choice(safe_ids))
            modified_rows.add(r)
        return ids, _summarise_edits(base_ids, ids, vocab, anchor_ids, len(modified_rows))

    raise ValueError(f"Unsupported marker_type: {mtype}")


def _summarise_edits(
    base_ids: IntArray,
    marked_ids: IntArray,
    vocab: SyntheticVocab,
    anchor_ids: tuple[int, ...],
    n_marked_sequences: int,
) -> dict[str, Any]:
    """Compute exact corpus audit statistics after marker injection."""
    diff_mask = base_ids != marked_ids
    n_seqs, seq_len = marked_ids.shape
    a0, a1 = anchor_ids[0], anchor_ids[1]

    has_a0 = np.any(marked_ids == a0, axis=1)
    has_a1 = np.any(marked_ids == a1, axis=1)
    p0 = float(has_a0.mean())
    p1 = float(has_a1.mean())
    p01 = float(np.logical_and(has_a0, has_a1).mean())
    pmi_nats = float(np.log(p01 / (p0 * p1))) if (p0 > 0.0 and p1 > 0.0 and p01 > 0.0) else None

    # Template B indicator: token index 2 of each 8-token clause is "was"
    was_id = vocab.token_to_id["was"]
    template_b_rate = float((marked_ids[:, 2::8] == was_id).mean())

    # Synonym 0 balance
    syn0_a, syn0_b = vocab.synonym_pairs[0]
    count_a = int((marked_ids == syn0_a).sum())
    count_b = int((marked_ids == syn0_b).sum())
    syn0_ratio = float(count_a / (count_a + count_b)) if (count_a + count_b) > 0 else 0.5

    return {
        "n_sequences": n_seqs,
        "seq_len": seq_len,
        "n_marked_sequences": n_marked_sequences,
        "n_modified_tokens": int(diff_mask.sum()),
        "anchor_pair_rate_a0": p0,
        "anchor_pair_rate_a1": p1,
        "anchor_pair_joint": p01,
        "anchor_pair_pmi_nats": pmi_nats,
        "template_b_rate": template_b_rate,
        "syn0_a_fraction": syn0_ratio,
    }


def generate_corpus(
    corpus_cfg: CorpusConfig,
    marker_cfg: MarkerConfig,
) -> GeneratedCorpus:
    """Generate deterministic clean/marked Tier 1 splits with exact audit metadata."""
    vocab = build_synthetic_vocab(
        domain_words_per_domain=corpus_cfg.domain_words_per_domain,
        n_synonym_pairs=corpus_cfg.n_synonym_pairs,
    )
    base_rng = np.random.default_rng(corpus_cfg.seed)
    base_train = _generate_base_sequences(base_rng, vocab, corpus_cfg.n_train, corpus_cfg.seq_len)
    val_ids = _generate_base_sequences(base_rng, vocab, corpus_cfg.n_val, corpus_cfg.seq_len)
    base_probe = _generate_base_sequences(base_rng, vocab, corpus_cfg.n_probe, corpus_cfg.seq_len)

    marker_rng = np.random.default_rng(marker_cfg.seed + 10_000)
    train_ids, train_stats = _apply_marker(
        base_train,
        vocab,
        marker_cfg,
        marker_rng,
        force_mark_all=False,
    )

    probe_rng = np.random.default_rng(marker_cfg.seed + 20_000)
    probe_marked_ids, probe_stats = _apply_marker(
        base_probe,
        vocab,
        marker_cfg,
        probe_rng,
        force_mark_all=(marker_cfg.marker_type != MarkerType.CLEAN),
    )

    return GeneratedCorpus(
        vocab=vocab,
        train_ids=train_ids,
        val_ids=val_ids,
        probe_marked_ids=probe_marked_ids,
        probe_unmarked_ids=base_probe.copy(),
        marker_config=marker_cfg,
        corpus_config=corpus_cfg,
        metadata={
            "train": train_stats,
            "probe_marked": probe_stats,
        },
    )
