"""Typed configuration schemas with explicit input validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class MarkerType(StrEnum):
    """Supported marker families and experimental controls."""

    CLEAN = "clean"
    RANDOM_CTRL = "random_ctrl"
    TOKEN_BASELINE = "token_baseline"
    STRUCTURAL_COOCCUR = "structural_cooccur"
    STRUCTURAL_PMI_SWEEP = "structural_pmi_sweep"
    NULLSPACE_SYNONYM_SWAP = "nullspace_synonym_swap"
    NULLSPACE_OUT_OF_WINDOW = "nullspace_out_of_window"
    DISTRIBUTIONAL_SHIFT = "distributional_shift"
    HIGH_DENSITY_POSITIVE = "high_density_positive"


@dataclass(frozen=True)
class CorpusConfig:
    """Configuration for Tier 1 synthetic PCFG/domain-slot corpus generation."""

    seq_len: int = 64
    n_train: int = 4096
    n_val: int = 512
    n_probe: int = 512
    seed: int = 0
    domain_words_per_domain: int = 16
    n_synonym_pairs: int = 4

    def __post_init__(self) -> None:
        if self.seq_len < 16:
            raise ValueError(f"seq_len must be >= 16, got {self.seq_len}")
        if self.seq_len % 8 != 0:
            raise ValueError(f"seq_len must be divisible by 8, got {self.seq_len}")
        if self.n_train < 16 or self.n_val < 8 or self.n_probe < 8:
            raise ValueError("n_train >= 16, n_val >= 8, and n_probe >= 8 are required")
        if self.n_train % 2 != 0:
            raise ValueError(f"n_train must be even for cross-window pairing, got {self.n_train}")
        if self.n_probe % 2 != 0:
            raise ValueError(f"n_probe must be even for paired probing, got {self.n_probe}")
        if self.domain_words_per_domain < 4:
            raise ValueError("domain_words_per_domain must be >= 4")
        if self.n_synonym_pairs < 2:
            raise ValueError("n_synonym_pairs must be >= 2")


@dataclass(frozen=True)
class MarkerConfig:
    """Configuration for embedding a marker or control perturbation."""

    marker_type: MarkerType = MarkerType.CLEAN
    density: float = 0.0
    pmi_nats: float = 0.0
    shift_delta: float = 0.0
    target_token_edits: int | None = None
    anchor_words: tuple[str, ...] = ("eigenvalue", "glacier", "ribosome")
    randomise_positions: bool = False
    n_redundant_copies: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.density <= 1.0:
            raise ValueError(f"density must be in [0.0, 1.0], got {self.density}")
        if self.pmi_nats < 0.0:
            raise ValueError(f"pmi_nats must be >= 0.0, got {self.pmi_nats}")
        if not -0.5 <= self.shift_delta <= 0.5:
            raise ValueError(f"shift_delta must be in [-0.5, 0.5], got {self.shift_delta}")
        if self.target_token_edits is not None and self.target_token_edits < 0:
            raise ValueError("target_token_edits must be >= 0 when set")
        if len(self.anchor_words) < 2:
            raise ValueError("anchor_words must contain at least 2 distinct words")
        if len(set(self.anchor_words)) != len(self.anchor_words):
            raise ValueError("anchor_words must be unique")
        if self.n_redundant_copies < 1 or self.n_redundant_copies > 3:
            raise ValueError(f"n_redundant_copies must be in [1, 3], got {self.n_redundant_copies}")
        if self.marker_type == MarkerType.CLEAN and self.density != 0.0:
            raise ValueError("clean marker requires density == 0.0")
        if self.marker_type == MarkerType.HIGH_DENSITY_POSITIVE and self.density < 0.1:
            raise ValueError("high_density_positive requires density >= 0.1")


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a decoder-only MiniGPT transformer."""

    vocab_size: int
    n_layers: int = 2
    n_heads: int = 4
    d_model: int = 64
    d_mlp: int = 256
    max_seq_len: int = 64
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size < 16:
            raise ValueError(f"vocab_size must be >= 16, got {self.vocab_size}")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {self.n_heads}")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_mlp < self.d_model:
            raise ValueError("d_mlp must be >= d_model")
        if self.max_seq_len < 8:
            raise ValueError("max_seq_len must be >= 8")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0.0, 1.0)")

    @classmethod
    def tiny_2l(cls, vocab_size: int, max_seq_len: int = 64) -> ModelConfig:
        """Return the tiny-2L screening preset (~0.1M to 0.2M parameters)."""
        return cls(
            vocab_size=vocab_size,
            n_layers=2,
            n_heads=4,
            d_model=64,
            d_mlp=256,
            max_seq_len=max_seq_len,
        )

    @classmethod
    def mini_4l(cls, vocab_size: int, max_seq_len: int = 64) -> ModelConfig:
        """Return the mini-4L screening preset (~0.8M to 1.0M parameters)."""
        return cls(
            vocab_size=vocab_size,
            n_layers=4,
            n_heads=4,
            d_model=128,
            d_mlp=512,
            max_seq_len=max_seq_len,
        )

    @classmethod
    def small_6l(cls, vocab_size: int, max_seq_len: int = 64) -> ModelConfig:
        """Return the small-6L promotion preset (~2.8M to 3.0M parameters)."""
        return cls(
            vocab_size=vocab_size,
            n_layers=6,
            n_heads=4,
            d_model=192,
            d_mlp=768,
            max_seq_len=max_seq_len,
        )


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings for reproducible CPU or GPU runs."""

    batch_size: int = 32
    max_steps: int = 200
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    seed: int = 0
    device: str = "cpu"
    deterministic: bool = True

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.0")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0.0")
        if self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be > 0.0")


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level serialisable experiment specification."""

    exp_id: str
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    marker: MarkerConfig = field(default_factory=MarkerConfig)
    model: ModelConfig = field(default_factory=lambda: ModelConfig.tiny_2l(vocab_size=256))
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        if not self.exp_id.strip():
            raise ValueError("exp_id must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        """Convert config to a JSON-compatible dictionary."""
        raw = asdict(self)
        raw["marker"]["marker_type"] = self.marker.marker_type.value
        raw["marker"]["anchor_words"] = list(self.marker.anchor_words)
        return raw

    def to_json(self, path: Path) -> None:
        """Write config JSON to disk, creating parent directories if needed."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> ExperimentConfig:
        """Load and validate an experiment config from JSON."""
        data = json.loads(path.read_text())
        marker_raw = dict(data["marker"])
        marker_raw["marker_type"] = MarkerType(marker_raw["marker_type"])
        marker_raw["anchor_words"] = tuple(marker_raw["anchor_words"])
        return cls(
            exp_id=data["exp_id"],
            corpus=CorpusConfig(**data["corpus"]),
            marker=MarkerConfig(**marker_raw),
            model=ModelConfig(**data["model"]),
            train=TrainConfig(**data["train"]),
        )
