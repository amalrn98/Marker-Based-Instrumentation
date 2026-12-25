"""Unit tests for typed configuration schemas."""

from __future__ import annotations

from pathlib import Path

import pytest

from spm.config import (
    CorpusConfig,
    ExperimentConfig,
    MarkerConfig,
    MarkerType,
    ModelConfig,
    TrainConfig,
)


def test_experiment_config_roundtrip_json(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        exp_id="roundtrip-001",
        corpus=CorpusConfig(seq_len=32, n_train=64, n_val=16, n_probe=16, seed=7),
        marker=MarkerConfig(
            marker_type=MarkerType.STRUCTURAL_COOCCUR,
            density=0.05,
            anchor_words=("eigenvalue", "glacier", "ribosome"),
            seed=3,
        ),
        model=ModelConfig.tiny_2l(vocab_size=128, max_seq_len=32),
        train=TrainConfig(batch_size=8, max_steps=10, seed=5),
    )
    out = tmp_path / "exp.json"
    cfg.to_json(out)
    loaded = ExperimentConfig.from_json(out)
    assert loaded == cfg


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seq_len": 12},
        {"seq_len": 20},
        {"n_train": 17},
        {"n_probe": 9},
        {"n_train": 8},
    ],
)
def test_corpus_config_rejects_invalid_values(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        CorpusConfig(**kwargs)


def test_marker_config_rejects_invalid_combinations() -> None:
    with pytest.raises(ValueError, match="clean marker requires density == 0.0"):
        MarkerConfig(marker_type=MarkerType.CLEAN, density=0.05)
    with pytest.raises(ValueError, match="high_density_positive requires density >= 0.1"):
        MarkerConfig(marker_type=MarkerType.HIGH_DENSITY_POSITIVE, density=0.02)
    with pytest.raises(ValueError, match="unique"):
        MarkerConfig(anchor_words=("eigenvalue", "eigenvalue"))
    with pytest.raises(ValueError, match="density must be in"):
        MarkerConfig(marker_type=MarkerType.TOKEN_BASELINE, density=1.2)


def test_model_presets_divisible_by_heads() -> None:
    for factory in (ModelConfig.tiny_2l, ModelConfig.mini_4l, ModelConfig.small_6l):
        cfg = factory(vocab_size=100, max_seq_len=64)
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.d_mlp >= cfg.d_model
