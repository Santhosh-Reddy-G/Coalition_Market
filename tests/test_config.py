"""
test_config.py
--------------
The config loader's refusals.

Every check here exists because the failure it prevents is silent. v1 reported
14.20 with no config file, no run record and no seed log, so there was nothing
to check the number against; a loader that accepts a typo and falls back to a
default recreates exactly that situation one hyperparameter at a time.
"""

from __future__ import annotations

import pytest

from coalition_market.config import DEFAULT_CONFIG_PATH, load_config, run_record


def _write(tmp_path, text: str) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return str(path)


def test_the_shipped_config_loads_and_validates():
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config.instances.overlap() == []
    assert config.grpo.num_generations >= 2
    assert config.fingerprint()


def test_overlapping_train_and_eval_seeds_are_refused(tmp_path):
    path = _write(
        tmp_path,
        "instances:\n  train_seeds: [0, 1000]\n  eval_seeds: [500, 600]\n",
    )
    with pytest.raises(ValueError, match="overlap"):
        load_config(path)


def test_model_seeds_inside_the_training_range_are_refused(tmp_path):
    """The subtler version of the same mistake.

    The scripted grid can be held out correctly while the *model's* grid, which
    is a separate and smaller range, quietly overlaps training -- and the model
    is the one policy whose number anybody cares about.
    """
    path = _write(
        tmp_path,
        "instances:\n  train_seeds: [0, 1000]\n  eval_seeds: [10000, 10040]\n"
        "eval:\n  model_seeds: [10, 20]\n",
    )
    with pytest.raises(ValueError, match="model_seeds overlaps"):
        load_config(path)


def test_an_unknown_key_is_refused_not_defaulted(tmp_path):
    path = _write(tmp_path, "grpo:\n  learnign_rate: 5.0e-5\n")
    with pytest.raises(ValueError, match="unknown key"):
        load_config(path)


def test_an_unknown_section_is_refused(tmp_path):
    path = _write(tmp_path, "trainign:\n  episodes: 10\n")
    with pytest.raises(ValueError, match="unknown config section"):
        load_config(path)


def test_a_single_generation_is_refused(tmp_path):
    """GRPO's advantage is the spread within a group, and a group of one has none."""
    path = _write(tmp_path, "grpo:\n  num_generations: 1\n")
    with pytest.raises(ValueError, match="num_generations"):
        load_config(path)


def test_out_of_range_difficulty_is_refused(tmp_path):
    path = _write(tmp_path, "instances:\n  eval_difficulties: [0.0, 1.5]\n")
    with pytest.raises(ValueError, match="must be in"):
        load_config(path)


def test_the_run_record_captures_what_a_reader_needs():
    record = run_record(load_config(DEFAULT_CONFIG_PATH), stage="test")
    for key in (
        "timestamp_utc",
        "git_commit",
        "git_dirty",
        "config_fingerprint",
        "config",
        "versions",
    ):
        assert key in record, f"run record is missing {key}"
    assert record["stage"] == "test"
    assert "python" in record["versions"]


def test_the_fingerprint_tracks_the_settings():
    a = load_config(DEFAULT_CONFIG_PATH)
    b = load_config(DEFAULT_CONFIG_PATH)
    assert a.fingerprint() == b.fingerprint()
    b.grpo.learning_rate = 1e-4
    assert a.fingerprint() != b.fingerprint()
