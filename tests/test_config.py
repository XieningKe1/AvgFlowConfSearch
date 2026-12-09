"""Configuration loading, deep merge and validation tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from avgconf.config import ConfigError, load_config, load_configs


def _write(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_defaults_load_with_expected_scientific_caliber() -> None:
    config = load_config()
    assert config.search.retention_rule == "free_energy_only"
    assert config.search.retention.energy_window_kcal == 6.0
    assert config.search.retention.rmsd_threshold_A == 0.5
    assert config.search.stereo.min_accepted == 256
    assert config.search.stereo.low_yield_ceiling == 512
    assert config.search.relaxation.opt_level == "normal"
    assert config.generation.target_accepted == 256
    assert config.generation.max_raw_conformers == 16384
    assert config.search.thermochemistry.scope == "top100"
    assert config.search.thermochemistry.electronic.method == "HF-3c"
    assert config.search.thermochemistry.mrrho.gfn_level == 2
    assert config.search.thermochemistry.mrrho.bhess_level == "normal"
    assert config.avgflow.max_atoms_exclusive == 100


def test_user_file_deep_merges_over_defaults(tmp_path: Path) -> None:
    user = _write(
        tmp_path / "local.yaml",
        {"search": {"retention": {"energy_window_kcal": 10.0}}, "project": "custom"},
    )
    config = load_config(user)
    assert config.project == "custom"
    assert config.search.retention.energy_window_kcal == 10.0
    # untouched keys keep the defaults
    assert config.search.retention.rmsd_threshold_A == 0.5
    assert config.search.thermochemistry.scope == "top100"


def test_electronic_caliber_does_not_require_thermochemistry(tmp_path: Path) -> None:
    user = _write(
        tmp_path / "local.yaml",
        {
            "search": {
                "retention_rule": "electronic_energy_only",
                "thermochemistry": {"enabled": False},
            }
        },
    )
    config = load_config(user)
    assert config.search.retention_rule == "electronic_energy_only"
    assert config.search.thermochemistry.enabled is False


def test_free_energy_caliber_requires_thermochemistry(tmp_path: Path) -> None:
    user = _write(
        tmp_path / "local.yaml",
        {
            "search": {
                "retention_rule": "free_energy_only",
                "thermochemistry": {"enabled": False},
            }
        },
    )
    with pytest.raises(ConfigError, match="requires search.thermochemistry.enabled"):
        load_config(user)


def test_unknown_retention_rule_is_rejected(tmp_path: Path) -> None:
    user = _write(
        tmp_path / "local.yaml", {"search": {"retention_rule": "whatever"}}
    )
    with pytest.raises(ConfigError, match="retention_rule must be one of"):
        load_config(user)


def test_target_accepted_cannot_exceed_raw_cap(tmp_path: Path) -> None:
    user = _write(
        tmp_path / "local.yaml",
        {"generation": {"target_accepted": 999, "max_raw_conformers": 100}},
    )
    with pytest.raises(ConfigError, match="exceeds max_raw_conformers"):
        load_config(user)


def test_low_yield_ceiling_must_cover_min_accepted(tmp_path: Path) -> None:
    user = _write(
        tmp_path / "local.yaml",
        {"search": {"stereo": {"min_accepted": 512, "low_yield_ceiling": 256}}},
    )
    with pytest.raises(ConfigError, match="low_yield_ceiling"):
        load_config(user)


def test_paths_expand_environment_variables(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AVGCONF_TEST_XTB", str(tmp_path / "xtb"))
    user = _write(tmp_path / "local.yaml", {"xtb": {"binary": "$AVGCONF_TEST_XTB"}})
    config = load_config(user)
    assert config.xtb.binary == tmp_path / "xtb"


def test_missing_config_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="config file not found"):
        load_config(tmp_path / "missing.yaml")


def test_config_round_trips_through_dict() -> None:
    config = load_config()
    payload = config.as_dict()
    assert payload["search"]["retention_rule"] == "free_energy_only"
    assert payload["generation"]["target_accepted"] == 256


def test_repeated_configs_merge_left_to_right(tmp_path: Path) -> None:
    first = _write(
        tmp_path / "first.yaml",
        {
            "avgflow": {"repo": "/data/avgflow"},
            "search": {"retention": {"energy_window_kcal": 8.0}},
        },
    )
    second = _write(
        tmp_path / "second.yaml",
        {
            "search": {"retention": {"energy_window_kcal": 10.0}},
            "generation": {"target_accepted": 32},
        },
    )
    config = load_configs([first, second])
    # later file wins on the conflicting scalar
    assert config.search.retention.energy_window_kcal == 10.0
    # earlier file's unrelated key survives
    assert config.avgflow.repo == Path("/data/avgflow")
    # later file's new key is applied
    assert config.generation.target_accepted == 32


def test_default_config_has_no_machine_paths() -> None:
    config = load_config()
    assert config.avgflow.repo is None
    assert config.avgflow.python is None
    assert config.avgflow.checkpoint is None
    assert config.xtb.binary is None
    assert config.orca.binary is None
