"""Ported parity tests for :mod:`avgconf.thermo`.

These are the RPH free-energy thermo-layer tests, extracted with only import
changes so the same inputs assert the same behaviour (runners are injected; no
QC binaries).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from avgconf import thermo as thermo
from avgconf.ensemble import read_ensemble_frames


def _candidate(conf_id: str, energy: float, *, hit: bool) -> thermo.ThermoCandidate:
    if hit:
        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
    else:
        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [9.0, 0.0, 0.0],
                [0.0, 9.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
    return thermo.ThermoCandidate(
        conf_id=conf_id,
        symbols=("C", "C", "C", "C"),
        coords=coords,
        gfn2_energy_hartree=float(energy),
    )


def _options(**overrides) -> thermo.ThermoOptions:
    payload = {
        "scope": "top100",
        "max_pool": 1000,
        "hit_count_guard": {"enabled": True, "min_hit": 5, "escalate_to": "all"},
        "temperature_k": 298.15,
        "electronic": {"engine": "orca", "method": "HF-3c", "parallel_jobs": 1, "cores_per_job": 1},
        "mrrho": {
            "engine": "xtb",
            "gfn_level": 2,
            "parallel_jobs": 1,
            "cores_per_job": 1,
            "failure_policy": "defer",
        },
    }
    payload.update(overrides)
    return thermo.ThermoOptions.from_mapping(payload)


PAIRS = ((0, 1), (0, 2))


def test_hit_count_guard_escalates_to_all() -> None:
    candidates = []
    for index in range(150):
        # The top100 pool by GFN2 energy has no geometry hits; the rest do.
        candidates.append(
            _candidate(f"conf_{index:04d}", -100.0 + index * 1.0e-4, hit=index >= 100)
        )
    pool = thermo.select_thermo_pool(
        candidates, options=_options(), reaction_pairs=PAIRS
    )
    assert pool.requested == "top100"
    assert pool.actual == "all_escalated"
    assert len(pool.candidates) == 150
    assert pool.n_hit == 50


def test_hit_count_guard_leaves_hit_rich_top100_alone() -> None:
    candidates = [
        _candidate(f"conf_{index:04d}", -100.0 + index * 1.0e-4, hit=True)
        for index in range(150)
    ]
    pool = thermo.select_thermo_pool(
        candidates, options=_options(), reaction_pairs=PAIRS
    )
    assert pool.actual == "top100"
    assert len(pool.candidates) == 100
    assert pool.n_hit == 100


def test_guard_can_be_disabled() -> None:
    candidates = [
        _candidate(f"conf_{index:04d}", -100.0 + index * 1.0e-4, hit=index >= 100)
        for index in range(150)
    ]
    options = _options(hit_count_guard={"enabled": False, "min_hit": 5})
    pool = thermo.select_thermo_pool(candidates, options=options, reaction_pairs=PAIRS)
    assert pool.actual == "top100"
    assert len(pool.candidates) == 100
    assert pool.n_hit == 0


def test_explicit_all_scope_honours_max_pool() -> None:
    candidates = [
        _candidate(f"conf_{index:04d}", -100.0 + index * 1.0e-4, hit=True)
        for index in range(150)
    ]
    options = _options(scope="all", max_pool=120)
    pool = thermo.select_thermo_pool(candidates, options=options, reaction_pairs=PAIRS)
    assert pool.actual == "all"
    assert len(pool.candidates) == 120


def test_thermo_ensemble_sorts_by_g_and_populations_sum_to_one(tmp_path: Path) -> None:
    candidates = [
        _candidate(f"conf_{index:04d}", -100.0 + index * 1.0e-5, hit=True)
        for index in range(3)
    ]

    def hf3c(candidate, _out):
        index = int(candidate.conf_id.rsplit("_", 1)[-1])
        return {"status": "ok", "energy_hartree": -200.0 + index * 1.0e-5}

    def mrrho(candidate, _out):
        index = int(candidate.conf_id.rsplit("_", 1)[-1])
        return {"status": "ok", "g_rrho_hartree": 0.5 + index * 0.2e-5, "n_imag": 0}

    result = thermo.run_thermo_ensemble(
        candidates,
        options=_options(min_retained=1),
        hf3c_runner=hf3c,
        mrrho_runner=mrrho,
        directory=tmp_path,
        reaction_pairs=PAIRS,
    )
    assert result.ok
    assert result.status == "complete"
    assert result.n_valid == 3
    assert result.thermo_status == "complete"
    assert [frame.conf_id for frame in result.frames] == [
        "conf_0000",
        "conf_0001",
        "conf_0002",
    ]
    assert result.frames[0].relative_g_kcal == pytest.approx(0.0)
    assert result.frames[-1].relative_g_kcal > result.frames[0].relative_g_kcal
    assert sum(
        frame.boltzmann_population for frame in result.frames
    ) == pytest.approx(1.0)
    assert result.ensemble["population_sum"] == pytest.approx(1.0)
    assert result.ensemble["g_conf_kcal"] is not None


def test_partial_thermo_failure_is_deferred_and_marked_incomplete(
    tmp_path: Path,
) -> None:
    candidates = [
        _candidate(f"conf_{index:04d}", -100.0 + index * 1.0e-5, hit=True)
        for index in range(3)
    ]

    def hf3c(candidate, _out):
        if candidate.conf_id == "conf_0001":
            return {"status": "failed", "error": "scf did not converge"}
        return {"status": "ok", "energy_hartree": -200.0}

    def mrrho(candidate, _out):
        return {"status": "ok", "g_rrho_hartree": 0.5, "n_imag": 0}

    result = thermo.run_thermo_ensemble(
        candidates,
        options=_options(min_retained=1),
        hf3c_runner=hf3c,
        mrrho_runner=mrrho,
        directory=tmp_path,
        reaction_pairs=PAIRS,
    )
    assert result.ok  # defer policy: two successful frames are enough
    assert result.status == "incomplete"
    assert result.thermo_status == "incomplete"
    assert result.n_valid == 2
    assert result.n_rejected == 1
    assert [frame.conf_id for frame in result.frames] == ["conf_0000", "conf_0002"]
    failed = next(record for record in result.records if record.conf_id == "conf_0001")
    assert failed.status == "failed"
    assert "scf did not converge" in (failed.error or "")


def test_strict_policy_fails_on_partial_failure(tmp_path: Path) -> None:
    candidates = [
        _candidate("conf_0000", -100.0, hit=True),
        _candidate("conf_0001", -99.999, hit=True),
    ]

    def hf3c(candidate, _out):
        if candidate.conf_id == "conf_0001":
            return {"status": "failed", "error": "boom"}
        return {"status": "ok", "energy_hartree": -200.0}

    def mrrho(_candidate, _out):
        return {"status": "ok", "g_rrho_hartree": 0.5, "n_imag": 0}

    options = _options(
        min_retained=1,
        mrrho={"failure_policy": "strict", "parallel_jobs": 1, "cores_per_job": 1},
    )
    result = thermo.run_thermo_ensemble(
        candidates,
        options=options,
        hf3c_runner=hf3c,
        mrrho_runner=mrrho,
        directory=tmp_path,
        reaction_pairs=PAIRS,
    )
    assert not result.ok
    assert result.reason == "thermo_failure_strict"


def test_imaginary_frequencies_are_excluded(tmp_path: Path) -> None:
    candidates = [
        _candidate("conf_0000", -100.0, hit=True),
        _candidate("conf_0001", -99.999, hit=True),
    ]

    def hf3c(_candidate, _out):
        return {"status": "ok", "energy_hartree": -200.0}

    def mrrho(candidate, _out):
        n_imag = 0 if candidate.conf_id == "conf_0000" else 2
        return {"status": "ok", "g_rrho_hartree": 0.5, "n_imag": n_imag}

    result = thermo.run_thermo_ensemble(
        candidates,
        options=_options(min_retained=1),
        hf3c_runner=hf3c,
        mrrho_runner=mrrho,
        directory=tmp_path,
        reaction_pairs=PAIRS,
    )
    assert result.ok
    assert result.n_valid == 1
    assert [frame.conf_id for frame in result.frames] == ["conf_0000"]
    rejected = next(record for record in result.records if record.conf_id == "conf_0001")
    assert rejected.status == "imaginary"


def test_below_min_retained_fails(tmp_path: Path) -> None:
    candidates = [_candidate("conf_0000", -100.0, hit=True)]

    def hf3c(_candidate, _out):
        return {"status": "ok", "energy_hartree": -200.0}

    def mrrho(_candidate, _out):
        return {"status": "ok", "g_rrho_hartree": 0.5, "n_imag": 0}

    result = thermo.run_thermo_ensemble(
        candidates,
        options=_options(min_retained=20),
        hf3c_runner=hf3c,
        mrrho_runner=mrrho,
        directory=tmp_path,
        reaction_pairs=PAIRS,
    )
    assert not result.ok
    assert result.reason == "thermo_insufficient"


def test_artifacts_contain_only_frames_with_free_energy(tmp_path: Path) -> None:
    candidates = [
        _candidate(f"conf_{index:04d}", -100.0 + index * 1.0e-5, hit=True)
        for index in range(3)
    ]

    def hf3c(candidate, _out):
        index = int(candidate.conf_id.rsplit("_", 1)[-1])
        if index == 2:
            return {"status": "failed", "error": "no energy"}
        return {"status": "ok", "energy_hartree": -200.0 + index * 1.0e-4}

    def mrrho(_candidate, _out):
        return {"status": "ok", "g_rrho_hartree": 0.5, "n_imag": 0}

    result = thermo.run_thermo_ensemble(
        candidates,
        options=_options(min_retained=1),
        hf3c_runner=hf3c,
        mrrho_runner=mrrho,
        directory=tmp_path,
        reaction_pairs=PAIRS,
    )
    artifacts = thermo.write_thermo_artifacts(tmp_path, result)
    frames = read_ensemble_frames(Path(artifacts["conformers_xyz"]))
    assert len(frames) == result.n_conformers == 2
    assert all(frame.energy_hartree is not None for frame in frames)
    # The first token of every comment is G_total in hartree.
    for frame, record in zip(frames, result.frames):
        assert frame.energy_hartree == pytest.approx(record.g_total_hartree)
    energies = Path(artifacts["conformers_energies"]).read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(energies) == 2

    payload = json.loads(Path(artifacts["thermo_json"]).read_text(encoding="utf-8"))
    assert payload["schema_version"] == "avgconf_thermo.v1"
    assert payload["n_valid"] == 2
    assert payload["n_pool"] == 3
    assert payload["status"] == "incomplete"
    assert payload["best_thermo"] == result.best_thermo
    best = read_ensemble_frames(Path(artifacts["best_conformer"]))
    assert len(best) == 1
    assert best[0].energy_hartree == pytest.approx(result.frames[0].g_total_hartree)


def test_missing_n_imag_key_is_not_treated_as_a_valid_zero_imaginary_frame(
    tmp_path: Path,
) -> None:
    candidates = [_candidate("conf_0000", -100.0, hit=True)]

    def hf3c(_candidate, _out):
        return {"status": "ok", "energy_hartree": -200.0}

    def mrrho(_candidate, _out):
        return {"status": "ok", "g_rrho_hartree": 0.5}

    result = thermo.run_thermo_ensemble(
        candidates,
        options=_options(min_retained=1),
        hf3c_runner=hf3c,
        mrrho_runner=mrrho,
        directory=tmp_path,
        reaction_pairs=PAIRS,
    )
    assert not result.ok
    assert result.n_valid == 0
    assert "missing_n_imag" in (result.records[0].error or "")
