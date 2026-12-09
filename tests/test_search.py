"""Behavioural tests for the CPU refinement stage (all QC backends mocked)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from avgconf import xyz
from avgconf.search import run_search

from support import (
    FakeBackends,
    embed_frames,
    small_config,
    write_generation_asset,
)

HEXANE = "CCCCCC"
CHIRAL = "C[C@H](O)CC"  # 2-butanol, one tetrahedral centre


def _run(tmp_path: Path, config, backends: FakeBackends, *, n_confs: int = 24, **kwargs):
    generation = tmp_path / "gen"
    frames = embed_frames(HEXANE, n_confs)
    manifest = write_generation_asset(generation, HEXANE, frames)
    result = run_search(
        generation / "accepted.xyz",
        config,
        tmp_path / "search",
        generated_manifest=manifest,
        **kwargs,
    )
    return result, tmp_path / "search"


def _patch_backends(monkeypatch: pytest.MonkeyPatch, fake: FakeBackends) -> FakeBackends:
    monkeypatch.setattr("avgconf.search.xtb_runner.optimize", fake.optimize)
    monkeypatch.setattr("avgconf.search.orca_runner.single_point", fake.single_point)
    monkeypatch.setattr("avgconf.search.xtb_runner.enso_thermo", fake.enso_thermo)
    return fake


def test_free_energy_search_writes_g_sorted_ensemble(
    backends: FakeBackends, tmp_path: Path
) -> None:
    result, directory = _run(tmp_path, small_config(), backends)

    assert result.status == "complete", result.error
    assert result.yield_tier == "normal"
    assert result.thermo_status == "complete"
    assert result.n_conformers > 0
    assert result.n_conformers == result.n_retained

    manifest = json.loads((directory / "search_manifest.json").read_text())
    assert manifest["schema_version"] == "avgconf_search.v1"
    assert manifest["status"] == "complete"
    ensemble = manifest["evidence"]["conformer_ensemble"]
    assert ensemble["energy_basis"] == "hf3c_plus_mrrho"
    assert ensemble["n_conformers"] == result.n_conformers
    assert manifest["best_energy"]["basis"] == "g_hf3c_plus_mrrho"

    frames = xyz.read_frames(directory / "conformers.xyz")
    energies = [
        float(line.split()[1])
        for line in (directory / "conformers.energies").read_text().splitlines()
        if line.strip()
    ]
    assert len(frames) == result.n_conformers == len(energies)
    assert energies[0] == pytest.approx(0.0, abs=1e-9)
    assert energies == sorted(energies)
    # The first frame carries the free energy in its comment and is the best.
    assert frames[0].energy_hartree is not None
    best = xyz.read_frames(directory / "best_conformer.xyz")[0]
    assert np.allclose(best.coords, frames[0].coords, atol=1e-8)

    assert (directory / "candidates.xyz").is_file()
    assert (directory / "candidates.energies").is_file()
    assert (directory / "basins.json").is_file()
    assert (directory / "thermo.json").is_file()
    assert (directory / "refine.log").is_file()
    assert result.n_optimized > result.n_conformers  # dedup happened


def test_electronic_only_skips_thermochemistry(
    backends: FakeBackends, tmp_path: Path
) -> None:
    result, directory = _run(tmp_path, small_config("electronic_energy_only"), backends)

    assert result.status == "complete"
    assert result.thermo_status == "skipped"
    assert backends.hf3c_calls == []
    assert backends.mrrho_calls == []
    manifest = json.loads((directory / "search_manifest.json").read_text())
    ensemble = manifest["evidence"]["conformer_ensemble"]
    assert ensemble["energy_basis"] == "gfn2_electronic"
    assert manifest["best_energy"]["basis"] == "gfn2_electronic"
    assert manifest["thermochemistry"]["status"] == "skipped"
    frames = xyz.read_frames(directory / "conformers.xyz")
    assert len(frames) == result.n_conformers
    # Electronic mode keeps every retained candidate but still sorts by E.
    comments = [frame.comment for frame in frames]
    relative = [float(item.split("rel=")[1].split()[0]) for item in comments]
    assert relative == sorted(relative)


def test_low_stereo_yield_fails_before_optimisation(
    backends: FakeBackends, tmp_path: Path
) -> None:
    generation = tmp_path / "gen"
    frames = embed_frames(HEXANE, 2)
    manifest = write_generation_asset(generation, HEXANE, frames)
    config = small_config(min_accepted=4)
    result = run_search(
        generation / "accepted.xyz",
        config,
        tmp_path / "search",
        generated_manifest=manifest,
    )
    assert result.status == "failed"
    assert result.failure_type == "low_stereo_yield"
    assert result.yield_tier == "failed"
    assert backends.opt_calls == []


def test_mirrored_optimised_geometries_fail_post_opt_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _patch_backends(monkeypatch, FakeBackends(mirror=True))
    generation = tmp_path / "gen"
    frames = embed_frames(CHIRAL, 12)
    manifest = write_generation_asset(generation, CHIRAL, frames)
    result = run_search(
        generation / "accepted.xyz",
        small_config(min_accepted=4, min_retained=1),
        tmp_path / "search",
        generated_manifest=manifest,
    )
    assert result.status == "failed"
    assert result.failure_type == "post_opt_stereo_failure"
    assert len(fake.opt_calls) == 12


def test_relaxation_failure_fraction_is_a_hard_gate(
    backends: FakeBackends, tmp_path: Path
) -> None:
    generation = tmp_path / "gen"
    frames = embed_frames(HEXANE, 12)
    manifest = write_generation_asset(generation, HEXANE, frames)
    backends.opt_failure_ids = {f"conf_{index:04d}" for index in range(12)}
    result = run_search(
        generation / "accepted.xyz",
        small_config(min_accepted=4),
        tmp_path / "search",
        generated_manifest=manifest,
    )
    assert result.status == "failed"
    assert result.failure_type == "relaxation_failed"


def test_thermo_incomplete_keeps_successful_g_frames(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Equal electronic energies keep the candidate order deterministic, so the
    # first frame is certainly a basin representative and certainly in the pool.
    fake = _patch_backends(monkeypatch, FakeBackends(energy_step=0.0))
    fake.hf3c_failure_ids = {"conf_0000"}
    fake.mrrho_failure_ids = {"conf_0000"}
    result, directory = _run(tmp_path, small_config(min_retained=3), fake)
    assert result.status == "complete", result.error
    assert result.thermo_status == "incomplete"
    thermo = json.loads((directory / "thermo.json").read_text())
    assert thermo["status"] == "incomplete"
    assert thermo["n_rejected"] == 1
    assert thermo["n_valid"] == result.n_conformers
    assert result.n_conformers == result.n_retained - 1
    assert len(xyz.read_frames(directory / "conformers.xyz")) == result.n_conformers


def test_thermo_total_failure_is_failed_job(
    backends: FakeBackends, tmp_path: Path
) -> None:
    generation = tmp_path / "gen"
    frames = embed_frames(HEXANE, 12)
    manifest = write_generation_asset(generation, HEXANE, frames)
    backends.hf3c_failure_ids = {f"conf_{index:04d}" for index in range(12)}
    result = run_search(
        generation / "accepted.xyz",
        small_config(min_accepted=4),
        tmp_path / "search",
        generated_manifest=manifest,
    )
    assert result.status == "failed"
    assert result.failure_type == "thermo_failed"


def test_second_run_reuses_complete_job_without_backend_calls(
    backends: FakeBackends, tmp_path: Path
) -> None:
    first, directory = _run(tmp_path, small_config(), backends)
    assert first.status == "complete"
    backends.opt_calls.clear()
    backends.hf3c_calls.clear()
    backends.mrrho_calls.clear()
    second = run_search(
        tmp_path / "gen" / "accepted.xyz",
        small_config(),
        directory,
        generated_manifest=tmp_path / "gen" / "generation_manifest.json",
    )
    assert second.status == "complete"
    assert second.reused is True
    assert backends.opt_calls == []
    assert backends.hf3c_calls == []
    assert backends.mrrho_calls == []


def test_recompute_thermo_reuses_the_optimised_geometries(
    backends: FakeBackends, tmp_path: Path
) -> None:
    first, directory = _run(tmp_path, small_config(), backends)
    assert first.status == "complete"
    backends.opt_calls.clear()
    backends.hf3c_calls.clear()
    backends.mrrho_calls.clear()
    second = run_search(
        tmp_path / "gen" / "accepted.xyz",
        small_config(),
        directory,
        generated_manifest=tmp_path / "gen" / "generation_manifest.json",
        recompute="thermo",
    )
    assert second.status == "complete"
    assert second.reused is False
    assert backends.opt_calls == []
    assert backends.hf3c_calls  # the free-energy layer ran again


def test_atom_order_mismatch_is_a_hard_error(
    backends: FakeBackends, tmp_path: Path
) -> None:
    generation = tmp_path / "gen"
    frames = embed_frames(HEXANE, 12)
    # Corrupt the symbols in the accepted file while keeping the manifest.
    accepted = generation / "accepted.xyz"
    generation.mkdir(parents=True, exist_ok=True)
    from avgconf.manifest import sha256_file, atomic_write_json

    symbols = list(frames[0][0])
    symbols[0] = "O" if symbols[0] != "O" else "C"
    xyz.write_frames(
        accepted,
        [xyz.Frame(symbols=tuple(symbols), coords=frames[0][1])],
    )
    manifest = {
        "schema_version": "avgflow_generation.v1",
        "molecule_id": "mol",
        "smiles": HEXANE,
        "charge": 0,
        "multiplicity": 1,
        "complete": True,
        "n_frames": 1,
        "n_accepted": 1,
        "target_accepted": 1,
        "accepted_sha256": sha256_file(accepted),
        "device": "gpu",
        "symbols": list(frames[0][0]),
        "natoms": len(frames[0][0]),
    }
    atomic_write_json(generation / "generation_manifest.json", manifest)
    result = run_search(
        accepted,
        small_config(min_accepted=1),
        tmp_path / "search",
        generated_manifest=generation / "generation_manifest.json",
    )
    assert result.status == "failed"
    assert result.failure_type == "atom_order_mismatch"


def test_accepted_hash_mismatch_is_detected(
    backends: FakeBackends, tmp_path: Path
) -> None:
    generation = tmp_path / "gen"
    frames = embed_frames(HEXANE, 12)
    manifest = write_generation_asset(generation, HEXANE, frames)
    accepted = generation / "accepted.xyz"
    accepted.write_text(accepted.read_text() + "\n", encoding="utf-8")
    result = run_search(
        accepted,
        small_config(min_accepted=4),
        tmp_path / "search",
        generated_manifest=manifest,
    )
    assert result.status == "failed"
    assert result.failure_type == "raw_hash_mismatch"
