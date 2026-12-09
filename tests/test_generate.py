"""Offline contract tests for the GPU generation job boundary.

No GPU, no jax and no AvgFlow virtual environment here: ``subprocess.run`` is
replaced and the fake writes exactly the files the real launcher would write.
Every value in those files is derived from the argv the job built, so an argv
regression (wrong seed, wrong target, wrong out dir, ...) surfaces as a
validation failure instead of passing silently.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from avgconf import generate as generate_module
from avgconf.config import Config, load_config
from avgconf.errors import GenerationError, PreflightError
from avgconf.generate import (
    LAUNCHER_PATH,
    MANIFEST_SCHEMA_VERSION,
    GenerationResult,
    job_seed,
    np_seed_from_job_seed,
    run_generation,
)
from avgconf.manifest import hash_json, read_json, sha256_file
from avgconf.molecule import MoleculeSpec
from avgconf.preflight import expected_symbols

RAW_NAME = "raw.xyz"
ACCEPTED_NAME = "accepted.xyz"
STEREO_NAME = "stereo.jsonl"
MANIFEST_NAME = "generation_manifest.json"
LOG_NAME = "avgflow.log"
LOCK_NAME = ".avgflow_gpu.lock"

#: The generation_manifest.json file contract (CONTRACTS.md), minus the optional
#: reaction_center_bonds extension.
CONTRACT_MANIFEST_KEYS = (
    "schema_version",
    "molecule_id",
    "smiles",
    "charge",
    "multiplicity",
    "model",
    "checkpoint",
    "checkpoint_sha256",
    "generation_config",
    "generation_config_sha256",
    "symbols",
    "natoms",
    "n_seeds",
    "max_raw_conformers",
    "target_accepted",
    "n_frames",
    "n_accepted",
    "n_mirrored_rescued",
    "stereo_filtered",
    "stereo",
    "n_steps",
    "solver",
    "t_schedule",
    "batch_size",
    "device",
    "jax_version",
    "job_seed",
    "np_seed",
    "rounds",
    "raw_sha256",
    "accepted_sha256",
    "complete",
    "wall_s",
)


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _write_config(
    tmp_path: Path,
    *,
    enabled: bool = True,
    gpu_lock: bool = True,
    target_accepted: int = 2,
    max_raw: int = 4,
    round_raw_size: int = 2,
    low_yield_ceiling: int = 2,
    timeout_seconds: int = 60,
    max_atoms_exclusive: int = 100,
    require_explicit: bool = True,
    exclude_nitrogen: bool = True,
    rescue_mirror: bool = True,
) -> Config:
    """Materialise a throwaway AvgFlow installation and load a real Config."""

    repo = tmp_path / "avgflow_repo"
    repo.mkdir(exist_ok=True)
    python = tmp_path / "avgflow_python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    checkpoint = tmp_path / "avgflow_64m.pkl"
    checkpoint.write_bytes(b"fake-checkpoint")
    generation_config = tmp_path / "avgflow_64m_gen.yaml"
    generation_config.write_text("n_steps: 100\n", encoding="utf-8")
    payload = {
        "avgflow": {
            "enabled": enabled,
            "repo": str(repo),
            "python": str(python),
            "checkpoint": str(checkpoint),
            "generation_config": str(generation_config),
            "device": "gpu",
            "batch_size": 64,
            "batch_fallbacks": [32, 16],
            "n_steps": 100,
            "solver": "euler",
            "t_schedule": "uniform",
            "max_atoms_exclusive": max_atoms_exclusive,
            "timeout_seconds": timeout_seconds,
            "gpu_lock": gpu_lock,
        },
        "generation": {
            "target_accepted": target_accepted,
            "max_raw_conformers": max_raw,
            "round_raw_size": round_raw_size,
            "stereo": {
                "low_yield_ceiling": low_yield_ceiling,
                "require_explicit": require_explicit,
                "exclude_nitrogen_centres": exclude_nitrogen,
                "rescue_global_mirror": rescue_mirror,
            },
        },
    }
    user_config = tmp_path / "config.yaml"
    user_config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return load_config(user_config)


def _spec(
    *,
    molecule_id: str = "row_034_1",
    smiles: str = "CCO",
    charge: int = 0,
    multiplicity: int = 1,
    reaction_center_bonds: tuple[tuple[int, int], ...] = (),
) -> MoleculeSpec:
    return MoleculeSpec(
        molecule_id=molecule_id,
        smiles=smiles,
        charge=charge,
        multiplicity=multiplicity,
        reaction_center_bonds=reaction_center_bonds,
    )


def _out_dir(tmp_path: Path, molecule_id: str = "row_034_1") -> Path:
    return tmp_path / "run" / molecule_id / "00_generate"


def _argv(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def _write_xyz(
    path: Path,
    symbols: tuple[str, ...],
    n_frames: int,
    *,
    label: str = "frame",
) -> None:
    lines: list[str] = []
    for index in range(n_frames):
        lines.append(str(len(symbols)))
        lines.append(f"avgflow {label}={index}")
        for symbol in symbols:
            lines.append(f"{symbol} 0.0 0.0 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_bonds(text: str) -> list[list[int]]:
    pairs: list[list[int]] = []
    for chunk in str(text or "").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        left, right = chunk.split(":")
        pairs.append([int(left), int(right)])
    return pairs


def _write_launcher_outputs(
    out_dir: Path,
    command: list[str],
    *,
    symbols: tuple[str, ...] | None = None,
    n_frames: int | None = None,
    n_accepted: int | None = None,
    raw_frames: int | None = None,
    accepted_frames: int | None = None,
    stereo_records: int | None = None,
    comprehensive: bool | None = None,
    manifest_overrides: dict | None = None,
    drop_keys: tuple[str, ...] = (),
) -> None:
    """Write exactly what the real launcher writes, derived from the argv."""

    out_dir.mkdir(parents=True, exist_ok=True)
    smiles = _argv(command, "--smiles")
    target_accepted = int(_argv(command, "--target-accepted"))
    max_raw = int(_argv(command, "--n-seeds"))
    symbols = tuple(symbols) if symbols is not None else expected_symbols(smiles)
    n_frames = int(n_frames if n_frames is not None else max_raw)
    n_accepted = int(
        n_accepted if n_accepted is not None else (target_accepted if target_accepted else 0)
    )
    raw_frames = int(raw_frames if raw_frames is not None else n_frames)
    accepted_frames = int(
        accepted_frames if accepted_frames is not None else n_accepted
    )
    complete = (
        bool(comprehensive)
        if comprehensive is not None
        else (target_accepted <= 0 or n_accepted >= target_accepted)
    )

    raw_path = out_dir / RAW_NAME
    _write_xyz(raw_path, symbols, raw_frames, label="raw_frame")
    accepted_path = out_dir / ACCEPTED_NAME
    if target_accepted > 0:
        _write_xyz(accepted_path, symbols, accepted_frames, label="accepted_frame")
        records = (
            [{"stage": "raw", "frame_index": index, "ok": True} for index in range(n_frames)]
            if stereo_records is None
            else [
                {"stage": "raw", "frame_index": index, "ok": True}
                for index in range(int(stereo_records))
            ]
        )
        (out_dir / STEREO_NAME).write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    checkpoint = Path(_argv(command, "--checkpoint"))
    generation_config = (
        _argv(command, "--generation-config")
        if "--generation-config" in command
        else None
    )
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "molecule_id": _argv(command, "--molecule-id"),
        "smiles": smiles,
        "charge": int(_argv(command, "--charge")),
        "multiplicity": int(_argv(command, "--multiplicity")),
        "reaction_center_bonds": (
            _parse_bonds(_argv(command, "--reaction-center-bonds"))
            if "--reaction-center-bonds" in command
            else []
        ),
        "model": "avgflow_64m",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "generation_config": (
            str(Path(generation_config).resolve()) if generation_config else None
        ),
        "generation_config_sha256": (
            sha256_file(generation_config) if generation_config else None
        ),
        "symbols": list(symbols),
        "symbols_sha256": hash_json(list(symbols)),
        "natoms": len(symbols),
        "n_seeds": max_raw,
        "max_raw_conformers": max_raw,
        "target_accepted": target_accepted,
        "n_frames": n_frames,
        "n_accepted": n_accepted,
        "n_mirrored_rescued": 0,
        "stereo_filtered": True,
        "stereo": {
            "stage": "raw",
            "n_checked": n_frames,
            "n_accepted": n_accepted,
            "n_mirrored_rescued": 0,
            "n_rejected": n_frames - n_accepted,
            "pass_rate": (n_accepted / n_frames) if n_frames else 0.0,
        },
        "n_steps": int(_argv(command, "--steps")),
        "solver": _argv(command, "--solver"),
        "t_schedule": _argv(command, "--t-schedule"),
        "batch_size": int(_argv(command, "--batch")),
        "device": _argv(command, "--device"),
        "jax_version": "0.5.0",
        "job_seed": int(_argv(command, "--seed")),
        "np_seed": int(_argv(command, "--np-seed")),
        "rounds": [
            {"round": 0, "seed": 1, "np_seed": 1, "n_raw": n_frames, "batch": 64,
             "wall_s": 1.0, "raw_sha256": sha256_file(raw_path), "complete": True}
        ],
        "raw_sha256": sha256_file(raw_path),
        "accepted_sha256": (
            sha256_file(accepted_path) if target_accepted > 0 else None
        ),
        "complete": bool(complete),
        "wall_s": 1.0,
    }
    manifest.update(manifest_overrides or {})
    for key in drop_keys:
        manifest.pop(key, None)
    (out_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _fake_launcher(
    out_dir: Path,
    *,
    captured: list[list[str]] | None = None,
    returncode: int = 0,
    stdout: str = "ok\n",
    stderr: str = "",
    write_outputs: bool = True,
    **output_kwargs,
):
    """A stand-in for the AvgFlow launcher subprocess."""

    def run(command, **_kwargs):
        if captured is not None:
            captured.append(list(command))
        if write_outputs:
            _write_launcher_outputs(out_dir, list(command), **output_kwargs)
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)

    return run


def _launch(config: Config, spec: MoleculeSpec, out_dir: Path, side_effect, **kwargs):
    with patch.object(generate_module.subprocess, "run", side_effect=side_effect):
        return run_generation(spec, config, out_dir, **kwargs)


# ---------------------------------------------------------------------------
# Happy path: argv, manifest contract, evidence
# ---------------------------------------------------------------------------


def test_success_builds_the_full_launcher_argv(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    captured: list[list[str]] = []
    result = _launch(
        config,
        spec,
        out_dir,
        _fake_launcher(out_dir, captured=captured),
    )

    assert isinstance(result, GenerationResult)
    assert result.status == "complete"
    assert result.reused is False
    assert result.n_frames == 4
    assert result.n_accepted == 2
    assert result.target_accepted == 2
    assert result.n_mirrored_rescued == 0
    assert result.yield_tier == "normal"
    assert result.out_dir == out_dir
    assert result.raw_xyz == out_dir / RAW_NAME
    assert result.accepted_xyz == out_dir / ACCEPTED_NAME
    assert result.stereo_jsonl == out_dir / STEREO_NAME
    assert result.manifest_path == out_dir / MANIFEST_NAME
    assert result.log_path == out_dir / LOG_NAME
    assert result.error is None and result.failure_type is None
    assert (out_dir / LOG_NAME).read_text(encoding="utf-8") == "ok\n"

    assert len(captured) == 1
    command = captured[0]
    assert command[0] == str(config.avgflow.python)
    assert command[1] == str(LAUNCHER_PATH)
    assert LAUNCHER_PATH.name == "avgflow_generate.py"
    assert _argv(command, "--repo") == str(config.avgflow.repo)
    assert _argv(command, "--checkpoint") == str(config.avgflow.checkpoint)
    assert _argv(command, "--smiles") == "CCO"
    assert _argv(command, "--n-seeds") == "4"
    assert _argv(command, "--target-accepted") == "2"
    assert _argv(command, "--round-size") == "2"
    assert _argv(command, "--device") == "gpu"
    assert _argv(command, "--batch") == "64"
    assert _argv(command, "--batch-fallbacks") == "32,16"
    assert _argv(command, "--steps") == "100"
    assert _argv(command, "--solver") == "euler"
    assert _argv(command, "--t-schedule") == "uniform"
    assert _argv(command, "--max-atoms") == "100"
    assert _argv(command, "--out") == str(out_dir)
    assert _argv(command, "--molecule-id") == "row_034_1"
    assert _argv(command, "--charge") == "0"
    assert _argv(command, "--multiplicity") == "1"
    assert _argv(command, "--generation-config") == str(
        config.avgflow.generation_config
    )
    # Default stereo policy: all three booleans stay true (flags absent).
    assert "--no-stereo-require-explicit" not in command
    assert "--no-stereo-exclude-nitrogen" not in command
    assert "--no-stereo-rescue-mirror" not in command
    assert "--reaction-center-bonds" not in command

    seed = job_seed(
        molecule_id="row_034_1",
        smiles="CCO",
        checkpoint_sha256=sha256_file(config.avgflow.checkpoint),
        n_steps=100,
    )
    assert _argv(command, "--seed") == str(seed)
    assert _argv(command, "--np-seed") == str(np_seed_from_job_seed(seed))
    assert result.evidence["job_seed"] == seed
    assert result.evidence["np_seed"] == np_seed_from_job_seed(seed)
    assert result.evidence["preflight"]["natoms"] == 9
    assert result.evidence["launcher"]["exit_code"] == 0
    assert result.evidence["launcher"]["lock"] == str(tmp_path / "run" / LOCK_NAME)


def test_success_writes_the_manifest_file_contract(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec(charge=0, multiplicity=1)
    out_dir = _out_dir(tmp_path)
    result = _launch(config, spec, out_dir, _fake_launcher(out_dir))
    assert result.status == "complete"

    manifest = read_json(out_dir / MANIFEST_NAME)
    for key in CONTRACT_MANIFEST_KEYS:
        assert key in manifest, f"missing manifest key {key}"
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["molecule_id"] == "row_034_1"
    assert manifest["smiles"] == "CCO"
    assert manifest["charge"] == 0
    assert manifest["multiplicity"] == 1
    assert manifest["reaction_center_bonds"] == []
    assert manifest["symbols"] == list(expected_symbols("CCO"))
    assert manifest["natoms"] == 9
    assert manifest["symbols_sha256"] == result.evidence["preflight"]["symbols_sha256"]
    assert manifest["n_frames"] == 4
    assert manifest["n_accepted"] == 2
    assert manifest["target_accepted"] == 2
    assert manifest["job_seed"] == result.evidence["job_seed"]
    assert manifest["np_seed"] == result.evidence["np_seed"]
    assert manifest["complete"] is True
    assert manifest["raw_sha256"] == sha256_file(out_dir / RAW_NAME)
    assert manifest["accepted_sha256"] == sha256_file(out_dir / ACCEPTED_NAME)


def test_reaction_center_bonds_are_carried_into_the_manifest(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec(reaction_center_bonds=((1, 2), (3, 4)))
    out_dir = _out_dir(tmp_path)
    captured: list[list[str]] = []
    result = _launch(
        config, spec, out_dir, _fake_launcher(out_dir, captured=captured)
    )
    assert result.status == "complete"
    command = captured[0]
    assert _argv(command, "--reaction-center-bonds") == "1:2,3:4"
    assert result.evidence["reaction_center_bonds"] == [[1, 2], [3, 4]]
    assert read_json(out_dir / MANIFEST_NAME)["reaction_center_bonds"] == [
        [1, 2],
        [3, 4],
    ]


def test_stereo_policy_booleans_are_forwarded_as_negative_flags(tmp_path: Path) -> None:
    config = _write_config(
        tmp_path,
        require_explicit=False,
        exclude_nitrogen=False,
        rescue_mirror=False,
    )
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    captured: list[list[str]] = []
    result = _launch(
        config, spec, out_dir, _fake_launcher(out_dir, captured=captured)
    )
    assert result.status == "complete"
    command = captured[0]
    assert "--no-stereo-require-explicit" in command
    assert "--no-stereo-exclude-nitrogen" in command
    assert "--no-stereo-rescue-mirror" in command


def test_yield_tier_is_low_yield_below_the_ceiling(tmp_path: Path) -> None:
    config = _write_config(tmp_path, low_yield_ceiling=10)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(config, spec, out_dir, _fake_launcher(out_dir))
    assert result.status == "complete"
    assert result.n_accepted == 2
    assert result.yield_tier == "low_yield"


# ---------------------------------------------------------------------------
# GPU lock
# ---------------------------------------------------------------------------


def test_gpu_lock_lives_at_the_run_root_not_the_molecule_dir(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(config, spec, out_dir, _fake_launcher(out_dir))
    assert result.status == "complete"
    assert (tmp_path / "run" / LOCK_NAME).is_file()
    assert not (out_dir / LOCK_NAME).exists()
    assert not (out_dir.parent / LOCK_NAME).exists()


def test_explicit_lock_dir_is_honoured(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = tmp_path / "standalone" / "job"  # not a 00_generate directory
    lock_root = tmp_path / "run_root"
    result = _launch(
        config,
        spec,
        out_dir,
        _fake_launcher(out_dir),
        lock_dir=lock_root,
    )
    assert result.status == "complete"
    assert (lock_root / LOCK_NAME).is_file()
    assert not (out_dir / LOCK_NAME).exists()


def test_derived_lock_root_for_standalone_out_dir(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = tmp_path / "standalone" / "job"  # not a 00_generate directory
    result = _launch(config, spec, out_dir, _fake_launcher(out_dir))
    assert result.status == "complete"
    assert (out_dir / LOCK_NAME).is_file()


def test_gpu_lock_can_be_disabled(tmp_path: Path) -> None:
    config = _write_config(tmp_path, gpu_lock=False)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(config, spec, out_dir, _fake_launcher(out_dir))
    assert result.status == "complete"
    assert not (tmp_path / "run" / LOCK_NAME).exists()


def test_gpu_busy_raises_generation_error_with_exit_code_11(tmp_path: Path) -> None:
    import fcntl

    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    lock_root = tmp_path / "run"
    lock_root.mkdir(parents=True)
    lock_path = lock_root / LOCK_NAME
    with lock_path.open("a+", encoding="utf-8") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.object(
            generate_module.subprocess,
            "run",
            side_effect=AssertionError("gpu_busy must not launch"),
        ):
            with pytest.raises(GenerationError) as exc:
                run_generation(spec, config, out_dir)
    assert exc.value.exit_code == 11
    assert exc.value.reason == "gpu_busy"
    assert exc.value.failure_type == "gpu_busy"
    assert str(lock_path) in str(exc.value)


# ---------------------------------------------------------------------------
# Reuse
# ---------------------------------------------------------------------------


def test_completed_generation_is_reused_without_a_subprocess(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    first = _launch(config, spec, out_dir, _fake_launcher(out_dir))
    assert first.reused is False

    second = _launch(
        config,
        spec,
        out_dir,
        AssertionError("a completed generation must not relaunch"),
    )
    assert second.status == "complete"
    assert second.reused is True
    assert second.n_frames == first.n_frames
    assert second.n_accepted == first.n_accepted
    assert second.evidence["reused"] is True
    assert second.evidence["launcher"]["command"] is None


def test_changed_molecule_id_invalidates_reuse(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    out_dir = _out_dir(tmp_path)
    first = _launch(config, _spec(), out_dir, _fake_launcher(out_dir))
    assert first.reused is False

    captured: list[list[str]] = []
    second = _launch(
        config,
        _spec(molecule_id="row_034_2"),
        out_dir,
        _fake_launcher(out_dir, captured=captured),
    )
    assert len(captured) == 1
    assert second.reused is False


def test_raw_hash_mismatch_forces_regeneration(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    _launch(config, spec, out_dir, _fake_launcher(out_dir))
    (out_dir / RAW_NAME).write_text("tampered\n", encoding="utf-8")

    captured: list[list[str]] = []
    result = _launch(
        config, spec, out_dir, _fake_launcher(out_dir, captured=captured)
    )
    assert len(captured) == 1
    assert result.reused is False
    assert result.status == "complete"


def test_tampered_accepted_xyz_forces_regeneration(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    _launch(config, spec, out_dir, _fake_launcher(out_dir))
    symbols = expected_symbols("CCO")
    _write_xyz(out_dir / ACCEPTED_NAME, symbols, 1, label="accepted_frame")

    captured: list[list[str]] = []
    result = _launch(
        config, spec, out_dir, _fake_launcher(out_dir, captured=captured)
    )
    assert len(captured) == 1
    assert result.reused is False


def test_changed_checkpoint_invalidates_reuse(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    _launch(config, spec, out_dir, _fake_launcher(out_dir))
    Path(config.avgflow.checkpoint).write_bytes(b"a-different-checkpoint")

    captured: list[list[str]] = []
    result = _launch(
        config, spec, out_dir, _fake_launcher(out_dir, captured=captured)
    )
    assert len(captured) == 1
    assert result.reused is False
    assert result.evidence["checkpoint_sha256"] == sha256_file(
        config.avgflow.checkpoint
    )


def test_changed_generation_config_invalidates_reuse(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    _launch(config, spec, out_dir, _fake_launcher(out_dir))
    Path(config.avgflow.generation_config).write_text(
        "n_steps: 40\n", encoding="utf-8"
    )

    captured: list[list[str]] = []
    result = _launch(
        config, spec, out_dir, _fake_launcher(out_dir, captured=captured)
    )
    assert len(captured) == 1
    assert result.reused is False
    assert result.evidence["generation_config_sha256"] == sha256_file(
        config.avgflow.generation_config
    )


def test_recompute_forces_a_relaunch(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    _launch(config, spec, out_dir, _fake_launcher(out_dir))

    captured: list[list[str]] = []
    result = _launch(
        config,
        spec,
        out_dir,
        _fake_launcher(out_dir, captured=captured),
        recompute=True,
    )
    assert len(captured) == 1
    assert result.reused is False


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------


def test_dry_run_writes_only_a_skipped_manifest(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(
        config,
        spec,
        out_dir,
        AssertionError("dry-run must not launch the GPU job"),
        dry_run=True,
    )

    assert result.status == "skipped"
    assert result.reused is False
    assert result.n_frames == 0 and result.n_accepted == 0
    assert result.raw_xyz is None and result.accepted_xyz is None
    assert result.stereo_jsonl is None and result.log_path is None
    assert not (out_dir / RAW_NAME).exists()
    assert not (out_dir / ACCEPTED_NAME).exists()
    assert not (out_dir / STEREO_NAME).exists()

    manifest = read_json(out_dir / MANIFEST_NAME)
    assert manifest["status"] == "skipped"
    assert manifest["synthetic"] is True
    assert manifest["files"] == []
    assert manifest["complete"] is False
    assert manifest["dry_run"] is True
    assert "raw_sha256" not in manifest
    assert "accepted_sha256" not in manifest
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["molecule_id"] == "row_034_1"
    assert manifest["smiles"] == "CCO"
    assert manifest["charge"] == 0
    assert manifest["multiplicity"] == 1
    assert manifest["target_accepted"] == 2
    assert manifest["natoms"] == 9
    assert manifest["symbols_sha256"] == result.evidence["preflight"]["symbols_sha256"]
    assert manifest["job_seed"] == job_seed(
        molecule_id="row_034_1",
        smiles="CCO",
        checkpoint_sha256=sha256_file(config.avgflow.checkpoint),
        n_steps=100,
    )
    assert result.evidence["dry_run"] is True
    assert result.evidence["synthetic"] is True
    assert result.evidence["files"] == []


def test_dry_run_does_not_clobber_a_complete_artifact(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    _launch(config, spec, out_dir, _fake_launcher(out_dir))

    result = _launch(
        config,
        spec,
        out_dir,
        AssertionError("dry-run must not launch the GPU job"),
        dry_run=True,
    )
    assert result.status == "complete"
    assert result.reused is True
    manifest = read_json(out_dir / MANIFEST_NAME)
    assert manifest["complete"] is True
    assert "synthetic" not in manifest


# ---------------------------------------------------------------------------
# Launcher exit codes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("returncode", "failure_type"),
    [
        (10, "no_gpu"),
        (11, "oom"),
        (12, "atom_limit"),
        (13, "checkpoint"),
        (14, "low_stereo_yield"),
        (1, "oom"),
        (3, "oom"),
    ],
)
def test_launcher_exit_codes_are_mapped(
    tmp_path: Path, returncode: int, failure_type: str
) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    writes_outputs = returncode == 14
    result = _launch(
        config,
        spec,
        out_dir,
        _fake_launcher(
            out_dir,
            returncode=returncode,
            stderr="boom\n",
            write_outputs=writes_outputs,
            n_accepted=1 if writes_outputs else None,
        ),
    )

    assert result.status == "failed"
    assert result.failure_type == failure_type
    assert result.yield_tier == "failed"
    assert result.reused is False
    assert result.error is not None and "boom" in result.error
    assert result.evidence["launcher"]["exit_code"] == returncode
    if writes_outputs:
        assert result.n_frames == 4
        assert result.n_accepted == 1
        assert read_json(out_dir / MANIFEST_NAME)["complete"] is False
    else:
        assert result.n_frames == 0
        assert result.manifest_path is None


# ---------------------------------------------------------------------------
# Fresh-run output validation
# ---------------------------------------------------------------------------


def test_symbol_mismatch_fails_and_marks_the_manifest_incomplete(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(
        config,
        spec,
        out_dir,
        _fake_launcher(
            out_dir,
            symbols=("C", "C", "O", "H", "H", "H", "H", "H", "N"),
        ),
    )
    assert result.status == "failed"
    assert result.failure_type == "atom_order_mismatch"
    assert result.evidence["launcher"]["exit_code"] == 12
    manifest = read_json(out_dir / MANIFEST_NAME)
    assert manifest["complete"] is False
    assert manifest["validation_failure"] == "atom_order_mismatch"


def test_raw_frame_mismatch_fails(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(
        config, spec, out_dir, _fake_launcher(out_dir, raw_frames=2)
    )
    assert result.status == "failed"
    assert result.failure_type == "raw_frame_mismatch"
    assert result.n_frames == 4


def test_accepted_frame_mismatch_fails(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(
        config, spec, out_dir, _fake_launcher(out_dir, accepted_frames=1)
    )
    assert result.status == "failed"
    assert result.failure_type == "accepted_frame_mismatch"


def test_low_stereo_yield_after_a_zero_exit_is_not_complete(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(
        config,
        spec,
        out_dir,
        _fake_launcher(out_dir, n_accepted=1, comprehensive=True),
    )
    assert result.status == "failed"
    assert result.failure_type == "low_stereo_yield"
    assert result.evidence["launcher"]["exit_code"] == 14
    assert result.n_accepted == 1
    manifest = read_json(out_dir / MANIFEST_NAME)
    assert manifest["complete"] is False
    assert manifest["validation_failure"] == "low_stereo_yield"


def test_missing_outputs_fail(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(
        config, spec, out_dir, _fake_launcher(out_dir, write_outputs=False)
    )
    assert result.status == "failed"
    assert result.failure_type == "missing_outputs"
    assert result.raw_xyz is None
    assert result.manifest_path is None


@pytest.mark.parametrize(
    ("output_kwargs", "failure_type", "exit_code"),
    [
        ({"manifest_overrides": {"schema_version": "nope"}}, "invalid_manifest", 11),
        ({"drop_keys": ("molecule_id",)}, "invalid_manifest", 11),
        ({"manifest_overrides": {"stereo_filtered": False}}, "stereo_not_filtered", 11),
        ({"manifest_overrides": {"target_accepted": 5}}, "target_mismatch", 11),
        ({"manifest_overrides": {"job_seed": 1}}, "seed_mismatch", 11),
        (
            {"manifest_overrides": {"raw_sha256": "sha256:" + "0" * 64}},
            "raw_hash_mismatch",
            11,
        ),
        (
            {"manifest_overrides": {"accepted_sha256": "sha256:" + "0" * 64}},
            "accepted_hash_mismatch",
            11,
        ),
        (
            {"manifest_overrides": {"checkpoint_sha256": "sha256:" + "0" * 64}},
            "checkpoint_mismatch",
            13,
        ),
        ({"stereo_records": 0}, "stereo_records_missing", 11),
        ({"comprehensive": False, "n_accepted": 1}, "incomplete_generation", 11),
    ],
)
def test_output_validation_failures(
    tmp_path: Path,
    output_kwargs: dict,
    failure_type: str,
    exit_code: int,
) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(
        config, spec, out_dir, _fake_launcher(out_dir, **output_kwargs)
    )
    assert result.status == "failed"
    assert result.failure_type == failure_type
    assert result.evidence["launcher"]["exit_code"] == exit_code
    assert error_is_marked_incomplete(out_dir, failure_type)


def error_is_marked_incomplete(out_dir: Path, failure_type: str) -> bool:
    manifest = read_json(out_dir / MANIFEST_NAME)
    return manifest.get("complete") is False and manifest.get(
        "validation_failure"
    ) == failure_type


# ---------------------------------------------------------------------------
# Boundary errors
# ---------------------------------------------------------------------------


def test_timeout_returns_a_failed_result(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(
        config,
        spec,
        out_dir,
        subprocess.TimeoutExpired(["launcher"], 60),
    )
    assert result.status == "failed"
    assert result.failure_type == "timeout"
    assert result.evidence["launcher"]["exit_code"] == 11
    assert "timed out" in (out_dir / LOG_NAME).read_text(encoding="utf-8")


def test_preflight_failure_propagates(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    out_dir = _out_dir(tmp_path)
    with patch.object(
        generate_module.subprocess,
        "run",
        side_effect=AssertionError("preflight must run before the launcher"),
    ):
        with pytest.raises(PreflightError) as exc:
            run_generation(_spec(smiles="not-a-smiles"), config, out_dir)
    assert exc.value.code == "invalid_smiles"


# ---------------------------------------------------------------------------
# Seed policy and static contracts
# ---------------------------------------------------------------------------


def test_job_seed_is_deterministic_and_input_sensitive() -> None:
    base = job_seed(
        molecule_id="row_034_1",
        smiles="CCO",
        checkpoint_sha256="sha256:abc",
        n_steps=100,
    )
    assert base == job_seed(
        molecule_id="row_034_1",
        smiles="CCO",
        checkpoint_sha256="sha256:abc",
        n_steps=100,
    )
    assert 0 <= base <= 0xFFFFFFFF
    assert base != job_seed(
        molecule_id="row_034_2",
        smiles="CCO",
        checkpoint_sha256="sha256:abc",
        n_steps=100,
    )
    assert base != job_seed(
        molecule_id="row_034_1",
        smiles="CC",
        checkpoint_sha256="sha256:abc",
        n_steps=100,
    )
    assert base != job_seed(
        molecule_id="row_034_1",
        smiles="CCO",
        checkpoint_sha256="sha256:def",
        n_steps=100,
    )
    assert base != job_seed(
        molecule_id="row_034_1",
        smiles="CCO",
        checkpoint_sha256="sha256:abc",
        n_steps=50,
    )
    assert np_seed_from_job_seed(base) == base ^ 0x5EED


def test_launcher_is_the_only_jax_boundary_and_imports_the_local_stereo_gate() -> None:
    import re

    launcher_source = LAUNCHER_PATH.read_text(encoding="utf-8")
    assert "rph_core" not in launcher_source
    assert "from avgconf.stereo import (" in launcher_source
    assert re.search(r"^\s*import jax", launcher_source, re.MULTILINE)
    for flag in (
        "--repo",
        "--checkpoint",
        "--smiles",
        "--n-seeds",
        "--target-accepted",
        "--round-size",
        "--seed",
        "--np-seed",
        "--device",
        "--batch",
        "--batch-fallbacks",
        "--steps",
        "--solver",
        "--t-schedule",
        "--max-atoms",
        "--out",
        "--stereo-require-explicit",
        "--stereo-exclude-nitrogen",
        "--stereo-rescue-mirror",
        "--generation-config",
        "--molecule-id",
        "--charge",
        "--multiplicity",
        "--reaction-center-bonds",
    ):
        assert flag in launcher_source, f"launcher lost the {flag} flag"

    for name in ("generate.py", "preflight.py"):
        source = (
            Path(__file__).resolve().parents[1] / "avgconf" / name
        ).read_text(encoding="utf-8")
        assert "rph_core" not in source
        assert not re.search(r"^\s*import jax", source, re.MULTILINE)


def test_launcher_module_imports_without_jax() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "avgflow_launcher_under_test", LAUNCHER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert callable(module.main)


def test_dry_run_result_is_not_a_fabricated_asset(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    spec = _spec()
    out_dir = _out_dir(tmp_path)
    result = _launch(
        config,
        spec,
        out_dir,
        AssertionError("dry-run must not launch"),
        dry_run=True,
    )
    assert result.status == "skipped"
    assert result.yield_tier == "failed"
    files = {path.name for path in out_dir.iterdir()}
    assert files == {MANIFEST_NAME}
