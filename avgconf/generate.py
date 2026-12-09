"""GPU generation job orchestration.

The heavy lifting never happens in this process: it is delegated to
``scripts/avgflow_generate.py``, the only script that imports jax/flax, running
inside the AvgFlow virtual environment.  This module owns the boundary around
that one subprocess:

* static preflight (paths, SMILES, atom limit, element table, stereo targets);
* a deterministic seed policy derived from the molecule identity, the
  checkpoint hash and the sampler step count, so a rerun of the same request is
  byte-for-byte the same request;
* reuse of a completed artifact without touching the GPU;
* a run-root-level GPU file lock (``.avgflow_gpu.lock``, ``fcntl``, non
  blocking), never one lock per molecule;
* exit-code mapping (10 no GPU, 11 OOM, 12 atom limit, 13 checkpoint,
  14 low stereochemistry yield);
* full output validation: atom order, frame counts, accepted-frame count, raw
  and accepted hashes, stereo-gate evidence.

A failure is never reported as ``complete``: the launcher manifest is marked
``complete=false`` when the outputs fail validation, and the returned
:class:`GenerationResult` carries a stable ``failure_type``.

Error contract: a static contract violation raises
:class:`avgconf.errors.PreflightError`; a second generation holding the GPU lock
raises :class:`avgconf.errors.GenerationError` (exit code 11, ``gpu_busy``); a
launcher that produced output but failed returns ``status="failed"``.  The
pipeline may treat the first two as "not attempted" and the last one as a
failed attempt with evidence.
"""

from __future__ import annotations

import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

from avgconf.config import Config
from avgconf.errors import (
    EXIT_ATOM_LIMIT,
    EXIT_CHECKPOINT,
    EXIT_LOW_YIELD,
    EXIT_NO_GPU,
    EXIT_OOM,
    GenerationError,
    PreflightError,
)
from avgconf.manifest import (
    atomic_write_json,
    atomic_write_text,
    hash_json,
    read_json,
    read_jsonl,
    sha256_file,
)
from avgconf.molecule import MoleculeSpec
from avgconf.preflight import PreflightReport, preflight_molecule
from avgconf.xyz import count_frames

__all__ = [
    "GenerationResult",
    "LAUNCHER_PATH",
    "MANIFEST_SCHEMA_VERSION",
    "job_seed",
    "np_seed_from_job_seed",
    "run_generation",
]

MANIFEST_SCHEMA_VERSION = "avgflow_generation.v1"

RAW_NAME = "raw.xyz"
ACCEPTED_NAME = "accepted.xyz"
STEREO_NAME = "stereo.jsonl"
MANIFEST_NAME = "generation_manifest.json"
DECISION_NAME = "decision.json"
LOG_NAME = "avgflow.log"
GPU_LOCK_NAME = ".avgflow_gpu.lock"

#: The launcher lives in this project; the AvgFlow checkout is reached through
#: ``--repo`` because it is a separate (unversioned) installation.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER_PATH = _PROJECT_ROOT / "scripts" / "avgflow_generate.py"

#: Launcher exit code -> stable failure type.  Anything else is an OOM-class
#: failure, exactly like the RPH adapter this boundary was extracted from.
_EXIT_FAILURE_TYPES: Mapping[int, str] = {
    EXIT_NO_GPU: "no_gpu",
    EXIT_OOM: "oom",
    EXIT_ATOM_LIMIT: "atom_limit",
    EXIT_CHECKPOINT: "checkpoint",
    EXIT_LOW_YIELD: "low_stereo_yield",
}

#: Keys every launcher-written manifest must carry before it is trusted.
_REQUIRED_MANIFEST_KEYS = (
    "schema_version",
    "molecule_id",
    "smiles",
    "charge",
    "multiplicity",
    "checkpoint_sha256",
    "generation_config_sha256",
    "symbols",
    "natoms",
    "n_frames",
    "n_accepted",
    "n_mirrored_rescued",
    "target_accepted",
    "stereo_filtered",
    "job_seed",
    "np_seed",
    "raw_sha256",
    "accepted_sha256",
    "complete",
)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class GenerationResult:
    """Outcome of one ``00_generate`` stage."""

    status: str  # complete | failed | skipped
    out_dir: Path
    raw_xyz: Path | None
    accepted_xyz: Path | None
    stereo_jsonl: Path | None
    manifest_path: Path | None
    log_path: Path | None
    n_frames: int
    n_accepted: int
    target_accepted: int
    n_mirrored_rescued: int
    yield_tier: str  # failed | low_yield | normal
    reused: bool
    wall_s: float
    evidence: dict[str, Any]
    error: str | None = None
    failure_type: str | None = None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Paths:
    out_dir: Path
    raw: Path
    accepted: Path
    stereo: Path
    manifest: Path
    decision: Path
    log: Path

    @classmethod
    def from_dir(cls, out_dir: Path) -> "_Paths":
        out_dir = Path(out_dir)
        return cls(
            out_dir=out_dir,
            raw=out_dir / RAW_NAME,
            accepted=out_dir / ACCEPTED_NAME,
            stereo=out_dir / STEREO_NAME,
            manifest=out_dir / MANIFEST_NAME,
            decision=out_dir / DECISION_NAME,
            log=out_dir / LOG_NAME,
        )


class _OutputInvalid(Exception):
    """Internal: the launcher output violates the stage contract."""

    def __init__(
        self,
        failure_type: str,
        message: str,
        *,
        exit_code: int = EXIT_OOM,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.failure_type = str(failure_type)
        self.exit_code = int(exit_code)
        self.extra: dict[str, Any] = dict(extra or {})


def _hash_hex(value: Any) -> str:
    """Normalise ``sha256:<hex>`` / ``<hex>`` / ``None`` to a bare hex string."""

    return str(value or "").split(":", 1)[-1].lower()


def _same_hash(recorded: Any, current: Any) -> bool:
    left, right = _hash_hex(recorded), _hash_hex(current)
    return bool(left) and left == right


def _same_optional_hash(recorded: Any, current: Any) -> bool:
    return _hash_hex(recorded) == _hash_hex(current)


def job_seed(
    *,
    molecule_id: str,
    smiles: str,
    checkpoint_sha256: str,
    n_steps: int,
) -> int:
    """Deterministic JAX key seed for one molecule/checkpoint/step request."""

    digest = hash_json(
        {
            "molecule_id": str(molecule_id or ""),
            "smiles": str(smiles or ""),
            "checkpoint_sha256": str(checkpoint_sha256 or ""),
            "n_steps": int(n_steps),
        }
    )
    return int(str(digest).split(":", 1)[-1][:8], 16)


def np_seed_from_job_seed(seed: int) -> int:
    """AvgFlow flips positional-encoding signs through numpy, so seed it too."""

    return int(seed) ^ 0x5EED


def _first_frame_symbols(path: Path) -> tuple[str, ...] | None:
    """Read only the symbol column of the first frame (cheap sanity check)."""

    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
            while True:
                line = handle.readline()
                if not line:
                    return None
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    natoms = int(stripped)
                except ValueError:
                    return None
                if natoms <= 0:
                    return None
                # XYZ: atom count, comment line, then one line per atom.
                if not handle.readline():
                    return None
                symbols: list[str] = []
                for _ in range(natoms):
                    row = handle.readline()
                    if not row:
                        return None
                    parts = row.split()
                    if not parts:
                        return None
                    symbols.append(parts[0])
                return tuple(symbols)
    except OSError:
        return None
    return None


def _write_launcher_log(path: Path, completed: subprocess.CompletedProcess) -> None:
    text = (completed.stdout or "") + (completed.stderr or "")
    atomic_write_text(path, text)


def _tail(completed: subprocess.CompletedProcess, limit: int = 400) -> str:
    text = (completed.stderr or completed.stdout or "").strip()
    lines = text.splitlines()
    return (lines[-1] if lines else "")[:limit]


# ---------------------------------------------------------------------------
# Reuse / validation
# ---------------------------------------------------------------------------


def _validate_outputs(
    paths: _Paths,
    *,
    spec: MoleculeSpec,
    report: PreflightReport,
    target_accepted: int,
    max_raw: int,
    seed: int,
    np_seed: int,
) -> dict[str, Any]:
    """Validate a launcher output directory; return the trusted manifest.

    Raises :class:`_OutputInvalid` on the first contract violation.  The checks
    are ordered from cheap identity to expensive file hashing.
    """

    required = [paths.raw, paths.manifest]
    if target_accepted > 0:
        required.extend([paths.accepted, paths.stereo])
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise _OutputInvalid(
            "missing_outputs",
            f"launcher wrote no {', '.join(missing)}",
            exit_code=EXIT_OOM,
        )

    manifest = read_json(paths.manifest)
    if not manifest:
        raise _OutputInvalid(
            "invalid_manifest", f"{paths.manifest} is empty or not a JSON object"
        )
    absent = [key for key in _REQUIRED_MANIFEST_KEYS if key not in manifest]
    if absent:
        raise _OutputInvalid(
            "invalid_manifest",
            f"{paths.manifest} is missing required fields: {', '.join(absent)}",
            extra={"missing_fields": absent},
        )
    if str(manifest.get("schema_version")) != MANIFEST_SCHEMA_VERSION:
        raise _OutputInvalid(
            "invalid_manifest",
            f"unexpected schema_version {manifest.get('schema_version')!r} "
            f"(expected {MANIFEST_SCHEMA_VERSION!r})",
        )
    if not bool(manifest.get("complete")):
        raise _OutputInvalid(
            "incomplete_generation", f"{paths.manifest} is not marked complete"
        )

    symbols = tuple(str(item) for item in manifest.get("symbols") or ())
    if symbols != report.symbols:
        raise _OutputInvalid(
            "atom_order_mismatch",
            f"manifest symbols ({len(symbols)}) disagree with AddHs(SMILES) "
            f"({len(report.symbols)})",
            exit_code=EXIT_ATOM_LIMIT,
        )
    if str(manifest.get("smiles") or "") != spec.smiles:
        raise _OutputInvalid(
            "smiles_mismatch",
            f"manifest smiles {manifest.get('smiles')!r} != requested "
            f"{spec.smiles!r}",
            exit_code=EXIT_ATOM_LIMIT,
        )
    if int(manifest.get("charge") or 0) != int(spec.charge) or int(
        manifest.get("multiplicity") or 0
    ) != int(spec.multiplicity):
        raise _OutputInvalid(
            "charge_multiplicity_mismatch",
            "manifest charge/multiplicity disagree with the molecule spec",
        )
    if int(manifest.get("job_seed") or 0) != int(seed) or int(
        manifest.get("np_seed") or 0
    ) != int(np_seed):
        raise _OutputInvalid(
            "seed_mismatch",
            "manifest job_seed/np_seed disagree with the deterministic request",
        )
    if not _same_hash(manifest.get("checkpoint_sha256"), report.checkpoint_sha256):
        raise _OutputInvalid(
            "checkpoint_mismatch",
            "manifest checkpoint_sha256 disagrees with the configured checkpoint",
            exit_code=EXIT_CHECKPOINT,
        )
    if not _same_optional_hash(
        manifest.get("generation_config_sha256"), report.generation_config_sha256
    ):
        raise _OutputInvalid(
            "generation_config_mismatch",
            "manifest generation_config_sha256 disagrees with the configured file",
            exit_code=EXIT_CHECKPOINT,
        )
    if int(manifest.get("target_accepted") or 0) != int(target_accepted):
        raise _OutputInvalid(
            "target_mismatch",
            f"manifest target_accepted {manifest.get('target_accepted')} != "
            f"requested {target_accepted}",
        )

    n_frames = int(manifest.get("n_frames") or 0)
    if n_frames <= 0 or n_frames > int(max_raw):
        raise _OutputInvalid(
            "incomplete_generation",
            f"manifest n_frames={n_frames} is outside 1..{max_raw}",
        )
    if count_frames(paths.raw) != n_frames:
        raise _OutputInvalid(
            "raw_frame_mismatch",
            f"{paths.raw} does not contain the {n_frames} manifest frames",
        )
    if not _same_hash(manifest.get("raw_sha256"), sha256_file(paths.raw)):
        raise _OutputInvalid(
            "raw_hash_mismatch",
            f"{paths.raw} does not match the manifest raw_sha256",
        )
    raw_symbols = _first_frame_symbols(paths.raw)
    if raw_symbols is not None and raw_symbols != report.symbols:
        raise _OutputInvalid(
            "atom_order_mismatch",
            "raw.xyz atom order disagrees with AddHs(SMILES)",
            exit_code=EXIT_ATOM_LIMIT,
        )

    if target_accepted > 0:
        if not bool(manifest.get("stereo_filtered")):
            raise _OutputInvalid(
                "stereo_not_filtered", "manifest claims an unfiltered raw ensemble"
            )
        n_accepted = int(manifest.get("n_accepted") or 0)
        if n_accepted > n_frames:
            raise _OutputInvalid(
                "accepted_exceeds_raw",
                f"n_accepted={n_accepted} exceeds n_frames={n_frames}",
            )
        if n_accepted < int(target_accepted):
            raise _OutputInvalid(
                "low_stereo_yield",
                f"only {n_accepted} frames passed the stereo gate for a target of "
                f"{target_accepted} (raw={n_frames})",
                exit_code=EXIT_LOW_YIELD,
                extra={"n_accepted": n_accepted, "n_frames": n_frames},
            )
        accepted_frames = count_frames(paths.accepted)
        if accepted_frames != n_accepted:
            raise _OutputInvalid(
                "accepted_frame_mismatch",
                f"{paths.accepted} holds {accepted_frames} frames, manifest says "
                f"{n_accepted}",
            )
        if not _same_hash(manifest.get("accepted_sha256"), sha256_file(paths.accepted)):
            raise _OutputInvalid(
                "accepted_hash_mismatch",
                f"{paths.accepted} does not match the manifest accepted_sha256",
            )
        accepted_symbols = _first_frame_symbols(paths.accepted)
        if accepted_symbols is not None and accepted_symbols != report.symbols:
            raise _OutputInvalid(
                "atom_order_mismatch",
                "accepted.xyz atom order disagrees with AddHs(SMILES)",
                exit_code=EXIT_ATOM_LIMIT,
            )
        if not read_jsonl(paths.stereo):
            raise _OutputInvalid(
                "stereo_records_missing",
                f"{paths.stereo} holds no stereo decision records",
            )

    return manifest


# ---------------------------------------------------------------------------
# Command construction
# ---------------------------------------------------------------------------


def _build_command(
    spec: MoleculeSpec,
    report: PreflightReport,
    config: Config,
    *,
    out_dir: Path,
    seed: int,
    np_seed: int,
    target_accepted: int,
    max_raw: int,
    round_raw_size: int,
) -> list[str]:
    """The exact launcher argv (the same flag set as the RPH adapter)."""

    avgflow = config.avgflow
    command = [
        str(avgflow.python),
        str(LAUNCHER_PATH),
        "--repo",
        str(avgflow.repo),
        "--checkpoint",
        str(avgflow.checkpoint),
        "--smiles",
        spec.smiles,
        "--n-seeds",
        str(int(max_raw)),
        "--target-accepted",
        str(int(target_accepted)),
        "--round-size",
        str(int(round_raw_size)),
        "--seed",
        str(int(seed)),
        "--np-seed",
        str(int(np_seed)),
        "--device",
        str(avgflow.device),
        "--batch",
        str(int(avgflow.batch_size)),
        "--batch-fallbacks",
        ",".join(str(int(item)) for item in avgflow.batch_fallbacks),
        "--steps",
        str(int(avgflow.n_steps)),
        "--solver",
        str(avgflow.solver),
        "--t-schedule",
        str(avgflow.t_schedule),
        "--max-atoms",
        str(int(avgflow.max_atoms_exclusive)),
        "--out",
        str(out_dir),
        "--molecule-id",
        str(spec.molecule_id),
        "--charge",
        str(int(spec.charge)),
        "--multiplicity",
        str(int(spec.multiplicity)),
    ]
    stereo = config.generation.stereo
    if not bool(stereo.require_explicit):
        command.append("--no-stereo-require-explicit")
    if not bool(stereo.exclude_nitrogen_centres):
        command.append("--no-stereo-exclude-nitrogen")
    if not bool(stereo.rescue_global_mirror):
        command.append("--no-stereo-rescue-mirror")
    if avgflow.generation_config is not None:
        command.extend(["--generation-config", str(avgflow.generation_config)])
    if spec.reaction_center_bonds:
        command.extend(
            [
                "--reaction-center-bonds",
                ",".join(
                    f"{int(left)}:{int(right)}"
                    for left, right in spec.reaction_center_bonds
                ),
            ]
        )
    return command


# ---------------------------------------------------------------------------
# GPU lock
# ---------------------------------------------------------------------------


def _lock_root(out_dir: Path, lock_dir: Path | None) -> Path:
    """Where ``.avgflow_gpu.lock`` lives: the run root, never a molecule dir."""

    if lock_dir is not None:
        return Path(lock_dir)
    out_dir = Path(out_dir)
    if out_dir.name == "00_generate":
        return out_dir.parents[1]
    return out_dir


@contextmanager
def _gpu_lock(lock_root: Path, *, enabled: bool) -> Iterator[Path | None]:
    """Hold the run-root GPU lock for the duration of one launcher call."""

    if not enabled:
        yield None
        return
    import fcntl

    lock_root = Path(lock_root)
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / GPU_LOCK_NAME
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise GenerationError(
                f"another AvgFlow generation holds {lock_path}",
                exit_code=EXIT_OOM,
                reason="gpu_busy",
                failure_type="gpu_busy",
                extra={"lock_path": str(lock_path)},
            ) from exc
        yield lock_path
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:  # pragma: no cover - best-effort release
            pass
        handle.close()


# ---------------------------------------------------------------------------
# Result builders
# ---------------------------------------------------------------------------


def _yield_tier(n_accepted: int, config: Config) -> str:
    ceiling = int(config.generation.stereo.low_yield_ceiling or 0)
    if ceiling > 0 and n_accepted < ceiling:
        return "low_yield"
    return "normal"


def _evidence(
    *,
    spec: MoleculeSpec,
    report: PreflightReport,
    config: Config,
    paths: _Paths,
    manifest: Mapping[str, Any],
    seed: int,
    np_seed: int,
    target_accepted: int,
    max_raw: int,
    round_raw_size: int,
    reused: bool,
    lock_path: Path | None,
    command: list[str] | None,
    exit_code: int,
    stderr_tail: str = "",
) -> dict[str, Any]:
    avgflow = config.avgflow
    return {
        "molecule_id": spec.molecule_id,
        "smiles": spec.smiles,
        "charge": int(spec.charge),
        "multiplicity": int(spec.multiplicity),
        "reaction_center_bonds": [list(pair) for pair in spec.reaction_center_bonds],
        "preflight": {
            "natoms": int(report.natoms),
            "n_heavy": int(report.n_heavy),
            "n_centres": int(report.n_centres),
            "n_ez_bonds": int(report.n_ez_bonds),
            "symbols_sha256": hash_json(list(report.symbols)),
            "warnings": list(report.warnings),
        },
        "checkpoint": str(avgflow.checkpoint) if avgflow.checkpoint else None,
        "checkpoint_sha256": report.checkpoint_sha256,
        "generation_config": (
            str(avgflow.generation_config) if avgflow.generation_config else None
        ),
        "generation_config_sha256": report.generation_config_sha256,
        "job_seed": int(seed),
        "np_seed": int(np_seed),
        "n_seeds": int(max_raw),
        "max_raw_conformers": int(max_raw),
        "round_raw_size": int(round_raw_size),
        "target_accepted": int(target_accepted),
        "n_steps": int(avgflow.n_steps),
        "solver": str(avgflow.solver),
        "t_schedule": str(avgflow.t_schedule),
        "device": str(avgflow.device),
        "batch_size": int(avgflow.batch_size),
        "n_frames": int(manifest.get("n_frames") or 0),
        "n_accepted": int(manifest.get("n_accepted") or 0),
        "n_mirrored_rescued": int(manifest.get("n_mirrored_rescued") or 0),
        "stereo": dict(manifest.get("stereo") or {}),
        "raw_sha256": manifest.get("raw_sha256"),
        "accepted_sha256": manifest.get("accepted_sha256"),
        "files": {
            "raw_xyz": str(paths.raw) if paths.raw.is_file() else None,
            "accepted_xyz": (
                str(paths.accepted) if paths.accepted.is_file() else None
            ),
            "stereo_jsonl": str(paths.stereo) if paths.stereo.is_file() else None,
            "manifest": str(paths.manifest) if paths.manifest.is_file() else None,
            "decision": str(paths.decision) if paths.decision.is_file() else None,
            "log": str(paths.log) if paths.log.is_file() else None,
        },
        "reused": bool(reused),
        "launcher": {
            "script": str(LAUNCHER_PATH),
            "command": list(command) if command is not None else None,
            "exit_code": int(exit_code),
            "lock": str(lock_path) if lock_path is not None else None,
            "stderr_tail": stderr_tail,
        },
        "schema_version": MANIFEST_SCHEMA_VERSION,
    }


def _complete_result(
    *,
    manifest: Mapping[str, Any],
    spec: MoleculeSpec,
    report: PreflightReport,
    config: Config,
    paths: _Paths,
    seed: int,
    np_seed: int,
    target_accepted: int,
    max_raw: int,
    round_raw_size: int,
    reused: bool,
    lock_path: Path | None,
    command: list[str] | None,
    start: float,
) -> GenerationResult:
    n_frames = int(manifest.get("n_frames") or 0)
    n_accepted = int(manifest.get("n_accepted") or 0)
    return GenerationResult(
        status="complete",
        out_dir=paths.out_dir,
        raw_xyz=paths.raw,
        accepted_xyz=paths.accepted if target_accepted > 0 else None,
        stereo_jsonl=paths.stereo if target_accepted > 0 else None,
        manifest_path=paths.manifest,
        log_path=paths.log if paths.log.is_file() else None,
        n_frames=n_frames,
        n_accepted=n_accepted,
        target_accepted=int(target_accepted),
        n_mirrored_rescued=int(manifest.get("n_mirrored_rescued") or 0),
        yield_tier=_yield_tier(n_accepted, config),
        reused=bool(reused),
        wall_s=time.perf_counter() - start,
        evidence=_evidence(
            spec=spec,
            report=report,
            config=config,
            paths=paths,
            manifest=manifest,
            seed=seed,
            np_seed=np_seed,
            target_accepted=target_accepted,
            max_raw=max_raw,
            round_raw_size=round_raw_size,
            reused=reused,
            lock_path=lock_path,
            command=command,
            exit_code=0,
        ),
    )


def _failure_result(
    *,
    failure_type: str,
    error: str,
    exit_code: int,
    spec: MoleculeSpec,
    report: PreflightReport,
    config: Config,
    paths: _Paths,
    manifest: Mapping[str, Any],
    seed: int,
    np_seed: int,
    target_accepted: int,
    max_raw: int,
    round_raw_size: int,
    lock_path: Path | None,
    command: list[str] | None,
    start: float,
    stderr_tail: str = "",
) -> GenerationResult:
    return GenerationResult(
        status="failed",
        out_dir=paths.out_dir,
        raw_xyz=paths.raw if paths.raw.is_file() else None,
        accepted_xyz=paths.accepted if paths.accepted.is_file() else None,
        stereo_jsonl=paths.stereo if paths.stereo.is_file() else None,
        manifest_path=paths.manifest if paths.manifest.is_file() else None,
        log_path=paths.log if paths.log.is_file() else None,
        n_frames=int(manifest.get("n_frames") or 0),
        n_accepted=int(manifest.get("n_accepted") or 0),
        target_accepted=int(target_accepted),
        n_mirrored_rescued=int(manifest.get("n_mirrored_rescued") or 0),
        yield_tier="failed",
        reused=False,
        wall_s=time.perf_counter() - start,
        evidence=_evidence(
            spec=spec,
            report=report,
            config=config,
            paths=paths,
            manifest=manifest,
            seed=seed,
            np_seed=np_seed,
            target_accepted=target_accepted,
            max_raw=max_raw,
            round_raw_size=round_raw_size,
            reused=False,
            lock_path=lock_path,
            command=command,
            exit_code=exit_code,
            stderr_tail=stderr_tail,
        ),
        error=str(error),
        failure_type=str(failure_type),
    )


def _mark_manifest_incomplete(path: Path, failure_type: str) -> None:
    """Never leave ``complete=true`` behind for an output that failed checks."""

    manifest = read_json(path)
    if not manifest:
        return
    manifest["complete"] = False
    manifest["validation_failure"] = str(failure_type)
    atomic_write_json(path, manifest)


def _write_dry_run_manifest(
    *,
    paths: _Paths,
    spec: MoleculeSpec,
    report: PreflightReport,
    config: Config,
    seed: int,
    np_seed: int,
    target_accepted: int,
    max_raw: int,
    round_raw_size: int,
) -> GenerationResult:
    """Write a clearly labelled ``skipped`` manifest; never a fake artifact."""

    paths.out_dir.mkdir(parents=True, exist_ok=True)
    avgflow = config.avgflow
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "status": "skipped",
        "synthetic": True,
        "dry_run": True,
        "files": [],
        "complete": False,
        "molecule_id": spec.molecule_id,
        "smiles": spec.smiles,
        "charge": int(spec.charge),
        "multiplicity": int(spec.multiplicity),
        "reaction_center_bonds": [list(pair) for pair in spec.reaction_center_bonds],
        "checkpoint": str(avgflow.checkpoint) if avgflow.checkpoint else None,
        "checkpoint_sha256": report.checkpoint_sha256,
        "generation_config": (
            str(avgflow.generation_config) if avgflow.generation_config else None
        ),
        "generation_config_sha256": report.generation_config_sha256,
        "natoms": int(report.natoms),
        "symbols_sha256": hash_json(list(report.symbols)),
        "n_steps": int(avgflow.n_steps),
        "solver": str(avgflow.solver),
        "t_schedule": str(avgflow.t_schedule),
        "n_seeds": int(max_raw),
        "max_raw_conformers": int(max_raw),
        "round_raw_size": int(round_raw_size),
        "target_accepted": int(target_accepted),
        "job_seed": int(seed),
        "np_seed": int(np_seed),
        "reason": "dry_run",
    }
    atomic_write_json(paths.manifest, manifest)
    return GenerationResult(
        status="skipped",
        out_dir=paths.out_dir,
        raw_xyz=None,
        accepted_xyz=None,
        stereo_jsonl=None,
        manifest_path=paths.manifest,
        log_path=None,
        n_frames=0,
        n_accepted=0,
        target_accepted=int(target_accepted),
        n_mirrored_rescued=0,
        yield_tier="failed",
        reused=False,
        wall_s=0.0,
        evidence={
            "molecule_id": spec.molecule_id,
            "smiles": spec.smiles,
            "charge": int(spec.charge),
            "multiplicity": int(spec.multiplicity),
            "reaction_center_bonds": [
                list(pair) for pair in spec.reaction_center_bonds
            ],
            "preflight": {
                "natoms": int(report.natoms),
                "n_heavy": int(report.n_heavy),
                "n_centres": int(report.n_centres),
                "n_ez_bonds": int(report.n_ez_bonds),
                "symbols_sha256": hash_json(list(report.symbols)),
                "warnings": list(report.warnings),
            },
            "job_seed": int(seed),
            "np_seed": int(np_seed),
            "target_accepted": int(target_accepted),
            "n_seeds": int(max_raw),
            "dry_run": True,
            "synthetic": True,
            "files": [],
            "manifest": str(paths.manifest),
            "schema_version": MANIFEST_SCHEMA_VERSION,
        },
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_generation(
    spec: MoleculeSpec,
    config: Config,
    out_dir: Path,
    *,
    dry_run: bool = False,
    recompute: bool = False,
    lock_dir: Path | None = None,
) -> GenerationResult:
    """Generate the stereo-gated raw seed bank for one molecule.

    ``out_dir`` is the stage directory (``<run_root>/<molecule_id>/00_generate``).
    ``lock_dir`` names the run root that owns ``.avgflow_gpu.lock``; when it is
    omitted it is derived from ``out_dir`` so standalone use and tests behave
    identically.
    """

    start = time.perf_counter()
    out_dir = Path(out_dir)
    generation = config.generation
    target_accepted = int(generation.target_accepted)
    max_raw = int(generation.max_raw_conformers)
    round_raw_size = int(generation.round_raw_size)
    if target_accepted > max_raw:
        raise PreflightError(
            f"generation.target_accepted ({target_accepted}) exceeds "
            f"max_raw_conformers ({max_raw})",
            code="target_exceeds_raw_budget",
            extra={"target_accepted": target_accepted, "max_raw": max_raw},
        )

    report = preflight_molecule(spec, config, require_avgflow=True, check_gpu=False)
    seed = job_seed(
        molecule_id=spec.molecule_id,
        smiles=spec.smiles,
        checkpoint_sha256=report.checkpoint_sha256,
        n_steps=int(config.avgflow.n_steps),
    )
    np_seed = np_seed_from_job_seed(seed)
    paths = _Paths.from_dir(out_dir)
    lock_root = _lock_root(out_dir, lock_dir)

    # A completed artifact is reusable without touching the GPU: reuse means
    # the exact same validation that a fresh run must pass.
    if not recompute:
        try:
            manifest = _validate_outputs(
                paths,
                spec=spec,
                report=report,
                target_accepted=target_accepted,
                max_raw=max_raw,
                seed=seed,
                np_seed=np_seed,
            )
        except _OutputInvalid:
            manifest = {}
        if manifest:
            return _complete_result(
                manifest=manifest,
                spec=spec,
                report=report,
                config=config,
                paths=paths,
                seed=seed,
                np_seed=np_seed,
                target_accepted=target_accepted,
                max_raw=max_raw,
                round_raw_size=round_raw_size,
                reused=True,
                lock_path=None,
                command=None,
                start=start,
            )

    if dry_run:
        # A dry run validates the request and writes only a skipped manifest; it
        # never fabricates raw/accepted assets and never holds the GPU lock.
        return _write_dry_run_manifest(
            paths=paths,
            spec=spec,
            report=report,
            config=config,
            seed=seed,
            np_seed=np_seed,
            target_accepted=target_accepted,
            max_raw=max_raw,
            round_raw_size=round_raw_size,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    if not LAUNCHER_PATH.is_file():
        raise GenerationError(
            f"the AvgFlow launcher is missing: {LAUNCHER_PATH}",
            exit_code=EXIT_CHECKPOINT,
            reason="launcher_missing",
            failure_type="launcher_missing",
            extra={"launcher": str(LAUNCHER_PATH)},
        )
    command = _build_command(
        spec,
        report,
        config,
        out_dir=out_dir,
        seed=seed,
        np_seed=np_seed,
        target_accepted=target_accepted,
        max_raw=max_raw,
        round_raw_size=round_raw_size,
    )
    timeout = max(60, int(config.avgflow.timeout_seconds))
    with _gpu_lock(lock_root, enabled=bool(config.avgflow.gpu_lock)) as held:
            try:
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as exc:
                atomic_write_text(
                    paths.log,
                    "launcher timed out after "
                    f"{timeout}s\n{(exc.stdout or '')}{(exc.stderr or '')}",
                )
                return _failure_result(
                    failure_type="timeout",
                    error=f"the AvgFlow launcher exceeded {timeout}s",
                    exit_code=EXIT_OOM,
                    spec=spec,
                    report=report,
                    config=config,
                    paths=paths,
                    seed=seed,
                    np_seed=np_seed,
                    target_accepted=target_accepted,
                    max_raw=max_raw,
                    round_raw_size=round_raw_size,
                    manifest=read_json(paths.manifest),
                    lock_path=held,
                    command=command,
                    start=start,
                )
            except OSError as exc:
                raise GenerationError(
                    f"cannot start the AvgFlow launcher: {exc}",
                    exit_code=EXIT_CHECKPOINT,
                    reason="launcher_os_error",
                    failure_type="launcher_os_error",
                    extra={"launcher": str(LAUNCHER_PATH), "command": command},
                ) from exc
            _write_launcher_log(paths.log, completed)

    if completed.returncode != 0:
        failure_type = _EXIT_FAILURE_TYPES.get(
            completed.returncode, "oom"
        )
        manifest = read_json(paths.manifest)
        detail = _tail(completed)
        return _failure_result(
            failure_type=failure_type,
            error=(
                f"AvgFlow launcher exited with code {completed.returncode} "
                f"({failure_type})" + (f": {detail}" if detail else "")
            ),
            exit_code=completed.returncode,
            spec=spec,
            report=report,
            config=config,
            paths=paths,
            manifest=manifest,
            seed=seed,
            np_seed=np_seed,
            target_accepted=target_accepted,
            max_raw=max_raw,
            round_raw_size=round_raw_size,
            lock_path=held,
            command=command,
            start=start,
            stderr_tail=detail,
        )

    try:
        manifest = _validate_outputs(
            paths,
            spec=spec,
            report=report,
            target_accepted=target_accepted,
            max_raw=max_raw,
            seed=seed,
            np_seed=np_seed,
        )
    except _OutputInvalid as exc:
        _mark_manifest_incomplete(paths.manifest, exc.failure_type)
        return _failure_result(
            failure_type=exc.failure_type,
            error=str(exc),
            exit_code=exc.exit_code,
            spec=spec,
            report=report,
            config=config,
            paths=paths,
            manifest=read_json(paths.manifest),
            seed=seed,
            np_seed=np_seed,
            target_accepted=target_accepted,
            max_raw=max_raw,
            round_raw_size=round_raw_size,
            lock_path=held,
            command=command,
            start=start,
            stderr_tail=str(exc),
        )

    return _complete_result(
        manifest=manifest,
        spec=spec,
        report=report,
        config=config,
        paths=paths,
        seed=seed,
        np_seed=np_seed,
        target_accepted=target_accepted,
        max_raw=max_raw,
        round_raw_size=round_raw_size,
        reused=False,
        lock_path=held,
        command=command,
        start=start,
    )
