"""Batch orchestration: GPU generation followed by CPU refinement.

The two stages are deliberately separate command-level jobs (``generate`` and
``search``) because they run on different hardware classes.  ``run_batch``
implements the same split:

* ``stage_class="gpu"`` runs generation only;
* ``stage_class="cpu"`` runs refinement only (molecules without a completed
  generation are reported as ``waiting`` instead of failing);
* ``stage_class="all"`` runs **all** generation jobs first and only then the
  refinement jobs, so a GPU process never overlaps a CPU job in the same run
  root (the original serial-execution hard rule).

Every molecule gets its own directory::

    <run>/
      run_manifest.json
      <molecule_id>/
        molecule.json
        molecule_summary.json
        00_generate/    # raw.xyz, accepted.xyz, stereo.jsonl, manifest, log
        01_search/      # opt/, basins, candidates, thermo, conformers, best
"""

from __future__ import annotations

import datetime as _dt
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from avgconf.config import Config
from avgconf.errors import ConfSearchError
from avgconf.generate import GenerationResult, run_generation
from avgconf.manifest import atomic_write_json, hash_json, read_json
from avgconf.molecule import MoleculeSpec, load_molecules
from avgconf.search import SearchResult, run_search

logger = logging.getLogger(__name__)

__all__ = [
    "MoleculeRun",
    "run_batch",
    "molecule_dir",
    "generate_dir",
    "search_dir",
    "load_run_manifest",
    "discover_molecules",
    "STAGE_CLASSES",
    "RECOMPUTE_SCOPES",
]

STAGE_CLASSES = ("all", "gpu", "cpu")
RECOMPUTE_SCOPES = ("none", "generate", "search", "thermo", "all")

_RUN_SCHEMA = "avgconf_run.v1"


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------


def molecule_dir(out_root: Path, spec: MoleculeSpec) -> Path:
    return Path(out_root) / spec.molecule_id


def generate_dir(out_root: Path, spec: MoleculeSpec) -> Path:
    return molecule_dir(out_root, spec) / "00_generate"


def search_dir(out_root: Path, spec: MoleculeSpec) -> Path:
    return molecule_dir(out_root, spec) / "01_search"


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _write_molecule_json(directory: Path, spec: MoleculeSpec) -> None:
    path = Path(directory) / "molecule.json"
    payload = {"schema_version": "avgconf_molecule.v1", **spec.as_dict()}
    existing = read_json(path)
    if existing != payload:
        atomic_write_json(path, payload)


def discover_molecules(out_root: Path) -> list[MoleculeSpec]:
    """Rebuild molecule specs from ``molecule.json`` files in a run root."""

    out_root = Path(out_root)
    if not out_root.is_dir():
        return []
    specs: list[MoleculeSpec] = []
    for path in sorted(out_root.glob("*/molecule.json")):
        payload = read_json(path)
        smiles = str(payload.get("smiles") or "").strip()
        if not smiles:
            continue
        specs.append(
            MoleculeSpec(
                molecule_id=str(payload.get("molecule_id") or path.parent.name),
                smiles=smiles,
                charge=int(payload.get("charge") or 0),
                multiplicity=int(payload.get("multiplicity") or 1),
                reaction_center_bonds=tuple(
                    (int(item[0]), int(item[1]))
                    for item in payload.get("reaction_center_bonds") or ()
                    if isinstance(item, (list, tuple)) and len(item) >= 2
                ),
                metadata=dict(payload.get("metadata") or {}),
            )
        )
    return specs


def load_run_manifest(out_root: Path) -> dict[str, Any]:
    return read_json(Path(out_root) / "run_manifest.json")


# ---------------------------------------------------------------------------
# Result record
# ---------------------------------------------------------------------------


@dataclass
class MoleculeRun:
    spec: MoleculeSpec
    generation: GenerationResult | None = None
    search: SearchResult | None = None
    status: str = "pending"  # complete | partial | failed | skipped | waiting
    error: str | None = None
    generation_summary: dict[str, Any] = field(default_factory=dict)
    search_summary: dict[str, Any] = field(default_factory=dict)

    def as_manifest_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "molecule_id": self.spec.molecule_id,
            "status": self.status,
            "error": self.error,
            "generation_status": self.generation_summary.get("status"),
            "search_status": self.search_summary.get("status"),
            "n_frames": self.generation_summary.get("n_frames", 0),
            "n_accepted": self.generation_summary.get("n_accepted", 0),
            "yield_tier": (
                "-"
                if self.generation_summary.get("status") == "skipped"
                else self.generation_summary.get("yield_tier")
                or self.search_summary.get("yield_tier")
            ),
            "n_conformers": self.search_summary.get("n_conformers", 0),
            "thermo_status": self.search_summary.get("thermo_status", "skipped"),
            "best_energy": self.search_summary.get("best_energy") or {},
        }
        return entry


# ---------------------------------------------------------------------------
# Stage summaries
# ---------------------------------------------------------------------------


def _yield_tier(accepted: int, config: Config) -> str:
    min_accepted = config.search.stereo.min_accepted
    ceiling = config.search.stereo.low_yield_ceiling
    if accepted < min_accepted:
        return "failed"
    if accepted < ceiling:
        return "low_yield"
    return "normal"


def _generation_summary(
    out_root: Path, spec: MoleculeSpec, config: Config
) -> dict[str, Any]:
    """Read the on-disk generation artifact (used by a CPU-only invocation)."""

    directory = generate_dir(out_root, spec)
    manifest = read_json(directory / "generation_manifest.json")
    if manifest and manifest.get("complete"):
        n_accepted = int(manifest.get("n_accepted") or 0)
        return {
            "status": "complete",
            "n_frames": int(manifest.get("n_frames") or 0),
            "n_accepted": n_accepted,
            "target_accepted": int(manifest.get("target_accepted") or 0),
            "yield_tier": _yield_tier(n_accepted, config),
            "accepted_xyz": str(directory / "accepted.xyz"),
            "manifest_path": str(directory / "generation_manifest.json"),
        }
    return {"status": "missing", "accepted_xyz": None, "manifest_path": None}


def _search_summary(result: SearchResult | None) -> dict[str, Any]:
    if result is None:
        return {"status": "missing"}
    summary = result.as_summary()
    return summary


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------


def run_batch(
    molecules: Sequence[MoleculeSpec],
    config: Config,
    out_root: Path,
    *,
    stage_class: str = "all",
    dry_run: bool = False,
    recompute: str = "none",
    limit: int | None = None,
    config_path: Path | str | Sequence[Path | str] | None = None,
) -> list[MoleculeRun]:
    """Run the requested stages for every molecule, isolating failures."""

    stage = str(stage_class or "all").strip().lower()
    if stage not in STAGE_CLASSES:
        raise ValueError(
            f"stage_class must be one of {STAGE_CLASSES}, got {stage_class!r}"
        )
    scope = str(recompute or "none").strip().lower()
    if scope not in RECOMPUTE_SCOPES:
        raise ValueError(
            f"recompute must be one of {RECOMPUTE_SCOPES}, got {recompute!r}"
        )
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    selected = list(molecules)
    if limit is not None and limit > 0:
        selected = selected[: int(limit)]
    if not selected:
        raise ValueError("no molecules selected")

    started = _now()
    manifest: dict[str, Any] = {
        "schema_version": _RUN_SCHEMA,
        "project": config.project,
        "created": started,
        "finished": None,
        "config_path": _config_paths_value(config_path),
        "config_sha256": hash_json(config.as_dict()),
        "stage_class": stage,
        "dry_run": bool(dry_run),
        "recompute": scope,
        "engines": {
            "avgflow": str(config.avgflow.repo) if config.avgflow.repo else None,
            "avgflow_python": str(config.avgflow.python) if config.avgflow.python else None,
            "checkpoint": str(config.avgflow.checkpoint) if config.avgflow.checkpoint else None,
            "xtb": str(config.xtb.binary) if config.xtb.binary else None,
            "orca": str(config.orca.binary) if config.orca.binary else None,
        },
        "molecules": [],
        "n_complete": 0,
        "n_failed": 0,
        "n_waiting": 0,
    }
    runs: list[MoleculeRun] = [
        MoleculeRun(spec=spec) for spec in selected
    ]
    _flush_manifest(out_root, manifest, runs)
    for run in runs:
        _write_molecule_json(molecule_dir(out_root, run.spec), run.spec)

    generate_recompute = scope in {"generate", "all"}
    if stage == "cpu" and generate_recompute:
        logger.warning("--class cpu ignores --recompute %s (generation is GPU-only)", scope)
        generate_recompute = False
    search_scope = {
        "none": "none",
        "generate": "search",  # the seed bank changed; refinement must rerun
        "search": "search",
        "thermo": "thermo",
        "all": "search",
    }[scope]

    # -- phase 1: GPU generation ------------------------------------------
    if stage in {"all", "gpu"}:
        for run in runs:
            try:
                run.generation = run_generation(
                    run.spec,
                    config,
                    generate_dir(out_root, run.spec),
                    dry_run=dry_run,
                    recompute=generate_recompute,
                    lock_dir=out_root,
                )
            except ConfSearchError as exc:
                # Static preflight / lock / launcher-path failures are isolated
                # per molecule: the rest of the batch still runs.
                logger.error("generation not attempted for %s: %s", run.spec.molecule_id, exc)
                run.generation = None
                run.generation_summary = {
                    "status": "failed",
                    "error": exc.message,
                    "failure_type": exc.code,
                    "n_frames": 0,
                    "n_accepted": 0,
                    "yield_tier": "failed",
                    "accepted_xyz": None,
                    "manifest_path": None,
                }
                run.error = exc.message
                _write_molecule_summary(out_root, run)
                _flush_manifest(out_root, manifest, runs)
                continue
            run.generation_summary = {
                "status": run.generation.status,
                "n_frames": run.generation.n_frames,
                "n_accepted": run.generation.n_accepted,
                "target_accepted": run.generation.target_accepted,
                "yield_tier": run.generation.yield_tier,
                "accepted_xyz": (
                    str(run.generation.accepted_xyz)
                    if run.generation.accepted_xyz is not None
                    else None
                ),
                "manifest_path": (
                    str(run.generation.manifest_path)
                    if run.generation.manifest_path is not None
                    else None
                ),
            }
            _flush_manifest(out_root, manifest, runs)

    # A CPU-only invocation has no in-memory generation result: read it back.
    for run in runs:
        if not run.generation_summary:
            run.generation_summary = _generation_summary(out_root, run.spec, config)

    # -- phase 2: CPU refinement ------------------------------------------
    if stage in {"all", "cpu"}:
        for run in runs:
            if dry_run:
                # No fabricated refinement result: record the stage as skipped.
                run.search_summary = {"status": "skipped"}
                run.status = "skipped"
                _write_molecule_summary(out_root, run)
                _flush_manifest(out_root, manifest, runs)
                continue
            generation = run.generation_summary
            if generation.get("status") != "complete" or not generation.get("accepted_xyz"):
                run.status = "waiting"
                run.search_summary = {"status": "waiting"}
                run.error = (
                    "generation is not complete; run `avgconf generate` "
                    "(or `avgconf run --class gpu`) first"
                )
                _write_molecule_summary(out_root, run)
                _flush_manifest(out_root, manifest, runs)
                continue
            run.search = run_search(
                Path(str(generation["accepted_xyz"])),
                config,
                search_dir(out_root, run.spec),
                generated_manifest=(
                    Path(str(generation["manifest_path"]))
                    if generation.get("manifest_path")
                    else None
                ),
                molecule=run.spec,
                recompute=search_scope,
                dry_run=dry_run,
            )
            run.search_summary = _search_summary(run.search)
            _write_molecule_summary(out_root, run)
            _flush_manifest(out_root, manifest, runs)

    # -- status roll-up ----------------------------------------------------
    for run in runs:
        run.status = _rollup_status(run, stage, dry_run)
        if run.status in {"failed", "partial"}:
            run.error = (
                run.error
                or (run.generation.error if run.generation else None)
                or (run.search.error if run.search else None)
            )
        _write_molecule_summary(out_root, run)

    entries = [run.as_manifest_entry() for run in runs]
    manifest["molecules"] = entries
    manifest["finished"] = _now()
    manifest["n_complete"] = sum(1 for entry in entries if entry["status"] == "complete")
    manifest["n_failed"] = sum(
        1 for entry in entries if entry["status"] in {"failed", "partial"}
    )
    manifest["n_waiting"] = sum(1 for entry in entries if entry["status"] == "waiting")
    _flush_manifest(out_root, manifest, runs)
    return runs


def _rollup_status(run: MoleculeRun, stage: str, dry_run: bool) -> str:
    generation_status = str(run.generation_summary.get("status") or "missing")
    search_status = str(run.search_summary.get("status") or "missing")
    if dry_run:
        return "skipped"
    if stage == "gpu":
        if generation_status == "complete":
            return "complete"
        if generation_status == "skipped":
            return "skipped"
        return "failed"
    if stage == "cpu":
        if search_status == "complete":
            return "complete"
        if search_status == "waiting":
            return "waiting"
        if search_status == "skipped":
            return "skipped"
        return "failed"
    # all: both stages were requested
    if generation_status == "complete" and search_status == "complete":
        return "complete"
    if generation_status == "skipped" or search_status == "skipped":
        return "skipped"
    if generation_status == "complete" and search_status in {"failed", "missing"}:
        return "partial"
    return "failed"


def _write_molecule_summary(out_root: Path, run: MoleculeRun) -> None:
    directory = molecule_dir(out_root, run.spec)
    payload = {
        "schema_version": "avgconf_molecule_summary.v1",
        "molecule": run.spec.as_dict(),
        "status": run.status,
        "error": run.error,
        "generation": run.generation_summary,
        "search": run.search_summary,
        "updated": _now(),
    }
    atomic_write_json(directory / "molecule_summary.json", payload)


def _flush_manifest(
    out_root: Path, manifest: dict[str, Any], runs: Sequence[MoleculeRun]
) -> None:
    """Rewrite the run manifest with the current per-molecule roll-up."""

    entries = [run.as_manifest_entry() for run in runs]
    manifest["molecules"] = entries
    manifest["n_complete"] = sum(
        1 for entry in entries if entry["status"] == "complete"
    )
    manifest["n_failed"] = sum(
        1 for entry in entries if entry["status"] in {"failed", "partial"}
    )
    manifest["n_waiting"] = sum(
        1 for entry in entries if entry["status"] == "waiting"
    )
    atomic_write_json(Path(out_root) / "run_manifest.json", manifest)


# ``run_batch`` builds the final manifest from live runs; the flush helper is
# only used for incremental progress writes before the first run finishes.
__all__ += ["load_molecules"]


def _config_paths_value(
    config_path: Path | str | Sequence[Path | str] | None,
) -> str | list[str] | None:
    """Serialize the (possibly repeated) --config value for the run manifest."""

    if config_path is None:
        return None
    if isinstance(config_path, (str, Path)):
        return str(config_path)
    return [str(item) for item in config_path]
