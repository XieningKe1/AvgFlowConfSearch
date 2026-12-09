"""CPU refinement stage of the conformer-search workflow.

Input is the GPU job's ``accepted.xyz`` -- frames that already passed the
target stereochemistry gate (including global-mirror rescue).  The stage runs,
in this fixed order and with no fallback engine::

    atom-order check -> GFN2-xTB normal relaxation (one directory per frame)
    -> unconditional post-opt stereo re-check -> symmetry-aware 0.5 A basin
    de-duplication -> 6 kcal electronic window -> retention rule

The retention rule decides the final ensemble:

``free_energy_only``
    the HF-3c single point + xTB SPH/mRRHO free energy (``G = E_HF3c +
    G_RRHO``) is computed for a ``top100`` (or escalated ``all``) pool;
    ``conformers.xyz`` contains only frames with a complete free energy, sorted
    by G, and ``best_conformer.xyz`` is the G minimum.

``electronic_energy_only``
    the thermochemistry layer is skipped; ``conformers.xyz`` holds every
    retained 6 kcal basin sorted by the GFN2 electronic energy and
    ``best_conformer.xyz`` is the electronic minimum.

Every stage writes a resumable artifact.  A failed run keeps its completed
stages for inspection but is never reported as complete.
"""

from __future__ import annotations

import logging
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from avgconf import xyz
from avgconf.config import Config
from avgconf.ensemble import (
    OptimizedConformer,
    XyzEnsembleFrame,
    select_candidates,
    write_ensemble_frames,
    write_energy_table,
)
from avgconf.errors import SearchError
from avgconf.manifest import (
    atomic_write_json,
    atomic_write_text,
    read_json,
    read_jsonl,
    sha256_file,
    write_jsonl_atomic,
)
from avgconf.molecule import MoleculeSpec
from avgconf.qc import orca as orca_runner
from avgconf.qc import xtb as xtb_runner
from avgconf.stereo import (
    StereoError,
    StereoFrame,
    StereoPass,
    StereoTargets,
    evaluate_frame,
    extract_stereo_targets,
    filter_post_opt_frames,
    read_xyz_frames,
)
from avgconf.thermo import (
    ThermoCandidate,
    ThermoEnsemble,
    ThermoOptions,
    run_thermo_ensemble,
    write_thermo_artifacts,
)

logger = logging.getLogger(__name__)

__all__ = ["SearchResult", "run_search"]

_SEARCH_SCHEMA = "avgconf_search.v1"
_RECOMPUTE_SCOPES = ("none", "search", "thermo", "all")


@dataclass
class SearchResult:
    """Outcome of the CPU refinement stage."""

    status: str  # complete | failed | skipped
    out_dir: Path
    accepted_xyz: Path | None = None
    stereo_jsonl: Path | None = None
    energies_jsonl: Path | None = None
    basins_path: Path | None = None
    candidates_xyz: Path | None = None
    candidates_energies: Path | None = None
    thermo_json: Path | None = None
    conformers_xyz: Path | None = None
    conformers_energies: Path | None = None
    best_conformer: Path | None = None
    manifest_path: Path | None = None
    n_conformers: int = 0
    n_retained: int = 0
    n_optimized: int = 0
    n_accepted: int = 0
    yield_tier: str = "failed"
    thermo_status: str = "skipped"
    best_energy: dict[str, Any] = field(default_factory=dict)
    reused: bool = False
    wall_s: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    failure_type: str | None = None

    def as_summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "error": self.error,
            "failure_type": self.failure_type,
            "n_accepted": int(self.n_accepted),
            "n_optimized": int(self.n_optimized),
            "n_conformers": int(self.n_conformers),
            "n_retained": int(self.n_retained),
            "yield_tier": self.yield_tier,
            "thermo_status": self.thermo_status,
            "reused": bool(self.reused),
            "wall_s": round(float(self.wall_s), 1),
            "out_dir": str(self.out_dir),
            "best_energy": dict(self.best_energy),
        }


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _yield_tier(accepted: int, *, min_accepted: int, low_yield_ceiling: int) -> str:
    if accepted < int(min_accepted):
        return "failed"
    if accepted < int(low_yield_ceiling):
        return "low_yield"
    return "normal"


def _reaction_pairs(
    reaction_center_bonds: Sequence[Sequence[int]],
    targets: StereoTargets,
) -> tuple[list[tuple[int, int]], list[list[int]]]:
    """Translate atom-map-number pairs to XYZ indices."""

    pairs: list[tuple[int, int]] = []
    unmapped: list[list[int]] = []
    for raw in reaction_center_bonds or ():
        try:
            left_map, right_map = int(raw[0]), int(raw[1])
        except (TypeError, ValueError, IndexError):
            continue
        left = targets.map_number_to_index.get(left_map)
        right = targets.map_number_to_index.get(right_map)
        if left is None or right is None or left == right:
            unmapped.append([left_map, right_map])
            continue
        pair = (int(left), int(right))
        if pair not in pairs and (pair[1], pair[0]) not in pairs:
            pairs.append(pair)
    return pairs, unmapped


def _relative(path: Path, root: Path) -> str:
    """Render a path relative to ``root`` when possible (stable provenance)."""

    path = Path(path)
    try:
        return path.resolve().relative_to(Path(root).resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def _load_generation_manifest(
    accepted_xyz: Path, generated_manifest: Path | None
) -> dict[str, Any]:
    manifest_path = (
        Path(generated_manifest)
        if generated_manifest is not None
        else Path(accepted_xyz).parent / "generation_manifest.json"
    )
    if not manifest_path.is_file():
        raise SearchError(
            "the accepted ensemble has no sibling generation_manifest.json; "
            "the GPU stereo gate cannot be verified",
            code="missing_generation_manifest",
        )
    manifest = read_json(manifest_path)
    if not manifest:
        raise SearchError(
            f"generation manifest is unreadable: {manifest_path}",
            code="invalid_generation_manifest",
        )
    if not manifest.get("complete"):
        raise SearchError(
            "the generation manifest is not complete; run `avgconf generate` first",
            code="incomplete_generation",
        )
    expected = str(manifest.get("accepted_sha256") or "")
    actual = sha256_file(accepted_xyz)
    if expected and (
        actual.split(":", 1)[-1].lower() != expected.split(":", 1)[-1].lower()
    ):
        raise SearchError(
            f"accepted.xyz hash {actual} does not match the generation manifest "
            f"{expected}; the seed bank was replaced after generation",
            code="raw_hash_mismatch",
        )
    return manifest


def _molecule_from_manifest(
    manifest: Mapping[str, Any], molecule: MoleculeSpec | None
) -> MoleculeSpec:
    if molecule is not None:
        return molecule
    smiles = str(manifest.get("smiles") or "").strip()
    if not smiles:
        raise SearchError(
            "generation manifest carries no smiles; pass the molecule explicitly",
            code="missing_molecule",
        )
    return MoleculeSpec(
        molecule_id=str(manifest.get("molecule_id") or "mol"),
        smiles=smiles,
        charge=_int(manifest.get("charge"), 0),
        multiplicity=_int(manifest.get("multiplicity"), 1),
        reaction_center_bonds=tuple(
            (int(item[0]), int(item[1]))
            for item in manifest.get("reaction_center_bonds") or ()
            if isinstance(item, (list, tuple)) and len(item) >= 2
        ),
    )


def _generator_evidence(
    manifest: Mapping[str, Any], accepted_xyz: Path
) -> dict[str, Any]:
    """Provenance block inherited from the GPU generation job."""

    return {
        "inherited_from": "00_generate",
        "engine": "avgflow",
        "model": str(manifest.get("model") or "avgflow_64m"),
        "device": str(manifest.get("device") or "gpu"),
        "jax_devices": manifest.get("jax_devices"),
        "gpu": manifest.get("gpu"),
        "checkpoint_sha256": manifest.get("checkpoint_sha256"),
        "generation_config_sha256": manifest.get("generation_config_sha256"),
        "n_seeds_raw": _int(manifest.get("n_frames"), 0),
        "n_accepted": _int(manifest.get("n_accepted"), 0),
        "target_accepted": _int(manifest.get("target_accepted"), 0),
        "n_mirrored_rescued": _int(manifest.get("n_mirrored_rescued"), 0),
        "stereo_filtered": bool(manifest.get("stereo_filtered", False)),
        "raw_gate_stage": "gpu",
        "raw_sha256": manifest.get("raw_sha256"),
        "accepted_sha256": manifest.get("accepted_sha256"),
        "accepted_xyz": accepted_xyz.name,
        "rounds": list(manifest.get("rounds") or ()),
        "preflight": {
            "natoms": _int(manifest.get("natoms"), 0),
            "symbols_sha256": manifest.get("symbols_sha256"),
        },
    }


def _write_manifest(directory: Path, payload: Mapping[str, Any]) -> Path:
    return atomic_write_json(Path(directory) / "search_manifest.json", dict(payload))


# ---------------------------------------------------------------------------
# Reuse
# ---------------------------------------------------------------------------


def _try_reuse(directory: Path) -> SearchResult | None:
    manifest_path = directory / "search_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "complete":
        return None
    if not str(manifest.get("schema_version") or "").startswith("avgconf_search"):
        return None
    conformers = directory / "conformers.xyz"
    energies = directory / "conformers.energies"
    best = directory / "best_conformer.xyz"
    if not (conformers.is_file() and energies.is_file() and best.is_file()):
        return None
    n_conformers = _int(manifest.get("n_conformers"), 0)
    if xyz.count_frames(conformers) != n_conformers:
        logger.warning("search manifest frame count disagrees with conformers.xyz; rerunning")
        return None
    evidence = dict(manifest.get("evidence") or {})
    ensemble = dict(evidence.get("conformer_ensemble") or {})
    logger.info("search reused: %s (%d conformers)", directory, n_conformers)
    return SearchResult(
        status="complete",
        out_dir=directory,
        accepted_xyz=directory / "accepted.xyz",
        stereo_jsonl=directory / "stereo.jsonl",
        energies_jsonl=directory / "energies.jsonl",
        basins_path=directory / "basins.json",
        candidates_xyz=directory / "candidates.xyz",
        candidates_energies=directory / "candidates.energies",
        thermo_json=directory / "thermo.json" if (directory / "thermo.json").is_file() else None,
        conformers_xyz=conformers,
        conformers_energies=energies,
        best_conformer=best,
        manifest_path=manifest_path,
        n_conformers=n_conformers,
        n_retained=_int(ensemble.get("n_retained"), n_conformers),
        n_optimized=_int(ensemble.get("n_optimized"), 0),
        n_accepted=_int(ensemble.get("n_accepted_stereo"), 0),
        yield_tier=str(manifest.get("yield_tier") or "failed"),
        thermo_status=str(manifest.get("thermo_status") or "skipped"),
        best_energy=dict(manifest.get("best_energy") or {}),
        reused=True,
        wall_s=float(manifest.get("wall_s") or 0.0),
        evidence=evidence,
    )


# ---------------------------------------------------------------------------
# Stage: relaxation
# ---------------------------------------------------------------------------


def _read_optimized_frame(
    path: Path, *, symbols: Sequence[str]
) -> tuple[np.ndarray, float] | None:
    """Read one ``xtbopt.xyz`` frame; ``None`` when unusable."""

    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        frames = read_xyz_frames(path)
    except Exception:  # noqa: BLE001 - a broken output is a failed frame
        return None
    frame = frames[0]
    energy = xyz.first_float(frame.comment)
    if energy is None or len(frame.symbols) != len(symbols):
        return None
    return np.asarray(frame.coords, dtype=float), float(energy)


def _relax(
    accepted: Sequence[StereoFrame],
    *,
    directory: Path,
    config: Config,
    charge: int,
    multiplicity: int,
    recompute: bool,
) -> list[dict[str, Any]]:
    """GFN2-xTB relaxation with per-frame resume and one retry on failure."""

    relaxation = config.search.relaxation
    workers = relaxation.workers or config.resources.total_cores
    solvent = config.search.solvent.strip() or None
    binary = config.xtb.binary
    if binary is None:
        raise SearchError("xtb.binary is not configured", code="missing_xtb_binary")

    opt_root = Path(directory) / "opt"
    opt_root.mkdir(parents=True, exist_ok=True)

    def _run_one(item: tuple[int, StereoFrame]) -> dict[str, Any]:
        index, action = item
        conf_id = f"conf_{index:04d}"
        frame_dir = opt_root / conf_id
        frame_dir.mkdir(parents=True, exist_ok=True)
        output_xyz = frame_dir / "xtbopt.xyz"
        cached = None if recompute else _read_optimized_frame(
            output_xyz, symbols=action.symbols
        )
        if cached is not None:
            coords, energy = cached
            return {
                "conf_id": conf_id,
                "status": "ok",
                "energy_hartree": energy,
                "coords": coords,
                "symbols": tuple(action.symbols),
                "attempts": 0,
                "reused": True,
                "error": None,
                "wall_s": 0.0,
            }
        input_xyz = frame_dir / "in.xyz"
        xyz.write_frames(
            input_xyz,
            [xyz.Frame(symbols=tuple(action.symbols), coords=np.asarray(action.coords))],
            comments=[f"conf={conf_id} raw_frame={action.frame_index}"],
        )
        result = xtb_runner.optimize(
            input_xyz,
            frame_dir,
            binary=binary,
            charge=charge,
            multiplicity=multiplicity,
            opt_level=relaxation.opt_level,
            cycles=None,
            nproc=1,
            gfn_level=2,
            solvent=solvent,
            timeout=relaxation.per_conformer_timeout_seconds,
            env=dict(config.xtb.env),
        )
        attempts = 1
        if not result.success and relaxation.retry_cycles:
            result = xtb_runner.optimize(
                input_xyz,
                frame_dir,
                binary=binary,
                charge=charge,
                multiplicity=multiplicity,
                opt_level=relaxation.opt_level,
                cycles=int(relaxation.retry_cycles),
                nproc=1,
                gfn_level=2,
                solvent=solvent,
                timeout=relaxation.per_conformer_timeout_seconds,
                env=dict(config.xtb.env),
            )
            attempts += 1
        ok = bool(result.success and result.coords is not None and result.energy_hartree is not None)
        return {
            "conf_id": conf_id,
            "status": "ok" if ok else "failed",
            "energy_hartree": float(result.energy_hartree) if result.energy_hartree is not None else None,
            "coords": np.asarray(result.coords, dtype=float) if ok else None,
            "symbols": tuple(action.symbols),
            "attempts": attempts,
            "reused": False,
            "error": None if ok else (result.error or "xtb optimization failed"),
            "wall_s": float(result.wall_s),
        }

    items = list(enumerate(accepted))
    worker_count = max(1, int(workers))
    if worker_count == 1:
        results = [_run_one(item) for item in items]
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            results = list(executor.map(_run_one, items))
    logger.info(
        "GFN2 relaxation finished: %d/%d ok (workers=%d)",
        sum(1 for item in results if item["status"] == "ok"),
        len(results),
        worker_count,
    )
    return results


# ---------------------------------------------------------------------------
# Thermo runners
# ---------------------------------------------------------------------------


def _write_probe_xyz(directory: Path, candidate: ThermoCandidate) -> Path:
    path = Path(directory) / "in.xyz"
    xyz.write_frames(
        path,
        [
            xyz.Frame(
                symbols=tuple(candidate.symbols),
                coords=np.asarray(candidate.coords, dtype=float),
            )
        ],
        comments=[str(candidate.conf_id)],
    )
    return path


def _maxcore_mb(config: Config, parallel_jobs: int) -> int:
    explicit = config.search.thermochemistry.electronic.maxcore_mb
    if explicit:
        return max(200, int(explicit))
    total_mb = int(config.resources.mem_gb * 1024)
    safety = float(config.resources.orca_maxcore_safety)
    return max(200, int(total_mb * safety / max(1, int(parallel_jobs))))


def _hf3c_runner(
    candidate: ThermoCandidate,
    out_dir: Path,
    *,
    config: Config,
    charge: int,
    multiplicity: int,
    thermo_options: ThermoOptions,
) -> dict[str, Any]:
    electronic = config.search.thermochemistry.electronic
    binary = config.orca.binary
    if binary is None:
        return {"status": "failed", "error": "orca.binary is not configured"}
    input_xyz = _write_probe_xyz(Path(out_dir), candidate)
    maxcore = _maxcore_mb(config, thermo_options.hf3c_parallel_jobs)
    result = orca_runner.single_point(
        input_xyz,
        Path(out_dir),
        binary=binary,
        method=str(thermo_options.electronic_method),
        charge=charge,
        multiplicity=multiplicity,
        nprocs=int(thermo_options.cores_per_job),
        maxcore_mb=maxcore,
        extra_route=str(electronic.extra_route or ""),
        timeout=float(electronic.timeout_seconds),
        ld_library_path=config.orca.ld_library_path,
        env=dict(config.orca.env),
    )
    ok = bool(result.success and result.energy_hartree is not None)
    return {
        "status": "ok" if ok else "failed",
        "energy_hartree": (
            float(result.energy_hartree) if result.energy_hartree is not None else None
        ),
        "output": str(result.output_file) if result.output_file is not None else None,
        "error": None if ok else (result.error or "HF-3c single point failed"),
    }


def _mrrho_runner(
    candidate: ThermoCandidate,
    out_dir: Path,
    *,
    config: Config,
    charge: int,
    multiplicity: int,
    thermo_options: ThermoOptions,
) -> dict[str, Any]:
    mrrho = config.search.thermochemistry.mrrho
    binary = config.xtb.binary
    if binary is None:
        return {"status": "failed", "error": "xtb.binary is not configured"}
    input_xyz = _write_probe_xyz(Path(out_dir), candidate)
    result = xtb_runner.enso_thermo(
        input_xyz,
        Path(out_dir),
        binary=binary,
        charge=charge,
        multiplicity=multiplicity,
        temperature_k=float(thermo_options.temperature_k),
        sthr=float(mrrho.sthr),
        imagthr=float(mrrho.imagthr),
        nproc=int(thermo_options.cores_per_job),
        gfn_level=int(mrrho.gfn_level),
        bhess_level=str(mrrho.bhess_level),
        solvent=None,
        max_scc_iterations=mrrho.max_scc_iterations,
        timeout=float(mrrho.timeout_seconds),
        omp_stacksize=mrrho.omp_stacksize,
        omp_max_active_levels=mrrho.omp_max_active_levels,
        ledger_tolerance_hartree=float(mrrho.ledger_tolerance_hartree),
        env=dict(config.xtb.env),
    )
    ok = bool(result.success and result.g_rrho_hartree is not None)
    return {
        "status": "ok" if ok else "failed",
        "g_rrho_hartree": (
            float(result.g_rrho_hartree)
            if result.g_rrho_hartree is not None
            else None
        ),
        "n_imag": result.n_imag,
        "output": str(result.enso_json) if result.enso_json is not None else None,
        "error": None if ok else (result.error or "xTB SPH+mRRHO failed"),
    }


# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------


def _write_refine_log(
    path: Path,
    *,
    molecule_id: str,
    smiles: str,
    raw_frames: int,
    stereo_accepted: int,
    mirrored: int,
    post_opt_checked: int,
    post_opt_rejected: int,
    optimized: int,
    selection: Any,
    thermo_result: ThermoEnsemble | None,
    retention_rule: str,
    wall_s: float,
) -> Path:
    lines = [
        "# AvgFlow conformer-search CPU refinement",
        f"molecule_id: {molecule_id}",
        f"smiles: {smiles}",
        f"retention_rule: {retention_rule}",
        f"raw_frames: {raw_frames}",
        f"stereo_accepted: {stereo_accepted} (mirrored={mirrored})",
        f"post_opt_checked: {post_opt_checked} (rejected={post_opt_rejected})",
        f"optimized: {optimized}",
        f"unique_basins: {selection.n_unique_basins}",
        f"candidates: {selection.n_retained} "
        f"(capped={selection.n_capped}, truncated={selection.truncated})",
    ]
    if thermo_result is not None:
        lines.extend(
            [
                f"thermo_pool: {thermo_result.n_pool} "
                f"(scope={thermo_result.scope_actual}, n_hit={thermo_result.n_hit})",
                f"thermo_valid: {thermo_result.n_valid}/{thermo_result.n_pool} "
                f"(status={thermo_result.thermo_status})",
                f"best_thermo: {thermo_result.best_thermo}",
            ]
        )
    else:
        lines.append("thermo: skipped (electronic_energy_only)")
    lines.append(f"wall_s: {wall_s}")
    return atomic_write_text(path, "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------


def run_search(
    accepted_xyz: Path,
    config: Config,
    out_dir: Path,
    *,
    generated_manifest: Path | None = None,
    molecule: MoleculeSpec | None = None,
    recompute: str = "none",
    dry_run: bool = False,
) -> SearchResult:
    """Run the CPU refinement for one molecule and return the result.

    ``recompute``: ``none`` reuses a complete job and resumes per-frame
    artifacts; ``search`` reruns relaxation and everything downstream;
    ``thermo`` reuses the 6 kcal candidates and reruns only the free-energy
    layer; ``all`` is an alias for ``search``.
    """

    accepted_xyz = Path(accepted_xyz)
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    scope = str(recompute or "none").strip().lower()
    if scope not in _RECOMPUTE_SCOPES:
        raise SearchError(
            f"unknown recompute scope {scope!r}; expected one of {_RECOMPUTE_SCOPES}",
            code="invalid_recompute_scope",
        )
    if scope == "all":
        scope = "search"

    if dry_run:
        payload = {
            "schema_version": _SEARCH_SCHEMA,
            "status": "skipped",
            "synthetic": True,
            "error": None,
            "failure_type": None,
            "reason": "dry_run",
            "wall_s": 0.0,
        }
        manifest_path = _write_manifest(directory, payload)
        return SearchResult(
            status="skipped",
            out_dir=directory,
            manifest_path=manifest_path,
            thermo_status="skipped",
            evidence={},
            wall_s=0.0,
        )

    if not accepted_xyz.is_file():
        error = SearchError(
            f"accepted ensemble not found: {accepted_xyz}",
            code="missing_accepted_ensemble",
        )
        _write_manifest(
            directory,
            {
                "schema_version": _SEARCH_SCHEMA,
                "status": "failed",
                "error": error.message,
                "failure_type": error.code,
                "wall_s": round(time.monotonic() - started, 1),
            },
        )
        return SearchResult(
            status="failed",
            out_dir=directory,
            error=error.message,
            failure_type=error.code,
            wall_s=time.monotonic() - started,
        )

    try:
        manifest = _load_generation_manifest(accepted_xyz, generated_manifest)
        spec = _molecule_from_manifest(manifest, molecule)
        stereo_cfg = config.search.stereo
        try:
            targets = extract_stereo_targets(
                spec.smiles,
                require_explicit=bool(stereo_cfg.require_explicit),
                exclude_nitrogen_centres=bool(stereo_cfg.exclude_nitrogen_centres),
            )
        except Exception as exc:  # StereoError -> typed search failure
            raise SearchError(str(exc), code=getattr(exc, "code", "stereo_definition")) from exc
    except SearchError as exc:
        _write_manifest(
            directory,
            {
                "schema_version": _SEARCH_SCHEMA,
                "status": "failed",
                "error": exc.message,
                "failure_type": exc.code,
                "wall_s": round(time.monotonic() - started, 1),
            },
        )
        return SearchResult(
            status="failed",
            out_dir=directory,
            error=exc.message,
            failure_type=exc.code,
            wall_s=time.monotonic() - started,
        )

    if scope == "none":
        reused = _try_reuse(directory)
        if reused is not None:
            return reused

    try:
        return _execute(
            accepted_xyz=accepted_xyz,
            directory=directory,
            manifest=manifest,
            spec=spec,
            targets=targets,
            config=config,
            recompute=scope,
            started=started,
        )
    except (SearchError, StereoError) as exc:
        message = exc.message if isinstance(exc, SearchError) else str(exc)
        failure_type = (
            exc.code if isinstance(exc, SearchError) else getattr(exc, "code", "stereo_definition")
        )
        extra = dict(exc.extra) if isinstance(exc, SearchError) else {}
        logger.error("search failed: %s", message)
        _write_manifest(
            directory,
            {
                "schema_version": _SEARCH_SCHEMA,
                "molecule_id": spec.molecule_id,
                "smiles": spec.smiles,
                "status": "failed",
                "error": message,
                "failure_type": failure_type,
                "stereo": dict(extra.get("stereo") or {}),
                "relaxation": dict(extra.get("relaxation") or {}),
                "thermochemistry": dict(extra.get("thermochemistry") or {}),
                "yield_tier": extra.get("yield_tier"),
                "wall_s": round(time.monotonic() - started, 1),
            },
        )
        return SearchResult(
            status="failed",
            out_dir=directory,
            error=message,
            failure_type=failure_type,
            yield_tier=str(extra.get("yield_tier") or "failed"),
            evidence={},
            wall_s=time.monotonic() - started,
        )


def _execute(
    *,
    accepted_xyz: Path,
    directory: Path,
    manifest: Mapping[str, Any],
    spec: MoleculeSpec,
    targets: StereoTargets,
    config: Config,
    recompute: str,
    started: float,
) -> SearchResult:
    stereo_cfg = config.search.stereo
    retention_cfg = config.search.retention
    thermo_cfg = config.search.thermochemistry
    retention_rule = config.search.retention_rule
    charge = int(spec.charge)
    multiplicity = int(spec.multiplicity)

    # -- accepted ensemble (already stereo-gated on the GPU) ----------------
    upstream_frames = read_xyz_frames(accepted_xyz)
    for frame in upstream_frames:
        if tuple(frame.symbols) != tuple(targets.symbols):
            raise SearchError(
                f"accepted frame {frame.index} symbols do not match "
                "AddHs(smiles); refusing to guess a permutation",
                code="atom_order_mismatch",
            )
    local_accepted = directory / "accepted.xyz"
    if not local_accepted.is_file() or sha256_file(local_accepted) != sha256_file(
        accepted_xyz
    ):
        shutil.copyfile(accepted_xyz, local_accepted)

    generator = _generator_evidence(manifest, accepted_xyz)
    n_checked = int(generator.get("n_seeds_raw") or 0) or len(upstream_frames)
    n_stereo_accepted = int(generator.get("n_accepted") or 0) or len(upstream_frames)
    n_mirrored = int(generator.get("n_mirrored_rescued") or 0)
    yield_tier = _yield_tier(
        n_stereo_accepted,
        min_accepted=stereo_cfg.min_accepted,
        low_yield_ceiling=stereo_cfg.low_yield_ceiling,
    )
    upstream_records = tuple(read_jsonl(Path(accepted_xyz).parent / "stereo.jsonl"))

    if len(upstream_frames) < stereo_cfg.min_accepted:
        raise SearchError(
            f"only {len(upstream_frames)} frames passed the GPU stereo gate "
            f"(< {stereo_cfg.min_accepted}); yield_tier={yield_tier}",
            code="low_stereo_yield",
            extra={
                "yield_tier": yield_tier,
                "stereo": {
                    "n_checked": n_checked,
                    "n_accepted": n_stereo_accepted,
                    "min_accepted": stereo_cfg.min_accepted,
                    "pass": False,
                },
            },
        )

    # The raw gate is not re-run: these frames are the GPU's output.  Wrap them
    # as an accepted pass so downstream bookkeeping has one representation.
    raw_pass = StereoPass(
        stage="raw_gpu",
        checked=n_checked,
        accepted=tuple(
            StereoFrame(
                frame_index=int(frame.index),
                ok=True,
                mirrored=("mirrored=1" in str(frame.comment or "")),
                reason=None,
                n_centres=len(targets.centres),
                n_inverted=0,
                ez_ok=True,
                symbols=tuple(frame.symbols),
                coords=np.asarray(frame.coords, dtype=float),
            )
            for frame in upstream_frames
        ),
        records=upstream_records,
        n_mirrored=n_mirrored,
        n_rejected=max(0, n_checked - len(upstream_frames)),
    )

    # -- GFN2 relaxation ----------------------------------------------------
    rerun_relaxation = recompute in {"search", "all"}
    relaxation_results = _relax(
        raw_pass.accepted,
        directory=directory,
        config=config,
        charge=charge,
        multiplicity=multiplicity,
        recompute=rerun_relaxation,
    )
    write_jsonl_atomic(
        directory / "energies.jsonl",
        [
            {
                "conf_id": item.get("conf_id"),
                "status": item.get("status"),
                "energy_hartree": item.get("energy_hartree"),
                "attempts": item.get("attempts"),
                "reused": item.get("reused"),
                "wall_s": item.get("wall_s"),
                "error": item.get("error"),
            }
            for item in relaxation_results
        ],
    )
    n_optimized = sum(1 for item in relaxation_results if item["status"] == "ok")
    n_failed = len(relaxation_results) - n_optimized
    failure_fraction = (n_failed / len(relaxation_results)) if relaxation_results else 1.0
    relaxation_wall = sum(float(item.get("wall_s") or 0.0) for item in relaxation_results)
    relaxation_evidence = {
        "method": "GFN2-xTB",
        "opt_level": config.search.relaxation.opt_level,
        "n_optimized": n_optimized,
        "n_failed": n_failed,
        "failure_fraction": failure_fraction,
        "wall_s": round(relaxation_wall, 1),
        "workers": config.search.relaxation.workers or config.resources.total_cores,
    }
    if failure_fraction > config.search.relaxation.max_failure_fraction:
        raise SearchError(
            f"GFN2 relaxation failure fraction {failure_fraction:.3f} exceeds "
            f"{config.search.relaxation.max_failure_fraction:.3f}",
            code="relaxation_failed",
            extra={"relaxation": relaxation_evidence},
        )
    if n_optimized == 0:
        raise SearchError(
            "no conformer survived GFN2 relaxation",
            code="relaxation_failed",
            extra={"relaxation": relaxation_evidence},
        )

    optimized_all: list[OptimizedConformer] = []
    for index, action in enumerate(raw_pass.accepted):
        conf_id = f"conf_{index:04d}"
        row = next(
            (item for item in relaxation_results if item["conf_id"] == conf_id), None
        )
        if row is None or row["status"] != "ok":
            continue
        optimized_all.append(
            OptimizedConformer(
                conf_id=conf_id,
                symbols=tuple(action.symbols),
                coords=np.asarray(row["coords"], dtype=float),
                energy_hartree=float(row["energy_hartree"]),
                source_frame_index=int(action.frame_index),
            )
        )

    # -- unconditional post-opt stereo re-check -----------------------------
    post_pass = filter_post_opt_frames(
        [(item.conf_id, item.symbols, item.coords) for item in optimized_all],
        targets,
        records_path=None,
    )
    post_rate = post_pass.pass_rate
    stereo_evidence = {
        "checked": True,
        "kind": "isomeric",
        "target_centres": [centre.atom_indices[0] for centre in targets.tetrahedral],
        "target_ez_bonds": [list(centre.atom_indices) for centre in targets.ez_bonds],
        "excluded_centres": list(targets.excluded_nitrogen),
        "n_checked": n_checked,
        "n_accepted": n_stereo_accepted,
        "n_window_accepted": len(upstream_frames),
        "stereo_source": "generation_manifest",
        "raw_gate_stage": "gpu",
        "n_mirrored_rescued": n_mirrored,
        "n_rejected": max(0, n_checked - n_stereo_accepted),
        "rejection_fraction": (
            max(0, n_checked - n_stereo_accepted) / n_checked if n_checked else 0.0
        ),
        "post_opt_check": True,
        "post_opt_checked": post_pass.checked,
        "post_opt_rejected": post_pass.n_rejected,
        "post_opt_pass_rate": post_rate,
        "mirror_coords": True,
        "min_accepted": stereo_cfg.min_accepted,
        "low_yield_ceiling": stereo_cfg.low_yield_ceiling,
        "pass": True,
    }
    write_jsonl_atomic(
        directory / "stereo.jsonl",
        tuple(upstream_records) + tuple(post_pass.records),
    )
    if post_rate < 0.95:
        raise SearchError(
            f"post-opt stereo pass rate {post_rate:.4f} < 0.95",
            code="post_opt_stereo_failure",
            extra={"stereo": stereo_evidence, "relaxation": relaxation_evidence,
                   "yield_tier": yield_tier},
        )
    if post_rate < 0.99:
        logger.warning("post-opt stereo pass rate %.4f < 0.99 (continuing)", post_rate)
    passed_ids = {
        str(record.get("conf_id")) for record in post_pass.records if record.get("ok")
    }
    optimized = [item for item in optimized_all if item.conf_id in passed_ids]
    if not optimized:
        raise SearchError(
            "no conformer survived the post-opt stereo re-check",
            code="no_optimized_conformers",
            extra={"stereo": stereo_evidence, "relaxation": relaxation_evidence},
        )

    # -- de-duplication + 6 kcal window -------------------------------------
    selection = select_candidates(
        optimized,
        mapped_smiles=spec.smiles,
        energy_window_kcal=float(retention_cfg.energy_window_kcal),
        rmsd_threshold_angstrom=float(retention_cfg.rmsd_threshold_A),
        max_retained=int(retention_cfg.max_retained),
        min_retained=int(retention_cfg.min_retained),
    )
    basins_path = directory / "basins.json"
    atomic_write_json(
        basins_path,
        {
            "schema_version": "avgconf_basins.v1",
            "n_unique_basins": selection.n_unique_basins,
            "n_retained": selection.n_retained,
            "n_capped": selection.n_capped,
            "truncated": selection.truncated,
            "energy_window_kcal": float(retention_cfg.energy_window_kcal),
            "rmsd_threshold_A": float(retention_cfg.rmsd_threshold_A),
            "basins": [
                {
                    "basin_id": basin.basin_id,
                    "conf_id": basin.representative.conf_id,
                    "energy_hartree": basin.energy_hartree,
                    "relative_energy_kcal": basin.relative_energy_kcal,
                    "n_members": basin.n_members,
                    "member_ids": list(basin.member_ids),
                }
                for basin in selection.basins
            ],
        },
    )
    candidates_xyz = directory / "candidates.xyz"
    candidates_energies = directory / "candidates.energies"
    write_ensemble_frames(
        candidates_xyz,
        [
            XyzEnsembleFrame(
                symbols=tuple(item.symbols),
                coords=np.asarray(item.coords, dtype=float),
            )
            for item in selection.candidates
        ],
        comments=[
            f"E={item.energy_hartree:.10f} rel={rel:.6f} conf={item.conf_id}"
            for item, rel in zip(
                selection.candidates, selection.relative_energies_kcal
            )
        ],
    )
    write_energy_table(candidates_energies, selection.relative_energies_kcal)
    if not selection.ok:
        raise SearchError(
            f"only {selection.n_retained} candidate basins survive the "
            f"{retention_cfg.energy_window_kcal:.1f} kcal window "
            f"(< {retention_cfg.min_retained})",
            code="insufficient_candidates",
            extra={"stereo": stereo_evidence, "relaxation": relaxation_evidence,
                   "yield_tier": yield_tier},
        )

    reaction_pairs, unmapped_pairs = _reaction_pairs(
        spec.reaction_center_bonds, targets
    )

    if retention_rule == "electronic_energy_only":
        return _finish_electronic(
            directory=directory,
            spec=spec,
            targets=targets,
            selection=selection,
            basins_path=basins_path,
            candidates_xyz=candidates_xyz,
            candidates_energies=candidates_energies,
            accepted_local=local_accepted,
            generator=generator,
            stereo_evidence=stereo_evidence,
            relaxation_evidence=relaxation_evidence,
            yield_tier=yield_tier,
            reaction_pairs=reaction_pairs,
            unmapped_pairs=unmapped_pairs,
            raw_frames=n_checked,
            stereo_accepted=n_stereo_accepted,
            n_post_opt_passed=len(optimized),
            started=started,
            energy_window_kcal=float(retention_cfg.energy_window_kcal),
            rmsd_threshold=float(retention_cfg.rmsd_threshold_A),
        )

    # -- free-energy layer --------------------------------------------------
    thermo_options = ThermoOptions(
        scope=thermo_cfg.scope,
        max_pool=int(thermo_cfg.max_pool),
        hit_guard_enabled=bool(thermo_cfg.hit_guard_enabled),
        min_hit=int(thermo_cfg.min_hit),
        escalate_to=str(thermo_cfg.escalate_to),
        temperature_k=float(thermo_cfg.temperature_k),
        hf3c_parallel_jobs=int(thermo_cfg.electronic.parallel_jobs),
        mrrho_parallel_jobs=int(thermo_cfg.mrrho.parallel_jobs),
        cores_per_job=int(thermo_cfg.electronic.cores_per_job),
        failure_policy=str(thermo_cfg.mrrho.failure_policy),
        min_retained=int(retention_cfg.min_retained),
        electronic_method=str(thermo_cfg.electronic.method),
        thermo_method="GFN2-xTB SPH+mRRHO",
        electronic_engine="orca",
        mrrho_engine="xtb",
    )
    thermo_candidates = [
        ThermoCandidate.from_optimized(item) for item in selection.candidates
    ]

    def hf3c_runner(candidate: ThermoCandidate, out_dir: Path) -> Mapping[str, Any]:
        return _hf3c_runner(
            candidate,
            out_dir,
            config=config,
            charge=charge,
            multiplicity=multiplicity,
            thermo_options=thermo_options,
        )

    def mrrho_runner(candidate: ThermoCandidate, out_dir: Path) -> Mapping[str, Any]:
        return _mrrho_runner(
            candidate,
            out_dir,
            config=config,
            charge=charge,
            multiplicity=multiplicity,
            thermo_options=thermo_options,
        )

    thermo_result = run_thermo_ensemble(
        thermo_candidates,
        options=thermo_options,
        hf3c_runner=hf3c_runner,
        mrrho_runner=mrrho_runner,
        directory=directory,
        reaction_pairs=reaction_pairs,
    )
    artifacts = write_thermo_artifacts(directory, thermo_result)
    thermo_evidence = _thermo_evidence(thermo_result)
    if not thermo_result.ok:
        # Stable public code: the thermo layer has several internal reasons
        # (strict policy, empty pool, too few valid frames) that all mean the
        # same thing to a batch consumer -- except an explicitly short pool.
        reason = str(thermo_result.reason or "")
        failure_code = (
            "thermo_insufficient"
            if reason == "thermo_insufficient"
            else "thermo_failed"
        )
        raise SearchError(
            f"thermochemistry failed: {reason or 'no reason recorded'}",
            code=failure_code,
            extra={
                "stereo": stereo_evidence,
                "relaxation": relaxation_evidence,
                "thermochemistry": thermo_evidence,
                "yield_tier": yield_tier,
            },
        )
    for frame in thermo_result.frames:
        decision = evaluate_frame(
            targets,
            frame.coords,
            symbols=frame.symbols,
            rescue_global_mirror=False,
        )
        if not decision.ok:
            raise SearchError(
                f"final conformer {frame.conf_id} fails the target stereo gate: "
                f"{decision.reason}",
                code="final_stereo_violation",
                extra={"stereo": stereo_evidence, "yield_tier": yield_tier},
            )

    n_conformers = thermo_result.n_conformers
    thermo_label = str(thermo_result.thermo_method).replace("SPH+", "")
    ensemble_evidence = {
        "geometry_file": _relative(Path(artifacts["conformers_xyz"]), directory),
        "energy_file": _relative(Path(artifacts["conformers_energies"]), directory),
        "energy_method": f"{thermo_result.electronic_method} + {thermo_label}",
        "energy_basis": "hf3c_plus_mrrho",
        "n_conformers": n_conformers,
        "n_seeds_raw": n_checked,
        "n_accepted_stereo": n_stereo_accepted,
        "n_window_accepted": len(upstream_frames),
        "raw_gate_stage": "gpu",
        "n_optimized": n_optimized,
        "n_post_opt_passed": len(optimized),
        "n_unique_basins": selection.n_unique_basins,
        "n_retained": selection.n_retained,
        "n_capped": selection.n_capped,
        "truncated": selection.truncated,
        "retention_rule": retention_rule,
        "energy_window_kcal": float(retention_cfg.energy_window_kcal),
        "deduplicate": True,
        "retention_policy": (
            "free_energy_only; window="
            f"{retention_cfg.energy_window_kcal:.1f} kcal/mol; "
            f"rmsd={retention_cfg.rmsd_threshold_A:.2f} A; "
            f"thermo_pool={thermo_result.scope_requested}(+hit_count_guard)"
        ),
        "thermo_scope_requested": thermo_result.scope_requested,
        "thermo_scope_actual": thermo_result.scope_actual,
        "n_hit": thermo_result.n_hit,
        "atom_order": "identity",
    }
    evidence = _base_evidence(
        generator=generator,
        stereo=stereo_evidence,
        relaxation=relaxation_evidence,
        thermochemistry=thermo_evidence,
        ensemble=ensemble_evidence,
        yield_tier=yield_tier,
        thermo_status=thermo_result.thermo_status,
        reaction_pairs=reaction_pairs,
        unmapped_pairs=unmapped_pairs,
    )
    log_path = _write_refine_log(
        directory / "refine.log",
        molecule_id=spec.molecule_id,
        smiles=spec.smiles,
        raw_frames=n_checked,
        stereo_accepted=n_stereo_accepted,
        mirrored=n_mirrored,
        post_opt_checked=post_pass.checked,
        post_opt_rejected=post_pass.n_rejected,
        optimized=n_optimized,
        selection=selection,
        thermo_result=thermo_result,
        retention_rule=retention_rule,
        wall_s=round(time.monotonic() - started, 1),
    )
    best = Path(str(artifacts["best_conformer"]))
    if not best.is_file():
        raise SearchError(
            "thermo ensemble produced no best geometry",
            code="missing_best_conformer",
        )
    best_record = thermo_result.frames[0]
    best_energy = {
        "basis": "g_hf3c_plus_mrrho",
        "hartree": float(best_record.g_total_hartree),
        "relative_kcal": 0.0,
        "conf_id": best_record.conf_id,
    }
    payload = {
        "schema_version": _SEARCH_SCHEMA,
        "molecule_id": spec.molecule_id,
        "smiles": spec.smiles,
        "status": "complete",
        "error": None,
        "failure_type": None,
        "generator": generator,
        "stereo": stereo_evidence,
        "relaxation": relaxation_evidence,
        "thermochemistry": thermo_evidence,
        "conformer_ensemble": ensemble_evidence,
        "yield_tier": yield_tier,
        "thermo_status": thermo_result.thermo_status,
        "n_conformers": n_conformers,
        "best_conformer": best.name,
        "best_energy": best_energy,
        "files": _file_map(
            directory,
            accepted=local_accepted,
            stereo=directory / "stereo.jsonl",
            energies=directory / "energies.jsonl",
            basins=basins_path,
            candidates=candidates_xyz,
            conformers=Path(artifacts["conformers_xyz"]),
            conformers_energies=Path(artifacts["conformers_energies"]),
            thermo_json=Path(artifacts["thermo_json"]),
            best=best,
            log=log_path,
        ),
        "wall_s": round(time.monotonic() - started, 1),
        "evidence": evidence,
    }
    manifest_path = _write_manifest(directory, payload)
    return SearchResult(
        status="complete",
        out_dir=directory,
        accepted_xyz=local_accepted,
        stereo_jsonl=directory / "stereo.jsonl",
        energies_jsonl=directory / "energies.jsonl",
        basins_path=basins_path,
        candidates_xyz=candidates_xyz,
        candidates_energies=candidates_energies,
        thermo_json=Path(artifacts["thermo_json"]),
        conformers_xyz=Path(artifacts["conformers_xyz"]),
        conformers_energies=Path(artifacts["conformers_energies"]),
        best_conformer=best,
        manifest_path=manifest_path,
        n_conformers=n_conformers,
        n_retained=selection.n_retained,
        n_optimized=n_optimized,
        n_accepted=n_stereo_accepted,
        yield_tier=yield_tier,
        thermo_status=thermo_result.thermo_status,
        best_energy=best_energy,
        wall_s=time.monotonic() - started,
        evidence=evidence,
    )


def _finish_electronic(
    *,
    directory: Path,
    spec: MoleculeSpec,
    targets: StereoTargets,
    selection: Any,
    basins_path: Path,
    candidates_xyz: Path,
    candidates_energies: Path,
    accepted_local: Path,
    generator: Mapping[str, Any],
    stereo_evidence: Mapping[str, Any],
    relaxation_evidence: Mapping[str, Any],
    yield_tier: str,
    reaction_pairs: Sequence[tuple[int, int]],
    unmapped_pairs: Sequence[Sequence[int]],
    raw_frames: int,
    stereo_accepted: int,
    n_post_opt_passed: int,
    started: float,
    energy_window_kcal: float,
    rmsd_threshold: float,
) -> SearchResult:
    conformers_xyz = directory / "conformers.xyz"
    conformers_energies = directory / "conformers.energies"
    write_ensemble_frames(
        conformers_xyz,
        [
            XyzEnsembleFrame(
                symbols=tuple(item.symbols),
                coords=np.asarray(item.coords, dtype=float),
            )
            for item in selection.candidates
        ],
        comments=[
            f"E={item.energy_hartree:.10f} rel={rel:.6f} conf={item.conf_id}"
            for item, rel in zip(
                selection.candidates, selection.relative_energies_kcal
            )
        ],
    )
    write_energy_table(conformers_energies, selection.relative_energies_kcal)
    for item in selection.candidates:
        decision = evaluate_frame(
            targets,
            item.coords,
            symbols=item.symbols,
            rescue_global_mirror=False,
        )
        if not decision.ok:
            raise SearchError(
                f"final conformer {item.conf_id} fails the target stereo gate: "
                f"{decision.reason}",
                code="final_stereo_violation",
                extra={"stereo": dict(stereo_evidence), "yield_tier": yield_tier},
            )
    best_item = selection.candidates[0]
    best = directory / "best_conformer.xyz"
    write_ensemble_frames(
        best,
        [
            XyzEnsembleFrame(
                symbols=tuple(best_item.symbols),
                coords=np.asarray(best_item.coords, dtype=float),
            )
        ],
        comments=[
            f"E={best_item.energy_hartree:.10f} rel=0.000000 conf={best_item.conf_id}"
        ],
    )
    ensemble_evidence = {
        "geometry_file": _relative(conformers_xyz, directory),
        "energy_file": _relative(conformers_energies, directory),
        "energy_method": "GFN2-xTB",
        "energy_basis": "gfn2_electronic",
        "selection_basis": "E_GFN2_electronic",
        "n_conformers": len(selection.candidates),
        "n_seeds_raw": raw_frames,
        "n_accepted_stereo": stereo_accepted,
        "n_window_accepted": raw_frames,
        "raw_gate_stage": "gpu",
        "n_optimized": int(relaxation_evidence["n_optimized"]),
        "n_post_opt_passed": int(n_post_opt_passed),
        "n_unique_basins": selection.n_unique_basins,
        "n_retained": selection.n_retained,
        "n_capped": selection.n_capped,
        "truncated": selection.truncated,
        "retention_rule": "electronic_energy_only",
        "energy_window_kcal": energy_window_kcal,
        "deduplicate": True,
        "retention_policy": (
            "electronic_energy_only; window="
            f"{energy_window_kcal:.1f} kcal/mol; rmsd={rmsd_threshold:.2f} A; "
            "sorted_by=E_GFN2"
        ),
        "thermo_scope_requested": None,
        "thermo_scope_actual": None,
        "n_hit": None,
        "atom_order": "identity",
    }
    thermochemistry = {
        "enabled": False,
        "status": "skipped",
        "reason": "retention_rule=electronic_energy_only",
    }
    evidence = _base_evidence(
        generator=generator,
        stereo=stereo_evidence,
        relaxation=relaxation_evidence,
        thermochemistry=thermochemistry,
        ensemble=ensemble_evidence,
        yield_tier=yield_tier,
        thermo_status="skipped",
        reaction_pairs=reaction_pairs,
        unmapped_pairs=unmapped_pairs,
    )
    log_path = _write_refine_log(
        directory / "refine.log",
        molecule_id=spec.molecule_id,
        smiles=spec.smiles,
        raw_frames=raw_frames,
        stereo_accepted=stereo_accepted,
        mirrored=int(generator.get("n_mirrored_rescued") or 0),
        post_opt_checked=int(stereo_evidence.get("post_opt_checked") or 0),
        post_opt_rejected=int(stereo_evidence.get("post_opt_rejected") or 0),
        optimized=int(relaxation_evidence["n_optimized"]),
        selection=selection,
        thermo_result=None,
        retention_rule="electronic_energy_only",
        wall_s=round(time.monotonic() - started, 1),
    )
    best_energy = {
        "basis": "gfn2_electronic",
        "hartree": float(best_item.energy_hartree),
        "relative_kcal": 0.0,
        "conf_id": best_item.conf_id,
    }
    payload = {
        "schema_version": _SEARCH_SCHEMA,
        "molecule_id": spec.molecule_id,
        "smiles": spec.smiles,
        "status": "complete",
        "error": None,
        "failure_type": None,
        "generator": dict(generator),
        "stereo": dict(stereo_evidence),
        "relaxation": dict(relaxation_evidence),
        "thermochemistry": thermochemistry,
        "conformer_ensemble": ensemble_evidence,
        "yield_tier": yield_tier,
        "thermo_status": "skipped",
        "n_conformers": len(selection.candidates),
        "best_conformer": best.name,
        "best_energy": best_energy,
        "files": _file_map(
            directory,
            accepted=accepted_local,
            stereo=directory / "stereo.jsonl",
            energies=directory / "energies.jsonl",
            basins=basins_path,
            candidates=candidates_xyz,
            conformers=conformers_xyz,
            conformers_energies=conformers_energies,
            thermo_json=None,
            best=best,
            log=log_path,
        ),
        "wall_s": round(time.monotonic() - started, 1),
        "evidence": evidence,
    }
    manifest_path = _write_manifest(directory, payload)
    return SearchResult(
        status="complete",
        out_dir=directory,
        accepted_xyz=accepted_local,
        stereo_jsonl=directory / "stereo.jsonl",
        energies_jsonl=directory / "energies.jsonl",
        basins_path=basins_path,
        candidates_xyz=candidates_xyz,
        candidates_energies=candidates_energies,
        conformers_xyz=conformers_xyz,
        conformers_energies=conformers_energies,
        best_conformer=best,
        manifest_path=manifest_path,
        n_conformers=len(selection.candidates),
        n_retained=selection.n_retained,
        n_optimized=int(relaxation_evidence["n_optimized"]),
        n_accepted=stereo_accepted,
        yield_tier=yield_tier,
        thermo_status="skipped",
        best_energy=best_energy,
        wall_s=time.monotonic() - started,
        evidence=evidence,
    )


def _thermo_evidence(result: ThermoEnsemble) -> dict[str, Any]:
    return {
        "enabled": True,
        "scope": result.scope_requested,
        "thermo_scope_requested": result.scope_requested,
        "thermo_scope_actual": result.scope_actual,
        "n_hit": result.n_hit,
        "n_valid": result.n_valid,
        "status": result.status,
        "electronic_method": result.electronic_method,
        "thermo_method": result.thermo_method,
        "ranking_formula": "E_HF3c + G_RRHO",
        "temperature_k": result.temperature_k,
        "n_pool": result.n_pool,
        "n_hf3c_ok": result.n_hf3c_ok,
        "n_mrrho_ok": result.n_mrrho_ok,
        "n_rejected": result.n_rejected,
        "best_thermo": result.best_thermo,
        "best_electronic": result.best_electronic,
        "best_geometry_source": "thermo",
        "hit_rule_applied": result.hit_rule_applied,
        "ensemble": dict(result.ensemble),
    }


def _base_evidence(
    *,
    generator: Mapping[str, Any],
    stereo: Mapping[str, Any],
    relaxation: Mapping[str, Any],
    thermochemistry: Mapping[str, Any],
    ensemble: Mapping[str, Any],
    yield_tier: str,
    thermo_status: str,
    reaction_pairs: Sequence[tuple[int, int]],
    unmapped_pairs: Sequence[Sequence[int]],
) -> dict[str, Any]:
    return {
        "generator": dict(generator),
        "stereo": dict(stereo),
        "relaxation": dict(relaxation),
        "thermochemistry": dict(thermochemistry),
        "conformer_ensemble": dict(ensemble),
        "yield_tier": yield_tier,
        "thermo_status": thermo_status,
        "reaction_center_pairs": [list(pair) for pair in reaction_pairs],
        "unmapped_reaction_center_pairs": [list(pair) for pair in unmapped_pairs],
    }


def _file_map(
    directory: Path,
    *,
    accepted: Path,
    stereo: Path,
    energies: Path,
    basins: Path,
    candidates: Path,
    conformers: Path,
    conformers_energies: Path,
    thermo_json: Path | None,
    best: Path,
    log: Path,
) -> dict[str, str]:
    return {
        "accepted_xyz": _relative(accepted, directory),
        "stereo_jsonl": _relative(stereo, directory),
        "energies_jsonl": _relative(energies, directory),
        "basins": _relative(basins, directory),
        "candidates_xyz": _relative(candidates, directory),
        "conformers_xyz": _relative(conformers, directory),
        "conformers_energies": _relative(conformers_energies, directory),
        "thermo_json": _relative(thermo_json, directory) if thermo_json else None,
        "best_conformer": _relative(best, directory),
        "log": _relative(log, directory),
    }
