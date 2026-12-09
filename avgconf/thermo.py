"""Free-energy ensemble aggregation for the AvgFlow conformer search.

This module is deliberately **pure orchestration**: it selects the thermo pool
(top100 by GFN2 electronic energy, or all basins with a hit-count guard),
fans the per-conformer runners out, and aggregates ``G = E_HF3c + G_RRHO`` and
Boltzmann populations.  The actual HF-3c/ORCA and xTB SPH+mRRHO subprocesses are
injected by the caller, which routes them through the QC boundary.

Only frames with a *complete* free energy are written to ``conformers.xyz``;
a partial thermo failure keeps the successful frames and marks
``thermo_status="incomplete"`` instead of falling back to electronic energies.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from avgconf.ensemble import (
    DEFAULT_GEOMETRY_RULE,
    HARTREE_TO_KCAL,
    OptimizedConformer,
    count_geometry_hits,
    write_ensemble_frames,
    write_energy_table,
    XyzEnsembleFrame,
)
from avgconf.manifest import atomic_write_json

logger = logging.getLogger(__name__)

__all__ = [
    "ThermoOptions",
    "ThermoCandidate",
    "ThermoRecord",
    "ThermoEnsemble",
    "select_thermo_pool",
    "run_thermo_ensemble",
    "write_thermo_artifacts",
]

#: Molar gas constant in kcal mol^-1 K^-1 (CODATA 2018).
R_KCAL_PER_MOL_K = 1.98720425864083e-3

_THERMO_SCHEMA = "avgconf_thermo.v1"


@dataclass(frozen=True)
class ThermoOptions:
    """Parameters read from ``conformer_search.parameters.thermochemistry``."""

    scope: str = "top100"
    max_pool: int = 1000
    hit_guard_enabled: bool = True
    min_hit: int = 5
    escalate_to: str = "all"
    temperature_k: float = 298.15
    hf3c_parallel_jobs: int = 20
    mrrho_parallel_jobs: int = 20
    cores_per_job: int = 1
    failure_policy: str = "defer"
    min_retained: int = 20
    electronic_method: str = "HF-3c"
    thermo_method: str = "GFN2-xTB SPH+mRRHO"
    electronic_engine: str = "orca"
    mrrho_engine: str = "xtb"
    geometry_rule: Mapping[str, Any] = field(default_factory=lambda: dict(DEFAULT_GEOMETRY_RULE))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "ThermoOptions":
        data = dict(raw or {})
        hit_guard = dict(data.get("hit_count_guard") or {})
        electronic = dict(data.get("electronic") or {})
        mrrho = dict(data.get("mrrho") or {})

        def _int(value: Any, default: int) -> int:
            try:
                return int(value)
            except (TypeError, ValueError):
                return default

        def _float(value: Any, default: float) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        return cls(
            scope=str(data.get("scope") or "top100").strip().lower(),
            max_pool=_int(data.get("max_pool"), 1000),
            hit_guard_enabled=bool(hit_guard.get("enabled", True)),
            min_hit=_int(hit_guard.get("min_hit"), 5),
            escalate_to=str(hit_guard.get("escalate_to") or "all").strip().lower(),
            temperature_k=_float(data.get("temperature_k"), 298.15),
            hf3c_parallel_jobs=_int(electronic.get("parallel_jobs"), 20),
            mrrho_parallel_jobs=_int(mrrho.get("parallel_jobs"), 20),
            cores_per_job=_int(
                electronic.get("cores_per_job") or mrrho.get("cores_per_job"), 1
            ),
            failure_policy=str(mrrho.get("failure_policy") or "defer").strip().lower(),
            min_retained=_int(
                data.get(
                    "min_retained",
                    (data.get("selection") or {}).get("min_retained"),
                ),
                20,
            ),
            electronic_method=str(electronic.get("method") or "HF-3c"),
            thermo_method=str(mrrho.get("method") or "GFN2-xTB SPH+mRRHO"),
            electronic_engine=str(electronic.get("engine") or "orca").strip().lower(),
            mrrho_engine=str(mrrho.get("engine") or "xtb").strip().lower(),
        )


@dataclass(frozen=True)
class ThermoCandidate:
    """One 6 kcal candidate entering the thermo layer."""

    conf_id: str
    symbols: tuple[str, ...]
    coords: np.ndarray
    gfn2_energy_hartree: float
    source_frame_index: int | None = None

    @classmethod
    def from_optimized(cls, conformer: OptimizedConformer) -> "ThermoCandidate":
        return cls(
            conf_id=str(conformer.conf_id),
            symbols=tuple(conformer.symbols),
            coords=np.asarray(conformer.coords, dtype=float),
            gfn2_energy_hartree=float(conformer.energy_hartree),
            source_frame_index=conformer.source_frame_index,
        )


@dataclass
class ThermoRecord:
    """Per-conformer thermo result (including failures)."""

    conf_id: str
    symbols: tuple[str, ...]
    coords: np.ndarray
    gfn2_energy_hartree: float
    status: str = "pending"  # ok | failed | imaginary
    e_hf3c_hartree: float | None = None
    g_rrho_hartree: float | None = None
    g_total_hartree: float | None = None
    relative_g_kcal: float | None = None
    boltzmann_population: float | None = None
    n_imag: int | None = None
    error: str | None = None
    hf3c_output: str | None = None
    mrrho_output: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "conf_id": self.conf_id,
            "status": self.status,
            "e_hf3c_hartree": self.e_hf3c_hartree,
            "g_rrho_hartree": self.g_rrho_hartree,
            "g_total_hartree": self.g_total_hartree,
            "relative_g_kcal": self.relative_g_kcal,
            "boltzmann_population": self.boltzmann_population,
            "gfn2_energy_hartree": self.gfn2_energy_hartree,
            "n_imag": self.n_imag,
            "error": self.error,
            "hf3c_output": self.hf3c_output,
            "mrrho_output": self.mrrho_output,
        }


@dataclass
class ThermoEnsemble:
    """Aggregated free-energy ensemble."""

    records: tuple[ThermoRecord, ...] = ()
    frames: tuple[ThermoRecord, ...] = ()  # successful, sorted by G
    scope_requested: str = "top100"
    scope_actual: str = "top100"
    n_hit: int | None = None
    n_pool: int = 0
    n_hf3c_ok: int = 0
    n_mrrho_ok: int = 0
    n_valid: int = 0
    n_rejected: int = 0
    status: str = "failed"
    temperature_k: float = 298.15
    electronic_method: str = "HF-3c"
    thermo_method: str = "GFN2-xTB SPH+mRRHO"
    best_thermo: str | None = None
    best_electronic: str | None = None
    ensemble: Mapping[str, Any] = field(default_factory=dict)
    ok: bool = False
    reason: str | None = None
    hit_rule_applied: bool = False

    @property
    def n_conformers(self) -> int:
        return len(self.frames)

    @property
    def thermo_status(self) -> str:
        return "complete" if self.status == "complete" else "incomplete"


# ---------------------------------------------------------------------------
# Pool selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThermoPool:
    requested: str
    actual: str
    candidates: tuple[ThermoCandidate, ...]
    n_hit: int | None
    hit_rule_applied: bool


def _ordered(candidates: Sequence[ThermoCandidate]) -> list[ThermoCandidate]:
    return sorted(
        (ThermoCandidate(
            conf_id=str(item.conf_id),
            symbols=tuple(item.symbols),
            coords=np.asarray(item.coords, dtype=float),
            gfn2_energy_hartree=float(item.gfn2_energy_hartree),
            source_frame_index=item.source_frame_index,
        ) for item in candidates),
        key=lambda item: (item.gfn2_energy_hartree, item.conf_id),
    )


def select_thermo_pool(
    candidates: Sequence[ThermoCandidate],
    *,
    options: ThermoOptions,
    reaction_pairs: Sequence[tuple[int, int]] = (),
    geometry_rule: Mapping[str, Any] | None = None,
) -> ThermoPool:
    """Choose the thermo pool and apply the top100 hit-count guard."""

    ordered = _ordered(candidates)
    requested = str(options.scope or "top100").strip().lower()
    if requested not in {"top100", "all"}:
        raise ValueError(f"unsupported thermo scope {requested!r}")
    if not ordered:
        return ThermoPool(requested, requested, (), 0, bool(reaction_pairs))
    rule = dict(geometry_rule or options.geometry_rule)
    pairs = tuple((int(a), int(b)) for a, b in reaction_pairs)
    applied = bool(pairs)

    if requested == "top100":
        pool = ordered[: min(100, len(ordered))]
        actual = "top100"
    else:
        pool = ordered[: max(1, int(options.max_pool))]
        actual = "all"

    n_hit = (
        count_geometry_hits(pool, pairs, rule=rule) if applied else None
    )
    if (
        requested == "top100"
        and options.hit_guard_enabled
        and applied
        and n_hit is not None
        and n_hit < int(options.min_hit)
    ):
        pool = ordered[: max(1, int(options.max_pool))]
        actual = "all_escalated"
        n_hit = count_geometry_hits(pool, pairs, rule=rule)
        logger.info(
            "thermo hit-count guard escalated top100 -> all_escalated "
            "(n_hit=%s < min_hit=%s, n_pool=%d)",
            n_hit,
            options.min_hit,
            len(pool),
        )
    return ThermoPool(
        requested=requested,
        actual=actual,
        candidates=tuple(pool),
        n_hit=n_hit,
        hit_rule_applied=applied,
    )


# ---------------------------------------------------------------------------
# Runner orchestration
# ---------------------------------------------------------------------------

HF3CRunner = Callable[[ThermoCandidate, Path], Mapping[str, Any]]
MrrhoRunner = Callable[[ThermoCandidate, Path], Mapping[str, Any]]


def _run_stage(
    pool: Sequence[ThermoCandidate],
    directory: Path,
    runner: Callable[[ThermoCandidate, Path], Mapping[str, Any]],
    *,
    workers: int,
    stage: str,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def _call(candidate: ThermoCandidate) -> dict[str, Any]:
        out_dir = Path(directory) / "thermo" / candidate.conf_id
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            payload = dict(runner(candidate, out_dir) or {})
        except Exception as exc:  # noqa: BLE001 - a failed conformer is data
            payload = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        payload.setdefault("status", "failed")
        payload["conf_id"] = candidate.conf_id
        return payload

    worker_count = max(1, int(workers))
    if worker_count == 1:
        results = [_call(candidate) for candidate in pool]
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            results = list(executor.map(_call, pool))
    logger.info(
        "thermo %s stage finished: requested=%d workers=%d ok=%d",
        stage,
        len(pool),
        worker_count,
        sum(1 for item in results if str(item.get("status")) == "ok"),
    )
    return results


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def run_thermo_ensemble(
    candidates: Sequence[ThermoCandidate],
    *,
    options: ThermoOptions,
    hf3c_runner: HF3CRunner,
    mrrho_runner: MrrhoRunner,
    directory: Path,
    reaction_pairs: Sequence[tuple[int, int]] = (),
    geometry_rule: Mapping[str, Any] | None = None,
) -> ThermoEnsemble:
    """Run HF-3c + xTB mRRHO for the selected pool and aggregate free energies."""

    pool = select_thermo_pool(
        candidates,
        options=options,
        reaction_pairs=reaction_pairs,
        geometry_rule=geometry_rule,
    )
    if not pool.candidates:
        return ThermoEnsemble(
            scope_requested=pool.requested,
            scope_actual=pool.actual,
            n_hit=pool.n_hit,
            status="failed",
            reason="empty_thermo_pool",
            temperature_k=options.temperature_k,
            electronic_method=options.electronic_method,
            thermo_method=options.thermo_method,
            hit_rule_applied=pool.hit_rule_applied,
        )

    hf3c_results = _run_stage(
        pool.candidates,
        Path(directory),
        hf3c_runner,
        workers=options.hf3c_parallel_jobs,
        stage="hf3c",
    )
    mrrho_results = _run_stage(
        pool.candidates,
        Path(directory),
        mrrho_runner,
        workers=options.mrrho_parallel_jobs,
        stage="mrrho",
    )
    hf3c_by_id = {str(item["conf_id"]): item for item in hf3c_results}
    mrrho_by_id = {str(item["conf_id"]): item for item in mrrho_results}

    records: list[ThermoRecord] = []
    for candidate in pool.candidates:
        hf3c = hf3c_by_id.get(candidate.conf_id, {})
        mrrho = mrrho_by_id.get(candidate.conf_id, {})
        record = ThermoRecord(
            conf_id=candidate.conf_id,
            symbols=tuple(candidate.symbols),
            coords=np.asarray(candidate.coords, dtype=float),
            gfn2_energy_hartree=float(candidate.gfn2_energy_hartree),
            hf3c_output=str(hf3c.get("output") or "") or None,
            mrrho_output=str(mrrho.get("output") or "") or None,
        )
        e_hf3c = _finite(hf3c.get("energy_hartree"))
        g_rrho = _finite(mrrho.get("g_rrho_hartree"))
        n_imag = mrrho.get("n_imag")
        try:
            n_imag_int = int(n_imag) if n_imag is not None else None
        except (TypeError, ValueError):
            n_imag_int = None
        record.e_hf3c_hartree = e_hf3c
        record.g_rrho_hartree = g_rrho
        record.n_imag = n_imag_int
        errors: list[str] = []
        if str(hf3c.get("status")) != "ok" or e_hf3c is None:
            errors.append(
                f"hf3c: {hf3c.get('error') or hf3c.get('status') or 'no energy'}"
            )
        if str(mrrho.get("status")) != "ok" or g_rrho is None:
            errors.append(
                f"mrrho: {mrrho.get('error') or mrrho.get('status') or 'no G_RRHO'}"
            )
        if n_imag_int is None:
            # ``xtb_enso.json`` always carries ``number of imags``; a missing
            # key means the frequency check did not happen, which cannot be
            # silently treated as a valid zero-imaginary frame.
            errors.append("missing_n_imag")
        elif n_imag_int > 0:
            errors.append(f"imaginary_frequencies:{n_imag_int}")
        if e_hf3c is not None and g_rrho is not None and not errors:
            record.g_total_hartree = e_hf3c + g_rrho
            record.status = "ok"
        elif n_imag_int is not None and n_imag_int > 0:
            record.status = "imaginary"
        else:
            record.status = "failed"
        if errors:
            record.error = "; ".join(errors)
        records.append(record)

    successful = [record for record in records if record.status == "ok"]
    n_hf3c_ok = sum(1 for record in records if _finite(record.e_hf3c_hartree) is not None)
    n_mrrho_ok = sum(1 for record in records if _finite(record.g_rrho_hartree) is not None)
    n_valid = len(successful)
    status = "complete" if n_valid == len(records) and n_valid > 0 else "incomplete"
    best_electronic_record = None
    electronic_candidates = [
        record for record in records if _finite(record.e_hf3c_hartree) is not None
    ]
    if electronic_candidates:
        best_electronic_record = min(
            electronic_candidates, key=lambda item: float(item.e_hf3c_hartree)
        )

    ensemble: dict[str, Any] = {}
    if successful:
        successful.sort(key=lambda item: (float(item.g_total_hartree), item.conf_id))
        minimum = float(successful[0].g_total_hartree)
        rt_kcal = R_KCAL_PER_MOL_K * float(options.temperature_k)
        relative = [
            (float(record.g_total_hartree) - minimum) * HARTREE_TO_KCAL
            for record in successful
        ]
        rt = max(rt_kcal, 1.0e-12)
        weights = [math.exp(-max(0.0, value) / rt) for value in relative]
        partition = float(sum(weights))
        if not math.isfinite(partition) or partition <= 0.0:
            partition = 0.0
            populations = [0.0] * len(successful)
        else:
            populations = [weight / partition for weight in weights]
        for record, rel, population in zip(successful, relative, populations):
            record.relative_g_kcal = float(rel)
            record.boltzmann_population = float(population)
        ensemble = {
            "z_rel": partition,
            "g_conf_kcal": (
                -rt * math.log(partition) if partition > 0.0 else None
            ),
            "population_sum": float(sum(populations)),
        }

    reason: str | None = None
    ok = True
    if not successful:
        ok = False
        reason = "thermo_no_valid_free_energy"
    elif options.failure_policy == "strict" and n_valid < len(records):
        ok = False
        reason = "thermo_failure_strict"
    elif n_valid < int(options.min_retained):
        ok = False
        reason = "thermo_insufficient"
    elif n_valid == 0:
        ok = False
        reason = "thermo_no_valid_free_energy"

    return ThermoEnsemble(
        records=tuple(records),
        frames=tuple(successful),
        scope_requested=pool.requested,
        scope_actual=pool.actual,
        n_hit=pool.n_hit,
        n_pool=len(records),
        n_hf3c_ok=n_hf3c_ok,
        n_mrrho_ok=n_mrrho_ok,
        n_valid=n_valid,
        n_rejected=len(records) - n_valid,
        status=status,
        temperature_k=float(options.temperature_k),
        electronic_method=options.electronic_method,
        thermo_method=options.thermo_method,
        best_thermo=successful[0].conf_id if successful else None,
        best_electronic=(
            best_electronic_record.conf_id if best_electronic_record is not None else None
        ),
        ensemble=ensemble,
        ok=ok,
        reason=reason,
        hit_rule_applied=pool.hit_rule_applied,
    )


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def write_thermo_artifacts(
    directory: Path,
    result: ThermoEnsemble,
    *,
    symbols: Sequence[str] | None = None,
) -> dict[str, str]:
    """Write ``thermo.json`` and the free-energy-only ensemble files."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    conformers_path = directory / "conformers.xyz"
    energies_path = directory / "conformers.energies"
    best_path = directory / "best_conformer.xyz"
    thermo_path = directory / "thermo.json"

    frames: list[XyzEnsembleFrame] = []
    comments: list[str] = []
    relative: list[float] = []
    for index, record in enumerate(result.frames):
        if record.g_total_hartree is None:
            continue
        frames.append(
            XyzEnsembleFrame(
                symbols=tuple(record.symbols) or tuple(symbols or ()),
                coords=np.asarray(record.coords, dtype=float),
                comment="",
            )
        )
        comments.append(
            f"{float(record.g_total_hartree):.8f}  "
            f"G(HF-3c+xTB mRRHO)  conf={record.conf_id}"
        )
        relative.append(float(record.relative_g_kcal or 0.0))
    write_ensemble_frames(conformers_path, frames, comments=comments)
    write_energy_table(energies_path, relative)

    if frames:
        best = frames[0]
        write_ensemble_frames(
            best_path,
            [best],
            comments=[comments[0]],
        )
    else:
        # A failed job must not leave a stale best geometry behind.
        for stale in (best_path,):
            if stale.exists():
                stale.unlink()

    payload = {
        "schema_version": _THERMO_SCHEMA,
        "thermo_scope_requested": result.scope_requested,
        "thermo_scope_actual": result.scope_actual,
        "n_hit": result.n_hit,
        "n_valid": result.n_valid,
        "temperature_k": result.temperature_k,
        "electronic_method": result.electronic_method,
        "thermo_method": result.thermo_method,
        "ranking_formula": "E_HF3c + G_RRHO",
        "n_pool": result.n_pool,
        "n_hf3c_ok": result.n_hf3c_ok,
        "n_mrrho_ok": result.n_mrrho_ok,
        "n_rejected": result.n_rejected,
        "status": result.status,
        "best_thermo": result.best_thermo,
        "best_electronic": result.best_electronic,
        "hit_rule_applied": result.hit_rule_applied,
        "conformers": [record.as_dict() for record in result.records],
        "ensemble": dict(result.ensemble),
    }
    atomic_write_json(thermo_path, payload, indent=2)
    return {
        "thermo_json": str(thermo_path),
        "conformers_xyz": str(conformers_path),
        "conformers_energies": str(energies_path),
        "best_conformer": str(best_path),
    }
