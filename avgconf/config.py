"""Typed configuration for the standalone conformer-search workflow.

Every method, path, resource and numeric knob lives in ``configs/default.yaml``
(or a user config merged over it); stage modules never hardcode them.  The
loader deep-merges the user file over the defaults, expands ``~`` and
environment variables in paths, and validates the physics-level invariants
(for example: ``free_energy_only`` requires the thermochemistry layer).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

__all__ = [
    "Config",
    "ConfigError",
    "load_config",
    "load_configs",
    "DEFAULT_CONFIG_PATH",
]

RETENTION_RULES = ("free_energy_only", "electronic_energy_only")
THERMO_SCOPES = ("top100", "all")

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


class ConfigError(ValueError):
    """The configuration is missing, malformed or internally inconsistent."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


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


def _bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _expand_path(value: Any) -> Path | None:
    text = str(value or "").strip()
    if not text:
        return None
    return Path(os.path.expandvars(os.path.expanduser(text)))


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(_mapping(merged[key]), value)
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AvgFlowConfig:
    enabled: bool = False
    repo: Path | None = None
    python: Path | None = None
    checkpoint: Path | None = None
    generation_config: Path | None = None
    device: str = "gpu"
    batch_size: int = 64
    batch_fallbacks: tuple[int, ...] = (32, 16)
    n_steps: int = 100
    solver: str = "euler"
    t_schedule: str = "uniform"
    max_atoms_exclusive: int = 100
    timeout_seconds: int = 10800
    gpu_lock: bool = True


@dataclass(frozen=True)
class XtbConfig:
    binary: Path | None = None
    #: Extra environment variables for every xTB subprocess.
    env: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class OrcaConfig:
    binary: Path | None = None
    ld_library_path: Path | None = None
    env: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ResourcesConfig:
    total_cores: int = 1
    mem_gb: float = 60.0
    max_workers: int = 1
    orca_maxcore_safety: float = 0.65


@dataclass(frozen=True)
class StereoConfig:
    require_explicit: bool = True
    rescue_global_mirror: bool = True
    exclude_nitrogen_centres: bool = True
    post_opt_check: bool = True
    min_accepted: int = 256
    low_yield_ceiling: int = 512


@dataclass(frozen=True)
class RelaxationConfig:
    opt_level: str = "normal"
    retry_cycles: int = 500
    per_conformer_timeout_seconds: float = 600.0
    max_failure_fraction: float = 0.05
    #: Parallel GFN2 optimizations; ``None`` falls back to ``resources.total_cores``.
    workers: int | None = None


@dataclass(frozen=True)
class RetentionConfig:
    energy_window_kcal: float = 6.0
    rmsd_threshold_A: float = 0.5
    max_retained: int = 1000
    min_retained: int = 20


@dataclass(frozen=True)
class ElectronicConfig:
    method: str = "HF-3c"
    parallel_jobs: int = 20
    cores_per_job: int = 1
    maxcore_mb: int | None = None
    timeout_seconds: int = 900
    extra_route: str = ""


@dataclass(frozen=True)
class MrrhoConfig:
    gfn_level: int = 2
    bhess_level: str = "normal"
    sthr: float = 50.0
    imagthr: float = -100.0
    parallel_jobs: int = 20
    cores_per_job: int = 1
    failure_policy: str = "defer"
    timeout_seconds: int = 900
    max_scc_iterations: int | None = None
    omp_max_active_levels: int | None = 1
    omp_stacksize: str | None = None
    ledger_tolerance_hartree: float = 1.0e-7


@dataclass(frozen=True)
class ThermoConfig:
    enabled: bool = True
    scope: str = "top100"
    max_pool: int = 1000
    hit_guard_enabled: bool = True
    min_hit: int = 5
    escalate_to: str = "all"
    temperature_k: float = 298.15
    electronic: ElectronicConfig = field(default_factory=ElectronicConfig)
    mrrho: MrrhoConfig = field(default_factory=MrrhoConfig)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "ThermoConfig":
        data = _mapping(raw)
        guard = _mapping(data.get("hit_count_guard"))
        electronic = _mapping(data.get("electronic"))
        mrrho = _mapping(data.get("mrrho"))
        maxcore = electronic.get("maxcore_mb")
        return cls(
            enabled=_bool(data.get("enabled"), True),
            scope=str(data.get("scope") or "top100").strip().lower(),
            max_pool=_int(data.get("max_pool"), 1000),
            hit_guard_enabled=_bool(guard.get("enabled"), True),
            min_hit=_int(guard.get("min_hit"), 5),
            escalate_to=str(guard.get("escalate_to") or "all").strip().lower(),
            temperature_k=_float(data.get("temperature_k"), 298.15),
            electronic=ElectronicConfig(
                method=str(electronic.get("method") or "HF-3c"),
                parallel_jobs=_int(electronic.get("parallel_jobs"), 20),
                cores_per_job=_int(electronic.get("cores_per_job"), 1),
                maxcore_mb=_int(maxcore, 0) or None,
                timeout_seconds=_int(electronic.get("timeout_seconds"), 900),
                extra_route=str(electronic.get("extra_route") or ""),
            ),
            mrrho=MrrhoConfig(
                gfn_level=_int(mrrho.get("gfn_level"), 2),
                bhess_level=str(mrrho.get("bhess_level") or "normal"),
                sthr=_float(mrrho.get("sthr"), 50.0),
                imagthr=_float(mrrho.get("imagthr"), -100.0),
                parallel_jobs=_int(mrrho.get("parallel_jobs"), 20),
                cores_per_job=_int(mrrho.get("cores_per_job"), 1),
                failure_policy=str(mrrho.get("failure_policy") or "defer").strip().lower(),
                timeout_seconds=_int(mrrho.get("timeout_seconds"), 900),
                max_scc_iterations=(
                    _int(mrrho.get("max_scc_iterations"), 0) or None
                ),
                omp_max_active_levels=(
                    _int(mrrho.get("omp_max_active_levels"), 1)
                    if mrrho.get("omp_max_active_levels") is not None
                    else None
                ),
                omp_stacksize=(
                    str(mrrho.get("omp_stacksize"))
                    if mrrho.get("omp_stacksize")
                    else None
                ),
                ledger_tolerance_hartree=_float(
                    mrrho.get("ledger_tolerance_hartree"), 1.0e-7
                ),
            ),
        )


@dataclass(frozen=True)
class GenerationParams:
    target_accepted: int = 256
    max_raw_conformers: int = 16384
    round_raw_size: int = 2048
    stereo: StereoConfig = field(default_factory=StereoConfig)


@dataclass(frozen=True)
class SearchParams:
    retention_rule: str = "free_energy_only"
    energy_window_kcal: float = 6.0
    deduplicate: bool = True
    solvent: str = ""
    stereo: StereoConfig = field(default_factory=StereoConfig)
    relaxation: RelaxationConfig = field(default_factory=RelaxationConfig)
    retention: RetentionConfig = field(default_factory=RetentionConfig)
    thermochemistry: ThermoConfig = field(default_factory=ThermoConfig)


@dataclass(frozen=True)
class Config:
    """Fully resolved configuration."""

    project: str
    avgflow: AvgFlowConfig
    xtb: XtbConfig
    orca: OrcaConfig
    resources: ResourcesConfig
    generation: GenerationParams
    search: SearchParams
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.raw)


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------


def _build_avgflow(raw: Mapping[str, Any]) -> AvgFlowConfig:
    data = _mapping(raw)
    fallbacks = tuple(_int(item, 0) for item in data.get("batch_fallbacks") or (32, 16))
    return AvgFlowConfig(
        enabled=_bool(data.get("enabled"), False),
        repo=_expand_path(data.get("repo")),
        python=_expand_path(data.get("python")),
        checkpoint=_expand_path(data.get("checkpoint")),
        generation_config=_expand_path(data.get("generation_config")),
        device=str(data.get("device") or "gpu"),
        batch_size=_int(data.get("batch_size"), 64),
        batch_fallbacks=tuple(item for item in fallbacks if item > 0) or (32, 16),
        n_steps=_int(data.get("n_steps"), 100),
        solver=str(data.get("solver") or "euler"),
        t_schedule=str(data.get("t_schedule") or "uniform"),
        max_atoms_exclusive=_int(data.get("max_atoms_exclusive"), 100),
        timeout_seconds=_int(data.get("timeout_seconds"), 10800),
        gpu_lock=_bool(data.get("gpu_lock"), True),
    )


def _build_xtb(raw: Mapping[str, Any]) -> XtbConfig:
    data = _mapping(raw)
    env = {
        str(key): str(value)
        for key, value in _mapping(data.get("env")).items()
        if value is not None
    }
    return XtbConfig(binary=_expand_path(data.get("binary")), env=env)


def _build_orca(raw: Mapping[str, Any]) -> OrcaConfig:
    data = _mapping(raw)
    env = {
        str(key): str(value)
        for key, value in _mapping(data.get("env")).items()
        if value is not None
    }
    return OrcaConfig(
        binary=_expand_path(data.get("binary")),
        ld_library_path=_expand_path(data.get("ld_library_path")),
        env=env,
    )


def _build_resources(raw: Mapping[str, Any]) -> ResourcesConfig:
    data = _mapping(raw)
    return ResourcesConfig(
        total_cores=max(1, _int(data.get("total_cores"), 1)),
        mem_gb=max(1.0, _float(data.get("mem_gb", data.get("mem_gb_total")), 60.0)),
        max_workers=max(1, _int(data.get("max_workers"), 1)),
        orca_maxcore_safety=min(
            1.0, max(0.1, _float(data.get("orca_maxcore_safety"), 0.65))
        ),
    )


def _build_stereo(raw: Mapping[str, Any], *, default_min_accepted: int) -> StereoConfig:
    data = _mapping(raw)
    return StereoConfig(
        require_explicit=_bool(data.get("require_explicit"), True),
        rescue_global_mirror=_bool(data.get("rescue_global_mirror"), True),
        exclude_nitrogen_centres=_bool(data.get("exclude_nitrogen_centres"), True),
        post_opt_check=_bool(data.get("post_opt_check"), True),
        min_accepted=_int(data.get("min_accepted"), default_min_accepted),
        low_yield_ceiling=_int(data.get("low_yield_ceiling"), 512),
    )


def _build_generation(raw: Mapping[str, Any]) -> GenerationParams:
    data = _mapping(raw)
    return GenerationParams(
        target_accepted=_int(data.get("target_accepted"), 256),
        max_raw_conformers=_int(data.get("max_raw_conformers"), 16384),
        round_raw_size=_int(data.get("round_raw_size"), 2048),
        stereo=_build_stereo(data.get("stereo"), default_min_accepted=256),
    )


def _build_search(raw: Mapping[str, Any]) -> SearchParams:
    data = _mapping(raw)
    relaxation = _mapping(data.get("relaxation"))
    retention = _mapping(data.get("retention"))
    configured_workers = relaxation.get("workers")
    workers = _int(configured_workers, 0) if configured_workers is not None else None
    workers = workers if workers and workers > 0 else None
    return SearchParams(
        retention_rule=str(data.get("retention_rule") or "free_energy_only")
        .strip()
        .lower(),
        energy_window_kcal=_float(data.get("energy_window_kcal"), 6.0),
        deduplicate=_bool(data.get("deduplicate"), True),
        solvent=str(data.get("solvent") or ""),
        stereo=_build_stereo(data.get("stereo"), default_min_accepted=256),
        relaxation=RelaxationConfig(
            opt_level=str(relaxation.get("opt_level") or "normal"),
            retry_cycles=_int(relaxation.get("retry_cycles"), 500),
            per_conformer_timeout_seconds=_float(
                relaxation.get("per_conformer_timeout_seconds"), 600.0
            ),
            max_failure_fraction=_float(
                relaxation.get("max_failure_fraction"), 0.05
            ),
            workers=workers,
        ),
        retention=RetentionConfig(
            energy_window_kcal=_float(retention.get("energy_window_kcal"), 6.0),
            rmsd_threshold_A=_float(retention.get("rmsd_threshold_A"), 0.5),
            max_retained=_int(retention.get("max_retained"), 1000),
            min_retained=_int(retention.get("min_retained"), 20),
        ),
        thermochemistry=ThermoConfig.from_mapping(data.get("thermochemistry")),
    )


def _validate(config: Config) -> None:
    generation = config.generation
    search = config.search
    if generation.target_accepted > generation.max_raw_conformers:
        raise ConfigError(
            "generation.target_accepted "
            f"({generation.target_accepted}) exceeds max_raw_conformers "
            f"({generation.max_raw_conformers})"
        )
    if search.stereo.low_yield_ceiling < search.stereo.min_accepted:
        raise ConfigError(
            "search.stereo.low_yield_ceiling must be >= search.stereo.min_accepted"
        )
    if search.retention_rule not in RETENTION_RULES:
        raise ConfigError(
            f"search.retention_rule must be one of {RETENTION_RULES}, "
            f"got {search.retention_rule!r}"
        )
    thermo = search.thermochemistry
    if search.retention_rule == "free_energy_only" and not thermo.enabled:
        raise ConfigError(
            "retention_rule=free_energy_only requires search.thermochemistry.enabled"
        )
    if thermo.scope not in THERMO_SCOPES:
        raise ConfigError(
            f"search.thermochemistry.scope must be one of {THERMO_SCOPES}, "
            f"got {thermo.scope!r}"
        )
    if thermo.mrrho.failure_policy not in {"defer", "strict"}:
        raise ConfigError(
            "search.thermochemistry.mrrho.failure_policy must be 'defer' or 'strict'"
        )
    if search.retention.energy_window_kcal <= 0:
        raise ConfigError("search.retention.energy_window_kcal must be > 0")
    if search.retention.rmsd_threshold_A <= 0:
        raise ConfigError("search.retention.rmsd_threshold_A must be > 0")
    if search.retention.min_retained < 1:
        raise ConfigError("search.retention.min_retained must be >= 1")
    if search.relaxation.max_failure_fraction < 0:
        raise ConfigError("search.relaxation.max_failure_fraction must be >= 0")
    if generation.round_raw_size < 1:
        raise ConfigError("generation.round_raw_size must be >= 1")
    if config.avgflow.max_atoms_exclusive < 2:
        raise ConfigError("avgflow.max_atoms_exclusive must be >= 2")


def _read_mapping(path: Path) -> dict[str, Any]:
    path = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot parse {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ConfigError(f"{path} must contain a mapping")
    return dict(payload)


def load_configs(paths: Sequence[Path | str] | None = None) -> Config:
    """Load ``configs/default.yaml`` and deep-merge user files left to right.

    Later files win on scalar keys; mappings merge recursively.  This is what
    makes ``--config configs/local.yaml --config configs/smoke.yaml`` express
    "my machine's paths, then the smoke-test overrides" without duplicating
    either file.
    """

    defaults_path = DEFAULT_CONFIG_PATH
    if not defaults_path.is_file():
        raise ConfigError(f"default config not found: {defaults_path}")
    merged: dict[str, Any] = _read_mapping(defaults_path)
    for path in paths or ():
        if path is None or str(path).strip() == "":
            continue
        merged = _deep_merge(merged, _read_mapping(Path(str(path))))

    config = Config(
        project=str(merged.get("project") or "avgflow-conformer-search"),
        avgflow=_build_avgflow(merged.get("avgflow")),
        xtb=_build_xtb(merged.get("xtb")),
        orca=_build_orca(merged.get("orca")),
        resources=_build_resources(merged.get("resources")),
        generation=_build_generation(merged.get("generation")),
        search=_build_search(merged.get("search")),
        raw=merged,
    )
    _validate(config)
    return config


def load_config(path: Path | str | None = None) -> Config:
    """Load defaults and one optional user config (thin wrapper)."""

    return load_configs([path] if path is not None else [])
