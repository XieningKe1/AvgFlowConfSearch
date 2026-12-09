"""Environment checks (``avgconf doctor``).

The doctor never launches generation or refinement; it only verifies that the
configured paths exist and that each engine answers a cheap version probe.  A
check is ``required`` when the workflow cannot run without it: generation
requires the AvgFlow checkout/venv/checkpoint/config plus a CUDA backend;
refinement requires xTB; the free-energy layer additionally requires ORCA.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from avgconf.config import Config

__all__ = ["Check", "run_checks", "format_checks", "checks_as_dict"]


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str
    required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "required": bool(self.required),
        }


def _executable(path: Path | None) -> tuple[bool, str]:
    if path is None:
        return False, "not configured"
    path = Path(path)
    if not path.exists():
        return False, f"missing: {path}"
    if not os.access(path, os.X_OK):
        return False, f"not executable: {path}"
    return True, str(path)


def _probe(command: Sequence[str], *, timeout: float = 60.0, env: Mapping[str, str] | None = None) -> tuple[bool, str]:
    merged = os.environ.copy()
    merged.update({str(key): str(value) for key, value in (env or {}).items()})
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=merged,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    text = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return completed.returncode == 0, "\n".join(lines)[:2000]


def _configured(path: object) -> bool:
    return path is not None and str(path).strip() != ""


def _check_avgflow_assets(config: Config) -> list[Check]:
    avgflow = config.avgflow
    checks: list[Check] = []
    enabled = bool(avgflow.enabled)
    checks.append(
        Check(
            "avgflow.enabled",
            "ok" if enabled else "warn",
            "generation enabled" if enabled else "generation disabled in config",
            required=False,
        )
    )
    directory_ok = _configured(avgflow.repo) and Path(str(avgflow.repo)).is_dir()
    checks.append(
        Check(
            "avgflow.repo",
            "ok" if directory_ok else ("fail" if enabled else "warn"),
            str(avgflow.repo)
            if directory_ok
            else (
                f"not a directory: {avgflow.repo}"
                if _configured(avgflow.repo)
                else "not configured (set avgflow.repo)"
            ),
            required=enabled,
        )
    )
    ok, detail = _executable(avgflow.python)
    checks.append(
        Check("avgflow.python", "ok" if ok else ("fail" if enabled else "warn"), detail, required=enabled)
    )
    if not _configured(avgflow.checkpoint) or not Path(
        str(avgflow.checkpoint)
    ).is_file():
        checks.append(
            Check(
                "avgflow.checkpoint",
                "fail" if enabled else "warn",
                f"missing: {avgflow.checkpoint}"
                if _configured(avgflow.checkpoint)
                else "not configured (set avgflow.checkpoint)",
                required=enabled,
            )
        )
    else:
        size_gb = Path(avgflow.checkpoint).stat().st_size / (1024**3)
        checks.append(
            Check(
                "avgflow.checkpoint",
                "ok",
                f"{avgflow.checkpoint} ({size_gb:.2f} GiB)",
                required=enabled,
            )
        )
    if not _configured(avgflow.generation_config) or not Path(
        str(avgflow.generation_config)
    ).is_file():
        checks.append(
            Check(
                "avgflow.generation_config",
                "fail" if enabled else "warn",
                f"missing: {avgflow.generation_config}"
                if _configured(avgflow.generation_config)
                else "not configured (set avgflow.generation_config)",
                required=enabled,
            )
        )
    else:
        checks.append(
            Check(
                "avgflow.generation_config",
                "ok",
                str(avgflow.generation_config),
                required=enabled,
            )
        )
    return checks


def _check_gpu(*, required: bool = True) -> list[Check]:
    checks: list[Check] = []
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        checks.append(
            Check(
                "gpu.nvidia-smi",
                "fail" if required else "warn",
                "nvidia-smi not on PATH",
                required=required,
            )
        )
        return checks
    ok, detail = _probe(
        [
            nvidia_smi,
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        timeout=30.0,
    )
    lines = [line.strip() for line in detail.splitlines() if line.strip()]
    summary = "; ".join(lines[:4]) if lines else "no GPU reported"
    checks.append(
        Check(
            "gpu.nvidia-smi",
            "ok" if ok and lines else ("fail" if required else "warn"),
            summary,
            required=required,
        )
    )
    if not (ok and lines):
        return checks

    # The pinned AvgFlow stack is a CUDA-12 JAX build: driver >= 525 is the
    # documented floor (docs/GPU.md); memory is advisory because batch_size is
    # configurable and OOM falls back automatically.
    drivers: list[str] = []
    memories_mib: list[int] = []
    for line in lines[:8]:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            drivers.append(parts[1])
            match = re.search(r"(\d+)\s*MiB", parts[2])
            if match:
                memories_mib.append(int(match.group(1)))
    if drivers:
        majors = []
        for driver in drivers:
            try:
                majors.append(int(driver.split(".")[0]))
            except ValueError:
                continue
        modern = all(major >= 525 for major in majors) if majors else True
        checks.append(
            Check(
                "gpu.driver",
                "ok" if modern else ("fail" if required else "warn"),
                f"{', '.join(drivers)} (CUDA-12 JAX needs >= 525)",
                required=required,
            )
        )
    if memories_mib:
        smallest = min(memories_mib)
        checks.append(
            Check(
                "gpu.memory",
                "ok" if smallest >= 7000 else "warn",
                f"{smallest} MiB per GPU"
                + ("" if smallest >= 7000 else "; reduce avgflow.batch_size"),
                required=False,
            )
        )
    return checks


def _check_jax(config: Config, *, required: bool = True) -> list[Check]:
    python = config.avgflow.python
    if python is None or not Path(python).is_file():
        return [
            Check(
                "gpu.jax",
                "fail" if required else "warn",
                "avgflow.python is not available; cannot probe the JAX backend",
                required=required,
            )
        ]
    probe = (
        "import jax; print(jax.__version__); "
        "print('backend=' + jax.default_backend()); "
        "print('devices=' + ','.join(str(d) for d in jax.devices()))"
    )
    ok, detail = _probe([str(python), "-c", probe], timeout=300.0)
    compact = " ".join(detail.splitlines())
    gpu_ok = "backend=gpu" in compact
    status = "ok" if ok and gpu_ok else ("warn" if ok else "fail")
    return [
        Check(
            "gpu.jax",
            status,
            compact if ok else f"probe failed: {compact}",
            required=required,
        )
    ]


def _check_xtb(config: Config) -> list[Check]:
    ok, detail = _executable(config.xtb.binary)
    if not ok:
        return [Check("xtb", "fail", detail, required=True)]
    probe_ok, probe_detail = _probe([str(config.xtb.binary), "--version"], timeout=60.0)
    match = re.search(r"xTB\s+version\s+([0-9][0-9A-Za-z.\-]*)", probe_detail, re.I)
    if match:
        version_line = f"xTB {match.group(1)}"
    else:
        version_line = next(
            (
                line.strip()
                for line in probe_detail.splitlines()
                if re.search(r"\d+\.\d+\.\d+", line)
            ),
            probe_detail.splitlines()[-1] if probe_detail else "",
        )
    return [
        Check(
            "xtb",
            "ok" if probe_ok else "warn",
            version_line if probe_ok else f"{detail}; version probe failed: {probe_detail}",
            required=True,
        )
    ]


def _check_orca(config: Config) -> list[Check]:
    checks: list[Check] = []
    thermo = config.search.thermochemistry
    required = (
        config.search.retention_rule == "free_energy_only" and bool(thermo.enabled)
    )
    ok, detail = _executable(config.orca.binary)
    checks.append(
        Check(
            "orca",
            "ok" if ok else ("fail" if required else "warn"),
            detail
            if ok
            else (
                f"{detail} (required for retention_rule=free_energy_only)"
                if required
                else f"{detail} (optional for electronic_energy_only)"
            ),
            required=required,
        )
    )
    ld_path = config.orca.ld_library_path
    if ld_path is not None:
        exists = Path(ld_path).is_dir()
        checks.append(
            Check(
                "orca.ld_library_path",
                "ok" if exists else "warn",
                str(ld_path) if exists else f"missing: {ld_path}",
                required=False,
            )
        )
    return checks


def _check_launcher(*, required: bool = True) -> list[Check]:
    """The GPU launcher is executed from the checkout by the AvgFlow venv."""

    from avgconf.generate import LAUNCHER_PATH

    exists = Path(LAUNCHER_PATH).is_file()
    return [
        Check(
            "launcher",
            "ok" if exists else ("fail" if required else "warn"),
            str(LAUNCHER_PATH) if exists else f"missing: {LAUNCHER_PATH}",
            required=required,
        )
    ]


def _check_rdkit() -> list[Check]:
    try:
        import rdkit  # noqa: F401

        return [Check("rdkit", "ok", str(rdkit.__version__), required=True)]
    except Exception as exc:  # noqa: BLE001 - the probe reports any failure
        return [Check("rdkit", "fail", f"{type(exc).__name__}: {exc}", required=True)]


def run_checks(config: Config) -> list[Check]:
    """Run every environment check.  Never raises for a failed probe."""

    generation = bool(config.avgflow.enabled)
    checks: list[Check] = [Check("config", "ok", f"loaded ({config.project})")]
    checks.extend(_check_avgflow_assets(config))
    checks.extend(_check_launcher(required=generation))
    checks.extend(_check_gpu(required=generation))
    checks.extend(_check_jax(config, required=generation))
    checks.extend(_check_xtb(config))
    checks.extend(_check_orca(config))
    checks.extend(_check_rdkit())
    return checks


def format_checks(checks: Sequence[Check]) -> str:
    width = max((len(check.name) for check in checks), default=10)
    lines = []
    for check in checks:
        marker = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}[check.status]
        suffix = "" if check.required else "  (optional)"
        lines.append(f"[{marker}] {check.name:<{width}}  {check.detail}{suffix}")
    n_fail = sum(1 for check in checks if check.status == "fail" and check.required)
    lines.append("")
    lines.append(
        "all required checks passed"
        if n_fail == 0
        else f"{n_fail} required check(s) failed"
    )
    return "\n".join(lines)


def checks_as_dict(checks: Sequence[Check]) -> dict[str, Any]:
    return {
        "checks": [check.as_dict() for check in checks],
        "ok": all(not (check.required and check.status == "fail") for check in checks),
    }
