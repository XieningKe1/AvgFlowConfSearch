"""xTB subprocess wrappers: GFN2 geometry optimisation and SPH+mRRHO thermo.

Two entry points mirror the RPH conformer-search funnel:

``optimize``
    ``xtb in.xyz --opt [level] [--cycles N] -P nproc --chrg q [--uhf u]
    [--gfn 2 --alpb solvent]`` run in a per-conformer directory.  The optimized
    geometry (and the energy on its comment line) comes from ``xtbopt.xyz``.

``enso_thermo``
    ``xtb enso_input.coord --gfn 2 --bhess normal --enso --chrg q --uhf u
    --parallel n -I xcontrol [--alpb solvent] [--iterations N]``.  The XYZ input
    is converted to a Turbomole ``.coord`` file in Bohr and the thermochemical
    correction ``G(T)`` is read from ``xtb_enso.json``.  The JSON energy ledger
    ``free energy = energy + G(T)`` is verified before the result is accepted.

A failed, killed or timed-out calculation is *data*: it returns a result with
``success=False`` and a human-readable ``error``; it never raises.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from avgconf.manifest import atomic_write_text

__all__ = [
    "BOHR_TO_ANGSTROM",
    "XtbOptResult",
    "XtbThermoResult",
    "enso_thermo",
    "optimize",
]

# Footnote: Angstrom per Bohr; every Turbomole ``$coord`` value is in Bohr.
BOHR_TO_ANGSTROM = 0.529177210903

# The xTB geometry comment line looks like
#   `` energy: -5.070544378448 gnorm: 0.000143720931 xtb: 6.7.1 (edcfbbe)``
# The first float on that line is the optimized energy (RPH ``_parse_energy``).
_FIRST_FLOAT_RE = re.compile(r"[-+]?\d+\.\d+(?:[Ee][-+]?\d+)?")


@dataclass
class XtbOptResult:
    """Outcome of one xTB geometry optimisation."""

    success: bool
    energy_hartree: float | None
    coords: np.ndarray | None          # (natoms, 3) optimized coordinates, Angstrom
    symbols: tuple[str, ...]
    output_xyz: Path | None            # <out_dir>/xtbopt.xyz
    log_path: Path | None              # <out_dir>/xtb.out
    returncode: int | None
    error: str | None
    attempts: int
    wall_s: float


@dataclass
class XtbThermoResult:
    """Outcome of one xTB single-point-Hessian + mRRHO calculation.

    ``g_rrho_hartree`` is the ``G(T)`` thermostatistical correction from
    ``xtb_enso.json`` (an addition to the electronic energy), *not* the total
    free energy; ``total_free_energy_hartree`` is the JSON ``free energy``
    value and must satisfy ``free = energy + G(T)``.
    """

    success: bool
    g_rrho_hartree: float | None
    electronic_energy_hartree: float | None
    total_free_energy_hartree: float | None
    ledger_residual_hartree: float | None
    temperature_k: float
    n_imag: int | None
    zpve: float | None
    h_total: float | None
    enso_json: Path | None
    log_path: Path | None
    returncode: int | None
    error: str | None
    wall_s: float


def _merged_env(env: Mapping[str, str] | None) -> dict[str, str]:
    """Inherited environment with optional caller overrides on top."""

    merged = {str(key): str(value) for key, value in os.environ.items()}
    if env:
        merged.update({str(key): str(value) for key, value in env.items()})
    return merged


def _stream_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _tail(value: str | bytes | None, limit: int = 2000) -> str:
    text = _stream_text(value)[-limit:].strip()
    return text if text else "(empty)"


def _write_stream_log(path: Path, stdout: str | bytes | None, stderr: str | bytes | None) -> Path:
    """Write captured stdout/stderr to one diagnostic log file."""

    text = _stream_text(stdout)
    error_text = _stream_text(stderr)
    if error_text:
        text = f"{text}\n{error_text}" if text else error_text
    path.write_text(text, encoding="utf-8", errors="replace")
    return path


def _read_xyz(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    """Parse a plain XYZ file into ``(symbols, (natoms, 3) float array)``."""

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise ValueError("XYZ file is missing its atom-count/title lines")
    try:
        natoms = int(lines[0].strip())
    except ValueError as exc:
        raise ValueError(f"invalid XYZ atom count: {lines[0]!r}") from exc
    if natoms <= 0:
        raise ValueError(f"invalid XYZ atom count: {natoms}")
    atom_lines = lines[2 : 2 + natoms]
    if len(atom_lines) < natoms:
        raise ValueError(f"expected {natoms} atom lines, found {len(atom_lines)}")

    symbols: list[str] = []
    coordinates: list[list[float]] = []
    for index, line in enumerate(atom_lines, start=1):
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"malformed atom line {index}: {line!r}")
        try:
            xyz = [float(parts[1]), float(parts[2]), float(parts[3])]
        except ValueError as exc:
            raise ValueError(f"malformed coordinates on atom line {index}: {line!r}") from exc
        symbols.append(parts[0])
        coordinates.append(xyz)
    return tuple(symbols), np.asarray(coordinates, dtype=float).reshape(natoms, 3)


def _parse_xtbopt_energy(path: Path) -> float | None:
    """Return the first float on line 2 of ``xtbopt.xyz`` (RPH parity)."""

    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if len(lines) < 2:
        return None
    match = _FIRST_FLOAT_RE.search(lines[1])
    if match is None:
        return None
    try:
        return float(match.group())
    except ValueError:
        return None


def _write_coord(input_xyz: Path, coord_path: Path) -> None:
    """Write a Turbomole ``$coord`` file in Bohr with lowercase symbols."""

    symbols, coordinates = _read_xyz(input_xyz)
    lines = ["$coord"]
    for symbol, (x, y, z) in zip(symbols, coordinates):
        lines.append(
            f"{x / BOHR_TO_ANGSTROM:16.10f}  {y / BOHR_TO_ANGSTROM:16.10f}  "
            f"{z / BOHR_TO_ANGSTROM:16.10f}  {symbol.lower()}"
        )
    lines.append("$end")
    atomic_write_text(coord_path, "\n".join(lines) + "\n")


def _write_xcontrol(
    xcontrol_path: Path,
    temperature_k: float,
    sthr: float,
    imagthr: float,
) -> None:
    """Write the ``xcontrol`` thermo/symmetry block (RPH byte-for-byte)."""

    content = (
        "$thermo\n"
        f"    temp={temperature_k}\n"
        f"    sthr={sthr}\n"
        f"    imagthr={imagthr}\n"
        "$symmetry\n"
        "     maxat=1000\n"
        "$end\n"
    )
    atomic_write_text(xcontrol_path, content)


def optimize(
    input_xyz: Path,
    out_dir: Path,
    *,
    binary: Path,
    charge: int = 0,
    multiplicity: int = 1,
    opt_level: str = "normal",
    cycles: int | None = None,
    nproc: int = 1,
    gfn_level: int = 2,
    solvent: str | None = None,
    timeout: float | None = 600.0,
    env: Mapping[str, str] | None = None,
) -> XtbOptResult:
    """Run ``xtb --opt`` on one conformer in its own directory.

    The input is copied to ``<out_dir>/in.xyz`` and the command is launched with
    ``cwd=<out_dir>`` so xTB writes ``xtbopt.xyz`` next to it.  xTB is never
    asked to run with ``check=True``: a non-zero exit code, a missing
    ``xtbopt.xyz`` or a timeout is returned as ``success=False``.
    """

    started = time.perf_counter()
    input_xyz = Path(input_xyz)
    out_dir = Path(out_dir)
    log_path: Path | None = None

    def _result(
        success: bool,
        *,
        energy: float | None = None,
        coords: np.ndarray | None = None,
        symbols: tuple[str, ...] = (),
        output_xyz: Path | None = None,
        returncode: int | None = None,
        error: str | None = None,
        attempts: int = 0,
    ) -> XtbOptResult:
        return XtbOptResult(
            success=success,
            energy_hartree=energy,
            coords=coords,
            symbols=symbols,
            output_xyz=output_xyz,
            log_path=log_path,
            returncode=returncode,
            error=error,
            attempts=attempts,
            wall_s=time.perf_counter() - started,
        )

    if not input_xyz.is_file():
        return _result(False, error=f"xTB input structure not found: {input_xyz}")

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        local_xyz = out_dir / "in.xyz"
        if input_xyz.resolve() != local_xyz.resolve():
            shutil.copyfile(input_xyz, local_xyz)
        # A reused conformer directory must not surface a previous attempt's
        # xtbopt.xyz as if this run had produced it.
        (out_dir / "xtbopt.xyz").unlink(missing_ok=True)
    except OSError as exc:
        return _result(False, error=f"could not prepare xTB work directory {out_dir}: {exc}")

    cmd: list[str] = [str(binary), "in.xyz", "--opt"]
    level = str(opt_level or "").strip().lower()
    if level and level != "normal":
        cmd.append(level)
    if cycles is not None:
        cmd.extend(["--cycles", str(max(1, int(cycles)))])
    cmd.extend(["-P", str(int(nproc))])
    cmd.extend(["--chrg", str(int(charge))])
    uhf = int(multiplicity) - 1
    if uhf > 0:
        cmd.extend(["--uhf", str(uhf)])
    if solvent:
        cmd.extend(["--gfn", str(int(gfn_level)), "--alpb", str(solvent)])

    output_xyz = out_dir / "xtbopt.xyz"
    run_timeout = float(timeout) if timeout is not None else None
    try:
        completed = subprocess.run(
            cmd,
            cwd=out_dir,
            capture_output=True,
            text=True,
            timeout=run_timeout,
            env=_merged_env(env),
        )
    except subprocess.TimeoutExpired as exc:
        log_path = _write_stream_log(out_dir / "xtb.out", exc.stdout, exc.stderr)
        return _result(
            False,
            error=f"xTB optimization timed out after {timeout}s",
            attempts=1,
        )
    except OSError as exc:
        return _result(
            False,
            error=f"xTB optimization failed to start ({binary}): {exc}",
            attempts=1,
        )

    log_path = _write_stream_log(out_dir / "xtb.out", completed.stdout, completed.stderr)

    if completed.returncode != 0:
        detail = _tail(completed.stderr) if _stream_text(completed.stderr).strip() else _tail(completed.stdout)
        return _result(
            False,
            output_xyz=output_xyz if output_xyz.exists() else None,
            returncode=completed.returncode,
            error=f"xTB optimization failed with return code {completed.returncode}: {detail}",
            attempts=1,
        )

    if not output_xyz.is_file():
        return _result(
            False,
            returncode=completed.returncode,
            error="xTB optimization completed but xtbopt.xyz not found",
            attempts=1,
        )
    if output_xyz.stat().st_size == 0:
        return _result(
            False,
            output_xyz=output_xyz,
            returncode=completed.returncode,
            error="xTB optimization produced an empty xtbopt.xyz",
            attempts=1,
        )

    try:
        symbols, coords = _read_xyz(output_xyz)
    except (OSError, ValueError) as exc:
        return _result(
            False,
            output_xyz=output_xyz,
            returncode=completed.returncode,
            error=f"could not parse optimized geometry from xtbopt.xyz: {exc}",
            attempts=1,
        )

    energy = _parse_xtbopt_energy(output_xyz)
    if energy is None:
        return _result(
            False,
            coords=coords,
            symbols=symbols,
            output_xyz=output_xyz,
            returncode=completed.returncode,
            error="could not parse energy from the xtbopt.xyz comment line",
            attempts=1,
        )

    return _result(
        True,
        energy=energy,
        coords=coords,
        symbols=symbols,
        output_xyz=output_xyz,
        returncode=completed.returncode,
        attempts=1,
    )


def _optional_float(payload: Mapping[str, object], key: str) -> float | None:
    if key not in payload:
        return None
    try:
        return float(payload[key])  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _optional_int(payload: Mapping[str, object], key: str) -> int | None:
    if key not in payload or payload[key] is None:
        return None
    try:
        return int(float(payload[key]))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def enso_thermo(
    input_xyz: Path,
    out_dir: Path,
    *,
    binary: Path,
    charge: int = 0,
    multiplicity: int = 1,
    temperature_k: float = 298.15,
    sthr: float = 50.0,
    imagthr: float = -100.0,
    nproc: int = 1,
    gfn_level: int = 2,
    bhess_level: str = "normal",
    solvent: str | None = None,
    max_scc_iterations: int | None = None,
    timeout: float | None = 900.0,
    omp_stacksize: str | None = None,
    omp_max_active_levels: int | None = 1,
    ledger_tolerance_hartree: float = 1.0e-7,
    env: Mapping[str, str] | None = None,
) -> XtbThermoResult:
    """Run ``xtb --bhess --enso`` and verify its thermochemical energy ledger.

    Thread environment variables are always pinned to ``nproc`` and an
    inherited ``OMP_STACKSIZE`` is removed unless the caller explicitly asks for
    one (an oversized inherited stack is multiplied by every thread).  A
    ``$thermo``/``$symmetry`` ``xcontrol`` file and a Bohr ``.coord`` geometry
    are written into ``out_dir`` before xTB is launched there.
    """

    started = time.perf_counter()
    input_xyz = Path(input_xyz)
    out_dir = Path(out_dir)
    log_path: Path | None = None
    enso_json: Path | None = None
    temperature = float(temperature_k)

    def _result(
        success: bool,
        *,
        g_rrho: float | None = None,
        electronic: float | None = None,
        total: float | None = None,
        residual: float | None = None,
        temperature_value: float | None = None,
        n_imag: int | None = None,
        zpve: float | None = None,
        h_total: float | None = None,
        returncode: int | None = None,
        error: str | None = None,
    ) -> XtbThermoResult:
        return XtbThermoResult(
            success=success,
            g_rrho_hartree=g_rrho,
            electronic_energy_hartree=electronic,
            total_free_energy_hartree=total,
            ledger_residual_hartree=residual,
            temperature_k=float(temperature_value) if temperature_value is not None else temperature,
            n_imag=n_imag,
            zpve=zpve,
            h_total=h_total,
            enso_json=enso_json,
            log_path=log_path,
            returncode=returncode,
            error=error,
            wall_s=time.perf_counter() - started,
        )

    tolerance = float(ledger_tolerance_hartree)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        return _result(
            False,
            error="ledger_tolerance_hartree must be finite and greater than zero",
        )

    if not input_xyz.is_file():
        return _result(False, error=f"xTB input structure not found: {input_xyz}")

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Never let an earlier attempt's ledger masquerade as this run's result.
        (out_dir / "xtb_enso.json").unlink(missing_ok=True)
        _write_coord(input_xyz, out_dir / "enso_input.coord")
        _write_xcontrol(out_dir / "xcontrol", temperature_k, sthr, imagthr)
    except (OSError, ValueError) as exc:
        return _result(False, error=f"could not prepare xTB thermochemistry input: {exc}")

    cmd: list[str] = [
        str(binary),
        "enso_input.coord",
        "--gfn",
        str(int(gfn_level)),
        "--bhess",
    ]
    if bhess_level:
        cmd.append(str(bhess_level))
    cmd.extend(
        [
            "--enso",
            "--chrg",
            str(int(charge)),
            "--uhf",
            str(int(multiplicity) - 1),
            "--parallel",
            str(int(nproc)),
            "-I",
            "xcontrol",
        ]
    )
    if solvent:
        cmd.extend(["--alpb", str(solvent)])
    if max_scc_iterations is not None:
        cmd.extend(["--iterations", str(int(max_scc_iterations))])

    run_env = _merged_env(env)
    run_env["OMP_NUM_THREADS"] = str(int(nproc))
    run_env["MKL_NUM_THREADS"] = str(int(nproc))
    run_env["OPENBLAS_NUM_THREADS"] = str(int(nproc))
    if omp_stacksize:
        run_env["OMP_STACKSIZE"] = str(omp_stacksize)
    else:
        run_env.pop("OMP_STACKSIZE", None)
    if omp_max_active_levels is not None:
        run_env["OMP_MAX_ACTIVE_LEVELS"] = str(omp_max_active_levels)

    run_timeout = float(timeout) if timeout is not None else None
    try:
        completed = subprocess.run(
            cmd,
            cwd=out_dir,
            capture_output=True,
            text=True,
            timeout=run_timeout,
            env=run_env,
        )
    except subprocess.TimeoutExpired as exc:
        log_path = _write_stream_log(out_dir / "xtb_enso.log", exc.stdout, exc.stderr)
        json_candidate = out_dir / "xtb_enso.json"
        enso_json = json_candidate if json_candidate.is_file() else None
        return _result(
            False,
            error=f"xTB SPH+mRRHO timed out after {timeout}s",
        )
    except OSError as exc:
        return _result(
            False,
            error=f"xTB SPH+mRRHO failed to start ({binary}): {exc}",
        )

    log_path = _write_stream_log(out_dir / "xtb_enso.log", completed.stdout, completed.stderr)

    if completed.returncode != 0:
        detail = (
            _tail(completed.stderr)
            if _stream_text(completed.stderr).strip()
            else _tail(completed.stdout)
        )
        json_candidate = out_dir / "xtb_enso.json"
        enso_json = json_candidate if json_candidate.is_file() else None
        return _result(
            False,
            returncode=completed.returncode,
            error=f"xTB SPH+mRRHO failed (return code {completed.returncode}): {detail}",
        )

    json_path = out_dir / "xtb_enso.json"
    if not json_path.is_file():
        return _result(
            False,
            returncode=completed.returncode,
            error=f"xTB SPH+mRRHO completed but xtb_enso.json not found in {out_dir}",
        )
    enso_json = json_path

    try:
        payload = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError) as exc:
        return _result(
            False,
            returncode=completed.returncode,
            error=f"failed to parse xtb_enso.json: {exc}",
        )
    if not isinstance(payload, Mapping):
        return _result(
            False,
            returncode=completed.returncode,
            error="xtb_enso.json is not a JSON object",
        )

    try:
        g_rrho = float(payload["G(T)"])
        electronic = float(payload["energy"])
        total = float(payload["free energy"])
    except (KeyError, TypeError, ValueError) as exc:
        return _result(
            False,
            returncode=completed.returncode,
            error=f"incomplete or invalid xTB energy ledger in xtb_enso.json: {exc}",
        )

    residual = total - electronic - g_rrho
    if not all(math.isfinite(value) for value in (g_rrho, electronic, total, residual)):
        return _result(
            False,
            electronic=electronic,
            total=total,
            residual=residual,
            returncode=completed.returncode,
            error="non-finite value in the xTB energy ledger",
        )
    if abs(residual) > tolerance:
        return _result(
            False,
            electronic=electronic,
            total=total,
            residual=residual,
            returncode=completed.returncode,
            error=(
                "inconsistent xTB energy ledger: free energy - energy - G(T) = "
                f"{residual:.12g} Eh exceeds {tolerance:.3g} Eh"
            ),
        )

    parsed_temperature = temperature
    if "temperature" in payload:
        try:
            parsed_temperature = float(payload["temperature"])  # type: ignore[arg-type]
        except (TypeError, ValueError):
            parsed_temperature = temperature

    return _result(
        True,
        g_rrho=g_rrho,
        electronic=electronic,
        total=total,
        residual=residual,
        temperature_value=parsed_temperature,
        n_imag=_optional_int(payload, "number of imags"),
        zpve=_optional_float(payload, "ZPVE"),
        h_total=_optional_float(payload, "H(T)"),
        returncode=completed.returncode,
    )
