"""ORCA single-point subprocess wrapper (HF-3c electronic energies).

The wrapper renders a small ``sp.inp`` into the requested output directory,
runs ``<binary> sp.inp`` there with a caller-supplied ``LD_LIBRARY_PATH``, saves
the captured stdout/stderr as ``sp.out`` and accepts the job only when all
three conditions hold:

* the process exited with return code 0,
* the output contains ``ORCA TERMINATED NORMALLY``,
* a ``FINAL SINGLE POINT ENERGY <value>`` line can be parsed.

Anything else - a crash, a timeout, a missing binary, an SCF that never reaches
normal termination - is returned as ``success=False`` plus an ``error`` string;
it never raises.  The captured ``sp.out`` is kept for post-mortem diagnosis.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from avgconf.manifest import atomic_write_text

__all__ = ["OrcaResult", "single_point"]

# ORCA prints e.g. `` Program Version 6.1.1  -  RELEASE   -`` on its banner.
_ORCA_VERSION_RE = re.compile(r"Program\s+Version\s+(\S+)", re.IGNORECASE)
# The run is only complete after ORCA writes this marker.
_ORCA_TERMINATED_RE = re.compile(r"ORCA\s+TERMINATED\s+NORMALLY", re.IGNORECASE)
# Last match wins; ORCA can echo an earlier energy in some workflows.
_FINAL_ENERGY_RE = re.compile(
    r"FINAL\s+SINGLE\s+POINT\s+ENERGY\s+([-+]?\d+\.\d+(?:[Ee][-+]?\d+)?)",
    re.IGNORECASE,
)


@dataclass
class OrcaResult:
    """Outcome of one ORCA single-point calculation."""

    success: bool
    energy_hartree: float | None
    output_file: Path | None
    returncode: int | None
    timed_out: bool
    error: str | None
    version: str | None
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


def _read_xyz_atom_lines(path: Path) -> list[str]:
    """Return the stripped coordinate lines of a plain XYZ file."""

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
    parsed: list[str] = []
    for index, line in enumerate(atom_lines, start=1):
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"malformed atom line {index}: {line!r}")
        for value in parts[1:4]:
            try:
                float(value)
            except ValueError as exc:
                raise ValueError(f"malformed coordinates on atom line {index}: {line!r}") from exc
        parsed.append(" ".join(parts))
    return parsed


def _render_input(
    *,
    atom_lines: list[str],
    method: str,
    charge: int,
    multiplicity: int,
    nprocs: int,
    maxcore_mb: int | None,
    extra_route: str,
) -> str:
    """Render the ``sp.inp`` content frozen by docs/CONTRACTS.md section 5."""

    route = str(method).strip()
    extra = str(extra_route or "").strip()
    if not route:
        raise ValueError("method must not be empty")
    if extra:
        route = f"{route} {extra}"

    lines = [f"! {route}"]
    if maxcore_mb is not None:
        lines.append(f"%maxcore {int(maxcore_mb)}")
    lines.append(f"%pal nprocs {int(nprocs)} end")
    lines.append(f"* xyz {int(charge)} {int(multiplicity)}")
    lines.extend(atom_lines)
    lines.append("*")
    return "\n".join(lines) + "\n"


def _ensure_output_file(
    out_file: Path,
    stdout: str | bytes | None,
    stderr: str | bytes | None,
) -> Path | None:
    """Materialise ``sp.out`` from captured streams when ORCA wrote no file.

    ORCA 6 writes its run log to stdout (RPH redirects that stream into a
    ``.out`` file); some versions write the ``.out`` file themselves.  Keeping
    whichever output exists preserves failure diagnostics either way.
    """

    if out_file.is_file() and out_file.stat().st_size > 0:
        return out_file
    text = _stream_text(stdout)
    error_text = _stream_text(stderr)
    if error_text:
        text = f"{text}\n{error_text}" if text else error_text
    if not text:
        return None
    out_file.write_text(text, encoding="utf-8", errors="replace")
    return out_file


def _parse_version(text: str) -> str | None:
    match = _ORCA_VERSION_RE.search(text or "")
    return match.group(1).strip() if match else None


def single_point(
    input_xyz: Path,
    out_dir: Path,
    *,
    binary: Path,
    method: str = "HF-3c",
    charge: int = 0,
    multiplicity: int = 1,
    nprocs: int = 1,
    maxcore_mb: int | None = None,
    extra_route: str = "",
    timeout: float | None = 900.0,
    ld_library_path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> OrcaResult:
    """Run one ORCA single point and parse its final energy.

    The job is launched as ``<binary> sp.inp`` with ``cwd=<out_dir>``.  When
    ``ld_library_path`` is given it is *prepended* to any inherited
    ``LD_LIBRARY_PATH`` so ORCA finds its bundled MPI libraries without losing
    the caller's library search path.
    """

    started = time.perf_counter()
    input_xyz = Path(input_xyz)
    out_dir = Path(out_dir)
    out_file = out_dir / "sp.out"

    def _result(
        success: bool,
        *,
        energy: float | None = None,
        output_file: Path | None = None,
        returncode: int | None = None,
        timed_out: bool = False,
        error: str | None = None,
        version: str | None = None,
    ) -> OrcaResult:
        return OrcaResult(
            success=success,
            energy_hartree=energy,
            output_file=output_file,
            returncode=returncode,
            timed_out=timed_out,
            error=error,
            version=version,
            wall_s=time.perf_counter() - started,
        )

    if not input_xyz.is_file():
        return _result(False, error=f"ORCA input structure not found: {input_xyz}")

    try:
        atom_lines = _read_xyz_atom_lines(input_xyz)
        out_dir.mkdir(parents=True, exist_ok=True)
        inp_path = out_dir / "sp.inp"
        atomic_write_text(
            inp_path,
            _render_input(
                atom_lines=atom_lines,
                method=method,
                charge=charge,
                multiplicity=multiplicity,
                nprocs=nprocs,
                maxcore_mb=maxcore_mb,
                extra_route=extra_route,
            ),
        )
        # A reused directory must not surface a previous run's energy as this
        # run's result when the new ORCA process produces no output.
        out_file.unlink(missing_ok=True)
    except (OSError, ValueError) as exc:
        return _result(False, error=f"could not prepare ORCA single-point input: {exc}")

    run_env = _merged_env(env)
    if ld_library_path is not None:
        library_path = str(ld_library_path)
        inherited = run_env.get("LD_LIBRARY_PATH", "")
        run_env["LD_LIBRARY_PATH"] = f"{library_path}:{inherited}" if inherited else library_path

    cmd = [str(binary), "sp.inp"]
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
        output_file = _ensure_output_file(out_file, exc.stdout, exc.stderr)
        version = None
        if output_file is not None:
            try:
                version = _parse_version(output_file.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                version = None
        return _result(
            False,
            output_file=output_file,
            timed_out=True,
            error=f"ORCA single point timed out after {timeout}s",
            version=version,
        )
    except OSError as exc:
        return _result(
            False,
            error=f"ORCA binary could not be started ({binary}): {exc}",
        )

    output_file = _ensure_output_file(out_file, completed.stdout, completed.stderr)
    content = ""
    if output_file is not None:
        try:
            content = output_file.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return _result(
                False,
                output_file=output_file,
                returncode=completed.returncode,
                error=f"could not read ORCA output file {output_file}: {exc}",
            )
    version = _parse_version(content)

    if completed.returncode != 0:
        detail = _tail(completed.stderr) if _stream_text(completed.stderr).strip() else _tail(content)
        return _result(
            False,
            output_file=output_file,
            returncode=completed.returncode,
            error=f"ORCA single point failed with return code {completed.returncode}: {detail}",
            version=version,
        )

    if output_file is None:
        return _result(
            False,
            returncode=completed.returncode,
            error="ORCA single point produced no output (sp.out missing)",
        )

    if _ORCA_TERMINATED_RE.search(content) is None:
        return _result(
            False,
            output_file=output_file,
            returncode=completed.returncode,
            error="ORCA did not terminate normally (marker 'ORCA TERMINATED NORMALLY' missing)",
            version=version,
        )

    matches = _FINAL_ENERGY_RE.findall(content)
    if not matches:
        return _result(
            False,
            output_file=output_file,
            returncode=completed.returncode,
            error="could not find 'FINAL SINGLE POINT ENERGY' in ORCA output",
            version=version,
        )
    try:
        energy = float(matches[-1])
    except ValueError as exc:
        return _result(
            False,
            output_file=output_file,
            returncode=completed.returncode,
            error=f"invalid ORCA final single-point energy {matches[-1]!r}: {exc}",
            version=version,
        )

    return _result(
        True,
        energy=energy,
        output_file=output_file,
        returncode=completed.returncode,
        version=version,
    )
