"""Unit tests for :mod:`avgconf.qc.orca` (HF-3c single point wrapper).

``subprocess.run`` is monkeypatched throughout, so the suite covers input
rendering, exact argv/env/cwd, energy/version parsing and every failure path
without an ORCA installation.  The real-binary smoke test at the bottom is
marked ``qc`` and skipped unless ``AVGCONF_RUN_QC=1``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from avgconf.qc.orca import single_point

ORCA_BINARY = Path("/opt/orca-6.1.1/orca")
ORCA_LD_LIBRARY_PATH = Path("/opt/orca-6.1.1")
QC_ENABLED = os.environ.get("AVGCONF_RUN_QC") == "1"

WATER_XYZ = """3
water
O 0.000000 0.000000 0.000000
H 0.757000 0.587000 0.000000
H -0.757000 0.587000 0.000000
"""

# Trimmed but representative real ORCA 6.1.1 output: banner version line,
# final energy and the normal-termination marker.
ORCA_OUTPUT = """                                 *****************
                                 * O   R   C   A *
                                 *****************

                         Program Version 6.1.1  -  RELEASE   -

FINAL SINGLE POINT ENERGY       -75.511744960561

                             ****ORCA TERMINATED NORMALLY****
TOTAL RUN TIME: 0 days 0 hours 0 minutes 0 seconds 626 msec
"""


def _write_water(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(WATER_XYZ, encoding="utf-8")
    return path


def _completed(argv, returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(argv, returncode, stdout, stderr)


def _fake_run(out_dir: Path, calls: list, output: str = ORCA_OUTPUT):
    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        cwd = Path(kwargs["cwd"])
        assert cwd == out_dir
        (cwd / "sp.out").write_text(output, encoding="utf-8")
        return _completed(cmd, 0, "", "")

    return fake_run


def test_single_point_exact_input_env_and_parse(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_run(out_dir, calls))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib")
    monkeypatch.setenv("AVGCONF_ORCA_INHERITED", "yes")

    result = single_point(
        input_xyz,
        out_dir,
        binary=ORCA_BINARY,
        charge=-1,
        multiplicity=2,
        nprocs=4,
        maxcore_mb=3200,
        extra_route="TightSCF",
        ld_library_path=ORCA_LD_LIBRARY_PATH,
        env={"AVGCONF_ORCA_UNIT": "1"},
    )

    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd == [str(ORCA_BINARY), "sp.inp"]
    assert kwargs["cwd"] == out_dir
    assert kwargs["timeout"] == 900.0
    assert kwargs["env"]["LD_LIBRARY_PATH"] == f"{ORCA_LD_LIBRARY_PATH}:/usr/lib"
    assert kwargs["env"]["AVGCONF_ORCA_INHERITED"] == "yes"
    assert kwargs["env"]["AVGCONF_ORCA_UNIT"] == "1"
    assert "PATH" in kwargs["env"]  # inherited environment is retained, not replaced

    expected_input = (
        "! HF-3c TightSCF\n"
        "%maxcore 3200\n"
        "%pal nprocs 4 end\n"
        "* xyz -1 2\n"
        "O 0.000000 0.000000 0.000000\n"
        "H 0.757000 0.587000 0.000000\n"
        "H -0.757000 0.587000 0.000000\n"
        "*\n"
    )
    assert (out_dir / "sp.inp").read_text(encoding="utf-8") == expected_input

    assert result.success is True
    assert result.energy_hartree == pytest.approx(-75.511744960561)
    assert result.version == "6.1.1"
    assert result.output_file == out_dir / "sp.out"
    assert result.returncode == 0
    assert result.timed_out is False
    assert result.error is None
    assert result.wall_s >= 0.0


def test_single_point_default_input_rendering(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_run(out_dir, calls))

    result = single_point(input_xyz, out_dir, binary=ORCA_BINARY)

    assert result.success is True
    expected_input = (
        "! HF-3c\n"
        "%pal nprocs 1 end\n"
        "* xyz 0 1\n"
        "O 0.000000 0.000000 0.000000\n"
        "H 0.757000 0.587000 0.000000\n"
        "H -0.757000 0.587000 0.000000\n"
        "*\n"
    )
    assert (out_dir / "sp.inp").read_text(encoding="utf-8") == expected_input


def test_single_point_parses_last_energy(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"
    calls: list = []
    output = (
        "Program Version 6.1.1  -  RELEASE   -\n"
        "FINAL SINGLE POINT ENERGY       -75.000000000000\n"
        "FINAL SINGLE POINT ENERGY       -75.511744960561\n"
        "****ORCA TERMINATED NORMALLY****\n"
    )
    monkeypatch.setattr(subprocess, "run", _fake_run(out_dir, calls, output=output))

    result = single_point(input_xyz, out_dir, binary=ORCA_BINARY)

    assert result.success is True
    assert result.energy_hartree == pytest.approx(-75.511744960561)


def test_single_point_stdout_fallback_writes_sp_out(tmp_path, monkeypatch):
    """ORCA 6 writes to stdout; the wrapper must still materialise sp.out."""

    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"

    def fake_run(cmd, **kwargs):
        return _completed(cmd, 0, stdout=ORCA_OUTPUT, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = single_point(input_xyz, out_dir, binary=ORCA_BINARY)

    assert result.success is True
    assert result.output_file == out_dir / "sp.out"
    assert "FINAL SINGLE POINT ENERGY" in (out_dir / "sp.out").read_text(encoding="utf-8")


def test_single_point_keeps_orca_written_sp_out(tmp_path, monkeypatch):
    """A version that writes sp.out itself must not be overwritten."""

    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_run(out_dir, calls))

    result = single_point(input_xyz, out_dir, binary=ORCA_BINARY)

    assert result.success is True
    assert result.output_file is not None
    assert result.output_file.stat().st_size == len(ORCA_OUTPUT.encode("utf-8"))


def test_single_point_does_not_parse_stale_sp_out(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"
    out_dir.mkdir()
    # A leftover result from an earlier attempt must not be reported as new.
    (out_dir / "sp.out").write_text(ORCA_OUTPUT, encoding="utf-8")

    def fake_run(cmd, **kwargs):
        return _completed(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = single_point(input_xyz, out_dir, binary=ORCA_BINARY)

    assert result.success is False
    assert "produced no output" in result.error
    assert result.output_file is None


def test_single_point_nonzero_returncode_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"

    def fake_run(cmd, **kwargs):
        (Path(kwargs["cwd"]) / "sp.out").write_text(ORCA_OUTPUT, encoding="utf-8")
        return _completed(cmd, 3, "", "MPI transport failed")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = single_point(input_xyz, out_dir, binary=ORCA_BINARY)

    assert result.success is False
    assert result.energy_hartree is None
    assert result.returncode == 3
    assert "return code 3" in result.error
    assert "MPI transport failed" in result.error
    assert result.output_file is not None
    assert result.version == "6.1.1"


def test_single_point_missing_normal_termination_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"
    calls: list = []
    output = "Program Version 6.1.1  -  RELEASE   -\nFINAL SINGLE POINT ENERGY -75.5\n"
    monkeypatch.setattr(subprocess, "run", _fake_run(out_dir, calls, output=output))

    result = single_point(input_xyz, out_dir, binary=ORCA_BINARY)

    assert result.success is False
    assert result.energy_hartree is None
    assert "did not terminate normally" in result.error
    assert result.output_file is not None


def test_single_point_missing_energy_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"
    calls: list = []
    output = "Program Version 6.1.1\n****ORCA TERMINATED NORMALLY****\n"
    monkeypatch.setattr(subprocess, "run", _fake_run(out_dir, calls, output=output))

    result = single_point(input_xyz, out_dir, binary=ORCA_BINARY)

    assert result.success is False
    assert "FINAL SINGLE POINT ENERGY" in result.error
    assert result.output_file is not None


def test_single_point_timeout_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=cmd,
            timeout=kwargs.get("timeout"),
            output=ORCA_OUTPUT,
            stderr="partial stderr",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = single_point(input_xyz, out_dir, binary=ORCA_BINARY, timeout=45.0)

    assert result.success is False
    assert result.timed_out is True
    assert result.returncode is None
    assert "timed out after 45.0s" in result.error
    assert result.output_file is not None
    assert "partial stderr" in result.output_file.read_text(encoding="utf-8")
    assert result.version == "6.1.1"


def test_single_point_missing_binary_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"

    def fake_run(cmd, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", cmd[0])

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = single_point(input_xyz, out_dir, binary=ORCA_BINARY)

    assert result.success is False
    assert result.timed_out is False
    assert result.returncode is None
    assert result.output_file is None
    assert "could not be started" in result.error


def test_single_point_missing_input_never_launches(tmp_path, monkeypatch):
    def fake_run(cmd, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("subprocess.run must not be called without an input")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = single_point(tmp_path / "absent.xyz", tmp_path / "sp", binary=ORCA_BINARY)

    assert result.success is False
    assert "not found" in result.error
    assert result.output_file is None
    assert result.wall_s >= 0.0


def test_single_point_malformed_xyz_never_launches(tmp_path, monkeypatch):
    bad_xyz = tmp_path / "bad.xyz"
    bad_xyz.write_text("3\nbroken\nO 0 0 0\n", encoding="utf-8")

    def fake_run(cmd, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("subprocess.run must not be called with a malformed XYZ")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = single_point(bad_xyz, tmp_path / "sp", binary=ORCA_BINARY)

    assert result.success is False
    assert "could not prepare ORCA single-point input" in result.error


def test_single_point_ld_library_path_none_keeps_inherited(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_run(out_dir, calls))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib")

    result = single_point(input_xyz, out_dir, binary=ORCA_BINARY, ld_library_path=None)

    assert result.success is True
    assert calls[0][1]["env"]["LD_LIBRARY_PATH"] == "/usr/lib"


def test_single_point_ld_library_path_without_inherited(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "sp"
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_run(out_dir, calls))
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)

    result = single_point(
        input_xyz,
        out_dir,
        binary=ORCA_BINARY,
        ld_library_path=ORCA_LD_LIBRARY_PATH,
    )

    assert result.success is True
    assert calls[0][1]["env"]["LD_LIBRARY_PATH"] == str(ORCA_LD_LIBRARY_PATH)


# ---------------------------------------------------------------------------
# Real-binary smoke test (opt-in via AVGCONF_RUN_QC=1)
# ---------------------------------------------------------------------------


@pytest.mark.qc
@pytest.mark.skipif(
    not (QC_ENABLED and ORCA_BINARY.is_file() and ORCA_LD_LIBRARY_PATH.is_dir()),
    reason="real ORCA smoke test disabled (set AVGCONF_RUN_QC=1)",
)
def test_real_orca_hf3c_single_point_water(tmp_path):
    input_xyz = _write_water(tmp_path / "water.xyz")
    result = single_point(
        input_xyz,
        tmp_path / "sp",
        binary=ORCA_BINARY,
        nprocs=1,
        timeout=600.0,
        ld_library_path=ORCA_LD_LIBRARY_PATH,
    )

    print(
        f"\n[real orca sp] success={result.success} energy={result.energy_hartree} Eh "
        f"version={result.version} wall={result.wall_s:.3f}s returncode={result.returncode}"
    )
    assert result.success is True, result.error
    assert result.energy_hartree is not None and result.energy_hartree < 0.0
    assert result.version is not None and result.version.startswith("6.")
    assert result.output_file is not None and result.output_file.is_file()
    assert "ORCA TERMINATED NORMALLY" in result.output_file.read_text(encoding="utf-8")
    assert result.returncode == 0
    assert result.timed_out is False
    assert result.wall_s > 0.0
