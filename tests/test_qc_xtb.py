"""Unit tests for :mod:`avgconf.qc.xtb` (xTB opt / enso wrappers).

Everything here runs offline: ``subprocess.run`` is monkeypatched, so command
construction, environment pinning, output parsing and the failure/timeout data
paths are all checked without an xTB installation.  The real-binary smoke tests
at the bottom are marked ``qc`` and skipped unless ``AVGCONF_RUN_QC=1``.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from avgconf.qc.xtb import BOHR_TO_ANGSTROM, enso_thermo, optimize

XTB_BINARY = Path("/opt/xtb-6.7.1/bin/xtb")
QC_ENABLED = os.environ.get("AVGCONF_RUN_QC") == "1"

WATER_XYZ = """3
water
O 0.000000 0.000000 0.000000
H 0.757000 0.587000 0.000000
H -0.757000 0.587000 0.000000
"""

XTBOPT_XYZ = """3
 energy: -5.070544378448 gnorm: 0.000143720931 xtb: 6.7.1 (edcfbbe)
O 0.0000000000 0.0000000000 0.0000000000
H 0.7569500000 0.5868300000 0.0000000000
H -0.7569500000 0.5868300000 0.0000000000
"""

XCONTROL_TEXT = (
    "$thermo\n"
    "    temp=298.15\n"
    "    sthr=50.0\n"
    "    imagthr=-100.0\n"
    "$symmetry\n"
    "     maxat=1000\n"
    "$end\n"
)

# Real values from an ``xtb --bhess --enso`` water run (GFN2, 298.15 K).
ENSO_JSON = {
    "temperature": 298.150000000000,
    "unit": "hartree",
    "energy": -5.070544378448,
    "free energy": -5.068040638146,
    "G(T)": 0.002503740302,
    "ZPVE": 0.020121654966,
    "number of imags": 0,
    "point group": "c2v",
}


def _write_water(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(WATER_XYZ, encoding="utf-8")
    return path


def _completed(argv, returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(argv, returncode, stdout, stderr)


def _fake_opt_run(out_dir: Path, calls: list):
    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        cwd = Path(kwargs["cwd"])
        assert cwd == out_dir
        (cwd / "xtbopt.xyz").write_text(XTBOPT_XYZ, encoding="utf-8")
        return _completed(cmd, 0, "xtb stdout", "normal termination of xtb")

    return fake_run


def _fake_enso_run(out_dir: Path, calls: list, payload=None):
    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        cwd = Path(kwargs["cwd"])
        assert cwd == out_dir
        (cwd / "xtb_enso.json").write_text(
            json.dumps(ENSO_JSON if payload is None else payload),
            encoding="utf-8",
        )
        return _completed(cmd, 0, "xtb enso stdout", "normal termination of xtb")

    return fake_run


# ---------------------------------------------------------------------------
# optimize()
# ---------------------------------------------------------------------------


def test_optimize_exact_command_env_and_parse(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "opt"
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_opt_run(out_dir, calls))
    monkeypatch.setenv("AVGCONF_QC_INHERITED", "yes")

    result = optimize(
        input_xyz,
        out_dir,
        binary=XTB_BINARY,
        charge=0,
        multiplicity=3,
        opt_level="tight",
        cycles=250,
        nproc=4,
        solvent="water",
        env={"AVGCONF_QC_UNIT": "1"},
    )

    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd == [
        str(XTB_BINARY),
        "in.xyz",
        "--opt",
        "tight",
        "--cycles",
        "250",
        "-P",
        "4",
        "--chrg",
        "0",
        "--uhf",
        "2",
        "--gfn",
        "2",
        "--alpb",
        "water",
    ]
    assert kwargs["cwd"] == out_dir
    assert kwargs["timeout"] == 600.0
    assert kwargs["env"]["AVGCONF_QC_UNIT"] == "1"
    assert kwargs["env"]["AVGCONF_QC_INHERITED"] == "yes"
    assert "PATH" in kwargs["env"]  # inherited environment is retained, not replaced

    # The input is copied to the per-conformer directory under the frozen name.
    assert (out_dir / "in.xyz").read_text(encoding="utf-8") == WATER_XYZ

    assert result.success is True
    assert result.energy_hartree == pytest.approx(-5.070544378448)
    assert result.symbols == ("O", "H", "H")
    assert isinstance(result.coords, np.ndarray)
    assert result.coords.shape == (3, 3)
    assert result.coords[1, 0] == pytest.approx(0.75695)
    assert result.output_xyz == out_dir / "xtbopt.xyz"
    assert result.log_path == out_dir / "xtb.out"
    assert "xtb stdout" in result.log_path.read_text(encoding="utf-8")
    assert result.returncode == 0
    assert result.error is None
    assert result.attempts == 1
    assert result.wall_s >= 0.0


def test_optimize_defaults_omit_optional_flags(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "opt"
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_opt_run(out_dir, calls))

    result = optimize(input_xyz, out_dir, binary=XTB_BINARY)

    assert result.success is True
    cmd = calls[0][0]
    # default "normal" level, no cycles, no uhf (singlet), gas phase
    assert cmd == [str(XTB_BINARY), "in.xyz", "--opt", "-P", "1", "--chrg", "0"]


def test_optimize_accepts_input_already_in_out_dir(tmp_path, monkeypatch):
    out_dir = tmp_path / "opt"
    out_dir.mkdir()
    input_xyz = out_dir / "in.xyz"
    input_xyz.write_text(WATER_XYZ, encoding="utf-8")
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_opt_run(out_dir, calls))

    result = optimize(input_xyz, out_dir, binary=XTB_BINARY)

    assert result.success is True
    assert len(calls) == 1


def test_optimize_nonzero_returncode_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "opt"

    def fake_run(cmd, **kwargs):
        return _completed(cmd, 2, "some stdout", "SCF not converged")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = optimize(input_xyz, out_dir, binary=XTB_BINARY)

    assert result.success is False
    assert result.energy_hartree is None
    assert result.returncode == 2
    assert "return code 2" in result.error
    assert "SCF not converged" in result.error
    assert result.log_path is not None
    assert "SCF not converged" in result.log_path.read_text(encoding="utf-8")


def test_optimize_timeout_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "opt"

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=cmd,
            timeout=kwargs.get("timeout"),
            output="partial stdout",
            stderr="partial stderr",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = optimize(input_xyz, out_dir, binary=XTB_BINARY, timeout=12.5)

    assert result.success is False
    assert result.energy_hartree is None
    assert result.returncode is None
    assert "timed out after 12.5s" in result.error
    assert result.attempts == 1
    assert result.log_path is not None
    log_text = result.log_path.read_text(encoding="utf-8")
    assert "partial stdout" in log_text
    assert "partial stderr" in log_text


def test_optimize_missing_binary_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "opt"

    def fake_run(cmd, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", cmd[0])

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = optimize(input_xyz, out_dir, binary=XTB_BINARY)

    assert result.success is False
    assert "failed to start" in result.error
    assert result.log_path is None
    assert result.returncode is None
    assert result.attempts == 1


def test_optimize_missing_input_never_launches(tmp_path, monkeypatch):
    def fake_run(cmd, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("subprocess.run must not be called without an input")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = optimize(tmp_path / "absent.xyz", tmp_path / "opt", binary=XTB_BINARY)

    assert result.success is False
    assert result.energy_hartree is None
    assert result.attempts == 0
    assert "not found" in result.error
    assert result.wall_s >= 0.0


def test_optimize_missing_xtbopt_xyz_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")

    def fake_run(cmd, **kwargs):
        return _completed(cmd, 0, "finished", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = optimize(input_xyz, tmp_path / "opt", binary=XTB_BINARY)

    assert result.success is False
    assert result.returncode == 0
    assert "xtbopt.xyz not found" in result.error
    assert result.output_xyz is None


def test_optimize_empty_xtbopt_xyz_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "opt"

    def fake_run(cmd, **kwargs):
        (Path(kwargs["cwd"]) / "xtbopt.xyz").write_text("", encoding="utf-8")
        return _completed(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = optimize(input_xyz, out_dir, binary=XTB_BINARY)

    assert result.success is False
    assert "empty xtbopt.xyz" in result.error


def test_optimize_does_not_parse_stale_xtbopt_xyz(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "opt"
    out_dir.mkdir()
    # A leftover file from an earlier attempt must not be reported as this run.
    (out_dir / "xtbopt.xyz").write_text(XTBOPT_XYZ, encoding="utf-8")

    def fake_run(cmd, **kwargs):
        return _completed(cmd, 0, "produced nothing new", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = optimize(input_xyz, out_dir, binary=XTB_BINARY)

    assert result.success is False
    assert "xtbopt.xyz not found" in result.error


def test_optimize_unparseable_energy_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "opt"

    def fake_run(cmd, **kwargs):
        (Path(kwargs["cwd"]) / "xtbopt.xyz").write_text(
            "3\nno energy here\nO 0 0 0\nH 1 0 0\nH 0 1 0\n",
            encoding="utf-8",
        )
        return _completed(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = optimize(input_xyz, out_dir, binary=XTB_BINARY)

    assert result.success is False
    assert "parse energy" in result.error
    assert result.coords is not None and result.coords.shape == (3, 3)
    assert result.returncode == 0


def test_optimize_malformed_geometry_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "opt"

    def fake_run(cmd, **kwargs):
        (Path(kwargs["cwd"]) / "xtbopt.xyz").write_text(
            "3\n energy: -5.07\nO 0 0 0\nH 1 0 0\n",
            encoding="utf-8",
        )
        return _completed(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = optimize(input_xyz, out_dir, binary=XTB_BINARY)

    assert result.success is False
    assert "optimized geometry" in result.error


# ---------------------------------------------------------------------------
# enso_thermo()
# ---------------------------------------------------------------------------


def test_enso_exact_command_coord_xcontrol_and_parse(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "enso"
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_enso_run(out_dir, calls))

    result = enso_thermo(
        input_xyz,
        out_dir,
        binary=XTB_BINARY,
        temperature_k=298.15,
        nproc=4,
    )

    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd == [
        str(XTB_BINARY),
        "enso_input.coord",
        "--gfn",
        "2",
        "--bhess",
        "normal",
        "--enso",
        "--chrg",
        "0",
        "--uhf",
        "0",
        "--parallel",
        "4",
        "-I",
        "xcontrol",
    ]
    assert kwargs["cwd"] == out_dir
    assert kwargs["timeout"] == 900.0
    assert kwargs["env"]["OMP_NUM_THREADS"] == "4"
    assert kwargs["env"]["MKL_NUM_THREADS"] == "4"
    assert kwargs["env"]["OPENBLAS_NUM_THREADS"] == "4"
    assert kwargs["env"]["OMP_MAX_ACTIVE_LEVELS"] == "1"
    assert "OMP_STACKSIZE" not in kwargs["env"]  # inherited value is deleted

    # Frozen xcontrol content (RPH byte-for-byte).
    assert (out_dir / "xcontrol").read_text(encoding="utf-8") == XCONTROL_TEXT

    # XYZ -> Turbomole .coord: Bohr units, lowercase symbols.
    coord_lines = (out_dir / "enso_input.coord").read_text(encoding="utf-8").splitlines()
    assert coord_lines[0] == "$coord"
    assert coord_lines[-1] == "$end"
    oxygen = coord_lines[1].split()
    assert oxygen[-1] == "o"
    assert [float(value) for value in oxygen[:3]] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    first_h = coord_lines[2].split()
    assert first_h[-1] == "h"
    assert float(first_h[0]) == pytest.approx(0.757 / BOHR_TO_ANGSTROM, rel=1e-9)
    assert float(first_h[1]) == pytest.approx(0.587 / BOHR_TO_ANGSTROM, rel=1e-9)

    assert result.success is True
    assert result.g_rrho_hartree == pytest.approx(0.002503740302)
    assert result.electronic_energy_hartree == pytest.approx(-5.070544378448)
    assert result.total_free_energy_hartree == pytest.approx(-5.068040638146)
    assert result.ledger_residual_hartree == pytest.approx(0.0, abs=1e-12)
    assert result.temperature_k == pytest.approx(298.15)
    assert result.n_imag == 0
    assert result.zpve == pytest.approx(0.020121654966)
    assert result.h_total is None
    assert result.enso_json == out_dir / "xtb_enso.json"
    assert result.log_path == out_dir / "xtb_enso.log"
    assert "xtb enso stdout" in result.log_path.read_text(encoding="utf-8")
    assert result.returncode == 0
    assert result.error is None
    assert result.wall_s >= 0.0


def test_enso_solvent_iterations_and_charged_radical(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "enso"
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_enso_run(out_dir, calls))

    result = enso_thermo(
        input_xyz,
        out_dir,
        binary=XTB_BINARY,
        charge=-1,
        multiplicity=3,
        temperature_k=310.0,
        sthr=25.0,
        imagthr=-50.0,
        nproc=2,
        bhess_level="loose",
        solvent="toluene",
        max_scc_iterations=250,
    )

    assert result.success is True
    cmd = calls[0][0]
    assert cmd == [
        str(XTB_BINARY),
        "enso_input.coord",
        "--gfn",
        "2",
        "--bhess",
        "loose",
        "--enso",
        "--chrg",
        "-1",
        "--uhf",
        "2",
        "--parallel",
        "2",
        "-I",
        "xcontrol",
        "--alpb",
        "toluene",
        "--iterations",
        "250",
    ]
    xcontrol = (out_dir / "xcontrol").read_text(encoding="utf-8")
    assert "    temp=310.0\n" in xcontrol
    assert "    sthr=25.0\n" in xcontrol
    assert "    imagthr=-50.0\n" in xcontrol


def test_enso_empty_bhess_level_omits_token(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "enso"
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_enso_run(out_dir, calls))

    result = enso_thermo(input_xyz, out_dir, binary=XTB_BINARY, bhess_level="")

    assert result.success is True
    cmd = calls[0][0]
    assert "--bhess" in cmd
    assert cmd[cmd.index("--bhess") + 1] == "--enso"


def test_enso_env_pins_threads_and_handles_stacksize(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    monkeypatch.setenv("OMP_STACKSIZE", "512M")
    monkeypatch.setenv("AVGCONF_QC_INHERITED", "yes")
    monkeypatch.delenv("OMP_MAX_ACTIVE_LEVELS", raising=False)

    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_enso_run(tmp_path / "enso1", calls))
    first = enso_thermo(
        input_xyz,
        tmp_path / "enso1",
        binary=XTB_BINARY,
        nproc=3,
        omp_stacksize=None,
        omp_max_active_levels=None,
        env={"AVGCONF_QC_EXTRA": "1"},
    )
    assert first.success is True
    env = calls[0][1]["env"]
    assert env["OMP_NUM_THREADS"] == "3"
    assert env["AVGCONF_QC_INHERITED"] == "yes"
    assert env["AVGCONF_QC_EXTRA"] == "1"
    assert "OMP_STACKSIZE" not in env
    assert "OMP_MAX_ACTIVE_LEVELS" not in env

    calls.clear()
    monkeypatch.setattr(subprocess, "run", _fake_enso_run(tmp_path / "enso2", calls))
    second = enso_thermo(
        input_xyz,
        tmp_path / "enso2",
        binary=XTB_BINARY,
        nproc=2,
        omp_stacksize="64M",
        omp_max_active_levels=2,
    )
    assert second.success is True
    env = calls[0][1]["env"]
    assert env["OMP_STACKSIZE"] == "64M"
    assert env["OMP_MAX_ACTIVE_LEVELS"] == "2"


def test_enso_missing_json_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")

    def fake_run(cmd, **kwargs):
        return _completed(cmd, 0, "done", "normal termination of xtb")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(input_xyz, tmp_path / "enso", binary=XTB_BINARY)

    assert result.success is False
    assert result.returncode == 0
    assert "xtb_enso.json not found" in result.error
    assert result.enso_json is None


def test_enso_does_not_parse_stale_json(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    out_dir = tmp_path / "enso"
    out_dir.mkdir()
    (out_dir / "xtb_enso.json").write_text(json.dumps(ENSO_JSON), encoding="utf-8")

    def fake_run(cmd, **kwargs):
        return _completed(cmd, 0, "produced nothing new", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(input_xyz, out_dir, binary=XTB_BINARY)

    assert result.success is False
    assert "xtb_enso.json not found" in result.error
    assert result.enso_json is None


def test_enso_invalid_json_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")

    def fake_run(cmd, **kwargs):
        (Path(kwargs["cwd"]) / "xtb_enso.json").write_text("{not json", encoding="utf-8")
        return _completed(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(input_xyz, tmp_path / "enso", binary=XTB_BINARY)

    assert result.success is False
    assert "failed to parse xtb_enso.json" in result.error
    assert result.enso_json is not None


def test_enso_missing_ledger_keys_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")

    def fake_run(cmd, **kwargs):
        (Path(kwargs["cwd"]) / "xtb_enso.json").write_text(
            json.dumps({"energy": -5.0}), encoding="utf-8"
        )
        return _completed(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(input_xyz, tmp_path / "enso", binary=XTB_BINARY)

    assert result.success is False
    assert "incomplete or invalid xTB energy ledger" in result.error


def test_enso_ledger_mismatch_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    payload = {
        "energy": -5.0,
        "free energy": -4.8,
        "G(T)": 0.1,
        "number of imags": 0,
    }

    def fake_run(cmd, **kwargs):
        (Path(kwargs["cwd"]) / "xtb_enso.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        return _completed(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(input_xyz, tmp_path / "enso", binary=XTB_BINARY)

    assert result.success is False
    assert "energy ledger" in result.error
    assert result.ledger_residual_hartree == pytest.approx(0.1)
    assert result.g_rrho_hartree is None
    assert result.electronic_energy_hartree == pytest.approx(-5.0)
    assert result.total_free_energy_hartree == pytest.approx(-4.8)


def test_enso_non_finite_ledger_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    payload = {
        "energy": -5.0,
        "free energy": float("nan"),
        "G(T)": 0.1,
    }

    def fake_run(cmd, **kwargs):
        (Path(kwargs["cwd"]) / "xtb_enso.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        return _completed(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(input_xyz, tmp_path / "enso", binary=XTB_BINARY)

    assert result.success is False
    assert "non-finite" in result.error


def test_enso_tolerance_from_json_and_h_total(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")
    payload = {
        "temperature": 333.0,
        "energy": -5.0,
        "free energy": -4.9,
        "G(T)": 0.1,
        "number of imags": 2,
        "ZPVE": 0.2,
        "H(T)": -0.05,
    }

    def fake_run(cmd, **kwargs):
        (Path(kwargs["cwd"]) / "xtb_enso.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        return _completed(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(input_xyz, tmp_path / "enso", binary=XTB_BINARY, temperature_k=298.15)

    assert result.success is True
    assert result.temperature_k == pytest.approx(333.0)
    assert result.n_imag == 2
    assert result.h_total == pytest.approx(-0.05)


def test_enso_nonzero_returncode_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")

    def fake_run(cmd, **kwargs):
        return _completed(cmd, 1, "stdout blob", "SCC failed to converge")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(input_xyz, tmp_path / "enso", binary=XTB_BINARY)

    assert result.success is False
    assert result.returncode == 1
    assert "return code 1" in result.error
    assert "SCC failed to converge" in result.error
    assert result.log_path is not None
    assert "SCC failed to converge" in result.log_path.read_text(encoding="utf-8")


def test_enso_timeout_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=cmd,
            timeout=kwargs.get("timeout"),
            output="partial enso stdout",
            stderr="partial enso stderr",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(input_xyz, tmp_path / "enso", binary=XTB_BINARY, timeout=33.0)

    assert result.success is False
    assert result.returncode is None
    assert "timed out after 33.0s" in result.error
    assert result.log_path is not None
    log_text = result.log_path.read_text(encoding="utf-8")
    assert "partial enso stdout" in log_text
    assert "partial enso stderr" in log_text


def test_enso_missing_binary_is_data(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")

    def fake_run(cmd, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", cmd[0])

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(input_xyz, tmp_path / "enso", binary=XTB_BINARY)

    assert result.success is False
    assert "failed to start" in result.error
    assert result.log_path is None
    assert result.returncode is None


def test_enso_invalid_tolerance_never_launches(tmp_path, monkeypatch):
    input_xyz = _write_water(tmp_path / "water.xyz")

    def fake_run(cmd, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("subprocess.run must not be called with bad tolerance")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(
        input_xyz,
        tmp_path / "enso",
        binary=XTB_BINARY,
        ledger_tolerance_hartree=0.0,
    )

    assert result.success is False
    assert "ledger_tolerance_hartree" in result.error


def test_enso_missing_input_never_launches(tmp_path, monkeypatch):
    def fake_run(cmd, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("subprocess.run must not be called without an input")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(tmp_path / "absent.xyz", tmp_path / "enso", binary=XTB_BINARY)

    assert result.success is False
    assert "not found" in result.error
    assert result.log_path is None


def test_enso_malformed_xyz_is_data(tmp_path, monkeypatch):
    bad_xyz = tmp_path / "bad.xyz"
    bad_xyz.write_text("3\nbroken\nO 0 0 0\n", encoding="utf-8")

    def fake_run(cmd, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("subprocess.run must not be called with a malformed XYZ")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = enso_thermo(bad_xyz, tmp_path / "enso", binary=XTB_BINARY)

    assert result.success is False
    assert "could not prepare xTB thermochemistry input" in result.error


# ---------------------------------------------------------------------------
# Real-binary smoke tests (opt-in via AVGCONF_RUN_QC=1)
# ---------------------------------------------------------------------------


@pytest.mark.qc
@pytest.mark.skipif(
    not (QC_ENABLED and XTB_BINARY.is_file()),
    reason="real xTB smoke test disabled (set AVGCONF_RUN_QC=1)",
)
def test_real_xtb_optimize_water(tmp_path):
    input_xyz = _write_water(tmp_path / "water.xyz")
    result = optimize(input_xyz, tmp_path / "opt", binary=XTB_BINARY, nproc=1, timeout=300.0)

    print(
        f"\n[real xtb opt] success={result.success} energy={result.energy_hartree} "
        f"Eh wall={result.wall_s:.3f}s returncode={result.returncode}"
    )
    assert result.success is True, result.error
    assert result.output_xyz is not None and result.output_xyz.is_file()
    assert result.energy_hartree is not None and result.energy_hartree < 0.0
    assert result.symbols == ("O", "H", "H")
    assert result.coords is not None and result.coords.shape == (3, 3)
    assert result.log_path is not None and result.log_path.is_file()
    assert "normal termination" in result.log_path.read_text(encoding="utf-8").lower()
    assert result.wall_s > 0.0


@pytest.mark.qc
@pytest.mark.skipif(
    not (QC_ENABLED and XTB_BINARY.is_file()),
    reason="real xTB smoke test disabled (set AVGCONF_RUN_QC=1)",
)
def test_real_xtb_enso_water_298k(tmp_path):
    input_xyz = _write_water(tmp_path / "water.xyz")
    result = enso_thermo(
        input_xyz,
        tmp_path / "enso",
        binary=XTB_BINARY,
        temperature_k=298.15,
        nproc=1,
        timeout=600.0,
    )

    print(
        f"\n[real xtb enso] success={result.success} E={result.electronic_energy_hartree} Eh "
        f"G(T)={result.g_rrho_hartree} Eh G={result.total_free_energy_hartree} Eh "
        f"n_imag={result.n_imag} wall={result.wall_s:.3f}s"
    )
    assert result.success is True, result.error
    assert result.enso_json is not None and result.enso_json.is_file()
    assert result.n_imag == 0
    assert result.temperature_k == pytest.approx(298.15)
    assert abs(result.ledger_residual_hartree) <= 1.0e-7
    assert result.total_free_energy_hartree == pytest.approx(
        result.electronic_energy_hartree + result.g_rrho_hartree, abs=1.0e-7
    )
    assert result.wall_s > 0.0
