"""Static preflight tests (no GPU, no jax, no AvgFlow venv).

The preflight has to reject everything that would otherwise fail deep inside a
multi-hour GPU run: missing paths, an unparsable or multi-fragment SMILES, an
atom count over the model limit, an element outside the AvgFlow table, or a
stereo definition the raw gate cannot enforce.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from avgconf.config import Config, load_config
from avgconf.errors import PreflightError
from avgconf.manifest import sha256_file
from avgconf.molecule import MoleculeSpec
from avgconf.preflight import AVGFLOW_ELEMENTS, PreflightReport, preflight_molecule


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _write_config(
    tmp_path: Path,
    *,
    enabled: bool = True,
    generation_config: bool | str = True,
    max_atoms_exclusive: int = 100,
) -> Config:
    """Materialise a throwaway AvgFlow installation and load a real Config."""

    repo = tmp_path / "avgflow_repo"
    repo.mkdir(exist_ok=True)
    python = tmp_path / "avgflow_python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    checkpoint = tmp_path / "avgflow_64m.pkl"
    checkpoint.write_bytes(b"fake-checkpoint")
    if generation_config is True:
        config_path: str | None = str(tmp_path / "avgflow_64m_gen.yaml")
        Path(config_path).write_text("n_steps: 100\n", encoding="utf-8")
    elif generation_config is False:
        config_path = None
    else:
        config_path = str(tmp_path / generation_config)  # a missing file
    payload = {
        "avgflow": {
            "enabled": enabled,
            "repo": str(repo),
            "python": str(python),
            "checkpoint": str(checkpoint),
            "generation_config": config_path,
            "max_atoms_exclusive": max_atoms_exclusive,
            "timeout_seconds": 60,
        },
        "generation": {
            "target_accepted": 2,
            "max_raw_conformers": 4,
            "round_raw_size": 2,
            "stereo": {"low_yield_ceiling": 2},
        },
    }
    user_config = tmp_path / "config.yaml"
    user_config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return load_config(user_config)


def _spec(smiles: str = "CCO", *, molecule_id: str = "row_034_1") -> MoleculeSpec:
    return MoleculeSpec(molecule_id=molecule_id, smiles=smiles)


def _completed(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["nvidia-smi"], returncode, stdout, "")


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_report_for_achiral_molecule(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    report = preflight_molecule(_spec(), config)

    assert isinstance(report, PreflightReport)
    assert report.molecule_id == "row_034_1"
    assert report.smiles == "CCO"
    assert report.natoms == 9
    assert report.symbols == ("C", "C", "O", "H", "H", "H", "H", "H", "H")
    assert report.n_heavy == 3
    assert report.checkpoint_sha256 == sha256_file(config.avgflow.checkpoint)
    assert report.generation_config_sha256 == sha256_file(
        config.avgflow.generation_config
    )
    assert report.n_centres == 0
    assert report.n_ez_bonds == 0
    assert "no_stereo_targets" in report.warnings


def test_report_counts_a_specified_stereocentre(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    report = preflight_molecule(_spec("C[C@H](O)CC"), config)
    assert report.n_centres == 1
    assert report.n_ez_bonds == 0
    assert "no_stereo_targets" not in report.warnings


def test_report_counts_a_specified_ez_bond(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    report = preflight_molecule(_spec("C/C=C/C"), config)
    assert report.n_centres == 0
    assert report.n_ez_bonds == 1


def test_generation_config_unset_is_only_a_warning(tmp_path: Path) -> None:
    config = _write_config(tmp_path, generation_config=False)
    report = preflight_molecule(_spec(), config)
    assert "generation_config_unset" in report.warnings
    assert report.generation_config_sha256 is None


def test_require_avgflow_false_skips_the_path_gate(tmp_path: Path) -> None:
    config = _write_config(tmp_path, enabled=False)
    report = preflight_molecule(_spec(), config, require_avgflow=False)
    assert "avgflow_disabled" in report.warnings
    assert report.natoms == 9


# ---------------------------------------------------------------------------
# AvgFlow path gate
# ---------------------------------------------------------------------------


def test_avgflow_disabled_is_rejected(tmp_path: Path) -> None:
    config = _write_config(tmp_path, enabled=False)
    with pytest.raises(PreflightError) as exc:
        preflight_molecule(_spec(), config)
    assert exc.value.code == "avgflow_disabled"


@pytest.mark.parametrize(
    ("field", "code"),
    [
        ("repo", "repo_missing"),
        ("python", "python_missing"),
        ("checkpoint", "checkpoint_missing"),
    ],
)
def test_missing_avgflow_path_is_rejected(
    tmp_path: Path, field: str, code: str
) -> None:
    config = _write_config(tmp_path)
    target = Path(getattr(config.avgflow, field))
    if target.is_dir():
        for child in target.iterdir():
            child.unlink()
        target.rmdir()
    else:
        target.unlink()
    with pytest.raises(PreflightError) as exc:
        preflight_molecule(_spec(), config)
    assert exc.value.code == code
    assert code.islower()


def test_missing_generation_config_is_rejected(tmp_path: Path) -> None:
    config = _write_config(tmp_path, generation_config="does-not-exist.yaml")
    with pytest.raises(PreflightError) as exc:
        preflight_molecule(_spec(), config)
    assert exc.value.code == "generation_config_missing"


# ---------------------------------------------------------------------------
# Molecule gate
# ---------------------------------------------------------------------------


def test_invalid_smiles_is_rejected(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    with pytest.raises(PreflightError) as exc:
        preflight_molecule(_spec("not-a-smiles"), config)
    assert exc.value.code == "invalid_smiles"


def test_multi_fragment_smiles_is_rejected(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    with pytest.raises(PreflightError) as exc:
        preflight_molecule(_spec("CCO.CC"), config)
    assert exc.value.code == "multi_fragment"


def test_atom_limit_is_strict(tmp_path: Path) -> None:
    # Ethanol has 9 atoms after AddHs, so a limit of 9 must already fail.
    config = _write_config(tmp_path, max_atoms_exclusive=9)
    with pytest.raises(PreflightError) as exc:
        preflight_molecule(_spec(), config)
    assert exc.value.code == "natoms_exceeds_limit"
    assert exc.value.extra["natoms"] == 9


def test_element_outside_the_avgflow_table_is_rejected(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    with pytest.raises(PreflightError) as exc:
        preflight_molecule(_spec("C[Sn](C)(C)C"), config)
    assert exc.value.code == "element_not_supported"
    assert exc.value.extra["elements"] == ["Sn"]
    assert "Sn" not in AVGFLOW_ELEMENTS
    assert len(AVGFLOW_ELEMENTS) == 35


def test_unspecified_stereocentre_is_rejected(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    with pytest.raises(PreflightError) as exc:
        preflight_molecule(_spec("CC(Cl)CC"), config)
    assert exc.value.code == "stereo_unspecified_stereocentre"
    assert exc.value.extra["stereo_code"] == "unspecified_stereocentre"


def test_defined_nitrogen_stereocentre_is_rejected(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    smiles = "[N@+:1]([O-:2])([CH3:3])([CH2:4][CH3:5])[CH2:6][CH2:7][CH3:8]"
    with pytest.raises(PreflightError) as exc:
        preflight_molecule(_spec(smiles), config)
    assert exc.value.code == "stereo_nitrogen_stereocentre"


# ---------------------------------------------------------------------------
# Optional GPU probe
# ---------------------------------------------------------------------------


def test_check_gpu_succeeds_when_nvidia_smi_lists_a_device(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    output = "GPU 0: NVIDIA GeForce GTX 1070 Ti (UUID: GPU-f0123456)\n"
    with patch(
        "avgconf.preflight.subprocess.run", return_value=_completed(output)
    ) as run:
        report = preflight_molecule(_spec(), config, check_gpu=True)
    assert report.natoms == 9
    run.assert_called_once()
    assert run.call_args.args[0] == ["nvidia-smi", "-L"]


@pytest.mark.parametrize(
    "result",
    [
        _completed("", returncode=0),
        _completed("GPU 0: NVIDIA GeForce GTX 1070 Ti\n", returncode=1),
        _completed("no devices were found\n", returncode=0),
    ],
)
def test_check_gpu_requires_a_listed_device(
    tmp_path: Path, result: subprocess.CompletedProcess
) -> None:
    config = _write_config(tmp_path)
    with patch("avgconf.preflight.subprocess.run", return_value=result):
        with pytest.raises(PreflightError) as exc:
            preflight_molecule(_spec(), config, check_gpu=True)
    assert exc.value.code == "no_gpu"


def test_check_gpu_handles_a_missing_binary(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    with patch("avgconf.preflight.subprocess.run", side_effect=FileNotFoundError):
        with pytest.raises(PreflightError) as exc:
            preflight_molecule(_spec(), config, check_gpu=True)
    assert exc.value.code == "no_gpu"


# ---------------------------------------------------------------------------
# Static contract
# ---------------------------------------------------------------------------


def test_preflight_never_imports_jax() -> None:
    source = Path(__file__).resolve().parents[1] / "avgconf" / "preflight.py"
    text = source.read_text(encoding="utf-8")
    assert "import jax" not in text
    assert "rph_core" not in text
    assert "AvgFlow" in text
