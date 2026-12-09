"""Shared test fixtures: real RDKit conformers, fake QC backends, small configs.

No test in the default suite calls a GPU, xTB or ORCA.  The backend results are
synthetic but geometrically real (RDKit ETKDG), so the stereo gate, the
symmetry-aware de-duplication and the energy sorting all run for real.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from avgconf.config import Config, load_config
from avgconf.manifest import atomic_write_json, sha256_file
from avgconf.qc.orca import OrcaResult
from avgconf.qc.xtb import XtbOptResult, XtbThermoResult
from avgconf import xyz


def add_hs(smiles: str) -> Chem.Mol:
    molecule = Chem.MolFromSmiles(smiles)
    assert molecule is not None, smiles
    return Chem.AddHs(molecule)


def symbols_of(smiles: str) -> tuple[str, ...]:
    return tuple(atom.GetSymbol() for atom in add_hs(smiles).GetAtoms())


def embed_frames(
    smiles: str, n_confs: int = 24, *, seed: int = 0xC0FFEE
) -> list[tuple[tuple[str, ...], np.ndarray]]:
    """Embed ``n_confs`` distinct RDKit conformers in AddHs atom order."""

    molecule = add_hs(smiles)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    conf_ids = list(AllChem.EmbedMultipleConfs(molecule, numConfs=n_confs, params=params))
    assert conf_ids, "RDKit embedding failed"
    symbols = tuple(atom.GetSymbol() for atom in molecule.GetAtoms())
    frames: list[tuple[tuple[str, ...], np.ndarray]] = []
    for conf_id in conf_ids:
        coords = np.asarray(molecule.GetConformer(conf_id).GetPositions(), dtype=float)
        frames.append((symbols, coords))
    return frames


def write_frames(
    path: Path,
    frames: Sequence[tuple[tuple[str, ...], np.ndarray]],
    *,
    mirrored: bool = False,
) -> Path:
    return xyz.write_frames(
        path,
        [xyz.Frame(symbols=symbols, coords=coords) for symbols, coords in frames],
        comments=[
            f"raw_frame={index} mirrored={int(mirrored)} stereo_ok=1"
            for index in range(len(frames))
        ],
    )


def write_generation_asset(
    directory: Path,
    smiles: str,
    frames: Sequence[tuple[tuple[str, ...], np.ndarray]],
    *,
    target_accepted: int | None = None,
    charge: int = 0,
    multiplicity: int = 1,
    molecule_id: str = "mol",
) -> Path:
    """Write the ``accepted.xyz`` + ``generation_manifest.json`` pair that the
    CPU stage consumes, with hashes that match by construction."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    accepted = write_frames(directory / "accepted.xyz", frames)
    symbols = list(symbols_of(smiles))
    payload = {
        "schema_version": "avgflow_generation.v1",
        "molecule_id": molecule_id,
        "smiles": smiles,
        "charge": charge,
        "multiplicity": multiplicity,
        "model": "avgflow_64m",
        "checkpoint": "/tmp/avgflow_64m.pkl",
        "checkpoint_sha256": "sha256:" + "0" * 64,
        "generation_config": None,
        "generation_config_sha256": None,
        "symbols": symbols,
        "natoms": len(symbols),
        "n_seeds": 4096,
        "max_raw_conformers": 16384,
        "target_accepted": int(target_accepted or len(frames)),
        "n_frames": len(frames),
        "n_accepted": len(frames),
        "n_mirrored_rescued": 0,
        "stereo_filtered": True,
        "stereo": {
            "stage": "raw",
            "n_checked": len(frames),
            "n_accepted": len(frames),
            "n_mirrored_rescued": 0,
            "n_rejected": 0,
            "pass_rate": 1.0,
        },
        "n_steps": 100,
        "solver": "euler",
        "t_schedule": "uniform",
        "batch_size": 64,
        "device": "gpu",
        "jax_version": "0.5.0",
        "job_seed": 123456789,
        "np_seed": 123451737,
        "rounds": [],
        "raw_sha256": sha256_file(accepted),
        "accepted_sha256": sha256_file(accepted),
        "complete": True,
        "wall_s": 1.0,
    }
    atomic_write_json(directory / "generation_manifest.json", payload)
    return directory / "generation_manifest.json"


def small_config(
    retention_rule: str = "free_energy_only",
    *,
    min_accepted: int = 4,
    low_yield_ceiling: int = 8,
    min_retained: int = 3,
    workers: int = 4,
    post_opt_check: bool = True,
    thermo_scope: str = "top100",
    hit_guard: bool = False,
) -> Config:
    """Default config with test-sized gates and mocked-friendly workers."""

    config = load_config()
    # QC backends are mocked in tests, but the runners require a configured
    # binary path before they dispatch.  Any executable path works.
    engine = Path("/usr/bin/true")
    config = replace(
        config,
        xtb=replace(config.xtb, binary=engine),
        orca=replace(config.orca, binary=engine),
    )
    search = replace(
        config.search,
        retention_rule=retention_rule,
        stereo=replace(
            config.search.stereo,
            min_accepted=int(min_accepted),
            low_yield_ceiling=int(low_yield_ceiling),
            post_opt_check=bool(post_opt_check),
        ),
        relaxation=replace(
            config.search.relaxation,
            workers=int(workers),
            retry_cycles=0,
            per_conformer_timeout_seconds=30.0,
            max_failure_fraction=0.5,
        ),
        retention=replace(
            config.search.retention,
            min_retained=int(min_retained),
            max_retained=1000,
        ),
        thermochemistry=replace(
            config.search.thermochemistry,
            enabled=(retention_rule == "free_energy_only"),
            scope=thermo_scope,
            max_pool=1000,
            hit_guard_enabled=bool(hit_guard),
            electronic=replace(
                config.search.thermochemistry.electronic,
                parallel_jobs=2,
                timeout_seconds=30,
            ),
            mrrho=replace(
                config.search.thermochemistry.mrrho,
                parallel_jobs=2,
                timeout_seconds=30,
            ),
        ),
    )
    return replace(config, search=search)


class FakeBackends:
    """Deterministic fake xTB/ORCA backends that write plausible artifacts."""

    def __init__(self, *, energy_step: float = 1.0e-4, mirror: bool = False) -> None:
        self.opt_calls: list[str] = []
        self.hf3c_calls: list[str] = []
        self.mrrho_calls: list[str] = []
        self.energy_step = float(energy_step)
        self.mirror = bool(mirror)
        self.opt_failure_ids: set[str] = set()
        self.hf3c_failure_ids: set[str] = set()
        self.mrrho_failure_ids: set[str] = set()
        self.opt_energy_shift: dict[str, float] = {}

    # -- xTB optimisation -------------------------------------------------
    def optimize(self, input_xyz, out_dir, **kwargs) -> XtbOptResult:  # noqa: ANN001
        out_dir = Path(out_dir)
        conf_id = out_dir.name
        self.opt_calls.append(conf_id)
        frames = xyz.read_frames(Path(input_xyz))
        frame = frames[0]
        coords = np.asarray(frame.coords, dtype=float).copy()
        if self.mirror:
            coords[:, 0] *= -1.0
        if conf_id in self.opt_failure_ids:
            return XtbOptResult(
                success=False,
                energy_hartree=None,
                coords=None,
                symbols=tuple(frame.symbols),
                output_xyz=None,
                log_path=None,
                returncode=1,
                error="synthetic failure",
                attempts=1,
                wall_s=0.001,
            )
        index = int(conf_id.rsplit("_", 1)[-1])
        energy = -76.4 - index * self.energy_step + self.opt_energy_shift.get(conf_id, 0.0)
        # Write a real xtbopt.xyz so per-frame resume is exercised too.
        xyz.write_frames(
            out_dir / "xtbopt.xyz",
            [xyz.Frame(symbols=tuple(frame.symbols), coords=coords)],
            comments=[f"{energy:.10f} xtb synthetic"],
        )
        return XtbOptResult(
            success=True,
            energy_hartree=energy,
            coords=coords,
            symbols=tuple(frame.symbols),
            output_xyz=out_dir / "xtbopt.xyz",
            log_path=None,
            returncode=0,
            error=None,
            attempts=1,
            wall_s=0.001,
        )

    # -- ORCA HF-3c -------------------------------------------------------
    def single_point(self, input_xyz, out_dir, **kwargs) -> OrcaResult:  # noqa: ANN001
        out_dir = Path(out_dir)
        conf_id = out_dir.name
        self.hf3c_calls.append(conf_id)
        if conf_id in self.hf3c_failure_ids:
            return OrcaResult(
                success=False,
                energy_hartree=None,
                output_file=None,
                returncode=1,
                timed_out=False,
                error="synthetic HF-3c failure",
                version=None,
                wall_s=0.001,
            )
        index = int(conf_id.rsplit("_", 1)[-1])
        energy = -76.5 - index * self.energy_step
        (out_dir / "sp.out").write_text("FINAL SINGLE POINT ENERGY\n", encoding="utf-8")
        return OrcaResult(
            success=True,
            energy_hartree=energy,
            output_file=out_dir / "sp.out",
            returncode=0,
            timed_out=False,
            error=None,
            version="6.1.1",
            wall_s=0.001,
        )

    # -- xTB ENSO ---------------------------------------------------------
    def enso_thermo(self, input_xyz, out_dir, **kwargs) -> XtbThermoResult:  # noqa: ANN001
        out_dir = Path(out_dir)
        conf_id = out_dir.name
        self.mrrho_calls.append(conf_id)
        if conf_id in self.mrrho_failure_ids:
            return XtbThermoResult(
                success=False,
                g_rrho_hartree=None,
                electronic_energy_hartree=None,
                total_free_energy_hartree=None,
                ledger_residual_hartree=None,
                temperature_k=298.15,
                n_imag=None,
                zpve=None,
                h_total=None,
                enso_json=None,
                log_path=None,
                returncode=1,
                error="synthetic mRRHO failure",
                wall_s=0.001,
            )
        index = int(conf_id.rsplit("_", 1)[-1])
        g_rrho = 0.5 + index * 1.0e-6
        payload = {
            "G(T)": g_rrho,
            "energy": -76.4,
            "free energy": -76.4 + g_rrho,
            "number of imags": 0,
            "ZPVE": 0.1,
            "H(T)": 0.2,
            "temperature": 298.15,
        }
        enso_json = out_dir / "xtb_enso.json"
        enso_json.write_text(json.dumps(payload), encoding="utf-8")
        return XtbThermoResult(
            success=True,
            g_rrho_hartree=g_rrho,
            electronic_energy_hartree=-76.4,
            total_free_energy_hartree=-76.4 + g_rrho,
            ledger_residual_hartree=0.0,
            temperature_k=298.15,
            n_imag=0,
            zpve=0.1,
            h_total=0.2,
            enso_json=enso_json,
            log_path=None,
            returncode=0,
            error=None,
            wall_s=0.001,
        )
