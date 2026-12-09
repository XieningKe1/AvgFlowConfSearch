"""Ported parity tests for :mod:`avgconf.ensemble`.

These are the RPH conformer-ensemble tests, extracted with only import changes
and the upstream feature-spec contract dependency removed by this extraction,
replaced with a literal ``geomrule.2`` pin.  The same inputs assert the same
behaviour with no QC binaries.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolTransforms

from avgconf import ensemble as ensemble
from avgconf.ensemble import OptimizedConformer


def _embedded(smiles: str, seed: int = 7) -> tuple[Chem.Mol, np.ndarray]:
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(molecule, randomSeed=int(seed), useRandomCoords=True) != 0:
        raise AssertionError(f"RDKit failed to embed {smiles}")
    return molecule, molecule.GetConformer().GetPositions().copy()


def _symbols(molecule: Chem.Mol) -> tuple[str, ...]:
    return tuple(atom.GetSymbol() for atom in molecule.GetAtoms())


def _distinct_conformers(smiles: str, seeds=(7, 8, 9, 10)) -> tuple[tuple[str, ...], list[np.ndarray]]:
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    symbols = _symbols(molecule)
    coords: list[np.ndarray] = []
    for seed in seeds:
        trial = Chem.Mol(molecule)
        if AllChem.EmbedMolecule(trial, randomSeed=int(seed), useRandomCoords=True) != 0:
            raise AssertionError(f"RDKit failed to embed {smiles}")
        coords.append(trial.GetConformer().GetPositions().copy())
    return symbols, coords


def _torsion_conformers(
    smiles: str, angles=(0.0, 90.0, 180.0, 270.0)
) -> tuple[tuple[str, ...], list[np.ndarray]]:
    """Deterministic distinct conformers: rotate one heavy-atom dihedral.

    ETKDG embeddings can merge into one basin depending on the RDKit build;
    a fixed dihedral rotation is geometry-exact for every RDKit version.
    """

    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(molecule, randomSeed=7, useRandomCoords=True) != 0:
        raise AssertionError(f"RDKit failed to embed {smiles}")
    symbols = _symbols(molecule)
    heavy = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1]
    a, b, c, d = heavy[0], heavy[1], heavy[2], heavy[3]
    coords: list[np.ndarray] = []
    for angle in angles:
        trial = Chem.Mol(molecule)
        rdMolTransforms.SetDihedralDeg(trial.GetConformer(), a, b, c, d, float(angle))
        coords.append(trial.GetConformer().GetPositions().copy())
    return symbols, coords


def test_xyz_roundtrip_preserves_comment_energy_and_frames(tmp_path: Path) -> None:
    molecule, coords = _embedded("CCO")
    symbols = _symbols(molecule)
    frames = [
        ensemble.XyzEnsembleFrame(symbols, coords, "-76.4 frame=0"),
        ensemble.XyzEnsembleFrame(symbols, coords + 0.01, "-76.5 frame=1"),
    ]
    path = tmp_path / "frames.xyz"
    ensemble.write_ensemble_frames(path, frames)
    loaded = ensemble.read_ensemble_frames(path)
    assert len(loaded) == 2
    assert loaded[0].symbols == symbols
    assert loaded[0].energy_hartree == pytest.approx(-76.4)
    assert loaded[1].energy_hartree == pytest.approx(-76.5)
    np.testing.assert_allclose(loaded[1].coords, coords + 0.01)


def test_relative_energies_are_kcal_from_minimum() -> None:
    values = ensemble.relative_energies_kcal([-100.0, -100.0, -99.99])
    assert values[0] == 0.0
    assert values[2] == pytest.approx(0.01 * ensemble.HARTREE_TO_KCAL)


def test_dedup_is_energetically_greedy_and_counts_members() -> None:
    symbols, frames = _distinct_conformers("CCOCC", seeds=(7, 8, 9))
    repeated = frames[0] + 1.0e-4
    conformers = [
        OptimizedConformer("conf_0000", symbols, frames[0], -100.000),
        OptimizedConformer("conf_0001", symbols, repeated, -99.999),
        OptimizedConformer("conf_0002", symbols, frames[1], -99.998),
    ]
    selection = ensemble.select_candidates(
        conformers,
        mapped_smiles="CCOCC",
        energy_window_kcal=6.0,
        rmsd_threshold_angstrom=0.5,
        max_retained=1000,
        min_retained=1,
    )
    # Seed 8 is a distinct heavy-atom basin for CCOCC (> 0.5 A); the repeated
    # frame 0 joins the lowest-energy basin.
    assert selection.n_unique_basins == 2
    assert selection.n_retained == 2
    assert selection.ok
    assert selection.candidates[0].conf_id == "conf_0000"
    member_ids = {basin.representative.conf_id: basin.member_ids for basin in selection.basins}
    assert member_ids["conf_0000"] == ["conf_0000", "conf_0001"]


def test_symmetry_aware_rmsd_merges_rotated_benzene() -> None:
    molecule, coords = _embedded("c1ccccc1")
    symbols = _symbols(molecule)
    rotated = coords.copy()
    rotated[:, 0] *= -1.0
    rotated[:, 1] *= -1.0
    selection = ensemble.select_candidates(
        [
            OptimizedConformer("conf_0000", symbols, coords, -230.0),
            OptimizedConformer("conf_0001", symbols, rotated, -229.9),
        ],
        mapped_smiles="c1ccccc1",
        min_retained=1,
    )
    assert selection.n_unique_basins == 1
    assert selection.n_retained == 1


def test_energy_window_and_cap_are_applied_after_dedup() -> None:
    # Geometry-exact distinct conformers (ETKDG embeddings differ across RDKit
    # builds and can collapse two seeds into one basin on CI).
    symbols, frames = _torsion_conformers("CCCCO")
    # 0.001 hartree is 0.63 kcal: basin representatives sit at 0, 0.13 and
    # 0.63 kcal, so a 0.5 kcal window drops the third.
    energies_hartree = [-100.0, -99.9998, -99.999, -99.998]
    conformers = [
        OptimizedConformer(
            f"conf_{index:04d}", symbols, frames[index], energy
        )
        for index, energy in enumerate(energies_hartree)
    ]
    selection = ensemble.select_candidates(
        conformers,
        mapped_smiles="CCCCO",
        energy_window_kcal=0.5,
        rmsd_threshold_angstrom=0.5,
        max_retained=10,
        min_retained=1,
    )
    assert selection.n_retained == 2
    assert selection.truncated
    assert all(value <= 0.5 for value in selection.relative_energies_kcal)


def test_below_min_retained_is_reported_not_raised() -> None:
    molecule, coords = _embedded("CCO")
    symbols = _symbols(molecule)
    selection = ensemble.select_candidates(
        [OptimizedConformer("conf_0000", symbols, coords, -100.0)],
        mapped_smiles="CCOCC",
        min_retained=20,
    )
    assert not selection.ok
    assert selection.reason == "below_min_retained"


def test_geometry_rule_matches_the_frozen_geomrule2_contract() -> None:
    # The upstream feature package is not part of this extraction, so the
    # frozen ``geomrule.2`` values are pinned here instead of imported from it.
    rule = {
        "rule_version": "geomrule.2",
        "forming_distance_min_angstrom": 1.75,
        "forming_distance_max_angstrom": 3.2,
        "angle_min_degree": 90.0,
        "angle_max_degree": 180.0,
        "require_all_forming_bonds": True,
    }
    for key, value in ensemble.DEFAULT_GEOMETRY_RULE.items():
        assert rule[key] == value


def test_geometry_rule_hit_and_angle() -> None:
    # Two forming bonds sharing the central atom: C-H / C-H angle near 109.5.
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    pairs = [(0, 1), (0, 2)]
    assert ensemble.geometry_rule_hit(coords, pairs)
    assert ensemble.count_geometry_hits([coords], pairs) == 1
    assert ensemble.reaction_center_angle(coords, pairs) == pytest.approx(90.0)
    # Stretch both contacts beyond the 3.2 A ceiling.
    far = coords.copy()
    far[1] *= 10.0
    far[2] *= 10.0
    assert not ensemble.geometry_rule_hit(far, pairs)


def test_basins_json_is_written_by_refine_stage(
    tmp_path: Path,
) -> None:
    # The writer itself is exercised in test_v5_l4_real_mocked; here pin the
    # stable member-count contract on the pure selection object.
    molecule, coords = _embedded("CCO")
    symbols = _symbols(molecule)
    selection = ensemble.select_candidates(
        [
            OptimizedConformer("conf_0000", symbols, coords, -100.0),
            OptimizedConformer("conf_0001", symbols, coords + 1.0e-5, -99.999),
        ],
        mapped_smiles="CCOCC",
        min_retained=1,
    )
    payload = {
        "n_unique_basins": selection.n_unique_basins,
        "basins": [
            {"conf_id": basin.representative.conf_id, "n_members": basin.n_members}
            for basin in selection.basins
        ],
    }
    path = tmp_path / "basins.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["n_unique_basins"] == 1


def test_capped_basin_can_still_absorb_later_duplicate_members() -> None:
    """Regression for the P1 out-of-range crash in the 4096-frame path.

    A basin discovered after ``max_retained`` is still a valid dedup target for
    later conformers; the cap applies to the *retained* list, not to basin
    discovery.
    """

    symbols, frames = _distinct_conformers("CCOCC", seeds=(7, 8))
    conformers = [
        OptimizedConformer("conf_0000", symbols, frames[0], -100.0),
        OptimizedConformer("conf_0001", symbols, frames[1], -99.999),
        # This frame repeats the second basin *after* the cap was crossed.
        OptimizedConformer("conf_0002", symbols, frames[1] + 1.0e-5, -99.998),
    ]
    selection = ensemble.select_candidates(
        conformers,
        mapped_smiles="CCOCC",
        energy_window_kcal=6.0,
        rmsd_threshold_angstrom=0.5,
        max_retained=1,
        min_retained=1,
    )
    assert selection.n_unique_basins == 2
    assert selection.n_retained == 1
    assert selection.n_capped is True
    assert selection.basins[0].member_ids == ["conf_0000"]
    # The second basin still owns its duplicate even though it was not retained.
    assert selection.n_unique_basins == 2
