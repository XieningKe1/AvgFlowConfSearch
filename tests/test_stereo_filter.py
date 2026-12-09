"""Ported parity tests for :mod:`avgconf.stereo`.

These are the RPH stereo-gate tests, extracted with only import changes so the
same inputs assert the same behaviour.  They use only synthetic RDKit
geometries: no GPU, no QC binary.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from avgconf import stereo as stereo


TWO_CENTRE = "[CH3:1][C@H:2]([OH:3])[C@@H:4]([F:5])[CH3:6]"
TWO_CENTRE_LOCAL = "[CH3:1][C@H:2]([OH:3])[C@H:4]([F:5])[CH3:6]"
EZ_TARGET = "[CH3:1]/[CH:2]=[CH:3]/[CH3:4]"
EZ_MISMATCH = "[CH3:1]/[CH:2]=[CH:3]\\[CH3:4]"


def _embed(smiles: str, seed: int = 7) -> tuple[Chem.Mol, np.ndarray]:
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(molecule, randomSeed=int(seed), useRandomCoords=True) != 0:
        raise AssertionError(f"RDKit failed to embed {smiles}")
    return molecule, molecule.GetConformer().GetPositions().copy()


def _symbols(molecule: Chem.Mol) -> tuple[str, ...]:
    return tuple(atom.GetSymbol() for atom in molecule.GetAtoms())


def test_extract_targets_records_cip_labels_and_map_numbers() -> None:
    targets = stereo.extract_stereo_targets(TWO_CENTRE)
    assert targets.symbols == _symbols(Chem.AddHs(Chem.MolFromSmiles(TWO_CENTRE)))
    assert [(c.kind, c.label) for c in targets.centres] == [
        ("tetrahedral", "S"),
        ("tetrahedral", "S"),
    ]
    assert [c.map_numbers[0] for c in targets.centres] == [2, 4]
    assert targets.map_number_to_index[2] == 1
    assert targets.map_number_to_index[4] == 3


def test_global_mirror_rescue_writes_mirrored_coordinates() -> None:
    targets = stereo.extract_stereo_targets(TWO_CENTRE)
    molecule, coords = _embed(TWO_CENTRE)
    direct = stereo.evaluate_frame(targets, coords, frame_index=0)
    assert direct.ok and not direct.mirrored

    mirrored_input = coords.copy()
    mirrored_input[:, 0] *= -1.0
    rescued = stereo.evaluate_frame(
        targets, mirrored_input, frame_index=0, rescue_global_mirror=True
    )
    assert rescued.ok and rescued.mirrored
    assert rescued.coords is not None
    np.testing.assert_allclose(rescued.coords[:, 0], -mirrored_input[:, 0])
    # Mirroring a mirrored frame recovers the target geometry; the recorded
    # hash is the hash of the coordinates actually written to accepted.xyz.
    assert rescued.coord_sha256 == direct.coord_sha256


def test_local_inversion_is_not_recovered_by_global_mirror() -> None:
    targets = stereo.extract_stereo_targets(TWO_CENTRE)
    _molecule, coords = _embed(TWO_CENTRE_LOCAL, seed=9)
    decision = stereo.evaluate_frame(
        targets, coords, frame_index=0, rescue_global_mirror=True
    )
    assert not decision.ok
    assert decision.n_inverted == 1
    assert decision.reason == "stereo_mismatch"


def test_ez_target_uses_e_z_labels_not_bond_trans_descriptor() -> None:
    targets = stereo.extract_stereo_targets(EZ_TARGET)
    assert [(c.kind, c.label, c.map_numbers) for c in targets.centres] == [
        ("ez", "E", (2, 3))
    ]

    _molecule, coords = _embed(EZ_TARGET, seed=11)
    assert stereo.evaluate_frame(targets, coords).ok

    _mismatch, bad_coords = _embed(EZ_MISMATCH, seed=11)
    decision = stereo.evaluate_frame(
        targets, bad_coords, rescue_global_mirror=True
    )
    assert not decision.ok
    assert not decision.ez_ok
    assert decision.reason == "stereo_mismatch"


def test_specified_nitrogen_centre_fails_preflight() -> None:
    smiles = "[N@+:1]([O-:2])([CH3:3])([CH2:4][CH3:5])[CH2:6][CH2:7][CH3:8]"
    with pytest.raises(stereo.StereoError) as exc:
        stereo.extract_stereo_targets(smiles)
    assert exc.value.code == "nitrogen_stereocentre"


def test_unspecified_tetrahedral_centre_fails_preflight() -> None:
    with pytest.raises(stereo.StereoError) as exc:
        stereo.extract_stereo_targets("[CH3:1][CH:2]([OH:3])[CH2:4][F:5]")
    assert exc.value.code == "unspecified_stereocentre"


def test_unspecified_ez_bond_fails_preflight() -> None:
    with pytest.raises(stereo.StereoError) as exc:
        stereo.extract_stereo_targets("[CH3:1]C=C[CH3:2]")
    assert exc.value.code == "unspecified_ez_bond"


def test_unspecified_nitrogen_is_excluded_not_filtered() -> None:
    smiles = "[N+:1]([O-:2])([CH3:3])([CH2:4][CH3:5])[CH2:6][CH2:7][CH3:8]"
    targets = stereo.extract_stereo_targets(smiles)
    assert targets.centres == ()
    assert targets.excluded_nitrogen == (0,)


def test_achiral_molecule_accepts_every_frame() -> None:
    targets = stereo.extract_stereo_targets("[CH3:1][CH2:2][CH3:3]")
    molecule, coords = _embed("[CH3:1][CH2:2][CH3:3]")
    decision = stereo.evaluate_frame(targets, coords)
    assert decision.ok and decision.n_centres == 0


def test_atom_order_mismatch_fails_loud() -> None:
    targets = stereo.extract_stereo_targets(TWO_CENTRE)
    _molecule, coords = _embed(TWO_CENTRE)
    wrong = list(targets.symbols)
    wrong[-1] = "N"
    with pytest.raises(stereo.StereoError) as exc:
        stereo.evaluate_frame(targets, coords, symbols=wrong)
    assert exc.value.code == "atom_order_mismatch"


def test_filter_raw_frames_writes_accepted_xyz_and_stereo_jsonl(tmp_path: Path) -> None:
    targets = stereo.extract_stereo_targets(TWO_CENTRE)
    molecule, coords = _embed(TWO_CENTRE)
    mirrored = coords.copy()
    mirrored[:, 0] *= -1.0
    _local_mol, local = _embed(TWO_CENTRE_LOCAL, seed=9)
    symbols = _symbols(molecule)
    frames = [
        stereo.RawFrame(0, symbols, coords),
        stereo.RawFrame(1, symbols, mirrored),
        stereo.RawFrame(2, symbols, local),
    ]
    accepted_path = tmp_path / "accepted.xyz"
    records_path = tmp_path / "stereo.jsonl"
    result = stereo.filter_raw_frames(
        frames,
        targets,
        accepted_path=accepted_path,
        records_path=records_path,
    )
    assert result.checked == 3
    assert result.n_accepted == 2
    assert result.n_mirrored == 1
    assert result.n_rejected == 1

    accepted = stereo.read_xyz_frames(accepted_path)
    assert len(accepted) == 2
    assert accepted[1].comment.startswith("raw_frame=1 mirrored=1")
    # The mirrored frame was written with x -> -x, not the original coordinate.
    np.testing.assert_allclose(accepted[1].coords[:, 0], -mirrored[:, 0])
    records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [record["verdict"] for record in records] == [
        "ok",
        "mirrored",
        "stereo_mismatch",
    ]
    assert records[0]["stage"] == "raw"


def test_global_mirror_rescue_can_be_disabled() -> None:
    targets = stereo.extract_stereo_targets(TWO_CENTRE)
    _molecule, coords = _embed(TWO_CENTRE)
    mirrored = coords.copy()
    mirrored[:, 0] *= -1.0
    decision = stereo.evaluate_frame(
        targets, mirrored, rescue_global_mirror=False
    )
    assert not decision.ok
    assert decision.reason == "stereo_mismatch"
