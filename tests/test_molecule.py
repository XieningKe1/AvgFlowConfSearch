"""Molecule input parsing tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from avgconf.molecule import (
    MoleculeInputError,
    MoleculeSpec,
    load_molecules,
    single_molecule,
)


def _write(path: Path, payload) -> Path:
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_loads_yaml_molecule_list_with_defaults(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "molecules.yaml",
        {
            "molecules": [
                {"id": "a", "smiles": "CCO"},
                {
                    "id": "b",
                    "smiles": "C[C@H](O)CC",
                    "charge": 1,
                    "multiplicity": 2,
                    "reaction_center_bonds": [[3, 4], [4, 5], [4, 3]],
                    "label": "butanol",
                },
            ]
        },
    )
    molecules = load_molecules(path)
    assert [item.molecule_id for item in molecules] == ["a", "b"]
    assert molecules[0].charge == 0 and molecules[0].multiplicity == 1
    assert molecules[1].charge == 1 and molecules[1].multiplicity == 2
    # duplicate pairs are normalised, reversed duplicates collapse
    assert molecules[1].reaction_center_bonds == ((3, 4), (4, 5))
    assert molecules[1].metadata == {"label": "butanol"}


def test_missing_id_gets_stable_positional_fallback(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "molecules.yaml", {"molecules": [{"smiles": "CCO"}]}
    )
    molecules = load_molecules(path)
    assert molecules[0].molecule_id == "mol_0001"


def test_json_list_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "molecules.json"
    path.write_text('[{"id": "x", "smiles": "CCO"}]', encoding="utf-8")
    molecules = load_molecules(path)
    assert molecules[0].molecule_id == "x"


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "molecules.yaml",
        {"molecules": [{"id": "a", "smiles": "CCO"}, {"id": "a", "smiles": "CCN"}]},
    )
    with pytest.raises(MoleculeInputError, match="duplicate molecule id"):
        load_molecules(path)


def test_missing_smiles_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "molecules.yaml", {"molecules": [{"id": "a"}]})
    with pytest.raises(MoleculeInputError, match="has no smiles"):
        load_molecules(path)


def test_self_referencing_reaction_pair_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "molecules.yaml",
        {"molecules": [{"id": "a", "smiles": "CCO", "reaction_center_bonds": [[2, 2]]}]},
    )
    with pytest.raises(MoleculeInputError, match="joins an atom to itself"):
        load_molecules(path)


def test_empty_list_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "molecules.yaml", {"molecules": []})
    with pytest.raises(MoleculeInputError, match="no molecules"):
        load_molecules(path)


def test_single_molecule_helper() -> None:
    spec = single_molecule("CCO", molecule_id="ethanol", charge=-1, multiplicity=2)
    assert spec == MoleculeSpec(
        molecule_id="ethanol",
        smiles="CCO",
        charge=-1,
        multiplicity=2,
        reaction_center_bonds=(),
        metadata={},
    )
    payload = spec.as_dict()
    assert payload["molecule_id"] == "ethanol"
    assert payload["reaction_center_bonds"] == []
