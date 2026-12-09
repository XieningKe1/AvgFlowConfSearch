"""Molecule input specification and batch loading.

A molecule is described by an isomeric SMILES.  Atom-mapped SMILES are
accepted unchanged: map numbers are only used to express
``reaction_center_bonds`` (the optional pre-organisation hit rule), never to
reorder atoms.  The XYZ atom order is always
``Chem.AddHs(Chem.MolFromSmiles(smiles))``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from avgconf.errors import ConfSearchError

__all__ = ["MoleculeSpec", "load_molecules", "MoleculeInputError"]


class MoleculeInputError(ConfSearchError):
    code = "invalid_molecule_input"


@dataclass(frozen=True)
class MoleculeSpec:
    """One molecule entering the workflow."""

    molecule_id: str
    smiles: str
    charge: int = 0
    multiplicity: int = 1
    #: Optional pairs of atom-map numbers describing forming bonds.  When
    #: present and the SMILES is atom-mapped, the thermochemistry hit-count
    #: guard can compute ``n_hit``; otherwise it is recorded as ``None``.
    reaction_center_bonds: tuple[tuple[int, int], ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "molecule_id": self.molecule_id,
            "smiles": self.smiles,
            "charge": int(self.charge),
            "multiplicity": int(self.multiplicity),
            "reaction_center_bonds": [list(pair) for pair in self.reaction_center_bonds],
            "metadata": dict(self.metadata),
        }


def _coerce_reaction_pairs(raw: Any) -> tuple[tuple[int, int], ...]:
    pairs: list[tuple[int, int]] = []
    for item in raw or ():
        try:
            left, right = int(item[0]), int(item[1])
        except (TypeError, ValueError, IndexError):
            raise MoleculeInputError(
                f"reaction_center_bonds entries must be [left, right] integers, got {item!r}"
            )
        if left == right:
            raise MoleculeInputError(
                f"reaction_center_bonds entry {item!r} joins an atom to itself"
            )
        pair = (left, right)
        if pair not in pairs and (right, left) not in pairs:
            pairs.append(pair)
    return tuple(pairs)


def _spec_from_mapping(raw: Mapping[str, Any], *, index: int) -> MoleculeSpec:
    smiles = str(raw.get("smiles") or "").strip()
    if not smiles:
        raise MoleculeInputError(f"molecule #{index} has no smiles")
    molecule_id = str(raw.get("molecule_id") or raw.get("id") or "").strip()
    if not molecule_id:
        # A stable fallback: the input order, never the SMILES text.
        molecule_id = f"mol_{index + 1:04d}"
    try:
        charge = int(raw.get("charge") or 0)
        multiplicity = int(raw.get("multiplicity") or 1)
    except (TypeError, ValueError) as exc:
        raise MoleculeInputError(
            f"molecule {molecule_id}: charge/multiplicity must be integers"
        ) from exc
    if multiplicity < 1:
        raise MoleculeInputError(
            f"molecule {molecule_id}: multiplicity must be >= 1"
        )
    metadata = {
        key: value
        for key, value in raw.items()
        if key
        not in {
            "molecule_id",
            "id",
            "smiles",
            "charge",
            "multiplicity",
            "reaction_center_bonds",
        }
    }
    return MoleculeSpec(
        molecule_id=molecule_id,
        smiles=smiles,
        charge=charge,
        multiplicity=multiplicity,
        reaction_center_bonds=_coerce_reaction_pairs(raw.get("reaction_center_bonds")),
        metadata=metadata,
    )


def load_molecules(path: Path) -> list[MoleculeSpec]:
    """Load ``molecules.yaml`` (``molecules:`` list) or a JSON list."""

    path = Path(path)
    if not path.is_file():
        raise MoleculeInputError(f"input file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            import json

            payload = json.loads(text)
        else:
            payload = yaml.safe_load(text)
    except (OSError, ValueError) as exc:
        raise MoleculeInputError(f"cannot parse {path}: {exc}") from exc

    if isinstance(payload, Mapping):
        raw_items = payload.get("molecules")
        if raw_items is None:
            raise MoleculeInputError(
                f"{path}: expected a top-level 'molecules:' list"
            )
    else:
        raw_items = payload
    if not isinstance(raw_items, Iterable) or isinstance(raw_items, (str, bytes)):
        raise MoleculeInputError(f"{path}: 'molecules' must be a list")

    molecules: list[MoleculeSpec] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_items):
        if not isinstance(item, Mapping):
            raise MoleculeInputError(f"{path}: molecule #{index} must be a mapping")
        spec = _spec_from_mapping(item, index=index)
        if spec.molecule_id in seen:
            raise MoleculeInputError(
                f"{path}: duplicate molecule id {spec.molecule_id!r}"
            )
        seen.add(spec.molecule_id)
        molecules.append(spec)
    if not molecules:
        raise MoleculeInputError(f"{path}: no molecules")
    return molecules


__all__ += ["load_molecules"]


def single_molecule(
    smiles: str, *, molecule_id: str = "mol", charge: int = 0, multiplicity: int = 1
) -> MoleculeSpec:
    return _spec_from_mapping(
        {
            "molecule_id": molecule_id,
            "smiles": smiles,
            "charge": charge,
            "multiplicity": multiplicity,
        },
        index=0,
    )
