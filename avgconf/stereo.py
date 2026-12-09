"""Stereochemistry gate for the AvgFlow conformer search.

The AvgFlow model is blind to absolute configuration (it drops RDKit's chiral
tag from the atom features), so roughly half of a raw ensemble is the mirror
image of the requested molecule and E/Z is sampled 50/50.  This module turns
the isomeric ``mapped_smiles`` into a **target stereo set** and applies the same
filter twice:

* once on the raw seed bank, before any xTB cost is paid, with a global
  mirror rescue that rewrites the *mirrored coordinates* into ``accepted.xyz``;
* once unconditionally after GFN2 relaxation, where mismatching frames are
  discarded (``post_opt_rejected``) -- the final ensemble must be 100 %
  target stereochemistry.

Both passes use ``AssignStereochemistryFrom3D`` followed by
``AssignStereochemistry(cleanIt=True, force=True)``.  E/Z labels therefore come
from the same CIP machinery as the target instead of the ``Bond_Trans``
descriptor from :func:`rdkit.Chem.FindPotentialStereo`, which is a different
(cis/trans) label.

Atom order is the AvgFlow launcher contract: ``AddHs(MolFromSmiles(mapped))``
-- heavy atoms in SMILES parse order, hydrogens appended.  Nothing here permutes
coordinates.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

logger = logging.getLogger(__name__)

__all__ = [
    "StereoError",
    "StereoCenter",
    "StereoTargets",
    "StereoFrame",
    "StereoPass",
    "extract_stereo_targets",
    "evaluate_frame",
    "filter_raw_frames",
    "filter_post_opt_frames",
    "write_xyz_frames_atomic",
    "read_xyz_frames",
]

_FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


class StereoError(RuntimeError):
    """A stereo definition that cannot be enforced (fail loud, never guess)."""

    def __init__(self, code: str, message: str, detail: Any = None) -> None:
        self.code = str(code)
        self.detail = detail
        super().__init__(f"{self.code}: {message}")


# ---------------------------------------------------------------------------
# Small XYZ helpers (kept local so the stereo gate has no QC dependency)
# ---------------------------------------------------------------------------


@dataclass
class RawFrame:
    """One XYZ frame with its original index in the raw ensemble."""

    index: int
    symbols: tuple[str, ...]
    coords: np.ndarray
    comment: str = ""


def read_xyz_frames(path: Path) -> list[RawFrame]:
    """Read a multi-frame XYZ file, preserving frame order and comments."""

    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise StereoError("raw_ensemble_unreadable", str(exc)) from exc
    frames: list[RawFrame] = []
    cursor = 0
    while cursor < len(lines):
        stripped = lines[cursor].strip()
        if not stripped:
            cursor += 1
            continue
        try:
            natoms = int(stripped)
        except ValueError as exc:
            raise StereoError(
                "raw_ensemble_invalid",
                f"expected an atom count at line {cursor + 1}, got {stripped!r}",
            ) from exc
        if natoms <= 0:
            raise StereoError(
                "raw_ensemble_invalid", f"invalid atom count {natoms} at line {cursor + 1}"
            )
        if cursor + 2 + natoms > len(lines):
            raise StereoError(
                "raw_ensemble_invalid",
                f"truncated frame starting at line {cursor + 1} "
                f"({natoms} atoms declared, {len(lines) - cursor - 2} lines left)",
            )
        comment = lines[cursor + 1].strip()
        symbols: list[str] = []
        coords: list[list[float]] = []
        for offset in range(natoms):
            row = lines[cursor + 2 + offset].split()
            if len(row) < 4:
                raise StereoError(
                    "raw_ensemble_invalid",
                    f"bad coordinate row at line {cursor + 3 + offset}",
                )
            symbols.append(row[0])
            try:
                coords.append([float(row[1]), float(row[2]), float(row[3])])
            except ValueError as exc:
                raise StereoError(
                    "raw_ensemble_invalid",
                    f"non-numeric coordinate at line {cursor + 3 + offset}",
                ) from exc
        frames.append(
            RawFrame(
                index=len(frames),
                symbols=tuple(symbols),
                coords=np.asarray(coords, dtype=float),
                comment=comment,
            )
        )
        cursor += 2 + natoms
    if not frames:
        raise StereoError("raw_ensemble_empty", f"no XYZ frames in {path}")
    return frames


def write_xyz_frames_atomic(
    path: Path,
    frames: Iterable[RawFrame],
    *,
    comments: Sequence[str] | None = None,
) -> Path:
    """Write frames via ``path.tmp`` + ``os.replace`` (never a partial file)."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    chunks: list[str] = []
    for position, frame in enumerate(frames):
        symbols = tuple(frame.symbols)
        coords = np.asarray(frame.coords, dtype=float)
        if coords.shape != (len(symbols), 3):
            raise StereoError(
                "frame_shape_mismatch",
                f"frame {position}: coords {coords.shape} vs {len(symbols)} symbols",
            )
        comment = (
            str(comments[position])
            if comments is not None and position < len(comments)
            else str(frame.comment or "")
        )
        chunks.append(str(len(symbols)))
        chunks.append(comment)
        for symbol, xyz in zip(symbols, coords):
            chunks.append(
                f"{symbol:<2s} {xyz[0]:15.10f} {xyz[1]:15.10f} {xyz[2]:15.10f}"
            )
    tmp.write_text("\n".join(chunks) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _mirror_coords(coords: np.ndarray) -> np.ndarray:
    mirrored = np.array(coords, dtype=float, copy=True)
    mirrored[:, 0] *= -1.0
    return mirrored


def _sha256_coords(coords: np.ndarray) -> str:
    import hashlib

    return "sha256:" + hashlib.sha256(
        np.asarray(coords, dtype=np.float64).tobytes()
    ).hexdigest()


# ---------------------------------------------------------------------------
# Target stereo set
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StereoCenter:
    """One tetrahedral centre or E/Z bond in the target molecule."""

    kind: str  # "tetrahedral" | "ez"
    label: str  # "R"/"S" or "E"/"Z"
    atom_indices: tuple[int, ...]  # 0-based XYZ indices
    map_numbers: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "atom_indices": list(self.atom_indices),
            "map_numbers": list(self.map_numbers),
        }


@dataclass
class StereoTargets:
    """Everything the per-frame filter needs about the requested molecule."""

    mapped_smiles: str
    symbols: tuple[str, ...]
    heavy_indices: tuple[int, ...]
    centres: tuple[StereoCenter, ...]
    excluded_nitrogen: tuple[int, ...]
    map_number_to_index: Mapping[int, int] = field(default_factory=dict)
    map_index_to_number: Mapping[int, int] = field(default_factory=dict)
    full_molecule: Chem.Mol | None = field(default=None, repr=False)
    heavy_molecule: Chem.Mol | None = field(default=None, repr=False)

    @property
    def tetrahedral(self) -> tuple[StereoCenter, ...]:
        return tuple(centre for centre in self.centres if centre.kind == "tetrahedral")

    @property
    def ez_bonds(self) -> tuple[StereoCenter, ...]:
        return tuple(centre for centre in self.centres if centre.kind == "ez")

    def as_dict(self) -> dict[str, Any]:
        return {
            "mapped_smiles": self.mapped_smiles,
            "natoms": len(self.symbols),
            "n_heavy": len(self.heavy_indices),
            "target_centres": [
                centre.atom_indices[0] for centre in self.tetrahedral
            ],
            "target_ez_bonds": [
                list(centre.atom_indices) for centre in self.ez_bonds
            ],
            "excluded_centres": list(self.excluded_nitrogen),
            "centres": [centre.as_dict() for centre in self.centres],
        }


def _full_template(mapped_smiles: str) -> tuple[Chem.Mol, Chem.Mol]:
    molecule = Chem.MolFromSmiles(str(mapped_smiles or ""))
    if molecule is None:
        raise StereoError(
            "invalid_mapped_smiles", f"RDKit cannot parse {mapped_smiles!r}"
        )
    if len(Chem.GetMolFrags(molecule)) > 1:
        raise StereoError(
            "multi_fragment", "the conformer search expects a single fragment"
        )
    heavy = Chem.Mol(molecule)
    full = Chem.AddHs(Chem.Mol(molecule))
    return full, heavy


def _map_number_map(molecule: Chem.Mol) -> tuple[dict[int, int], dict[int, int]]:
    by_number: dict[int, int] = {}
    by_index: dict[int, int] = {}
    for atom in molecule.GetAtoms():
        number = int(atom.GetAtomMapNum())
        index = int(atom.GetIdx())
        if number <= 0:
            continue
        if number in by_number:
            raise StereoError(
                "duplicate_atom_map",
                f"atom map number {number} appears on indices "
                f"{by_number[number]} and {index}",
            )
        by_number[number] = index
        by_index[index] = number
    return by_number, by_index


def _cip_labels(molecule: Chem.Mol) -> dict[int, str]:
    """Return ``{atom_index: "R"|"S"}`` after 3D assignment + cleanup."""

    labels: dict[int, str] = {}
    for index, label in Chem.FindMolChiralCenters(
        molecule, includeUnassigned=False, useLegacyImplementation=False
    ):
        labels[int(index)] = str(label)
    return labels


def _bond_label(bond: Chem.Bond) -> str | None:
    stereo = bond.GetStereo()
    if stereo == Chem.BondStereo.STEREOE:
        return "E"
    if stereo == Chem.BondStereo.STEREOZ:
        return "Z"
    return None


def _bond_labels(molecule: Chem.Mol) -> dict[int, str]:
    """Snapshot E/Z labels *before* ``FindMolChiralCenters`` touches the mol.

    RDKit's legacy chiral-centre helper re-runs assignment and rewrites an
    assigned E/Z bond to ``STEREOTRANS``/``STEREOCIS``; reading the bond labels
    after it would silently lose every target E/Z bond.  Capture them first.
    """

    labels: dict[int, str] = {}
    for bond in molecule.GetBonds():
        label = _bond_label(bond)
        if label is not None:
            labels[int(bond.GetIdx())] = label
    return labels


def extract_stereo_targets(
    mapped_smiles: str,
    *,
    require_explicit: bool = True,
    exclude_nitrogen_centres: bool = True,
) -> StereoTargets:
    """Build the target stereo set from the isomeric mapped SMILES.

    Raises :class:`StereoError` when a potential stereocentre/E/Z bond is
    unspecified (the ensemble would otherwise mix diastereomers), when an
    unsupported stereo type is specified, or when a nitrogen centre is
    explicitly defined (AvgFlow cannot be trusted to sample it).
    """

    full, heavy = _full_template(mapped_smiles)
    symbols = tuple(atom.GetSymbol() for atom in full.GetAtoms())
    by_number, by_index = _map_number_map(heavy)

    Chem.AssignStereochemistry(heavy, cleanIt=True, force=True)
    potentials = list(
        Chem.FindPotentialStereo(heavy, cleanIt=True, flagPossible=True)
    )
    ez_labels = _bond_labels(heavy)
    chiral = _cip_labels(heavy)

    centres: list[StereoCenter] = []
    excluded_n: list[int] = []
    for info in potentials:
        kind = info.type
        specified = info.specified == Chem.StereoSpecified.Specified
        if kind == Chem.StereoType.Atom_Tetrahedral:
            atom = heavy.GetAtomWithIdx(int(info.centeredOn))
            index = int(atom.GetIdx())
            if atom.GetSymbol() == "N":
                if specified:
                    raise StereoError(
                        "nitrogen_stereocentre",
                        "the mapped SMILES defines nitrogen stereochemistry; "
                        "AvgFlow does not sample N inversion reliably",
                    )
                if exclude_nitrogen_centres:
                    excluded_n.append(index)
                    continue
                # Excluding N is the configured policy; without it an
                # unspecified N centre still cannot be enforced.
                if require_explicit:
                    raise StereoError(
                        "unspecified_stereocentre",
                        f"nitrogen centre {index} has no specified configuration",
                    )
                continue
            if not specified:
                if require_explicit:
                    raise StereoError(
                        "unspecified_stereocentre",
                        f"atom {index} ({atom.GetSymbol()}) is a potential chiral "
                        "centre without a specified configuration",
                    )
                continue
            label = chiral.get(index)
            if label is None:
                raise StereoError(
                    "unassigned_stereocentre",
                    f"atom {index} was specified but RDKit assigned no CIP label",
                )
            map_number = by_index.get(index)
            centres.append(
                StereoCenter(
                    kind="tetrahedral",
                    label=label,
                    atom_indices=(index,),
                    map_numbers=(map_number,) if map_number is not None else (),
                )
            )
            continue
        if kind == Chem.StereoType.Bond_Double:
            bond = heavy.GetBondWithIdx(int(info.centeredOn))
            if not specified:
                if require_explicit:
                    raise StereoError(
                        "unspecified_ez_bond",
                        "a double bond has no specified E/Z configuration "
                        f"(atoms {bond.GetBeginAtomIdx()}-{bond.GetEndAtomIdx()})",
                    )
                continue
            label = ez_labels.get(int(bond.GetIdx()))
            if label is None:
                # ``_cip_labels`` may have rewritten the bond stereo, so fall
                # back to a fresh assignment before declaring the target lost.
                Chem.AssignStereochemistry(heavy, cleanIt=True, force=True)
                label = _bond_label(bond)
            if label is None:
                raise StereoError(
                    "unassigned_ez_bond",
                    "specified E/Z bond got no bonded stereo label after assignment",
                )
            begin, end = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
            centres.append(
                StereoCenter(
                    kind="ez",
                    label=label,
                    atom_indices=(begin, end),
                    map_numbers=tuple(
                        number
                        for number in (by_index.get(begin), by_index.get(end))
                        if number is not None
                    ),
                )
            )
            continue
        # Specified square-planar / atropisomer stereo is outside this
        # workflow's contract; fail rather than silently dropping the target.
        if specified:
            raise StereoError(
                "unsupported_stereo",
                f"stereo type {kind!s} is specified but not enforced by the "
                "stereo filter",
            )

    heavy_indices = tuple(
        index for index, atom in enumerate(full.GetAtoms()) if atom.GetAtomicNum() > 1
    )
    return StereoTargets(
        mapped_smiles=str(mapped_smiles),
        symbols=symbols,
        heavy_indices=heavy_indices,
        centres=tuple(centres),
        excluded_nitrogen=tuple(excluded_n),
        map_number_to_index=by_number,
        map_index_to_number=by_index,
        full_molecule=full,
        heavy_molecule=heavy,
    )


# ---------------------------------------------------------------------------
# Per-frame evaluation
# ---------------------------------------------------------------------------


@dataclass
class StereoFrame:
    """Decision for one geometry."""

    frame_index: int
    ok: bool
    mirrored: bool
    reason: str | None
    n_centres: int
    n_inverted: int
    ez_ok: bool
    labels: dict[str, str] = field(default_factory=dict)
    expected: dict[str, str] = field(default_factory=dict)
    symbols: tuple[str, ...] = ()
    coords: np.ndarray | None = field(default=None, repr=False)
    coord_sha256: str = ""

    @property
    def verdict(self) -> str:
        if self.ok:
            return "mirrored" if self.mirrored else "ok"
        return self.reason or "stereo_mismatch"

    def record(self, *, stage: str, conf_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "stage": stage,
            "frame_index": int(self.frame_index),
            "verdict": self.verdict,
            "ok": bool(self.ok),
            "mirrored": bool(self.mirrored),
            "n_centres": int(self.n_centres),
            "n_inverted": int(self.n_inverted),
            "ez_ok": bool(self.ez_ok),
            "reason": self.reason,
            "labels": dict(self.labels),
            "expected": dict(self.expected),
            "coord_sha256": self.coord_sha256,
        }
        if conf_id is not None:
            payload["conf_id"] = conf_id
        return payload


def _molecule_from_coords(targets: StereoTargets, coords: np.ndarray) -> Chem.Mol:
    if targets.full_molecule is None:
        raise StereoError("internal_error", "stereo targets carry no template molecule")
    molecule = Chem.Mol(targets.full_molecule)
    molecule.RemoveAllConformers()
    chemistry = Chem.Mol(molecule)
    Chem.RemoveStereochemistry(chemistry)
    conformer = Chem.Conformer(chemistry.GetNumAtoms())
    for index, xyz in enumerate(np.asarray(coords, dtype=float)):
        conformer.SetAtomPosition(index, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
    chemistry.AddConformer(conformer, assignId=True)
    Chem.AssignStereochemistryFrom3D(chemistry)
    Chem.AssignStereochemistry(chemistry, cleanIt=True, force=True)
    return chemistry


def _compare_labels(
    targets: StereoTargets, molecule: Chem.Mol
) -> tuple[dict[str, str], dict[str, str], int, bool]:
    """Compare target labels with one molecule; return labels/expected/inversions."""

    # Snapshot E/Z before ``_cip_labels`` rewrites bond stereo labels.
    Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)
    ez_labels = _bond_labels(molecule)
    chiral = _cip_labels(molecule)
    labels: dict[str, str] = {}
    expected: dict[str, str] = {}
    n_inverted = 0
    for centre in targets.centres:
        if centre.kind == "tetrahedral":
            index = centre.atom_indices[0]
            actual = chiral.get(index, "?")
            expected_key = f"tetra:{index}"
            expected[expected_key] = centre.label
            labels[expected_key] = actual
            if actual != centre.label:
                n_inverted += 1
            continue
        begin, end = centre.atom_indices
        bond = molecule.GetBondBetweenAtoms(int(begin), int(end))
        actual = ez_labels.get(int(bond.GetIdx())) if bond is not None else None
        expected_key = f"ez:{begin}-{end}"
        expected[expected_key] = centre.label
        labels[expected_key] = actual or "?"
    ez_ok = all(
        labels[f"ez:{centre.atom_indices[0]}-{centre.atom_indices[1]}"]
        == centre.label
        for centre in targets.ez_bonds
    )
    return labels, expected, n_inverted, ez_ok


def evaluate_frame(
    targets: StereoTargets,
    coords: np.ndarray,
    *,
    frame_index: int = 0,
    symbols: Sequence[str] | None = None,
    rescue_global_mirror: bool = False,
) -> StereoFrame:
    """Evaluate one geometry against ``targets`` (optionally rescuing a mirror)."""

    coords = np.asarray(coords, dtype=float)
    if coords.shape != (len(targets.symbols), 3):
        raise StereoError(
            "frame_shape_mismatch",
            f"got {coords.shape}, expected ({len(targets.symbols)}, 3)",
        )
    frame_symbols = tuple(symbols) if symbols is not None else targets.symbols
    if tuple(frame_symbols) != tuple(targets.symbols):
        raise StereoError(
            "atom_order_mismatch",
            "frame symbols do not match AddHs(mapped_smiles); refusing to "
            "guess a permutation",
        )

    molecule = _molecule_from_coords(targets, coords)
    labels, expected, n_inverted, ez_ok = _compare_labels(targets, molecule)
    ok = n_inverted == 0 and ez_ok
    mirrored = False
    chosen = coords
    reason: str | None = None
    if not ok and rescue_global_mirror:
        mirror = _mirror_coords(coords)
        mirrored_molecule = _molecule_from_coords(targets, mirror)
        m_labels, m_expected, m_inverted, m_ez_ok = _compare_labels(
            targets, mirrored_molecule
        )
        if m_inverted == 0 and m_ez_ok:
            ok = True
            mirrored = True
            chosen = mirror
            labels, expected = m_labels, m_expected
            n_inverted, ez_ok = m_inverted, m_ez_ok
        else:
            reason = "stereo_mismatch"
    elif not ok:
        reason = "stereo_mismatch"
    if not ok and reason is None:
        reason = "ez_mismatch" if not ez_ok else "stereo_mismatch"

    return StereoFrame(
        frame_index=int(frame_index),
        ok=bool(ok),
        mirrored=bool(mirrored),
        reason=reason,
        n_centres=len(targets.centres),
        n_inverted=int(n_inverted),
        ez_ok=bool(ez_ok),
        labels=labels,
        expected=expected,
        symbols=tuple(frame_symbols),
        coords=chosen,
        coord_sha256=_sha256_coords(chosen),
    )


# ---------------------------------------------------------------------------
# Raw / post-opt passes
# ---------------------------------------------------------------------------


@dataclass
class StereoPass:
    """Outcome of one filtering pass."""

    stage: str
    checked: int
    accepted: tuple[StereoFrame, ...]
    records: tuple[dict[str, Any], ...]
    n_mirrored: int = 0
    n_rejected: int = 0

    @property
    def n_accepted(self) -> int:
        return len(self.accepted)

    @property
    def pass_rate(self) -> float:
        return (len(self.accepted) / self.checked) if self.checked else 0.0

    def as_evidence(self, *, include_post_opt: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "stage": self.stage,
            "n_checked": int(self.checked),
            "n_accepted": len(self.accepted),
            "n_mirrored_rescued": int(self.n_mirrored),
            "n_rejected": int(self.n_rejected),
            "pass_rate": float(self.pass_rate),
        }
        if include_post_opt:
            payload["post_opt_check"] = True
            payload["post_opt_checked"] = int(self.checked)
            payload["post_opt_rejected"] = int(self.n_rejected)
            payload["post_opt_pass_rate"] = float(self.pass_rate)
        return payload


def _append_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    previous = path.read_text(encoding="utf-8") if path.is_file() else ""
    lines = [line for line in previous.splitlines() if line.strip()]
    lines.extend(json.dumps(dict(record), sort_keys=True) for record in records)
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, path)
    return path


def filter_raw_frames(
    frames: Sequence[RawFrame],
    targets: StereoTargets,
    *,
    rescue_global_mirror: bool = True,
    accepted_path: Path | None = None,
    records_path: Path | None = None,
) -> StereoPass:
    """Apply the stereo gate to the raw seed bank.

    Mirrored frames are accepted **with their mirrored coordinates**, never with
    the original coordinates plus a flag.  ``accepted.xyz`` and ``stereo.jsonl``
    are written atomically when paths are supplied.
    """

    accepted: list[StereoFrame] = []
    records: list[dict[str, Any]] = []
    for frame in frames:
        decision = evaluate_frame(
            targets,
            frame.coords,
            frame_index=frame.index,
            symbols=frame.symbols,
            rescue_global_mirror=rescue_global_mirror,
        )
        records.append(decision.record(stage="raw"))
        if decision.ok:
            accepted.append(decision)
    mirrored = sum(1 for decision in accepted if decision.mirrored)
    rejected = len(frames) - len(accepted)
    if accepted_path is not None:
        comments = [
            f"raw_frame={decision.frame_index} mirrored={int(decision.mirrored)} "
            f"stereo_ok=1"
            for decision in accepted
        ]
        write_xyz_frames_atomic(
            accepted_path,
            [
                RawFrame(
                    index=position,
                    symbols=decision.symbols,
                    coords=decision.coords if decision.coords is not None else np.zeros((0, 3)),
                )
                for position, decision in enumerate(accepted)
            ],
            comments=comments,
        )
    if records_path is not None:
        _append_jsonl(records_path, records)
    logger.info(
        "stereo raw pass: checked=%d accepted=%d mirrored=%d rejected=%d",
        len(frames),
        len(accepted),
        mirrored,
        rejected,
    )
    return StereoPass(
        stage="raw",
        checked=len(frames),
        accepted=tuple(accepted),
        records=tuple(records),
        n_mirrored=mirrored,
        n_rejected=rejected,
    )


def filter_post_opt_frames(
    frames: Sequence[tuple[str, tuple[str, ...], np.ndarray]],
    targets: StereoTargets,
    *,
    records_path: Path | None = None,
) -> StereoPass:
    """Re-check optimized geometries; no mirror rescue (discard mismatches)."""

    accepted: list[StereoFrame] = []
    records: list[dict[str, Any]] = []
    for conf_id, symbols, coords in frames:
        decision = evaluate_frame(
            targets,
            coords,
            frame_index=int(str(conf_id).rsplit("_", 1)[-1])
            if str(conf_id).rsplit("_", 1)[-1].isdigit()
            else 0,
            symbols=symbols,
            rescue_global_mirror=False,
        )
        record = decision.record(stage="post_opt", conf_id=str(conf_id))
        records.append(record)
        if decision.ok:
            accepted.append(decision)
    rejected = len(frames) - len(accepted)
    if records_path is not None:
        _append_jsonl(records_path, records)
    logger.info(
        "stereo post-opt pass: checked=%d passed=%d rejected=%d",
        len(frames),
        len(accepted),
        rejected,
    )
    return StereoPass(
        stage="post_opt",
        checked=len(frames),
        accepted=tuple(accepted),
        records=tuple(records),
        n_mirrored=0,
        n_rejected=rejected,
    )
