"""Pure conformer-ensemble maths for the AvgFlow conformer search.

This module has **no subprocess and no QC dependency**.  It owns:

* multi-frame XYZ parsing/writing (the AvgFlow launcher order is preserved),
* the 6 kcal electronic candidate window,
* symmetry-aware heavy-atom RMSD de-duplication (energetically greedy, so the
  lowest member of every basin survives),
* the versioned geometry rule (``geomrule.2``) used by the thermo
  ``hit_count_guard``.

The default geometry rule is the frozen ``geomrule.2`` definition: the angle is
read the same way in every consumer, so the constants live here and a test pins
the rule version.  Changing ``geomrule.2`` requires bumping the version and
updating every consumer in one commit.
"""

from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_GEOMETRY_RULE",
    "XyzEnsembleFrame",
    "OptimizedConformer",
    "Basin",
    "CandidateSelection",
    "read_ensemble_frames",
    "write_ensemble_frames",
    "write_energy_table",
    "relative_energies_kcal",
    "SymmetryAwareRmsd",
    "select_candidates",
    "geometry_rule_hit",
    "reaction_center_angle",
    "count_geometry_hits",
]

HARTREE_TO_KCAL = 627.5094740631

#: ``geomrule.2``: the angle is read at the shared atom when two forming bonds
#: share one, otherwise at the virtual shared centre
#: (``180 - angle(v1, v2)`` in [0, 180]).
DEFAULT_GEOMETRY_RULE: Mapping[str, Any] = {
    "rule_version": "geomrule.2",
    "forming_distance_min_angstrom": 1.75,
    "forming_distance_max_angstrom": 3.2,
    "angle_min_degree": 90.0,
    "angle_max_degree": 180.0,
    "require_all_forming_bonds": True,
}

_FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


@dataclass
class XyzEnsembleFrame:
    """One XYZ frame of a conformer ensemble."""

    symbols: tuple[str, ...]
    coords: np.ndarray
    comment: str = ""

    @property
    def energy_hartree(self) -> float | None:
        return _first_float(self.comment)

    @property
    def natoms(self) -> int:
        return len(self.symbols)


def _first_float(text: str) -> float | None:
    match = _FLOAT_RE.search(str(text or ""))
    if match is None:
        return None
    try:
        return float(match.group())
    except ValueError:  # pragma: no cover - regex guarantees a float
        return None


def read_ensemble_frames(path: Path) -> list[XyzEnsembleFrame]:
    """Read every frame of a multi-frame XYZ file."""

    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    frames: list[XyzEnsembleFrame] = []
    cursor = 0
    while cursor < len(lines):
        stripped = lines[cursor].strip()
        if not stripped:
            cursor += 1
            continue
        try:
            natoms = int(stripped)
        except ValueError as exc:
            raise ValueError(
                f"{path}: expected atom count at line {cursor + 1}, got {stripped!r}"
            ) from exc
        if natoms <= 0:
            raise ValueError(f"{path}: invalid atom count {natoms} at line {cursor + 1}")
        if cursor + 2 + natoms > len(lines):
            raise ValueError(f"{path}: truncated frame starting at line {cursor + 1}")
        comment = lines[cursor + 1].strip()
        symbols: list[str] = []
        coords: list[list[float]] = []
        for offset in range(natoms):
            row = lines[cursor + 2 + offset].split()
            if len(row) < 4:
                raise ValueError(
                    f"{path}: malformed coordinate line {cursor + 3 + offset}"
                )
            symbols.append(row[0])
            coords.append([float(row[1]), float(row[2]), float(row[3])])
        frames.append(
            XyzEnsembleFrame(
                symbols=tuple(symbols),
                coords=np.asarray(coords, dtype=float),
                comment=comment,
            )
        )
        cursor += 2 + natoms
    return frames


def write_ensemble_frames(
    path: Path,
    frames: Iterable[XyzEnsembleFrame],
    *,
    comments: Sequence[str] | None = None,
) -> Path:
    """Write frames atomically (``.tmp`` + ``os.replace``)."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    chunks: list[str] = []
    for position, frame in enumerate(frames):
        coords = np.asarray(frame.coords, dtype=float)
        if coords.shape != (len(frame.symbols), 3):
            raise ValueError(
                f"frame {position}: coords {coords.shape} do not match "
                f"{len(frame.symbols)} symbols"
            )
        comment = (
            str(comments[position])
            if comments is not None and position < len(comments)
            else str(frame.comment or "")
        )
        chunks.append(str(len(frame.symbols)))
        chunks.append(comment)
        for symbol, xyz in zip(frame.symbols, coords):
            chunks.append(
                f"{symbol:<2s} {xyz[0]:15.10f} {xyz[1]:15.10f} {xyz[2]:15.10f}"
            )
    tmp.write_text("\n".join(chunks) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def write_energy_table(path: Path, values_kcal: Sequence[float]) -> Path:
    """Write the ``index  relative_energy_kcal`` cross-check file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    lines = [f"{index}   {float(value):.6f}" for index, value in enumerate(values_kcal)]
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, path)
    return path


def relative_energies_kcal(energies_hartree: Sequence[float]) -> tuple[float, ...]:
    values = [float(value) for value in energies_hartree]
    if not values:
        return ()
    minimum = min(values)
    return tuple((value - minimum) * HARTREE_TO_KCAL for value in values)


# ---------------------------------------------------------------------------
# Symmetry-aware heavy-atom RMSD
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptimizedConformer:
    """One successfully GFN2-optimized geometry."""

    conf_id: str
    symbols: tuple[str, ...]
    coords: np.ndarray
    energy_hartree: float
    source_frame_index: int | None = None
    wall_s: float | None = None


@dataclass
class Basin:
    """A unique heavy-atom energy basin."""

    basin_id: str
    representative: OptimizedConformer
    member_ids: list[str] = field(default_factory=list)
    energy_hartree: float = 0.0
    relative_energy_kcal: float = 0.0

    @property
    def n_members(self) -> int:
        return len(self.member_ids)


@dataclass
class CandidateSelection:
    """Result of the 6 kcal + de-duplication selection."""

    basins: tuple[Basin, ...]
    candidates: tuple[OptimizedConformer, ...]
    relative_energies_kcal: tuple[float, ...]
    n_unique_basins: int
    n_retained: int
    n_capped: bool
    truncated: bool
    ok: bool
    reason: str | None = None


class SymmetryAwareRmsd:
    """Greedy basin matcher using symmetry-aware heavy-atom ``GetBestRMS``.

    A heavy-atom pairwise-distance descriptor is a **safe prefilter**: if the
    sorted distance vectors differ by more than ``2 * threshold``, no atom
    permutation (symmetry operation) can bring the geometries within
    ``threshold`` -- the largest possible per-pair distance deviation under an
    RMSD of ``r`` is ``2r``.
    """

    def __init__(
        self,
        mapped_smiles: str,
        *,
        threshold_angstrom: float = 0.5,
        max_matches: int = 1_000_000,
    ) -> None:
        molecule = Chem.MolFromSmiles(str(mapped_smiles or ""))
        if molecule is None:
            raise ValueError(f"cannot parse mapped SMILES for RMSD: {mapped_smiles!r}")
        full = Chem.AddHs(Chem.Mol(molecule))
        self.heavy_indices = tuple(
            index for index, atom in enumerate(full.GetAtoms()) if atom.GetAtomicNum() > 1
        )
        self.heavy_molecule = Chem.RemoveHs(Chem.Mol(full))
        self.threshold = float(threshold_angstrom)
        self.prefilter = 2.0 * self.threshold + 1.0e-6
        self.max_matches = int(max_matches)
        self._descriptors: list[np.ndarray] = []
        self._references: list[Chem.Mol] = []
        self._reference_coords: list[np.ndarray] = []

    # -- descriptors -----------------------------------------------------
    def _heavy_coords(self, coords: np.ndarray) -> np.ndarray:
        coords = np.asarray(coords, dtype=float)
        if len(self.heavy_indices) == 0:
            return np.zeros((0, 3), dtype=float)
        return coords[list(self.heavy_indices)]

    def _descriptor(self, coords: np.ndarray) -> np.ndarray:
        heavy = self._heavy_coords(coords)
        if len(heavy) < 2:
            return np.zeros((0,), dtype=float)
        deltas = heavy[:, None, :] - heavy[None, :, :]
        distances = np.sqrt(np.einsum("ijk,ijk->ij", deltas, deltas))
        upper = distances[np.triu_indices(len(heavy), k=1)]
        return np.sort(upper)

    def _molecule_with_coords(self, heavy_coords: np.ndarray) -> Chem.Mol:
        molecule = Chem.Mol(self.heavy_molecule)
        molecule.RemoveAllConformers()
        conformer = Chem.Conformer(molecule.GetNumAtoms())
        for index, xyz in enumerate(heavy_coords):
            conformer.SetAtomPosition(
                index, (float(xyz[0]), float(xyz[1]), float(xyz[2]))
            )
        molecule.AddConformer(conformer, assignId=True)
        return molecule

    # -- matching --------------------------------------------------------
    def match(self, coords: np.ndarray) -> int | None:
        """Return the basin index this geometry belongs to, or ``None`` if new."""

        descriptor = self._descriptor(coords)
        heavy = self._heavy_coords(coords)
        for index, reference_descriptor in enumerate(self._descriptors):
            if descriptor.size:
                if np.max(np.abs(descriptor - reference_descriptor)) > self.prefilter:
                    continue
            rmsd = self._exact_rmsd(heavy, index)
            if rmsd <= self.threshold:
                return index
        # New basin: cache the geometry/descriptor for future comparisons.
        self._descriptors.append(descriptor)
        self._references.append(self._molecule_with_coords(heavy))
        self._reference_coords.append(np.array(heavy, copy=True))
        return None

    def _exact_rmsd(self, heavy_coords: np.ndarray, reference_index: int) -> float:
        if len(self.heavy_indices) == 0:
            return 0.0
        try:
            probe = self._molecule_with_coords(heavy_coords)
            reference = Chem.Mol(self._references[reference_index])
            return float(
                rdMolAlign.GetBestRMS(
                    probe,
                    reference,
                    maxMatches=self.max_matches,
                    numThreads=1,
                )
            )
        except Exception as exc:  # noqa: BLE001 - a failed alignment is not a match
            logger.debug("GetBestRMS failed: %s", exc)
            return math.inf

    @property
    def n_basins(self) -> int:
        return len(self._references)


# ---------------------------------------------------------------------------
# Candidate selection
# ---------------------------------------------------------------------------


def select_candidates(
    conformers: Sequence[OptimizedConformer],
    *,
    mapped_smiles: str,
    energy_window_kcal: float = 6.0,
    rmsd_threshold_angstrom: float = 0.5,
    max_retained: int = 1000,
    min_retained: int = 20,
) -> CandidateSelection:
    """Greedily de-duplicate by energy then apply the electronic window/cap.

    De-duplication runs on *all* optimized conformers (so ``n_unique_basins``
    is meaningful), the 6 kcal window is applied to the unique basins, and the
    final list is capped at ``max_retained``.  The first candidate is the global
    electronic minimum.
    """

    if not conformers:
        return CandidateSelection(
            basins=(),
            candidates=(),
            relative_energies_kcal=(),
            n_unique_basins=0,
            n_retained=0,
            n_capped=False,
            truncated=False,
            ok=False,
            reason="no_optimized_conformers",
        )

    ordered = sorted(conformers, key=lambda item: (float(item.energy_hartree), item.conf_id))
    matcher = SymmetryAwareRmsd(
        mapped_smiles, threshold_angstrom=float(rmsd_threshold_angstrom)
    )
    # Discover every basin first; the cap is a *retention* limit, never a
    # dedup limit.  Dropping a basin here while the matcher still caches it
    # would let a later frame index a basin that no longer exists.
    basins: list[Basin] = []
    for conformer in ordered:
        matched = matcher.match(conformer.coords)
        if matched is None:
            basins.append(
                Basin(
                    basin_id=f"basin_{len(basins) + 1:04d}",
                    representative=conformer,
                    member_ids=[conformer.conf_id],
                    energy_hartree=float(conformer.energy_hartree),
                )
            )
        else:
            basins[matched].member_ids.append(conformer.conf_id)
    seen_basins = len(basins)
    capped = False

    if not basins:
        return CandidateSelection(
            basins=(),
            candidates=(),
            relative_energies_kcal=(),
            n_unique_basins=seen_basins,
            n_retained=0,
            n_capped=capped,
            truncated=False,
            ok=False,
            reason="no_basins_after_dedup",
        )

    minimum = min(basin.energy_hartree for basin in basins)
    window = max(0.0, float(energy_window_kcal))
    retained: list[Basin] = []
    for basin in basins:
        relative = (basin.energy_hartree - minimum) * HARTREE_TO_KCAL
        if relative <= window + 1.0e-9:
            basin.relative_energy_kcal = relative
            retained.append(basin)
    truncated = len(retained) < len(basins)
    if len(retained) > int(max_retained):
        retained = retained[: int(max_retained)]
        truncated = True
        capped = True
    candidates = tuple(basin.representative for basin in retained)
    energies = tuple(basin.relative_energy_kcal for basin in retained)
    ok = len(retained) >= int(min_retained)
    return CandidateSelection(
        basins=tuple(retained),
        candidates=candidates,
        relative_energies_kcal=energies,
        n_unique_basins=seen_basins,
        n_retained=len(retained),
        n_capped=capped,
        truncated=truncated,
        ok=ok,
        reason=None if ok else "below_min_retained",
    )


# ---------------------------------------------------------------------------
# Versioned geometry rule (``geomrule.2``)
# ---------------------------------------------------------------------------


def _angle_between(vector_a: np.ndarray, vector_b: np.ndarray) -> float | None:
    norm_a = float(np.linalg.norm(vector_a))
    norm_b = float(np.linalg.norm(vector_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return None
    cosine = float(np.dot(vector_a, vector_b) / (norm_a * norm_b))
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def reaction_center_angle(
    coords: np.ndarray, pairs: Sequence[tuple[int, int]]
) -> float | None:
    """Reaction-centre approach angle in degrees (``geomrule.2``)."""

    if len(pairs) < 2:
        return None
    first, second = pairs[0], pairs[1]
    shared = set(int(item) for item in first) & set(int(item) for item in second)
    coords = np.asarray(coords, dtype=float)
    if shared:
        centre = next(iter(shared))
        atom_a = int(first[0]) if int(first[1]) == centre else int(first[1])
        atom_b = int(second[0]) if int(second[1]) == centre else int(second[1])
        if atom_a == atom_b:
            return None
        vector_a = coords[atom_a] - coords[centre]
        vector_b = coords[atom_b] - coords[centre]
        return _angle_between(vector_a, vector_b)
    atom_a, atom_b = int(first[0]), int(first[1])
    atom_c, atom_d = int(second[0]), int(second[1])
    vector_a = coords[atom_b] - coords[atom_a]
    vector_b = coords[atom_d] - coords[atom_c]
    vector_angle = _angle_between(vector_a, vector_b)
    if vector_angle is None:
        return None
    return 180.0 - vector_angle


def geometry_rule_hit(
    coords: np.ndarray,
    pairs: Sequence[tuple[int, int]],
    *,
    rule: Mapping[str, Any] | None = None,
) -> bool:
    """Evaluate the versioned geometry rule (``geomrule.2``) for one geometry."""

    effective = dict(DEFAULT_GEOMETRY_RULE)
    if rule:
        effective.update(rule)
    if not pairs:
        return False
    coords = np.asarray(coords, dtype=float)
    minimum = float(effective["forming_distance_min_angstrom"])
    maximum = float(effective["forming_distance_max_angstrom"])
    checks = []
    for left, right in pairs:
        try:
            distance = float(np.linalg.norm(coords[int(left)] - coords[int(right)]))
        except (IndexError, TypeError, ValueError):
            return False
        checks.append(minimum <= distance <= maximum)
    distance_ok = (
        all(checks)
        if bool(effective.get("require_all_forming_bonds", True))
        else any(checks)
    )
    if not distance_ok:
        return False
    angle = reaction_center_angle(coords, pairs)
    if angle is not None:
        if not (
            float(effective["angle_min_degree"])
            <= angle
            <= float(effective["angle_max_degree"])
        ):
            return False
    return True


def count_geometry_hits(
    frames: Sequence[Any],
    pairs: Sequence[tuple[int, int]],
    *,
    rule: Mapping[str, Any] | None = None,
    coords_of=None,
) -> int:
    """Count frames satisfying the ``geomrule.2`` geometry rule.

    ``frames`` may be :class:`OptimizedConformer` objects or plain ``(coords,)``
    pairs; ``coords_of`` lets the caller supply a custom accessor.
    """

    if not pairs:
        return 0
    total = 0
    for frame in frames:
        if coords_of is not None:
            coords = coords_of(frame)
        elif hasattr(frame, "coords"):
            coords = frame.coords
        else:
            coords = frame
        if geometry_rule_hit(np.asarray(coords, dtype=float), pairs, rule=rule):
            total += 1
    return total
