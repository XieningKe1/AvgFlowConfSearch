"""Multi-frame XYZ IO shared by the standalone stages.

The workflow's atom order is fixed at the generation boundary:
``Chem.AddHs(Chem.MolFromSmiles(smiles))`` -- heavy atoms in SMILES parse
order, hydrogens appended.  Nothing in this module permutes coordinates; an
atom-order mismatch is always a hard error.

The stereo gate and the ensemble maths deliberately keep their own historical
readers so each ported module stays independently testable; this module is the
canonical reader for the CLI, reporting and stage-crossing code.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from avgconf.errors import ConfSearchError

__all__ = [
    "Frame",
    "read_frames",
    "write_frames",
    "count_frames",
    "first_float",
    "relative_energies_kcal",
    "write_energy_table",
    "HARTREE_TO_KCAL",
]

HARTREE_TO_KCAL = 627.5094740631

_FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


@dataclass
class Frame:
    """One XYZ frame."""

    symbols: tuple[str, ...]
    coords: np.ndarray
    comment: str = ""
    index: int = 0

    @property
    def natoms(self) -> int:
        return len(self.symbols)

    @property
    def energy_hartree(self) -> float | None:
        """First float in the comment line (the ensemble energy convention)."""

        return first_float(self.comment)


def first_float(text: str) -> float | None:
    match = _FLOAT_RE.search(str(text or ""))
    if match is None:
        return None
    try:
        return float(match.group())
    except ValueError:  # pragma: no cover - the regex guarantees a float
        return None


def read_frames(path: Path) -> list[Frame]:
    """Read a multi-frame XYZ file, preserving order and comment lines."""

    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise ConfSearchError(f"cannot read {path}: {exc}", code="xyz_unreadable") from exc
    frames: list[Frame] = []
    cursor = 0
    while cursor < len(lines):
        stripped = lines[cursor].strip()
        if not stripped:
            cursor += 1
            continue
        try:
            natoms = int(stripped)
        except ValueError as exc:
            raise ConfSearchError(
                f"{path}: expected an atom count at line {cursor + 1}, got {stripped!r}",
                code="xyz_invalid",
            ) from exc
        if natoms <= 0:
            raise ConfSearchError(
                f"{path}: invalid atom count {natoms} at line {cursor + 1}",
                code="xyz_invalid",
            )
        if cursor + 2 + natoms > len(lines):
            raise ConfSearchError(
                f"{path}: truncated frame starting at line {cursor + 1}",
                code="xyz_invalid",
            )
        comment = lines[cursor + 1].strip()
        symbols: list[str] = []
        coords: list[list[float]] = []
        for offset in range(natoms):
            row = lines[cursor + 2 + offset].split()
            if len(row) < 4:
                raise ConfSearchError(
                    f"{path}: malformed coordinate line {cursor + 3 + offset}",
                    code="xyz_invalid",
                )
            symbols.append(row[0])
            try:
                coords.append([float(row[1]), float(row[2]), float(row[3])])
            except ValueError as exc:
                raise ConfSearchError(
                    f"{path}: non-numeric coordinate at line {cursor + 3 + offset}",
                    code="xyz_invalid",
                ) from exc
        frames.append(
            Frame(
                symbols=tuple(symbols),
                coords=np.asarray(coords, dtype=float),
                comment=comment,
                index=len(frames),
            )
        )
        cursor += 2 + natoms
    if not frames:
        raise ConfSearchError(f"no XYZ frames in {path}", code="xyz_empty")
    return frames


def write_frames(
    path: Path,
    frames: Iterable[Frame],
    *,
    comments: Sequence[str] | None = None,
) -> Path:
    """Write frames atomically (``.tmp`` + ``os.replace``)."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[str] = []
    for position, frame in enumerate(frames):
        coords = np.asarray(frame.coords, dtype=float)
        if coords.shape != (len(frame.symbols), 3):
            raise ConfSearchError(
                f"frame {position}: coords {coords.shape} do not match "
                f"{len(frame.symbols)} symbols",
                code="frame_shape_mismatch",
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
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(chunks) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def count_frames(path: Path) -> int:
    """Count complete frames without materializing coordinates."""

    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return 0
    frames = 0
    cursor = 0
    while cursor < len(lines):
        stripped = lines[cursor].strip()
        if not stripped:
            cursor += 1
            continue
        try:
            natoms = int(stripped)
        except ValueError:
            return 0
        if natoms <= 0 or cursor + 2 + natoms > len(lines):
            return 0
        cursor += 2 + natoms
        frames += 1
    return frames


def relative_energies_kcal(energies_hartree: Sequence[float]) -> tuple[float, ...]:
    values = [float(value) for value in energies_hartree]
    if not values:
        return ()
    minimum = min(values)
    return tuple((value - minimum) * HARTREE_TO_KCAL for value in values)


def write_energy_table(path: Path, values_kcal: Sequence[float]) -> Path:
    """Write the ``index  relative_energy_kcal`` cross-check file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    lines = [f"{index}   {float(value):.6f}" for index, value in enumerate(values_kcal)]
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, path)
    return path
