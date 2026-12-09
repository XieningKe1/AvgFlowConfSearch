"""Shared XYZ IO tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from avgconf import xyz
from avgconf.errors import ConfSearchError


def _frames() -> list[xyz.Frame]:
    return [
        xyz.Frame(
            symbols=("C", "O"),
            coords=np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]),
            comment="-76.4 frame=0",
        ),
        xyz.Frame(
            symbols=("C", "O"),
            coords=np.array([[0.0, 0.1, 0.0], [1.1, 0.0, 0.0]]),
            comment="-76.3 frame=1",
        ),
    ]


def test_round_trip_preserves_order_and_comments(tmp_path: Path) -> None:
    path = tmp_path / "ensemble.xyz"
    xyz.write_frames(path, _frames())
    loaded = xyz.read_frames(path)
    assert [frame.comment for frame in loaded] == ["-76.4 frame=0", "-76.3 frame=1"]
    assert [frame.index for frame in loaded] == [0, 1]
    assert loaded[0].symbols == ("C", "O")
    assert np.allclose(loaded[1].coords, _frames()[1].coords)
    assert loaded[0].energy_hartree == pytest.approx(-76.4)
    assert loaded[1].energy_hartree == pytest.approx(-76.3)


def test_comment_override_writes_new_comments(tmp_path: Path) -> None:
    path = tmp_path / "ensemble.xyz"
    xyz.write_frames(path, _frames(), comments=["first", "second"])
    comments = [line for line in path.read_text().splitlines() if line in {"first", "second"}]
    assert comments == ["first", "second"]


def test_count_frames_matches_reader(tmp_path: Path) -> None:
    path = tmp_path / "ensemble.xyz"
    xyz.write_frames(path, _frames())
    assert xyz.count_frames(path) == 2
    assert xyz.count_frames(tmp_path / "missing.xyz") == 0


def test_truncated_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.xyz"
    path.write_text("2\ncomment\nC 0 0 0\n", encoding="utf-8")
    with pytest.raises(ConfSearchError, match="truncated"):
        xyz.read_frames(path)


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.xyz"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ConfSearchError, match="no XYZ frames"):
        xyz.read_frames(path)


def test_shape_mismatch_is_rejected(tmp_path: Path) -> None:
    frame = xyz.Frame(symbols=("C", "O"), coords=np.zeros((1, 3)))
    with pytest.raises(ConfSearchError, match="do not match"):
        xyz.write_frames(tmp_path / "bad.xyz", [frame])


def test_relative_energies_are_kcal_from_minimum() -> None:
    values = xyz.relative_energies_kcal([-100.0, -100.0, -99.99])
    assert values[0] == pytest.approx(0.0)
    assert values[2] == pytest.approx(0.01 * xyz.HARTREE_TO_KCAL, rel=1e-9)


def test_energy_table_format(tmp_path: Path) -> None:
    path = xyz.write_energy_table(tmp_path / "energies", [0.0, 0.5, 1.25])
    lines = path.read_text().splitlines()
    assert lines == ["0   0.000000", "1   0.500000", "2   1.250000"]
