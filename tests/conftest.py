"""Pytest fixtures shared by the test suite.

The heavy helpers live in ``tests/support.py`` so test modules can import them
directly; this file only wires the fake-backend fixture.
"""

from __future__ import annotations

import pytest

from support import FakeBackends


@pytest.fixture
def backends(monkeypatch: pytest.MonkeyPatch) -> FakeBackends:
    """Patch the search stage's QC calls with the fake xTB/ORCA backends."""

    fake = FakeBackends()
    monkeypatch.setattr("avgconf.search.xtb_runner.optimize", fake.optimize)
    monkeypatch.setattr("avgconf.search.orca_runner.single_point", fake.single_point)
    monkeypatch.setattr("avgconf.search.xtb_runner.enso_thermo", fake.enso_thermo)
    return fake
