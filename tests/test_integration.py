"""End-to-end wiring test: batch -> real CPU refinement -> status/report.

Generation is replaced by a real on-disk generation asset (the GPU boundary has
its own tests); the CPU stage runs for real against fake xTB/ORCA backends.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from avgconf import pipeline
from avgconf.generate import GenerationResult
from avgconf.molecule import MoleculeSpec
from avgconf.report import collect_rows, format_report, format_status

from support import FakeBackends, embed_frames, small_config, write_generation_asset

SALT = "CCCCCC"
SPECS = [
    MoleculeSpec(molecule_id="hex", smiles=SALT),
    MoleculeSpec(molecule_id="hex2", smiles="CCCCCCO", charge=0, multiplicity=1),
]


def _patch_backends(monkeypatch: pytest.MonkeyPatch) -> FakeBackends:
    fake = FakeBackends()
    monkeypatch.setattr("avgconf.search.xtb_runner.optimize", fake.optimize)
    monkeypatch.setattr("avgconf.search.orca_runner.single_point", fake.single_point)
    monkeypatch.setattr("avgconf.search.xtb_runner.enso_thermo", fake.enso_thermo)
    return fake


def test_full_batch_writes_a_usable_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _patch_backends(monkeypatch)

    def fake_generation(spec, config, out_dir, **kwargs):
        frames = embed_frames(spec.smiles, 16)
        write_generation_asset(Path(out_dir), spec.smiles, frames)
        return GenerationResult(
            status="complete",
            out_dir=Path(out_dir),
            raw_xyz=None,
            accepted_xyz=Path(out_dir) / "accepted.xyz",
            stereo_jsonl=None,
            manifest_path=Path(out_dir) / "generation_manifest.json",
            log_path=None,
            n_frames=16,
            n_accepted=16,
            target_accepted=4,
            n_mirrored_rescued=0,
            yield_tier="normal",
            reused=False,
            wall_s=1.0,
            evidence={},
        )

    monkeypatch.setattr(pipeline, "run_generation", fake_generation)
    run_root = tmp_path / "run"
    runs = pipeline.run_batch(
        SPECS,
        small_config(min_accepted=4, min_retained=3),
        run_root,
        stage_class="all",
    )
    assert [run.status for run in runs] == ["complete", "complete"]
    assert fake.hf3c_calls  # the free-energy layer really ran

    manifest = json.loads((run_root / "run_manifest.json").read_text())
    assert manifest["schema_version"] == "avgconf_run.v1"
    assert manifest["n_complete"] == 2
    assert manifest["finished"]
    for spec in SPECS:
        search_dir = run_root / spec.molecule_id / "01_search"
        assert (search_dir / "conformers.xyz").is_file()
        assert (search_dir / "conformers.energies").is_file()
        assert (search_dir / "best_conformer.xyz").is_file()
        assert (search_dir / "thermo.json").is_file()
        assert (search_dir / "search_manifest.json").is_file()
        payload = json.loads((search_dir / "search_manifest.json").read_text())
        assert payload["status"] == "complete"
        assert payload["best_energy"]["hartree"] is not None

    rows = collect_rows(run_root)
    assert {row["molecule_id"] for row in rows} == {"hex", "hex2"}
    assert all(row["status"] == "complete" for row in rows)
    assert all(row["energy_basis"] == "hf3c_plus_mrrho" for row in rows)

    status = format_status(run_root, rows)
    assert "2 complete" in status
    markdown = format_report(run_root, fmt="md", rows=rows)
    assert "| molecule |" in markdown
    csv_text = format_report(run_root, fmt="csv", rows=rows)
    assert csv_text.splitlines()[0].startswith("molecule,")


def test_second_batch_run_reuses_everything(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _patch_backends(monkeypatch)
    generation_calls: list[str] = []

    def fake_generation(spec, config, out_dir, **kwargs):
        generation_calls.append(spec.molecule_id)
        frames = embed_frames(spec.smiles, 12)
        write_generation_asset(Path(out_dir), spec.smiles, frames)
        return GenerationResult(
            status="complete",
            out_dir=Path(out_dir),
            raw_xyz=None,
            accepted_xyz=Path(out_dir) / "accepted.xyz",
            stereo_jsonl=None,
            manifest_path=Path(out_dir) / "generation_manifest.json",
            log_path=None,
            n_frames=12,
            n_accepted=12,
            target_accepted=4,
            n_mirrored_rescued=0,
            yield_tier="normal",
            reused=False,
            wall_s=1.0,
            evidence={},
        )

    monkeypatch.setattr(pipeline, "run_generation", fake_generation)
    run_root = tmp_path / "run"
    config = small_config(min_accepted=4, min_retained=3)
    pipeline.run_batch(SPECS[:1], config, run_root, stage_class="all")
    fake.opt_calls.clear()
    fake.hf3c_calls.clear()
    fake.mrrho_calls.clear()
    runs = pipeline.run_batch(SPECS[:1], config, run_root, stage_class="all")
    assert runs[0].status == "complete"
    assert fake.opt_calls == []
    assert fake.hf3c_calls == []
