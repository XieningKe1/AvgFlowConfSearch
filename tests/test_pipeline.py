"""Pipeline roll-up and stage-class behaviour (generation/search mocked)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from avgconf import pipeline
from avgconf.errors import PreflightError
from avgconf.generate import GenerationResult
from avgconf.molecule import MoleculeSpec
from avgconf.search import SearchResult

from support import embed_frames, small_config, write_generation_asset

SPECS = [
    MoleculeSpec(molecule_id="a", smiles="CCO"),
    MoleculeSpec(molecule_id="b", smiles="CCN"),
]


def _generation(status: str = "complete", *, accepted: Path | None = None) -> GenerationResult:
    complete = status == "complete"
    return GenerationResult(
        status=status,
        out_dir=accepted.parent if accepted else Path("."),
        raw_xyz=None,
        accepted_xyz=accepted if complete else None,
        stereo_jsonl=None,
        manifest_path=(accepted.parent / "generation_manifest.json") if accepted else None,
        log_path=None,
        n_frames=8 if complete else 0,
        n_accepted=8 if complete else 0,
        target_accepted=4,
        n_mirrored_rescued=0,
        yield_tier="normal" if complete else "failed",
        reused=False,
        wall_s=1.0,
        evidence={},
        error=None if complete else "synthetic generation failure",
        failure_type=None if complete else "low_stereo_yield",
    )


def _search_result(directory: Path, status: str = "complete") -> SearchResult:
    directory.mkdir(parents=True, exist_ok=True)
    return SearchResult(
        status=status,
        out_dir=directory,
        n_conformers=3 if status == "complete" else 0,
        n_retained=3 if status == "complete" else 0,
        n_optimized=8,
        n_accepted=8,
        yield_tier="normal",
        thermo_status="complete" if status == "complete" else "skipped",
        best_energy=(
            {"basis": "g_hf3c_plus_mrrho", "hartree": -76.4, "conf_id": "conf_0000"}
            if status == "complete"
            else {}
        ),
        wall_s=2.0,
        error=None if status == "complete" else "synthetic search failure",
        failure_type=None if status == "complete" else "relaxation_failed",
    )


def _generation_writer(tmp_path: Path, calls: list[str]):
    def fake(spec, config, out_dir, *, dry_run=False, recompute=False, lock_dir=None):
        calls.append(spec.molecule_id)
        out_dir = Path(out_dir)
        frames = embed_frames("CCCCCC", 8)
        write_generation_asset(out_dir, "CCCCCC", frames)
        return _generation("complete", accepted=out_dir / "accepted.xyz")

    return fake


def test_gpu_class_runs_generation_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(pipeline, "run_generation", _generation_writer(tmp_path, calls))
    runs = pipeline.run_batch(SPECS, small_config(), tmp_path / "run", stage_class="gpu")
    assert calls == ["a", "b"]
    assert [run.status for run in runs] == ["complete", "complete"]
    manifest = json.loads((tmp_path / "run" / "run_manifest.json").read_text())
    assert manifest["n_complete"] == 2
    assert manifest["stage_class"] == "gpu"
    assert {entry["molecule_id"] for entry in manifest["molecules"]} == {"a", "b"}


def test_cpu_class_without_generation_is_waiting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def boom(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("generation must not run with --class cpu")

    monkeypatch.setattr(pipeline, "run_generation", boom)
    runs = pipeline.run_batch(SPECS, small_config(), tmp_path / "run", stage_class="cpu")
    assert [run.status for run in runs] == ["waiting", "waiting"]
    assert all(run.error and "generation is not complete" in run.error for run in runs)
    manifest = json.loads((tmp_path / "run" / "run_manifest.json").read_text())
    assert manifest["n_waiting"] == 2


def test_cpu_class_refines_a_complete_generation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_root = tmp_path / "run"
    for spec in SPECS:
        frames = embed_frames("CCCCCC", 8)
        write_generation_asset(run_root / spec.molecule_id / "00_generate", "CCCCCC", frames)
        (run_root / spec.molecule_id / "molecule.json").write_text(
            json.dumps({"molecule_id": spec.molecule_id, "smiles": "CCCCCC"}),
            encoding="utf-8",
        )
    seen: list[str] = []

    def fake_search(accepted, config, out_dir, **kwargs):
        seen.append(Path(accepted).parent.parent.name)
        return _search_result(Path(out_dir))

    monkeypatch.setattr(pipeline, "run_search", fake_search)
    runs = pipeline.run_batch(SPECS, small_config(), run_root, stage_class="cpu")
    assert seen == ["a", "b"]
    assert [run.status for run in runs] == ["complete", "complete"]
    assert all(run.search_summary["n_conformers"] == 3 for run in runs)


def test_all_class_rolls_up_partial_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def fake_generation(spec, config, out_dir, **kwargs):
        calls.append(spec.molecule_id)
        if spec.molecule_id == "b":
            return _generation("failed")
        frames = embed_frames("CCCCCC", 8)
        write_generation_asset(Path(out_dir), "CCCCCC", frames)
        return _generation("complete", accepted=Path(out_dir) / "accepted.xyz")

    def fake_search(accepted, config, out_dir, **kwargs):
        return _search_result(Path(out_dir), status="failed")

    monkeypatch.setattr(pipeline, "run_generation", fake_generation)
    monkeypatch.setattr(pipeline, "run_search", fake_search)
    runs = pipeline.run_batch(SPECS, small_config(), tmp_path / "run", stage_class="all")
    by_id = {run.spec.molecule_id: run for run in runs}
    assert by_id["a"].status == "partial"  # generation ok, search failed
    assert by_id["b"].status == "failed"  # generation failed, search skipped
    assert calls == ["a", "b"]
    manifest = json.loads((tmp_path / "run" / "run_manifest.json").read_text())
    assert manifest["n_failed"] == 2
    assert manifest["n_complete"] == 0


def test_recompute_generate_forces_a_search_rerun(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, str] = {}

    def fake_generation(spec, config, out_dir, **kwargs):
        seen["generate_recompute"] = str(kwargs.get("recompute"))
        frames = embed_frames("CCCCCC", 8)
        write_generation_asset(Path(out_dir), "CCCCCC", frames)
        return _generation("complete", accepted=Path(out_dir) / "accepted.xyz")

    def fake_search(accepted, config, out_dir, **kwargs):
        seen["search_recompute"] = str(kwargs.get("recompute"))
        return _search_result(Path(out_dir))

    monkeypatch.setattr(pipeline, "run_generation", fake_generation)
    monkeypatch.setattr(pipeline, "run_search", fake_search)
    pipeline.run_batch(
        SPECS[:1],
        small_config(),
        tmp_path / "run",
        stage_class="all",
        recompute="generate",
    )
    assert seen == {"generate_recompute": "True", "search_recompute": "search"}


def test_limit_selects_leading_molecules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(pipeline, "run_generation", _generation_writer(tmp_path, calls))
    runs = pipeline.run_batch(
        SPECS, small_config(), tmp_path / "run", stage_class="gpu", limit=1
    )
    assert calls == ["a"]
    assert len(runs) == 1


def test_molecule_files_and_summaries_are_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pipeline, "run_generation", _generation_writer(tmp_path, []))
    pipeline.run_batch(SPECS, small_config(), tmp_path / "run", stage_class="gpu")
    for spec in SPECS:
        assert (tmp_path / "run" / spec.molecule_id / "molecule.json").is_file()
        assert (tmp_path / "run" / spec.molecule_id / "molecule_summary.json").is_file()


def test_preflight_failure_is_isolated_per_molecule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def fake_generation(spec, config, out_dir, **kwargs):
        calls.append(spec.molecule_id)
        if spec.molecule_id == "a":
            raise PreflightError(
                "element Sn is not supported by AvgFlow",
                code="element_not_supported",
            )
        frames = embed_frames("CCCCCC", 8)
        write_generation_asset(Path(out_dir), "CCCCCC", frames)
        return _generation("complete", accepted=Path(out_dir) / "accepted.xyz")

    monkeypatch.setattr(pipeline, "run_generation", fake_generation)
    runs = pipeline.run_batch(SPECS, small_config(), tmp_path / "run", stage_class="gpu")
    by_id = {run.spec.molecule_id: run for run in runs}
    assert calls == ["a", "b"]
    assert by_id["a"].status == "failed"
    assert by_id["a"].generation_summary["failure_type"] == "element_not_supported"
    assert by_id["b"].status == "complete"
    manifest = json.loads((tmp_path / "run" / "run_manifest.json").read_text())
    assert manifest["n_failed"] == 1
    assert manifest["n_complete"] == 1
