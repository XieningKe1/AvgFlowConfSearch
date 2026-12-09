"""CLI contract tests (no real engine is invoked)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from avgconf import cli
from avgconf.doctor import Check
from avgconf.generate import GenerationResult
from avgconf.search import SearchResult


def _input_file(tmp_path: Path) -> Path:
    path = tmp_path / "molecules.yaml"
    path.write_text(
        yaml.safe_dump({"molecules": [{"id": "a", "smiles": "CCO"}]}), encoding="utf-8"
    )
    return path


def _fake_generation(accepted: Path | None) -> GenerationResult:
    return GenerationResult(
        status="complete",
        out_dir=accepted.parent if accepted else Path("."),
        raw_xyz=None,
        accepted_xyz=accepted,
        stereo_jsonl=None,
        manifest_path=(
            accepted.parent / "generation_manifest.json" if accepted else None
        ),
        log_path=None,
        n_frames=8,
        n_accepted=8,
        target_accepted=4,
        n_mirrored_rescued=0,
        yield_tier="normal",
        reused=False,
        wall_s=1.0,
        evidence={},
    )


def test_version_and_help_exit_zero(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--version"])
    assert excinfo.value.code == 0
    assert "avgconf" in capsys.readouterr().out

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["run", "--help"])
    assert excinfo.value.code == 0


def test_run_returns_zero_on_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    class FakeRun:
        status = "complete"

        def as_manifest_entry(self):
            return {"molecule_id": "a", "status": "complete"}

    monkeypatch.setattr(cli, "run_batch", lambda *a, **k: [FakeRun()])
    code = cli.main(
        ["run", "--input", str(_input_file(tmp_path)), "--out", str(tmp_path / "run")]
    )
    assert code == 0
    assert "run root" in capsys.readouterr().out


def test_run_returns_one_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class FakeRun:
        status = "failed"

        def as_manifest_entry(self):
            return {"molecule_id": "a", "status": "failed"}

    monkeypatch.setattr(cli, "run_batch", lambda *a, **k: [FakeRun()])
    code = cli.main(
        [
            "run",
            "--input",
            str(_input_file(tmp_path)),
            "--out",
            str(tmp_path / "run"),
            "--json",
        ]
    )
    assert code == 1


def test_missing_config_exits_two(tmp_path: Path) -> None:
    code = cli.main(
        [
            "run",
            "--input",
            str(_input_file(tmp_path)),
            "--out",
            str(tmp_path / "run"),
            "--config",
            str(tmp_path / "nope.yaml"),
        ]
    )
    assert code == 2


def test_generate_requires_exactly_one_input_source(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["generate", "--out", str(tmp_path / "run")])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            [
                "generate",
                "--smiles",
                "CCO",
                "--input",
                str(_input_file(tmp_path)),
                "--out",
                str(tmp_path / "run"),
            ]
        )
    assert excinfo.value.code == 2


def test_search_single_molecule_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    accepted = tmp_path / "gen" / "accepted.xyz"
    accepted.parent.mkdir(parents=True)
    accepted.write_text("1\ncomment\nC 0 0 0\n", encoding="utf-8")
    (accepted.parent / "generation_manifest.json").write_text("{}", encoding="utf-8")
    captured = {}

    def fake_search(path, config, out_dir, **kwargs):
        captured["accepted"] = Path(path)
        captured["recompute"] = kwargs.get("recompute")
        return SearchResult(
            status="complete",
            out_dir=Path(out_dir),
            n_conformers=3,
            n_retained=3,
            n_optimized=8,
            n_accepted=8,
            yield_tier="normal",
            thermo_status="complete",
            best_energy={"basis": "g_hf3c_plus_mrrho", "hartree": -76.4},
            wall_s=1.0,
        )

    monkeypatch.setattr(cli, "run_search", fake_search)
    code = cli.main(
        [
            "search",
            "--out",
            str(tmp_path / "search"),
            "--accepted",
            str(accepted),
            "--recompute",
            "thermo",
        ]
    )
    assert code == 0
    assert captured["accepted"] == accepted
    assert captured["recompute"] == "thermo"
    out = capsys.readouterr().out
    assert "search : complete" in out
    assert "best   : -76.40000000 hartree" in out


def _fake_run_root(tmp_path: Path) -> Path:
    root = tmp_path / "run"
    root.mkdir(parents=True)
    (root / "run_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "avgconf_run.v1",
                "stage_class": "all",
                "molecules": [{"molecule_id": "a", "status": "complete"}],
                "n_complete": 1,
                "n_failed": 0,
                "n_waiting": 0,
            }
        ),
        encoding="utf-8",
    )
    (root / "a").mkdir()
    (root / "a" / "molecule_summary.json").write_text(
        json.dumps(
            {
                "molecule": {"molecule_id": "a", "smiles": "CCO"},
                "status": "complete",
                "generation": {"status": "complete", "n_frames": 8, "n_accepted": 8},
                "search": {"status": "complete", "n_conformers": 3},
            }
        ),
        encoding="utf-8",
    )
    (root / "a" / "01_search").mkdir()
    (root / "a" / "01_search" / "search_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "avgconf_search.v1",
                "status": "complete",
                "n_conformers": 3,
                "thermo_status": "complete",
                "best_energy": {"basis": "g_hf3c_plus_mrrho", "hartree": -76.4},
                "evidence": {
                    "conformer_ensemble": {
                        "energy_basis": "hf3c_plus_mrrho",
                        "n_optimized": 8,
                        "n_retained": 3,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return root


def test_status_table_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    root = _fake_run_root(tmp_path)
    assert cli.main(["status", "--out", str(root)]) == 0
    out = capsys.readouterr().out
    assert "1 complete" in out
    assert "a" in out

    assert cli.main(["status", "--out", str(root), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["molecules"][0]["molecule_id"] == "a"
    assert payload["counts"]["complete"] == 1


def test_report_formats(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    root = _fake_run_root(tmp_path)
    assert cli.main(["report", "--out", str(root)]) == 0
    assert "molecule" in capsys.readouterr().out

    assert cli.main(["report", "--out", str(root), "--format", "md"]) == 0
    assert "| molecule |" in capsys.readouterr().out

    assert cli.main(["report", "--out", str(root), "--format", "csv"]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith("molecule,")


def test_doctor_reports_checks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(
        cli,
        "run_checks",
        lambda config: [
            Check("xtb", "ok", "/opt/xtb", required=True),
            Check("orca", "warn", "missing", required=False),
        ],
    )
    assert cli.main(["doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert {item["name"] for item in payload["checks"]} == {"xtb", "orca"}

    monkeypatch.setattr(
        cli, "run_checks", lambda config: [Check("xtb", "fail", "missing", required=True)]
    )
    assert cli.main(["doctor"]) == 1


def test_repeated_config_flags_are_forwarded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first = tmp_path / "first.yaml"
    first.write_text("project: first\n", encoding="utf-8")
    second = tmp_path / "second.yaml"
    second.write_text("project: second\n", encoding="utf-8")
    captured: dict = {}

    class FakeRun:
        status = "complete"

        def as_manifest_entry(self):
            return {"molecule_id": "a", "status": "complete"}

    def fake_run_batch(molecules, config, out_root, **kwargs):
        captured["project"] = config.project
        captured["config_path"] = kwargs.get("config_path")
        return [FakeRun()]

    monkeypatch.setattr(cli, "run_batch", fake_run_batch)
    code = cli.main(
        [
            "--config",
            str(first),
            "--config",
            str(second),
            "run",
            "--input",
            str(_input_file(tmp_path)),
            "--out",
            str(tmp_path / "run"),
        ]
    )
    assert code == 0
    assert captured["project"] == "second"  # later file wins
    assert captured["config_path"] == [str(first), str(second)]
