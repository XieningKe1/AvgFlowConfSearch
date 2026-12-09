"""``avgconf`` command-line interface.

Subcommands mirror the two-stage split of the workflow:

``run``       generate (GPU) then refine (CPU), all molecules in one run root
``generate``  GPU seed-bank generation only
``search``    CPU refinement only (from a run root or one ``accepted.xyz``)
``status``    per-molecule status table from on-disk manifests
``report``    text / Markdown / CSV run report
``doctor``    environment and engine-path checks
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

from avgconf import __version__
from avgconf.config import Config, ConfigError, load_configs
from avgconf.doctor import checks_as_dict, format_checks, run_checks
from avgconf.errors import ConfSearchError
from avgconf.molecule import (
    MoleculeInputError,
    MoleculeSpec,
    load_molecules,
    single_molecule,
)
from avgconf.pipeline import (
    RECOMPUTE_SCOPES,
    STAGE_CLASSES,
    discover_molecules,
    load_run_manifest,
    run_batch,
)
from avgconf.report import collect_rows, format_report, format_status, report_rows_json
from avgconf.search import run_search

__all__ = ["main", "build_parser"]

logger = logging.getLogger("avgconf")


def _add_common(parser: argparse.ArgumentParser, *, suppressed: bool) -> None:
    default = argparse.SUPPRESS if suppressed else None
    parser.add_argument(
        "--config",
        action="append",
        default=default,
        metavar="FILE",
        help=(
            "configuration file deep-merged over configs/default.yaml; may be "
            "repeated, later files win"
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=default if suppressed else False,
        help="enable debug logging",
    )


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    _add_common(common, suppressed=True)

    parser = argparse.ArgumentParser(
        prog="avgconf",
        description=(
            "AvgFlow conformer search: GPU stereo-gated generation followed by "
            "GFN2-xTB / HF-3c refinement"
        ),
    )
    _add_common(parser, suppressed=False)
    parser.add_argument(
        "--version", action="version", version=f"avgconf {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    run = sub.add_parser(
        "run",
        parents=[common],
        help="generate then refine every molecule of an input file",
        description="Run both stages: all GPU generation first, then all CPU refinement.",
    )
    _add_input_group(run)
    run.add_argument("--out", required=True, metavar="RUN_DIR")
    run.add_argument("--class", dest="stage_class", choices=STAGE_CLASSES, default="all")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--recompute", choices=RECOMPUTE_SCOPES, default="none")
    run.add_argument("--limit", type=int, default=None, metavar="N")
    run.add_argument("--json", action="store_true")

    generate = sub.add_parser(
        "generate",
        parents=[common],
        help="run the GPU seed-bank generation stage",
    )
    _add_input_group(generate)
    generate.add_argument("--out", required=True, metavar="RUN_DIR")
    generate.add_argument("--dry-run", action="store_true")
    generate.add_argument(
        "--recompute", choices=("none", "generate", "all"), default="none"
    )
    generate.add_argument("--limit", type=int, default=None, metavar="N")
    generate.add_argument("--json", action="store_true")

    search = sub.add_parser(
        "search",
        parents=[common],
        help="run the CPU refinement stage",
        description=(
            "Consume a generation asset.  With --accepted, refine one ensemble; "
            "otherwise refine every complete molecule under --out."
        ),
    )
    search.add_argument("--out", required=True, metavar="DIR")
    search.add_argument(
        "--accepted",
        default=None,
        metavar="XYZ",
        help="one generation accepted.xyz (single-molecule mode)",
    )
    search.add_argument(
        "--generate-manifest",
        default=None,
        metavar="FILE",
        help="generation_manifest.json that describes --accepted",
    )
    search.add_argument(
        "--input",
        default=None,
        metavar="FILE",
        help="molecule list (defaults to discovery under --out)",
    )
    search.add_argument("--molecule-id", default=None, metavar="ID")
    search.add_argument("--smiles", default=None, help="single-molecule SMILES")
    search.add_argument("--charge", type=int, default=0)
    search.add_argument("--multiplicity", type=int, default=1)
    search.add_argument("--recompute", choices=RECOMPUTE_SCOPES, default="none")
    search.add_argument("--dry-run", action="store_true")
    search.add_argument("--json", action="store_true")

    status = sub.add_parser(
        "status", parents=[common], help="print the per-molecule status table"
    )
    status.add_argument("--out", required=True, metavar="RUN_DIR")
    status.add_argument("--molecule-id", default=None, metavar="ID")
    status.add_argument("--json", action="store_true")

    report = sub.add_parser(
        "report", parents=[common], help="render a run report (text/markdown/csv)"
    )
    report.add_argument("--out", required=True, metavar="RUN_DIR")
    report.add_argument("--format", choices=("text", "md", "csv"), default="text")
    report.add_argument("--molecule-id", default=None, metavar="ID")
    report.add_argument("--json", action="store_true")

    doctor = sub.add_parser(
        "doctor", parents=[common], help="check configured engines and the GPU"
    )
    doctor.add_argument("--json", action="store_true")

    return parser


def _add_input_group(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", metavar="FILE", help="molecule list (YAML or JSON)")
    group.add_argument("--smiles", help="single-molecule isomeric SMILES")
    parser.add_argument("--molecule-id", default=None, metavar="ID")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)


def _load_input(args: argparse.Namespace) -> list[MoleculeSpec]:
    if getattr(args, "smiles", None):
        return [
            single_molecule(
                str(args.smiles),
                molecule_id=str(args.molecule_id or "mol"),
                charge=int(getattr(args, "charge", 0) or 0),
                multiplicity=int(getattr(args, "multiplicity", 1) or 1),
            )
        ]
    path = getattr(args, "input", None)
    if not path:
        raise MoleculeInputError("either --input or --smiles is required")
    return load_molecules(Path(path))


def _config_paths(args: argparse.Namespace) -> list[str] | None:
    value = getattr(args, "config", None)
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def _load_config(args: argparse.Namespace) -> Config:
    return load_configs(_config_paths(args))


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    logging.getLogger("rdkit").setLevel(logging.ERROR)


def _print_batch(out_root: Path, *, as_json: bool) -> int:
    rows = collect_rows(out_root)
    if as_json:
        payload = report_rows_json(rows)
        payload["run_manifest"] = load_run_manifest(out_root)
        print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))
    else:
        print(format_status(out_root, rows))
    failed = sum(1 for row in rows if row["status"] in {"failed", "partial", "waiting"})
    return 1 if failed else 0


def _exit_code_for_status(statuses: Sequence[str]) -> int:
    return 0 if all(status in {"complete", "skipped"} for status in statuses) else 1


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def _handle_run(args: argparse.Namespace) -> int:
    config = _load_config(args)
    molecules = _load_input(args)
    runs = run_batch(
        molecules,
        config,
        Path(args.out),
        stage_class=str(args.stage_class),
        dry_run=bool(args.dry_run),
        recompute=str(args.recompute),
        limit=args.limit,
        config_path=_config_paths(args),
    )
    code = _exit_code_for_status([run.status for run in runs])
    if args.json:
        print(
            json.dumps(
                {
                    "out": str(Path(args.out)),
                    "molecules": [run.as_manifest_entry() for run in runs],
                    "exit_code": code,
                },
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    else:
        print(format_status(Path(args.out)))
    return code


def _handle_generate(args: argparse.Namespace) -> int:
    config = _load_config(args)
    molecules = _load_input(args)
    runs = run_batch(
        molecules,
        config,
        Path(args.out),
        stage_class="gpu",
        dry_run=bool(args.dry_run),
        recompute=str(args.recompute),
        limit=args.limit,
        config_path=_config_paths(args),
    )
    return _finish_batch(args, runs)


def _finish_batch(args: argparse.Namespace, runs: Sequence[Any]) -> int:
    code = _exit_code_for_status([run.status for run in runs])
    if args.json:
        print(
            json.dumps(
                {
                    "out": str(Path(args.out)),
                    "molecules": [run.as_manifest_entry() for run in runs],
                    "exit_code": code,
                },
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    else:
        print(format_status(Path(args.out)))
    return code


def _handle_search(args: argparse.Namespace) -> int:
    config = _load_config(args)

    if args.accepted:
        accepted = Path(args.accepted)
        molecule: MoleculeSpec | None = None
        if args.smiles:
            molecule = single_molecule(
                str(args.smiles),
                molecule_id=str(args.molecule_id or accepted.parent.name or "mol"),
                charge=int(args.charge),
                multiplicity=int(args.multiplicity),
            )
        elif args.input:
            wanted = str(args.molecule_id or "")
            candidates = load_molecules(Path(args.input))
            if wanted:
                candidates = [item for item in candidates if item.molecule_id == wanted]
            if not candidates:
                raise MoleculeInputError(
                    f"molecule {wanted!r} not found in {args.input}"
                )
            molecule = candidates[0]
        result = run_search(
            accepted,
            config,
            Path(args.out),
            generated_manifest=(
                Path(args.generate_manifest) if args.generate_manifest else None
            ),
            molecule=molecule,
            recompute=str(args.recompute),
            dry_run=bool(args.dry_run),
        )
        if args.json:
            print(json.dumps(result.as_summary(), indent=2, ensure_ascii=False, sort_keys=True))
        else:
            _print_search_result(result)
        return 0 if result.status in {"complete", "skipped"} else 1

    out_root = Path(args.out)
    if args.input:
        molecules = load_molecules(Path(args.input))
    else:
        molecules = discover_molecules(out_root)
    if args.molecule_id:
        wanted = str(args.molecule_id)
        molecules = [item for item in molecules if item.molecule_id == wanted]
    if args.smiles:
        molecules = [
            single_molecule(
                str(args.smiles),
                molecule_id=str(args.molecule_id or "mol"),
                charge=int(args.charge),
                multiplicity=int(args.multiplicity),
            )
        ]
    if not molecules:
        raise MoleculeInputError(
            f"no molecules to refine under {out_root}; pass --input or --accepted"
        )
    runs = run_batch(
        molecules,
        config,
        out_root,
        stage_class="cpu",
        dry_run=bool(args.dry_run),
        recompute=str(args.recompute),
        config_path=_config_paths(args),
    )
    return _finish_batch(args, runs)


def _print_search_result(result: Any) -> None:
    print(f"search : {result.status}")
    if result.error:
        print(f"error  : {result.failure_type}: {result.error}")
    print(f"out    : {result.out_dir}")
    print(f"accepted: {result.n_accepted} | optimized: {result.n_optimized} | "
          f"conformers: {result.n_conformers} | basins: {result.n_retained}")
    print(f"yield  : {result.yield_tier} | thermo: {result.thermo_status}")
    energy = result.best_energy or {}
    if energy.get("hartree") is not None:
        print(
            f"best   : {float(energy['hartree']):.8f} hartree "
            f"({energy.get('basis')}, {energy.get('conf_id')})"
        )
    print(f"wall   : {result.wall_s:.1f} s")


def _handle_status(args: argparse.Namespace) -> int:
    _load_config(args)  # config errors should fail loudly even for read-only views
    rows = collect_rows(Path(args.out))
    if args.molecule_id:
        rows = [row for row in rows if row["molecule_id"] == args.molecule_id]
    if args.json:
        print(json.dumps(report_rows_json(rows), indent=2, ensure_ascii=False, sort_keys=True))
    else:
        print(format_status(Path(args.out), rows))
    return 0


def _handle_report(args: argparse.Namespace) -> int:
    _load_config(args)
    rows = collect_rows(Path(args.out))
    if args.molecule_id:
        rows = [row for row in rows if row["molecule_id"] == args.molecule_id]
    if args.json:
        print(json.dumps(report_rows_json(rows), indent=2, ensure_ascii=False, sort_keys=True))
    else:
        print(
            format_report(
                Path(args.out),
                fmt=str(args.format),
                rows=rows,
                molecule_ids=[args.molecule_id] if args.molecule_id else None,
            )
        )
    return 0


def _handle_doctor(args: argparse.Namespace) -> int:
    config = _load_config(args)
    checks = run_checks(config)
    if args.json:
        payload = checks_as_dict(checks)
        payload["config"] = _config_paths(args) or []
        print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))
        return 0 if payload["ok"] else 1
    print(format_checks(checks))
    return 0 if checks_as_dict(checks)["ok"] else 1


_HANDLERS = {
    "run": _handle_run,
    "generate": _handle_generate,
    "search": _handle_search,
    "status": _handle_status,
    "report": _handle_report,
    "doctor": _handle_doctor,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(bool(getattr(args, "verbose", False)))
    handler = _HANDLERS[str(args.command)]
    try:
        return handler(args)
    except (ConfigError, MoleculeInputError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ConfSearchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
