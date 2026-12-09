"""Status and report rendering for a completed (or partial) run root.

Both commands read only on-disk manifests, so they work from a different
machine/session than the one that ran the workflow.  Missing manifests degrade
to ``missing`` rows instead of raising.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from avgconf.manifest import read_json
from avgconf.pipeline import load_run_manifest

__all__ = ["collect_rows", "format_status", "format_report", "report_rows_json"]


def _yield_tier(accepted: int, min_accepted: int, ceiling: int) -> str:
    if accepted < int(min_accepted):
        return "failed"
    if accepted < int(ceiling):
        return "low_yield"
    return "normal"


def collect_rows(out_root: Path) -> list[dict[str, Any]]:
    """Collect per-molecule rows from the run root's manifests."""

    out_root = Path(out_root)
    manifest = load_run_manifest(out_root)
    entries = {
        str(item.get("molecule_id")): dict(item)
        for item in manifest.get("molecules") or ()
        if item.get("molecule_id")
    }
    molecule_ids = sorted(entries) or sorted(
        path.parent.name for path in out_root.glob("*/molecule_summary.json")
    )
    rows: list[dict[str, Any]] = []
    for molecule_id in molecule_ids:
        directory = out_root / molecule_id
        summary = read_json(directory / "molecule_summary.json")
        search_manifest = read_json(directory / "01_search" / "search_manifest.json")
        generation_manifest = read_json(
            directory / "00_generate" / "generation_manifest.json"
        )
        generation = dict(summary.get("generation") or {})
        if not generation and generation_manifest:
            accepted = int(generation_manifest.get("n_accepted") or 0)
            generation = {
                "status": "complete" if generation_manifest.get("complete") else "failed",
                "n_frames": int(generation_manifest.get("n_frames") or 0),
                "n_accepted": accepted,
                "yield_tier": _yield_tier(accepted, 256, 512),
            }
        search = dict(summary.get("search") or {})
        ensemble = dict((search_manifest.get("evidence") or {}).get("conformer_ensemble") or {})
        rows.append(
            {
                "molecule_id": molecule_id,
                "status": str(
                    summary.get("status")
                    or entries.get(molecule_id, {}).get("status")
                    or "missing"
                ),
                "generation_status": str(generation.get("status") or "missing"),
                "n_frames": int(generation.get("n_frames") or 0),
                "n_accepted": int(generation.get("n_accepted") or 0),
                "yield_tier": (
                    "-"
                    if generation.get("status") == "skipped"
                    else str(
                        generation.get("yield_tier")
                        or entries.get(molecule_id, {}).get("yield_tier")
                        or "-"
                    )
                ),
                "search_status": str(
                    search.get("status")
                    or search_manifest.get("status")
                    or "missing"
                ),
                "n_conformers": int(
                    search_manifest.get("n_conformers")
                    or search.get("n_conformers")
                    or 0
                ),
                "n_optimized": int(
                    ensemble.get("n_optimized") or search.get("n_optimized") or 0
                ),
                "n_retained": int(
                    ensemble.get("n_retained") or search.get("n_retained") or 0
                ),
                "thermo_status": str(
                    search_manifest.get("thermo_status")
                    or search.get("thermo_status")
                    or "skipped"
                ),
                "energy_basis": str(ensemble.get("energy_basis") or "-"),
                "best_energy": dict(search_manifest.get("best_energy") or {}),
                "wall_s": float(
                    search_manifest.get("wall_s") or search.get("wall_s") or 0.0
                ),
                "error": summary.get("error")
                or entries.get(molecule_id, {}).get("error"),
            }
        )
    return rows


def _best_energy_text(row: dict[str, Any]) -> str:
    energy = row.get("best_energy") or {}
    value = energy.get("hartree")
    if value is None:
        return "-"
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return "-"


def _counts(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {
        "complete": sum(1 for row in rows if row["status"] == "complete"),
        "failed": sum(1 for row in rows if row["status"] in {"failed", "partial"}),
        "waiting": sum(1 for row in rows if row["status"] == "waiting"),
        "skipped": sum(1 for row in rows if row["status"] == "skipped"),
    }


def format_status(out_root: Path, rows: Sequence[dict[str, Any]] | None = None) -> str:
    """Plain-text status table."""

    rows = list(rows if rows is not None else collect_rows(out_root))
    counts = _counts(rows)
    lines = [
        f"run root : {Path(out_root)}",
        "status   : "
        f"{counts['complete']} complete, {counts['failed']} failed/partial, "
        f"{counts['waiting']} waiting, {counts['skipped']} skipped",
    ]
    if not rows:
        lines.append("(no molecules recorded)")
        return "\n".join(lines)
    header = (
        f"{'molecule':<24} {'status':<10} {'gen':<9} {'frames':>7} "
        f"{'accepted':>8} {'yield':<9} {'search':<9} {'confs':>6} "
        f"{'thermo':<10} {'best_E(hartree)':>17}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for row in rows:
        lines.append(
            f"{row['molecule_id']:<24} {row['status']:<10} "
            f"{row['generation_status']:<9} {row['n_frames']:>7} "
            f"{row['n_accepted']:>8} {row['yield_tier']:<9} "
            f"{row['search_status']:<9} {row['n_conformers']:>6} "
            f"{row['thermo_status']:<10} {_best_energy_text(row):>17}"
        )
        if row.get("error"):
            lines.append(f"  ! {row['error']}")
    return "\n".join(lines)


def format_report(
    out_root: Path,
    *,
    fmt: str = "text",
    rows: Sequence[dict[str, Any]] | None = None,
    molecule_ids: Sequence[str] | None = None,
) -> str:
    """Render a run report as text, Markdown or CSV."""

    rows = list(rows if rows is not None else collect_rows(out_root))
    if molecule_ids:
        wanted = set(molecule_ids)
        rows = [row for row in rows if row["molecule_id"] in wanted]
    fmt = str(fmt or "text").strip().lower()
    if fmt == "text":
        return format_status(out_root, rows)
    columns = [
        ("molecule_id", "molecule"),
        ("status", "status"),
        ("generation_status", "generation"),
        ("n_frames", "frames"),
        ("n_accepted", "accepted"),
        ("yield_tier", "yield_tier"),
        ("search_status", "search"),
        ("n_optimized", "optimized"),
        ("n_retained", "basins"),
        ("n_conformers", "conformers"),
        ("thermo_status", "thermo"),
        ("energy_basis", "energy_basis"),
        ("best_energy", "best_energy_hartree"),
        ("wall_s", "wall_s"),
    ]
    if fmt == "csv":
        lines = [",".join(label for _, label in columns)]
        for row in rows:
            values = []
            for key, _label in columns:
                value = row.get(key)
                if key == "best_energy":
                    energy = value or {}
                    value = energy.get("hartree")
                    value = "" if value is None else f"{float(value):.8f}"
                elif key == "wall_s":
                    value = f"{float(value or 0.0):.1f}"
                values.append(str(value if value is not None else "").replace(",", ";"))
            lines.append(",".join(values))
        return "\n".join(lines)
    if fmt == "md":
        lines = ["# Conformer-search run report", ""]
        counts = _counts(rows)
        lines.append(
            f"- run root: `{Path(out_root)}`\n"
            f"- complete: {counts['complete']} / failed-or-partial: {counts['failed']}"
            f" / waiting: {counts['waiting']} / skipped: {counts['skipped']}"
        )
        lines.append("")
        lines.append("| " + " | ".join(label for _, label in columns) + " |")
        lines.append("|" + "|".join("---" for _ in columns) + "|")
        for row in rows:
            cells = []
            for key, _label in columns:
                value = row.get(key)
                if key == "best_energy":
                    value = _best_energy_text(row)
                elif key == "wall_s":
                    value = f"{float(value or 0.0):.0f}"
                cells.append(str(value if value is not None else "-"))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)
    raise ValueError(f"unsupported report format {fmt!r}; expected text, md or csv")


def report_rows_json(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {"molecules": list(rows), "counts": _counts(rows)}
