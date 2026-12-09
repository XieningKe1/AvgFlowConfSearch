"""Atomic file IO and hashing helpers used by every stage.

Every manifest is written through ``.tmp`` + :func:`os.replace`, so a crash can
never leave a half-written completion marker behind.  A ``complete`` flag in a
manifest is the only thing that makes an artifact reusable.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping


def sha256_file(path: Path | None) -> str:
    """Return ``sha256:<hex>`` for a file; empty string when absent."""

    if path is None:
        return ""
    path = Path(path)
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def hash_json(payload: Any) -> str:
    """Canonical ``sha256:`` hash of a JSON-serializable payload."""

    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)
    return path


def atomic_write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    return atomic_write_text(
        path,
        json.dumps(payload, indent=indent, sort_keys=True, ensure_ascii=False) + "\n",
    )


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object; an unreadable file is an empty mapping."""

    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return dict(payload) if isinstance(payload, Mapping) else {}


def write_jsonl_atomic(path: Path, records: Iterable[Mapping[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(dict(record), sort_keys=True) for record in records]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if isinstance(item, Mapping):
                records.append(dict(item))
    except (OSError, ValueError):
        return []
    return records


__all__ = [
    "sha256_file",
    "hash_json",
    "atomic_write_text",
    "atomic_write_json",
    "read_json",
    "write_jsonl_atomic",
    "read_jsonl",
]
