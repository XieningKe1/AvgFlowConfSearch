"""Static preflight for the GPU generation stage.

The actual generation runs inside the AvgFlow virtual environment and is reached
only through a subprocess.  This module is the last place where every *static*
mistake is caught in the main environment, before an expensive GPU run starts:

* AvgFlow is enabled and its repo / python / checkpoint / generation config
  exist on disk;
* the isomeric SMILES parses in RDKit, is a single fragment, and its ``AddHs``
  atom count stays below the model limit;
* every element is in the AvgFlow ``dataset=drugs`` element table (anything
  else fails inside the model with an opaque ``KeyError``);
* the stereo target set can be stated unambiguously, because the raw gate will
  enforce exactly those targets later;
* optionally, a CUDA device is visible (``nvidia-smi -L``, never jax).

Nothing here imports jax: the preflight also has to work on the CPU-only
machine that only orchestrates the run.  Every failure raises
:class:`avgconf.errors.PreflightError` with a stable lowercase ``code`` so a
batch report can classify it without parsing prose.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from avgconf.config import Config
from avgconf.errors import PreflightError
from avgconf.manifest import sha256_file
from avgconf.molecule import MoleculeSpec

__all__ = [
    "AVGFLOW_ELEMENTS",
    "PreflightReport",
    "expected_symbols",
    "preflight_molecule",
]

#: AvgFlow ``dataset=drugs`` element table (its ``data_utils.py``).  The model
#: builds per-element input features from this fixed list; an element outside
#: it raises deep inside the loader, so it is rejected here instead.  Keep this
#: list byte-for-byte in sync with ``scripts/avgflow_generate.py``.
AVGFLOW_ELEMENTS: frozenset[str] = frozenset(
    {
        "H", "Li", "B", "C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S",
        "Cl", "K", "Ca", "V", "Cr", "Mn", "Cu", "Zn", "Ga", "Ge", "As", "Se",
        "Br", "Ag", "In", "Sb", "I", "Gd", "Pt", "Au", "Hg", "Bi",
    }
)


@dataclass
class PreflightReport:
    """Everything the generation stage learned about one molecule statically."""

    molecule_id: str
    smiles: str
    natoms: int
    symbols: tuple[str, ...]
    n_heavy: int
    checkpoint_sha256: str
    generation_config_sha256: str | None
    n_centres: int
    n_ez_bonds: int
    warnings: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Path and SMILES checks
# ---------------------------------------------------------------------------


def _check_avgflow_paths(
    config: Config, *, require_avgflow: bool, warnings: list[str]
) -> None:
    """Validate ``avgflow.*`` paths; raise ``PreflightError`` on the first gap."""

    avgflow = config.avgflow
    if not require_avgflow:
        if not avgflow.enabled:
            warnings.append("avgflow_disabled")
        return
    if not avgflow.enabled:
        raise PreflightError(
            "avgflow.enabled is false: the GPU generation stage is disabled",
            code="avgflow_disabled",
            extra={"field": "avgflow.enabled"},
        )
    for label, path in (
        ("repo", avgflow.repo),
        ("python", avgflow.python),
        ("checkpoint", avgflow.checkpoint),
    ):
        if path is None:
            raise PreflightError(
                f"avgflow.{label} is not configured",
                code=f"{label}_missing",
                extra={"field": f"avgflow.{label}"},
            )
        if not Path(path).exists():
            raise PreflightError(
                f"avgflow.{label} does not exist: {path}",
                code=f"{label}_missing",
                extra={"field": f"avgflow.{label}", "path": str(path)},
            )
    if avgflow.generation_config is None:
        # The launcher then falls back to the checkpoint's own architecture
        # defaults; that is legal, but a pinned generation config is the
        # reproducible choice, so surface it as a warning, not a failure.
        warnings.append("generation_config_unset")
    elif not Path(avgflow.generation_config).is_file():
        raise PreflightError(
            f"avgflow.generation_config does not exist: {avgflow.generation_config}",
            code="generation_config_missing",
            extra={
                "field": "avgflow.generation_config",
                "path": str(avgflow.generation_config),
            },
        )


def _rdkit():
    try:
        from rdkit import Chem
    except ImportError as exc:  # pragma: no cover - rdkit is a hard dependency
        raise PreflightError(
            "rdkit is not installed; the workflow cannot inspect the molecule",
            code="rdkit_missing",
        ) from exc
    return Chem


def expected_symbols(smiles: str) -> tuple[str, ...]:
    """The AvgFlow output atom order for ``smiles``.

    AvgFlow emits ``Chem.AddHs(Chem.MolFromSmiles(smiles))`` order: heavy atoms
    in SMILES parse order, hydrogens appended.  Nothing downstream permutes
    coordinates, so a mismatch here is a hard error rather than a hint.
    """

    Chem = _rdkit()
    text = str(smiles or "").strip()
    if not text:
        raise PreflightError("molecule has no SMILES", code="missing_smiles")
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        raise PreflightError(
            f"RDKit cannot parse SMILES {text!r}", code="invalid_smiles"
        )
    if len(Chem.GetMolFrags(molecule)) > 1:
        raise PreflightError(
            "the workflow expects one molecule per SMILES; the input has multiple "
            "fragments",
            code="multi_fragment",
        )
    return tuple(atom.GetSymbol() for atom in Chem.AddHs(molecule).GetAtoms())


def _stereo_targets(smiles: str, config: Config):
    """Build the stereo targets the raw gate will enforce.

    Imported lazily: the stereo gate is a separate, RDKit-heavy module and this
    keeps the static path/SMILES checks importable on their own.
    """

    from avgconf.stereo import StereoError, extract_stereo_targets

    stereo = config.generation.stereo
    try:
        return extract_stereo_targets(
            smiles,
            require_explicit=bool(stereo.require_explicit),
            exclude_nitrogen_centres=bool(stereo.exclude_nitrogen_centres),
        )
    except StereoError as exc:
        raise PreflightError(
            f"the target stereochemistry cannot be enforced: {exc}",
            code=f"stereo_{exc.code}",
            extra={"stereo_code": str(exc.code)},
        ) from exc


def _check_gpu() -> None:
    """Fail unless ``nvidia-smi -L`` lists at least one device (no jax import)."""

    try:
        completed = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise PreflightError(
            "nvidia-smi not found: no NVIDIA driver in this environment",
            code="no_gpu",
        ) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise PreflightError(
            f"nvidia-smi could not be run: {exc}", code="no_gpu"
        ) from exc
    devices = [
        line
        for line in (completed.stdout or "").splitlines()
        if line.strip().lower().startswith("gpu")
    ]
    if completed.returncode != 0 or not devices:
        raise PreflightError(
            "nvidia-smi reports no usable CUDA device",
            code="no_gpu",
            extra={"returncode": completed.returncode},
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def preflight_molecule(
    spec: MoleculeSpec,
    config: Config,
    *,
    require_avgflow: bool = True,
    check_gpu: bool = False,
) -> PreflightReport:
    """Validate one molecule for the GPU generation stage.

    ``require_avgflow=False`` is the CPU-only variant (used by status/report
    style callers): the SMILES, atom count, element table and stereo targets are
    still checked, but a disabled/unconfigured AvgFlow is only a warning.

    ``check_gpu=True`` additionally requires a visible CUDA device.  The
    generation job itself does not need this check -- the launcher reports exit
    code 10 when jax cannot see a GPU -- but ``doctor`` style commands do.
    """

    smiles = str(spec.smiles or "").strip()
    warnings: list[str] = []
    _check_avgflow_paths(config, require_avgflow=require_avgflow, warnings=warnings)

    symbols = expected_symbols(smiles)
    natoms = len(symbols)
    limit = int(config.avgflow.max_atoms_exclusive)
    if natoms >= limit:
        raise PreflightError(
            f"AddHs atom count {natoms} is not below the AvgFlow limit {limit}",
            code="natoms_exceeds_limit",
            extra={"natoms": natoms, "max_atoms_exclusive": limit},
        )
    unknown = sorted({symbol for symbol in symbols if symbol not in AVGFLOW_ELEMENTS})
    if unknown:
        raise PreflightError(
            f"elements outside the AvgFlow table: {', '.join(unknown)}",
            code="element_not_supported",
            extra={"elements": unknown},
        )

    targets = _stereo_targets(smiles, config)
    if tuple(str(item) for item in targets.symbols) != symbols:
        raise PreflightError(
            "the stereo target atom order disagrees with AddHs(SMILES)",
            code="stereo_atom_order",
            extra={"natoms": natoms, "stereo_natoms": len(targets.symbols)},
        )
    n_centres = len(targets.tetrahedral)
    n_ez_bonds = len(targets.ez_bonds)
    if not targets.centres:
        warnings.append("no_stereo_targets")

    checkpoint = config.avgflow.checkpoint
    generation_config = config.avgflow.generation_config
    checkpoint_sha256 = sha256_file(checkpoint) if checkpoint is not None else ""
    generation_config_sha256 = (
        sha256_file(generation_config)
        if generation_config is not None and Path(generation_config).is_file()
        else None
    )

    if check_gpu:
        _check_gpu()

    return PreflightReport(
        molecule_id=str(spec.molecule_id),
        smiles=smiles,
        natoms=natoms,
        symbols=symbols,
        n_heavy=sum(1 for symbol in symbols if symbol != "H"),
        checkpoint_sha256=checkpoint_sha256,
        generation_config_sha256=generation_config_sha256,
        n_centres=n_centres,
        n_ez_bonds=n_ez_bonds,
        warnings=tuple(warnings),
    )
