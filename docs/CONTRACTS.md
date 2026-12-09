# Interface Contracts (development edition)

> English | [简体中文](CONTRACTS.zh-CN.md)

This document is the **hard interface** used while the project was split across
parallel workstreams: function signatures, file artifacts and manifest/evidence
fields were frozen before implementation. Changing an interface requires
changing this document at the same time. Scientific logic is governed by
[WORKFLOW.md](WORKFLOW.md); all numerical parameters come from
`configs/default.yaml` (never hardcoded in code).

## Package structure

```text
avgconf/
  __init__.py
  errors.py          # frozen: ConfSearchError / PreflightError / GenerationError / SearchError
  manifest.py        # frozen: sha256_file / hash_json / atomic_write_json / read_json / write_jsonl_atomic / read_jsonl
  xyz.py             # frozen: Frame / read_frames / write_frames / count_frames / relative_energies_kcal / write_energy_table
  config.py          # frozen: load_config() -> Config (dataclass tree, see file)
  molecule.py        # frozen: MoleculeSpec / load_molecules
  preflight.py       # static GPU preflight (no jax)
  generate.py        # GPU job orchestration (subprocess to scripts/avgflow_generate.py)
  stereo.py          # stereo gate (ported from RPH utils/stereo_filter.py, logic unchanged)
  ensemble.py        # dedup / energy window / ranking (ported from RPH utils/conformer_ensemble.py)
  thermo.py          # HF-3c + mRRHO aggregation (ported from RPH utils/thermo_ensemble.py)
  qc/
    __init__.py
    xtb.py           # GFN2 opt / --bhess --enso subprocess wrapper
    orca.py          # HF-3c single-point wrapper
  search.py          # CPU job orchestration (stereo -> opt -> post-opt -> dedup -> 6 kcal -> thermo)
  pipeline.py        # batch orchestration (generate -> search, --class, --recompute)
  report.py          # status/report reads manifests
  cli.py             # argparse entry point
scripts/
  avgflow_generate.py  # the only jax/flax importer; runs inside the avgflow venv
```

## Ownership and write scopes (parallel development)

| Owner | Files |
|---|---|
| chemistry-core | `avgconf/stereo.py`, `avgconf/ensemble.py`, `avgconf/thermo.py`, `tests/test_stereo*.py`, `tests/test_ensemble.py`, `tests/test_thermo.py` |
| qc-runners | `avgconf/qc/__init__.py`, `avgconf/qc/xtb.py`, `avgconf/qc/orca.py`, `tests/test_qc_xtb.py`, `tests/test_qc_orca.py` |
| gpu-generation | `avgconf/preflight.py`, `avgconf/generate.py`, `scripts/avgflow_generate.py`, `tests/test_preflight.py`, `tests/test_generate.py` |
| lead | `avgconf/{errors,manifest,xyz,config,molecule}.py`, `search.py`, `pipeline.py`, `report.py`, `cli.py`, integration tests, README/docs wrap-up |

Only write files in your own scope; send cross-scope requests to the lead. All
modules may use `from avgconf.errors import ...`,
`from avgconf.manifest import ...`, `from avgconf.xyz import ...`,
`from avgconf.config import ...`.

## Frozen point 1: `avgconf/stereo.py` (port)

Source: `~/RPH/rph_core/utils/stereo_filter.py` (788 lines). Requirements:

- keep the full public API and behaviour: `StereoError`, `StereoCenter`,
  `StereoTargets`, `StereoFrame`, `StereoPass`, `RawFrame`, `read_xyz_frames`,
  `write_xyz_frames_atomic`, `extract_stereo_targets`, `evaluate_frame`,
  `filter_raw_frames`, `filter_post_opt_frames`.
- **do not change the scientific logic**: `AssignStereochemistryFrom3D` +
  `AssignStereochemistry(cleanIt=True, force=True)`; global-mirror rescue writes
  mirrored coordinates; E/Z uses the same label set; a defined N centre ->
  `StereoError`; ambiguous chirality -> `StereoError`; `post_opt` does no mirror
  rescue.
- remove RPH/V5/F2-specific narrative from docstrings, keeping the scientific
  explanation and contract description.
- do not import RPH; only numpy + rdkit + the standard library are needed.
- port `~/RPH/tests/test_v5_stereo_filter.py` (191 lines) to
  `tests/test_stereo_filter.py`, changing imports only.

## Frozen point 2: `avgconf/ensemble.py` (port)

Source: `~/RPH/rph_core/utils/conformer_ensemble.py` (555 lines). Keep:

- `XyzEnsembleFrame`, `OptimizedConformer`, `Basin`, `CandidateSelection`,
  `SymmetryAwareRmsd`, `read_ensemble_frames`, `write_ensemble_frames`,
  `write_energy_table`, `relative_energies_kcal`, `select_candidates`,
  `geometry_rule_hit`, `reaction_center_angle`, `count_geometry_hits`,
  `DEFAULT_GEOMETRY_RULE`, `HARTREE_TO_KCAL`.
- deduplication must be **symmetry-aware heavy-atom GetBestRMS,
  energy-ascending greedy, 0.5 Å**; the window applies to unique basins first
  and truncates afterwards; `basins` records all unique basins
  (`n_unique_basins` is independent of the cap).
- do not import RPH; only numpy + rdkit are needed.
- port `~/RPH/tests/test_v5_conformer_ensemble.py` (227 lines) to
  `tests/test_ensemble.py`, changing imports only.

## Frozen point 3: `avgconf/thermo.py` (port)

Source: `~/RPH/rph_core/utils/thermo_ensemble.py` (609 lines). Keep:

- `ThermoOptions`, `ThermoCandidate`, `ThermoRecord`, `ThermoEnsemble`,
  `select_thermo_pool`, `run_thermo_ensemble`, `write_thermo_artifacts`.
- `top100` + hit-count guard -> `all_escalated`; `G = E_HF3c + G_RRHO`;
  Boltzmann populations; keep only successful G frames; `thermo_status`
  complete/incomplete; successful G frames < `min_retained` -> `ok=False`.
- dependencies become `from avgconf.manifest import atomic_write_json`,
  `from avgconf.ensemble import ...`.
- port `~/RPH/tests/test_v5_thermo_ensemble.py` (337 lines) to
  `tests/test_thermo.py`, changing imports only; delete or rewrite any
  assertion that depends on `rph_core.utils.json_io`.

## Frozen point 4: `avgconf/qc/xtb.py`

```python
@dataclass
class XtbOptResult:
    success: bool
    energy_hartree: float | None
    coords: np.ndarray | None          # (natoms, 3) optimised coordinates
    symbols: tuple[str, ...]
    output_xyz: Path | None            # <out_dir>/xtbopt.xyz
    log_path: Path | None              # <out_dir>/xtb.out
    returncode: int | None
    error: str | None
    attempts: int
    wall_s: float

def optimize(
    input_xyz: Path, out_dir: Path, *,
    binary: Path, charge: int = 0, multiplicity: int = 1,
    opt_level: str = "normal", cycles: int | None = None,
    nproc: int = 1, gfn_level: int = 2, solvent: str | None = None,
    timeout: float | None = 600.0, env: Mapping[str, str] | None = None,
) -> XtbOptResult

@dataclass
class XtbThermoResult:
    success: bool
    g_rrho_hartree: float | None
    electronic_energy_hartree: float | None
    total_free_energy_hartree: float | None
    ledger_residual_hartree: float | None
    temperature_k: float
    n_imag: int | None
    zpve: float | None
    h_total: float | None
    enso_json: Path | None
    log_path: Path | None
    returncode: int | None
    error: str | None
    wall_s: float

def enso_thermo(
    input_xyz: Path, out_dir: Path, *,
    binary: Path, charge: int = 0, multiplicity: int = 1,
    temperature_k: float = 298.15, sthr: float = 50.0, imagthr: float = -100.0,
    nproc: int = 1, gfn_level: int = 2, bhess_level: str = "normal",
    solvent: str | None = None, max_scc_iterations: int | None = None,
    timeout: float | None = 900.0, omp_stacksize: str | None = None,
    omp_max_active_levels: int | None = 1,
    ledger_tolerance_hartree: float = 1.0e-7,
    env: Mapping[str, str] | None = None,
) -> XtbThermoResult
```

The commands must match RPH verbatim (see `~/RPH/rph_core/utils/xtb_runner.py:optimize`
and `~/RPH/rph_core/steps/conformer_search/xtb_thermo.py:run_xtb_enso`):

- opt: `xtb in.xyz --opt [level] [--cycles N] -P nproc --chrg q [--uhf u] [--gfn 2 --alpb solvent]`,
  cwd = a per-conformer directory; the energy is parsed from the first float on
  the second line of `xtbopt.xyz`.
- enso: write `xcontrol` (`$thermo temp/sthr/imagthr` + `$symmetry maxat=1000` +
  `$end`), convert xyz -> `.coord` (Angstrom -> Bohr), command
  `xtb enso_input.coord --gfn 2 --bhess normal --enso --chrg q --uhf u --parallel n -I xcontrol`;
  parse `G(T)` / `energy` / `free energy` / `number of imags` from
  `xtb_enso.json`, and verify `|free energy - energy - G(T)| <= 1e-7`.
  `OMP_STACKSIZE` is removed by default (do not inherit it when None).
- failure is data, not an exception: return `success=False` + `error`; the same
  applies to timeouts.

## Frozen point 5: `avgconf/qc/orca.py`

```python
@dataclass
class OrcaResult:
    success: bool
    energy_hartree: float | None
    output_file: Path | None
    returncode: int | None
    timed_out: bool
    error: str | None
    version: str | None
    wall_s: float

def single_point(
    input_xyz: Path, out_dir: Path, *,
    binary: Path, method: str = "HF-3c",
    charge: int = 0, multiplicity: int = 1,
    nprocs: int = 1, maxcore_mb: int | None = None,
    extra_route: str = "", timeout: float | None = 900.0,
    ld_library_path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> OrcaResult
```

- input: `<out_dir>/sp.inp`, containing
  ```
  ! HF-3c
  %maxcore <mb>
  %pal nprocs <n> end
  * xyz <charge> <spin>
  <coordinate lines>
  *
  ```
  (when `method` is `HF-3c`, no basis is appended; `extra_route` is appended
  verbatim to the end of the `!` line.)
- run: `<binary> sp.inp`, cwd=`out_dir`, injecting `LD_LIBRARY_PATH` (if
  configured).
- success criterion: process rc==0 and the output contains
  `ORCA TERMINATED NORMALLY` and the last `FINAL SINGLE POINT ENERGY` can be
  parsed. On failure, keep the `.out` diagnostics.

## Frozen point 6: `avgconf/preflight.py`

```python
@dataclass
class PreflightReport:
    molecule_id: str
    smiles: str
    natoms: int
    symbols: tuple[str, ...]
    n_heavy: int
    checkpoint_sha256: str
    generation_config_sha256: str | None
    n_centres: int
    n_ez_bonds: int
    warnings: tuple[str, ...]

def preflight_molecule(
    spec: MoleculeSpec, config: Config, *,
    require_avgflow: bool = True, check_gpu: bool = False,
) -> PreflightReport
```

- static checks (no jax): avgflow paths exist
  (repo/python/checkpoint/generation_config); SMILES parses, single fragment,
  `AddHs` atom count `< avgflow.max_atoms_exclusive`, elements inside the
  AvgFlow 35-element whitelist; `extract_stereo_targets(require_explicit=...)`
  succeeds.
- when `check_gpu=True`, use `nvidia-smi -L` (do not import jax); failure raises
  `PreflightError(code="no_gpu")`.
- all failures raise `PreflightError(code=...)` with a lowercase hyphenated
  code string.

## Frozen point 7: `avgconf/generate.py`

```python
@dataclass
class GenerationResult:
    status: str                      # complete | failed | skipped
    out_dir: Path
    raw_xyz: Path | None
    accepted_xyz: Path | None
    stereo_jsonl: Path | None
    manifest_path: Path | None
    log_path: Path | None
    n_frames: int
    n_accepted: int
    target_accepted: int
    n_mirrored_rescued: int
    yield_tier: str                  # failed | low_yield | normal
    reused: bool
    wall_s: float
    evidence: dict
    error: str | None = None
    failure_type: str | None = None

def run_generation(
    spec: MoleculeSpec, config: Config, out_dir: Path, *,
    dry_run: bool = False, recompute: bool = False,
    lock_dir: Path | None = None,   # default: run root derived from out_dir
) -> GenerationResult
```

- directory: use `out_dir` directly (the pipeline passes
  `<out>/<molecule_id>/00_generate`).
- reuse: when `generation_manifest.json` has `complete=true` and the
  raw/accepted sha256 values, frame counts, symbols, smiles, checkpoint sha and
  generation-config sha all match, reuse directly (without touching the GPU).
- launcher call: `scripts/avgflow_generate.py`, with the same argument set as
  the RPH adapter (`--repo/--checkpoint/--smiles/--n-seeds/--target-accepted/--round-size/--seed/--np-seed/
  --device/--batch/--batch-fallbacks/--steps/--solver/--t-schedule/--max-atoms/--out`,
  plus the 3 stereo boolean flags and `--generation-config`).
- exit-code mapping: 10 -> `no_gpu`, 11 -> `oom`, 12 -> `atom_limit`,
  13 -> `checkpoint`, 14 -> `low_stereo_yield`; any other non-zero is treated
  as `oom`. **Never** write a failure as `complete`.
- seeds: `job_seed = int(sha256(json({molecule_id, smiles, checkpoint_sha, n_steps}))[:8], 16)`,
  `np_seed = job_seed ^ 0x5EED`; reruns with the same input are reproducible.
  Write them into the manifest.
- GPU file lock: `<run_root>/.avgflow_gpu.lock` with non-blocking
  `fcntl.flock` (run_root is the `--out` of `avgconf run/generate`, not a
  single molecule directory; one generation process per output root at a time).
  Failure to acquire -> `GenerationError(..., exit_code=11, reason="gpu_busy")`.
  **Do not** put one lock in every molecule directory.
- dry-run: write `generation_manifest.json` (`status="skipped"`,
  `synthetic=true`, `files=[]`, `complete=false`) and return
  `status="skipped"`; do not produce fake done artifacts.

## Frozen point 8: `avgconf/search.py`

```python
@dataclass
class SearchResult:
    status: str                      # complete | failed | skipped
    out_dir: Path
    accepted_xyz: Path | None
    stereo_jsonl: Path | None
    energies_jsonl: Path | None
    basins_path: Path | None
    candidates_xyz: Path | None
    candidates_energies: Path | None
    thermo_json: Path | None
    conformers_xyz: Path | None
    conformers_energies: Path | None
    best_conformer: Path | None
    manifest_path: Path | None
    n_conformers: int
    n_retained: int
    n_optimized: int
    n_accepted: int
    yield_tier: str
    thermo_status: str
    best_energy: dict         # {basis, hartree, relative_kcal, conf_id}
    reused: bool
    wall_s: float
    evidence: dict
    error: str | None = None
    failure_type: str | None = None

def run_search(
    accepted_xyz: Path, config: Config, out_dir: Path, *,
    generated_manifest: Path | None = None,   # defaults to the sibling of accepted.xyz
    molecule: MoleculeSpec | None = None,     # defaults to reconstruction from the generation manifest
    recompute: str = "none",                  # none | search | thermo | all
    dry_run: bool = False,
) -> SearchResult
```

- input: the GPU job's `accepted.xyz` (already mirror-rescued and stereo-gated);
  a sibling `generation_manifest.json` must exist; verify that the accepted
  sha256 matches the manifest. The smiles/charge/multiplicity in
  `generated_manifest` are the input source for search.
- pipeline (fixed order, no guessing):
  `re-check raw accepted (do not repeat the raw gate; validate frames/atom order
  only) -> GFN2 opt (per-frame directory, retry once with 500 cycles on
  failure) -> unconditional post-opt stereo re-check (<0.95 failed, <0.99
  warning) -> symmetry-aware dedup 0.5 Å -> 6 kcal electronic window ->
  [free_energy_only] top100(+guard) HF-3c + mRRHO -> G-sorted ensemble`,
  or `[electronic_energy_only] directly GFN2-sorted ensemble`.
- artifact filenames are fixed: `accepted.xyz`, `stereo.jsonl`,
  `opt/conf_XXXX/`, `energies.jsonl`, `basins.json`, `candidates.xyz`,
  `candidates.energies`, `thermo/`, `thermo.json`, `conformers.xyz`,
  `conformers.energies`, `best_conformer.xyz`, `search_manifest.json`,
  `refine.log`.
- failure codes (`failure_type`): `low_stereo_yield`, `relaxation_failed`,
  `post_opt_stereo_failure`, `no_optimized_conformers`,
  `insufficient_candidates`, `thermo_failed`, `thermo_insufficient`,
  `final_stereo_violation`, `raw_hash_mismatch`, `atom_order_mismatch`.
  Internal thermochemistry reasons (`thermo_failure_strict`,
  `thermo_no_valid_free_energy`, `empty_thermo_pool`) are normalised to
  `thermo_failed`; only `thermo_insufficient` is kept separate.
- final hard assertions: every `conformers.xyz` frame passes the target
  stereochemistry, frame count == `n_conformers` == `conformers.energies` rows;
  `best_conformer` = the lowest-G (or lowest-E) frame.
- `thermo_status`: complete / incomplete / skipped.

## Frozen point 9: `avgconf/pipeline.py` + `avgconf/cli.py`

```python
@dataclass
class MoleculeRun:
    spec: MoleculeSpec
    generation: GenerationResult | None
    search: SearchResult | None
    status: str          # complete | partial | failed | skipped | waiting
    error: str | None

def run_batch(
    molecules: Sequence[MoleculeSpec], config: Config, out_root: Path, *,
    stage_class: str = "all",       # all | gpu | cpu
    dry_run: bool = False,
    recompute: str = "none",        # none | generate | search | thermo | all
    limit: int | None = None,
    config_path: Path | str | None = None,   # recorded in run_manifest.json
) -> list[MoleculeRun]
```

- `--class gpu` runs generate only; `--class cpu` runs search only (generation
  must be complete, otherwise `status="waiting"` is recorded); `--class all`
  runs generate for everything first, then search for everything (the CPU stage
  starts only after the GPU stage has fully finished, matching the serial hard
  rule).
- output root: `<out>/<molecule_id>/00_generate`,
  `<out>/<molecule_id>/01_search`,
  `<out>/<molecule_id>/molecule.json` (input snapshot, required by
  `discover_molecules`), `<out>/<molecule_id>/molecule_summary.json`,
  `<out>/run_manifest.json`.
- single-molecule failure isolation: `PreflightError`/`GenerationError` in the
  generate stage (failures that did not really start the launcher) are recorded
  as that molecule `failed`, without interrupting the rest of the batch.
- `run_manifest.json`: schema_version, created/finished, config_sha256, engine
  versions, and each molecule's status and key counts.
- CLI subcommands: `run`, `generate`, `search`, `status`, `report`, `doctor`.
  Global: `--config FILE` (repeatable, deep-merged in order, later wins),
  `-v/--verbose`, `--version`. Engine paths in the default
  `configs/default.yaml` are empty; machine paths go into
  `configs/local.yaml` (gitignored); `configs/local.example.yaml` is the
  template.
  - `run (--input FILE | --smiles S [--molecule-id ID] [--charge N]
    [--multiplicity N]) --out RUN [--class all|gpu|cpu] [--dry-run]
    [--recompute none|generate|search|thermo|all] [--limit N] [--json]`
  - `generate (--input FILE | --smiles S [--molecule-id ID] [--charge N]
    [--multiplicity N]) --out RUN [--dry-run] [--recompute none|generate|all]
    [--limit N] [--json]`
  - `search --out DIR [--accepted XYZ] [--generate-manifest FILE] [--input FILE]
    [--molecule-id ID] [--smiles S] [--recompute none|generate|search|thermo|all]
    [--dry-run] [--json]`
  - `status --out RUN [--molecule-id ID] [--json]`
  - `report --out RUN [--format text|md|csv] [--molecule-id ID] [--json]`
  - `doctor [--json]`
- exit codes: 0 all successful (or no molecule failed; `skipped` also counts as
  0); 1 any molecule failed/waiting; 2 configuration/input error; 130
  interrupted. `status`/`report`/`doctor` are read-only: status/report return 0
  as soon as they read successfully, doctor returns 0/1 based on required-check
  results.

## File contracts (must be implemented verbatim)

### `generation_manifest.json`

```json
{
  "schema_version": "avgflow_generation.v1",
  "molecule_id": "row_034_1",
  "smiles": "<isomeric smiles>",
  "charge": 0,
  "multiplicity": 1,
  "model": "avgflow_64m",
  "checkpoint": "/abs/path/avgflow_64m.pkl",
  "checkpoint_sha256": "sha256:...",
  "generation_config": "/abs/path/avgflow_64m_gen.yaml",
  "generation_config_sha256": "sha256:...",
  "symbols": ["C", "C", ...],
  "natoms": 68,
  "n_seeds": 16384,
  "max_raw_conformers": 16384,
  "target_accepted": 256,
  "n_frames": 4096,
  "n_accepted": 390,
  "n_mirrored_rescued": 200,
  "stereo_filtered": true,
  "stereo": {"stage": "raw", "n_checked": 4096, "n_accepted": 390,
              "n_mirrored_rescued": 200, "n_rejected": 3706, "pass_rate": 0.095},
  "n_steps": 100, "solver": "euler", "t_schedule": "uniform",
  "batch_size": 64, "device": "gpu", "jax_version": "0.5.0",
  "jax_devices": ["cuda:0"],
  "gpu": {"devices": [{"name": "NVIDIA GeForce GTX 1070 Ti",
                        "driver_version": "580.178.04",
                        "memory_total": "8192 MiB"}]},
  "job_seed": 123456789, "np_seed": 123451737,
  "rounds": [{"round": 0, "seed": 1, "np_seed": 1, "n_raw": 2048, "batch": 64,
              "wall_s": 630.1, "raw_sha256": "sha256:...", "complete": true}],
  "raw_sha256": "sha256:...",
  "accepted_sha256": "sha256:...",
  "complete": true,
  "wall_s": 1265.0
}
```

### `search_manifest.json`

```json
{
  "schema_version": "avgconf_search.v1",
  "molecule_id": "...",
  "smiles": "...",
  "status": "complete|failed",
  "error": null,
  "failure_type": null,
  "generator": {"inherited_from": "00_generate", "model": "avgflow_64m",
                 "checkpoint_sha256": "...", "n_seeds_raw": 4096,
                 "n_accepted": 390, "raw_gate_stage": "gpu"},
  "stereo": {"checked": true, "kind": "isomeric", "target_centres": [3, 8],
              "target_ez_bonds": [], "n_checked": 4096, "n_accepted": 390,
              "n_mirrored_rescued": 200, "post_opt_check": true,
              "post_opt_checked": 390, "post_opt_rejected": 2,
              "post_opt_pass_rate": 0.9949, "min_accepted": 256, "pass": true},
  "relaxation": {"method": "GFN2-xTB", "opt_level": "normal", "n_optimized": 388,
                  "n_failed": 2, "failure_fraction": 0.005, "wall_s": 3720.0,
                  "workers": 20},
  "conformer_ensemble": {"geometry_file": "conformers.xyz",
                          "energy_file": "conformers.energies",
                          "energy_method": "HF-3c + GFN2-xTB mRRHO",
                          "energy_basis": "hf3c_plus_mrrho",
                          "n_conformers": 100, "n_seeds_raw": 4096,
                          "n_accepted_stereo": 390, "n_optimized": 388,
                          "n_unique_basins": 340, "n_retained": 100,
                          "retention_rule": "free_energy_only",
                          "energy_window_kcal": 6.0, "deduplicate": true,
                          "thermo_scope_requested": "top100",
                          "thermo_scope_actual": "top100",
                          "atom_order": "identity"},
  "thermochemistry": {"enabled": true, "status": "complete",
                       "thermo_scope_requested": "top100",
                       "thermo_scope_actual": "top100",
                       "n_pool": 100, "n_hf3c_ok": 100, "n_mrrho_ok": 100,
                       "n_valid": 100, "n_rejected": 0, "n_hit": null,
                       "electronic_method": "HF-3c",
                       "thermo_method": "GFN2-xTB SPH+mRRHO",
                       "best_thermo": "conf_0001", "best_electronic": "conf_0001"},
  "yield_tier": "normal",
  "thermo_status": "complete",
  "n_conformers": 100,
  "best_conformer": "best_conformer.xyz",
  "files": {"conformers_xyz": "conformers.xyz", "...": "..."},
  "wall_s": 4200.0
}
```

On failure, `status="failed"`, `failure_type` carries the stable code, `error`
carries a human-readable message, and the files from completed stages are kept.

### `run_manifest.json`

```json
{
  "schema_version": "avgconf_run.v1",
  "project": "avgflow-conformer-search",
  "created": "2026-12-09T12:00:00+08:00",
  "finished": "...",
  "config_path": "...",
  "config_sha256": "sha256:...",
  "stage_class": "all",
  "molecules": [
    {"molecule_id": "row_034_1", "status": "complete", "error": null,
     "generation_status": "complete", "search_status": "complete",
     "n_frames": 4096, "n_accepted": 390, "n_conformers": 100,
     "yield_tier": "normal", "thermo_status": "complete"}
  ],
  "n_complete": 1, "n_failed": 0, "n_waiting": 0
}
```

## Testing requirements

- `pytest -q` must be fully green and **must not depend on GPU/ORCA/xTB** (all
  mocked or pure functions).
- ported tests must prove behaviour parity with RPH (same input, same
  assertions).
- markers: real-backend tests marked `@pytest.mark.gpu`,
  `@pytest.mark.qc`, `@pytest.mark.slow` are skipped by default and run
  explicitly with `pytest -m gpu`.
