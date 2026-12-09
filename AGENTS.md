# AGENTS.md — operating this repository as an agent

This file is for AI coding agents (and humans who want the fast path). It is the
**operational** guide: environment, commands, invariants, pitfalls. Scientific
rationale lives in `docs/WORKFLOW.md`; file formats in `docs/CONTRACTS.md`;
GPU stack details in `docs/GPU.md`.

## 0. What this repository is

A standalone extraction of the AvgFlow conformer-search workflow (from
ReactionProfileHunter V5-L4). Two stages:

- **Stage A (`avgconf generate`, GPU)**: AvgFlow 64M adaptive generation →
  per-frame stereochemistry gate with global-mirror rescue → `accepted.xyz`.
- **Stage B (`avgconf search`, CPU)**: GFN2-xTB normal relaxation →
  unconditional post-opt stereo re-check → symmetry-aware 0.5 Å dedup →
  6 kcal window → HF-3c + xTB mRRHO free energy (`free_energy_only`) or GFN2
  electronic ranking (`electronic_energy_only`) → `conformers.xyz` + `best_conformer.xyz`.

Status: v0.1.0 research software. The workflow logic is implemented and tested;
**scientific calibration has not been redone in this project**. Numbers quoted
in docs are calibration evidence from the upstream project.

## 1. Golden rules (do not break these)

1. **Configuration is the only source of paths/numbers.** Every method, path,
   threshold and parallel width lives in `configs/default.yaml` (or a merged
   `--config` file). Stage code must never hardcode them.
2. **This project must stay standalone.** No `rph_core`, `rph_features`,
   `rph_ml` imports anywhere (tests assert this). The upstream is only a
   provenance note.
3. **JAX/Flax live in exactly one file**: `scripts/avgflow_generate.py`. The
   main environment (`avgconf/*`, tests, CI) must never import jax.
4. **Subprocess boundaries**: only `avgconf/qc/xtb.py`, `avgconf/qc/orca.py`
   and `avgconf/generate.py` (which launches the script) may spawn external
   programs. Stage/orchestration modules call those functions.
5. **Atomic writes and completion markers.** JSON/XYZ written through
   `avgconf.manifest.atomic_write_*` / the module writers (`.tmp` +
   `os.replace`); a job is reusable only when its manifest says `complete`.
   Never write `status="complete"` on a partial or degraded result.
6. **Stable failure codes.** Batch consumers and docs depend on the vocabulary
   in `docs/CONTRACTS.md` (`low_stereo_yield`, `relaxation_failed`,
   `thermo_failed`, `insufficient_candidates`, …). Add new codes to the
   contract and tests together.
7. **Atom order is fixed**: `Chem.AddHs(Chem.MolFromSmiles(smiles))` — heavy
   atoms in SMILES parse order, hydrogens appended. Never permute coordinates;
   a symbol mismatch is a hard error.
8. **The science cuts are deliberate.** No GFN2-SP shortcut, no FF pre-filter,
   no loose opt, no CREST fallback, no per-conformer cap magic. See
   `docs/WORKFLOW.md` §3 before "optimising" anything.
9. **Tests must pass offline.** GPU/xTB/ORCA tests are marked and skipped by
   default; CI runs the offline suite only.

## 2. Environment

- Linux, Python ≥ 3.10 (3.11 tested).
- Main env dependencies: `numpy`, `rdkit`, `pyyaml`, `pytest` (`requirements.txt`).
- **Recommended: conda** (RDKit + scientific stack from conda-forge as one
  consistent binary set):

```bash
conda env create -f environment.yml     # pins Python 3.11
conda activate avgconf
python -m pip install -e ".[dev]"       # editable: the GPU launcher is not in the wheel
```

- pip alternative:
  `python -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements.txt && python -m pip install -e ".[dev]"`.

- **No GPU is needed for development or CI.** The offline suite mocks every
  backend.
- Real backends (only for smoke/validation):
  - xTB 6.x: `/opt/xtb-6.7.1/bin/xtb` (tested), any `xtb` on PATH also works.
  - ORCA 6.x: academic registration required; `LD_LIBRARY_PATH` must contain
    its shared libraries.
  - AvgFlow GPU stack: official checkout + separate venv (jax 0.5.0,
    jax-cuda12-plugin 0.5.0, flax 0.10.2) + 64M checkpoint from NGC. Details in
    `docs/GPU.md`. Weights are never committed.

### Config layout (important)

`configs/default.yaml` has **empty engine paths on purpose** — it is the public
template. Machine paths go into `configs/local.yaml` (gitignored):

```bash
cp configs/local.example.yaml configs/local.yaml
$EDITOR configs/local.yaml
```

`--config` may be repeated and is deep-merged left to right (later wins):

```bash
avgconf --config configs/local.yaml --config configs/smoke.yaml ...
```

Do **not** put your machine paths back into `configs/default.yaml`.

## 3. Verification commands

The commands below assume the `avgconf` conda env is active. In a fresh shell,
prefix them with `conda run -n avgconf` (e.g. `conda run -n avgconf pytest -q`).

```bash
# 1) Fast offline suite — the minimum gate before any commit
pytest -q                       # expected: 205 passed, 3 skipped

# 2) Real xTB + ORCA smoke tests on water (fast, needs binaries)
AVGCONF_RUN_QC=1 pytest -q -m qc   # expected: 3 passed

# 3) Environment readiness (exit 0 = all required checks pass)
avgconf --config configs/local.yaml doctor

# 4) Real end-to-end GPU + xTB + ORCA smoke (~1 min, smoke config, NOT science)
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  generate --smiles 'C[C@H](O)CC' --molecule-id butanol --out /tmp/avgconf_smoke
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  search --out /tmp/avgconf_smoke
avgconf --config configs/local.yaml status --out /tmp/avgconf_smoke
```

Expected smoke result: 64 raw frames / 64 stereo-accepted, 64/64 GFN2, post-opt
pass rate 1.0, 3 basins, 3 G frames, `best_conformer.xyz` ≈ −230.55 Eh.
`pytest -m gpu` is for real GPU generation tests; never run it in CI and do not
add GPU generation to the default suite.

## 4. Repository map

| Path | Responsibility |
|---|---|
| `avgconf/config.py` | typed config dataclasses, deep-merge loader, invariants |
| `avgconf/molecule.py` | `MoleculeSpec`, YAML/JSON input loading |
| `avgconf/preflight.py` | static GPU preflight: paths, SMILES, natoms, elements, stereo |
| `avgconf/generate.py` | GPU job: seed policy, lock, subprocess, validation, reuse |
| `scripts/avgflow_generate.py` | the only jax/flax importer; round checkpoints, stereo gate |
| `avgconf/stereo.py` | target stereo set, per-frame decision, mirror rescue, post-opt pass |
| `avgconf/ensemble.py` | symmetry-aware RMSD dedup, 6 kcal window, ensemble writing |
| `avgconf/thermo.py` | HF-3c + mRRHO pool/aggregation, Boltzmann populations |
| `avgconf/qc/xtb.py` | xTB subprocess wrapper (opt, SPH+mRRHO) |
| `avgconf/qc/orca.py` | ORCA single-point wrapper (HF-3c) |
| `avgconf/search.py` | CPU job: stereo → opt → post-opt → dedup → window → thermo |
| `avgconf/pipeline.py` | batch orchestration, `--class gpu|cpu|all`, roll-up, run manifest |
| `avgconf/report.py` / `avgconf/cli.py` / `avgconf/doctor.py` | status/report, argparse entry, env checks |
| `environment.yml` | conda env for the recommended install (Python 3.11) |
| `configs/default.yaml` | public defaults (paths empty) |
| `configs/local.example.yaml` | machine template; copy to `configs/local.yaml` |
| `configs/smoke.yaml` | tiny non-scientific gates for smoke runs (8 accepted / 3 retained) |
| `docs/` | WORKFLOW (science), CONTRACTS (formats/CLI), CALIBRATION (upstream evidence), GPU, SMOKE — English primary with `*.zh-CN.md` counterparts |

## 5. Common tasks

**Add a config knob**
1. Add the dataclass field in `avgconf/config.py` and parse it in the relevant
   `_build_*` function.
2. Add the key to `configs/default.yaml` with a comment; add to
   `configs/local.example.yaml` only if machine-specific.
3. Document it in `docs/CONTRACTS.md` and, if scientific, in `docs/WORKFLOW.md`.
4. Add a config test and a behavioural test that proves the knob is honoured.

**Add or rename a failure code**
1. Raise `SearchError(...)` / `GenerationError(...)` with the code in the stage.
2. Normalise at the run boundary if the internal reason is more granular
   (see the thermo mapping in `search.py`).
3. Update `docs/CONTRACTS.md` §failure types and the assertions in
   `tests/test_search.py` / `tests/test_generate.py`.

**Debug a failed molecule**
1. `avgconf status --out RUN` and `avgconf report --out RUN --json`.
2. Generation: `00_generate/generation_manifest.json` (`n_accepted`,
   `failure_type`), `00_generate/stereo.jsonl` (per-frame verdict),
   `00_generate/avgflow.log`.
3. Refinement: `01_search/search_manifest.json` (`failure_type`, evidence),
   `01_search/refine.log`, `01_search/energies.jsonl` (per-frame opt status),
   `01_search/opt/conf_XXXX/` (per-frame diagnostics), `01_search/thermo.json`.

**Resume / recompute**
- Default (`--recompute none`) reuses completed manifests and per-frame
  artifacts. `generate` and `search` are idempotent.
- `--recompute thermo` reuses GFN2 geometries and reruns only HF-3c/mRRHO.
  The log still prints "GFN2 relaxation finished"; check
  `energies.jsonl` (`"reused": true`) to confirm no backend call happened.
- `--recompute generate` changes the seed bank; the search stage is forced to
  rerun because the accepted hash changes.

## 6. Pitfalls an agent will hit

- **Empty default paths are intentional.** `avgconf doctor` failing at
  `avgflow.repo` on a fresh checkout means "configure local.yaml", not "code is
  broken".
- **Do not commit** checkpoints (`*.pkl`), run outputs (`runs/`), `*.xyz`,
  `configs/local.yaml`. The `.gitignore` already covers them; verify with
  `git status` before staging.
- **Small molecules are expected to fail refinement.** `min_retained: 20` means
  fewer than 20 unique 0.5 Å basins → `insufficient_candidates`. Ethanol has
  one basin; that is a feature, not a bug.
- **GPU generation has a ~20 s silent JAX compile on the first round.** Do not
  kill it as "hung". Each new natom count compiles once.
- **OOM falls back 64→32→16** and records the actual `batch_size` in the
  manifest. Do not add a hard batch assertion.
- **`max_atoms_exclusive: 100` must not be raised** to admit larger molecules:
  AvgFlow switches to a non-reproducible ARPACK branch at ≥100 atoms.
- **The GPU stage needs a checkout/editable install.** The launcher lives in
  `scripts/` and is executed by the AvgFlow venv; a wheel-only install cannot
  generate (doctor fails on `launcher`).
- **`flock` on NFS is unreliable**; one generation process per run root, or keep
  generation on local disk.
- **Don't "optimise" the science** by adding a GFN2 single-point prefilter, FF
  pre-optimisation, loose opt, or a CREST fallback. All were measured and
  rejected; see `docs/WORKFLOW.md` §3 and `docs/CALIBRATION.md`.
- **Multi-GPU** is not implemented in-process. Use one run root per GPU with
  `CUDA_VISIBLE_DEVICES`.
- **Tests import `tests/support.py` directly** (no `tests/__init__.py`). Keep it
  that way or update all test imports together.

## 7. Release / licensing

- License: MIT (see `LICENSE`); code is derived from the MIT-licensed
  ReactionProfileHunter (see `NOTICE`). Third-party engines/assets are not
  redistributed (see `THIRD_PARTY.md`).
- Version: `avgconf.__version__` and `pyproject.toml` must agree.
- Changelog: update `CHANGELOG.md` for user-visible changes.
- Never commit weights, credentials, machine-local config or run products.
