# Contributing to AvgFlowConfSearch

Thanks for taking the time to contribute. This is research software extracted
from [ReactionProfileHunter](https://github.com/PengYangchao0808/ReactionProfileHunter)
(RPH), so two things matter more than usual: **scientific behaviour must stay
equivalent to the upstream design**, and **the package must stay standalone**
(no `rph_core` imports, no hidden engine fallbacks).

Before changing code, read:

- [AGENTS.md](AGENTS.md) — operational guide (golden rules, environment, repo
  map, pitfalls). This is the fastest path for both humans and coding agents.
- [docs/WORKFLOW.md](docs/WORKFLOW.md) — the scientific design; explains why
  every calibrated choice exists.
- [docs/CONTRACTS.md](docs/CONTRACTS.md) — frozen interfaces: signatures, file
  formats, manifest fields, CLI.
- [docs/CALIBRATION.md](docs/CALIBRATION.md) — measured evidence from the
  upstream calibration runs and how to re-measure on your machine.

---

## Development environment

Requirements: Linux, Python ≥ 3.10 (3.11 tested). **No GPU is needed** for
development or CI — the offline suite mocks every backend.

```bash
git clone <this-repo> AvgFlowConfSearch
cd AvgFlowConfSearch
conda env create -f environment.yml      # recommended: RDKit from conda-forge
conda activate avgconf
python -m pip install -e ".[dev]"
```

If conda is unavailable:
`python -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements.txt && python -m pip install -e ".[dev]"`.

Runtime dependencies are `numpy`, `rdkit` and `pyyaml`; `.[dev]` adds `pytest`.
The main environment deliberately does not install JAX/Flax: GPU computation
happens in the AvgFlow venv through `scripts/avgflow_generate.py`.

Real backends (only for smoke/validation, not for day-to-day work):

| Backend | Requirement |
|---|---|
| xTB 6.x | an `xtb` binary on PATH or `xtb.binary` in `configs/local.yaml` |
| ORCA 6.x | academic registration; `LD_LIBRARY_PATH` must contain its shared libraries |
| AvgFlow GPU | official checkout + separate venv (jax/flax) + 64M checkpoint from NGC; see [docs/GPU.md](docs/GPU.md) |

Machine paths belong in `configs/local.yaml` (gitignored):

```bash
cp configs/local.example.yaml configs/local.yaml
$EDITOR configs/local.yaml
```

`configs/default.yaml` intentionally has empty engine paths; do not put your
machine paths back into it. `--config` may be repeated and is deep-merged left
to right (later files win).

---

## Verification commands

```bash
# 1) Minimum gate before any commit: fast offline suite
pytest -q                           # expected: 205 passed, 3 skipped

# 2) Real xTB + ORCA unit smoke tests (water); needs binaries
AVGCONF_RUN_QC=1 pytest -q -m qc    # expected: 3 passed

# 3) Environment readiness (exit 0 = all required checks pass)
avgconf --config configs/local.yaml doctor

# 4) Real end-to-end smoke (~1 min, smoke config, NOT science)
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  generate --smiles 'C[C@H](O)CC' --molecule-id butanol --out /tmp/avgconf_smoke
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  search --out /tmp/avgconf_smoke
avgconf --config configs/local.yaml status --out /tmp/avgconf_smoke
```

Test markers (configured in `pyproject.toml`):

| Marker | Meaning |
|---|---|
| `gpu` | needs CUDA + the AvgFlow checkpoint; never run in CI |
| `qc` | needs real xTB/ORCA binaries; also requires `AVGCONF_RUN_QC=1` |
| `slow` | long-running or end-to-end tests |

The default suite must pass without a GPU, ORCA or xTB. CI runs only
`pytest -q`; do not move backend-dependent tests into the default suite.

---

## Code principles (do not break these)

1. **Configuration is the only source of paths and numbers.** Every method,
   path, threshold and parallel width lives in `configs/default.yaml` (or a
   merged `--config` file). Stage code must never hardcode them.
2. **Stay standalone.** No `rph_core`, `rph_features` or `rph_ml` imports
   anywhere; tests assert this. The upstream project is only a provenance note.
3. **JAX/Flax live in exactly one file**: `scripts/avgflow_generate.py`. The
   main environment (`avgconf/*`, tests, CI) must never import jax.
4. **Subprocess boundaries.** Only `avgconf/qc/xtb.py`, `avgconf/qc/orca.py`
   and `avgconf/generate.py` (which launches the script) may spawn external
   programs. Stage/orchestration modules call those functions.
5. **Atomic writes and completion markers.** JSON/XYZ are written through
   `avgconf.manifest.atomic_write_*` / the module writers (`.tmp` +
   `os.replace`). A job is reusable only when its manifest says `complete`.
   Never write `complete` on a partial or degraded result.
6. **Stable failure codes.** Batch consumers and docs depend on the vocabulary
   in `docs/CONTRACTS.md` (`low_stereo_yield`, `relaxation_failed`,
   `thermo_failed`, `insufficient_candidates`, ...). Add a new code to the
   contract and tests together.
7. **Atom order is fixed**: `Chem.AddHs(Chem.MolFromSmiles(smiles))` — heavy
   atoms in SMILES parse order, hydrogens appended. Never permute coordinates;
   a symbol mismatch is a hard error.
8. **The science cuts are deliberate.** No GFN2 single-point shortcut, no
   force-field pre-filter, no loose optimisation, no CREST fallback, no
   per-conformer cap magic. Read `docs/WORKFLOW.md` §3 before "optimising" any
   of them; the alternatives were measured and rejected.
9. **Tests pass offline.** Backend-dependent tests are marked and skipped by
   default.

---

## Repository map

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
| `avgconf/pipeline.py` | batch orchestration, `--class gpu\|cpu\|all`, roll-up, run manifest |
| `avgconf/report.py`, `avgconf/cli.py`, `avgconf/doctor.py` | status/report, argparse entry, environment checks |
| `configs/default.yaml` | public defaults (engine paths empty) |
| `configs/local.example.yaml` | machine template; copy to `configs/local.yaml` |
| `configs/smoke.yaml` | tiny non-scientific gates for smoke runs (8 accepted / 3 retained) |
| `docs/` | WORKFLOW (science), CONTRACTS (formats/CLI), CALIBRATION (upstream evidence), GPU, SMOKE |
| `tests/` | offline parity/behaviour tests + marked real-backend tests |

---

## Common changes

**Add a config knob**

1. Add the dataclass field in `avgconf/config.py` and parse it in the relevant
   `_build_*` function.
2. Add the key to `configs/default.yaml` with a comment; add it to
   `configs/local.example.yaml` only if it is machine-specific.
3. Document it in `docs/CONTRACTS.md` and, if scientific, in
   `docs/WORKFLOW.md`.
4. Add a config test and a behavioural test proving the knob is honoured.

**Add or rename a failure code**

1. Raise `SearchError(...)` / `GenerationError(...)` with the code in the stage.
2. Normalise at the run boundary if the internal reason is more granular (see
   the thermo mapping in `search.py`).
3. Update the failure-type section of `docs/CONTRACTS.md` and the assertions in
   `tests/test_search.py` / `tests/test_generate.py`.

**Port or fix a scientific module**

Ported modules (`stereo`, `ensemble`, `thermo`, `qc/xtb`, `qc/orca`) must keep
behaviour parity with the upstream implementation; the ported tests keep the
upstream assertions. If a change is scientifically justified, add the evidence
(or a pointer to `docs/CALIBRATION.md`) to the PR description.

**Debug a failed molecule**

1. `avgconf status --out RUN` and `avgconf report --out RUN --json`.
2. Generation: `00_generate/generation_manifest.json` (`n_accepted`,
   `failure_type`), `00_generate/stereo.jsonl`, `00_generate/avgflow.log`.
3. Refinement: `01_search/search_manifest.json` (`failure_type`, evidence),
   `01_search/refine.log`, `01_search/energies.jsonl`,
   `01_search/opt/conf_XXXX/`, `01_search/thermo.json`.

---

## Pull request checklist

- [ ] `pytest -q` passes offline (205 passed / 3 skipped on the reference
      machine).
- [ ] Behavioural change is covered by a test; ported assertions are not
      weakened.
- [ ] No `rph_core` / `rph_features` / `rph_ml` imports; no jax import outside
      `scripts/avgflow_generate.py`.
- [ ] No hardcoded paths/numbers in stage code; new knobs are in configs and
      documented.
- [ ] No new subprocess calls outside the `qc/` + launcher boundary.
- [ ] Manifests/artifacts still written atomically; no `complete` on partial
      results.
- [ ] Failure codes match `docs/CONTRACTS.md`; docs updated if an interface
      changed.
- [ ] `git status` shows no checkpoints (`*.pkl`), run outputs (`runs/`,
      `*.xyz`), `configs/local.yaml`, credentials or machine-specific paths.
- [ ] `avgconf.__version__` and `pyproject.toml` agree; `CHANGELOG.md` updated
      for user-visible changes.

If a change can only be validated with real backends, say so in the PR and
include the exact commands, versions and the relevant manifest excerpt. Do not
claim a calibration result unless it was actually measured on this
distribution.

---

## Scope and non-goals

Accepted scope: single-fragment organic molecules, `natoms < 100`, explicit
stereochemistry, gas phase, AvgFlow element whitelist.

Out of scope for this repository: reaction paths/TS/IRC, DFT, solvation,
protonation or tautomer enumeration, multi-fragment complexes, N stereocentres,
CREST fallback, downstream feature extraction/ML. See
[docs/WORKFLOW.md §1.3](docs/WORKFLOW.md) for the full list and the reasons.

---

## Licensing of contributions

By contributing you agree that your changes are licensed under the MIT licence
of this repository (Copyright © 2026 KE XIENING; see [LICENSE](LICENSE)). The code is derived from the
MIT-licensed ReactionProfileHunter; see [NOTICE](NOTICE) and
[THIRD_PARTY.md](THIRD_PARTY.md) before adding third-party code or assets.
Never commit model weights, binaries, datasets, credentials or run products.
