# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- Installation is now split into two documented flows: **for humans** (conda
  recommended, `environment.yml`) and **for AI agents / CI** (scripted,
  non-interactive). A pip-only alternative remains.
- All documentation is bilingual: English primary (`docs/*.md`,
  `README.md`) with Chinese counterparts (`docs/*.zh-CN.md`,
  `README.zh-CN.md`).

### Added
- Documented the supported NVIDIA GPU matrix (CUDA-12 JAX wheels: compute
  capability >= 5.2, Linux driver >= 525, >= 8 GiB VRAM recommended) in
  `docs/GPU.md` and both READMEs.
- `avgconf doctor` now reports the driver version against the CUDA-12 JAX floor
  (`gpu.driver`) and a VRAM advisory (`gpu.memory`).

## [0.1.0] - 2026-12-09

Initial standalone extraction of the AvgFlow conformer-search workflow from
ReactionProfileHunter (RPH) V5 stage 1, level L4. Research software: the
workflow is implemented and tested, but scientific calibration has **not** been
redone in this project.

### Added

- **Two-stage workflow.**
  - Stage A (`avgconf generate`, GPU): static preflight, deterministic seed
    policy, adaptive AvgFlow 64M generation with per-round checkpoints, a
    per-frame stereochemistry gate with global-mirror rescue (mirrored
    coordinates committed), a run-root GPU lock, and exit-code mapping
    (10 no GPU, 11 OOM/failure, 12 atom limit, 13 checkpoint, 14 low stereo
    yield).
  - Stage B (`avgconf search`, CPU): GFN2-xTB normal relaxation with per-frame
    work directories and one retry, unconditional post-optimisation stereo
    re-check, symmetry-aware heavy-atom deduplication (0.5 Å, energy-ascending
    greedy), 6 kcal electronic window, and an HF-3c + GFN2-xTB mRRHO
    free-energy layer with `top100` + hit-count guard (escalation to `all`,
    capped at 1000) producing a G-sorted, free-energy-only ensemble.
- **Configuration layer.** Typed config tree, deep-merge loader with invariant
  validation, `--config` repeatable and merged left to right, neutral public
  defaults with empty engine paths, `configs/local.example.yaml` machine
  template (copy to gitignored `configs/local.yaml`), and `configs/smoke.yaml`
  for non-scientific end-to-end smoke runs.
- **CLI.** `avgconf run`, `generate`, `search`, `status`, `report` and
  `doctor`, with `--class {all,gpu,cpu}`, `--dry-run`,
  `--recompute {none,generate,search,thermo,all}`, `--limit`, `--json`,
  `--format {text,md,csv}`; per-molecule failure isolation so one bad input
  does not abort a batch; `waiting` status for CPU-only runs of unfinished
  generations.
- **Artifacts and provenance.** Atomic writes throughout; `generation_manifest.json`
  and `search_manifest.json` as completion markers; `raw.xyz`, `accepted.xyz`,
  `stereo.jsonl`, per-frame `opt/` and `thermo/` directories, `basins.json`,
  `candidates.xyz`/`candidates.energies`, `thermo.json`, `conformers.xyz`,
  `conformers.energies` and `best_conformer.xyz`; GPU provenance (`gpu` device
  block and `jax_devices`) recorded in the generation manifest.
- **Environment checks.** `avgconf doctor` verifies config loading, the AvgFlow
  checkout/venv/checkpoint/generation config, the launcher path, `nvidia-smi`
  model/driver/memory, the JAX backend and devices, xTB, ORCA (required only
  for the free-energy retention rule) and RDKit.
- **Ported scientific modules.** `avgconf/stereo.py` (target stereo set,
  per-frame decisions, mirror rescue, post-opt pass), `avgconf/ensemble.py`
  (symmetry-aware RMSD dedup, 6 kcal window, ensemble writing),
  `avgconf/thermo.py` (HF-3c + mRRHO pool/aggregation, Boltzmann populations),
  `avgconf/qc/xtb.py` (optimisation, SPH+mRRHO) and `avgconf/qc/orca.py`
  (HF-3c single points), with ported parity tests.
- **Documentation.** `docs/WORKFLOW.md` (scientific design), `docs/CONTRACTS.md`
  (frozen interfaces), `docs/CALIBRATION.md` (upstream measured evidence and
  re-measurement method), `docs/GPU.md` (GPU stack and new-machine checklist),
  `docs/SMOKE.md` (real end-to-end validation record), `AGENTS.md` (operational
  guide for coding agents), `CONTRIBUTING.md`, `CHANGELOG.md`, English and
  Chinese READMEs, and `examples/molecules.yaml`.
- **Licensing.** MIT `LICENSE` with upstream attribution in `NOTICE`;
  third-party software and asset terms in `THIRD_PARTY.md`.

### Changed

- RPH planning/ledger machinery (`obligations`, `job_key`, `qc_asset`,
  supersede/ledger, F2 feature consumption) is intentionally not part of this
  project; the two-stage workflow and its file contracts are the whole surface.
- Small molecules with fewer than `min_retained` (20) unique basins now fail
  `insufficient_candidates` by design instead of producing a one-conformer
  ensemble.

### Verification

- Offline suite: **205 passed, 3 skipped** (`pytest -q`); no GPU, ORCA or xTB
  required.
- Real backend smoke tests: `AVGCONF_RUN_QC=1 pytest -q -m qc` — 3 passed
  (xTB GFN2 opt, xTB SPH+mRRHO, ORCA HF-3c on water).
- Real end-to-end smoke on the reference machine (GTX 1070 Ti, xTB 6.7.1,
  ORCA 6.1.1) with `configs/smoke.yaml`: 2-butanol, 64 generated frames / 64
  stereo-accepted / 64 GFN2-optimised, post-opt pass rate 1.0, 3 unique basins,
  3 free-energy frames, `best_conformer.xyz` ≈ −230.55891 Eh (run-to-run spread
  ~7×10⁻⁶ Eh), about one minute end-to-end. Details in `docs/SMOKE.md`.
- `avgconf doctor` passes all required checks on the reference machine with a
  configured `configs/local.yaml`.

### Notes

- Calibration numbers quoted in `docs/WORKFLOW.md` and `docs/CALIBRATION.md`
  originate from the upstream RPH project, not from this distribution; see
  `docs/CALIBRATION.md` for provenance and the re-measurement plan.
- `configs/smoke.yaml` is not a scientific configuration; its gates
  (`target_accepted=8`, `min_retained=3`) exist only to exercise the real
  backends quickly.
- AvgFlow weights (NVIDIA Open Model License), the AvgFlow checkout and the
  separate JAX venv are not distributed with this repository.
