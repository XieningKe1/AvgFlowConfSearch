# AvgFlowConfSearch

**GPU-generated conformer ensembles with GFN2-xTB / HF-3c free energies.**

English | [简体中文](README.zh-CN.md)

AvgFlowConfSearch is a standalone extraction of the conformer-search workflow
designed in [ReactionProfileHunter (RPH)](https://github.com/PengYangchao0808/ReactionProfileHunter)
at V5 stage 1, level L4. It couples the NVIDIA **AvgFlow 64M** generative model
(GPU, JAX) with a CPU refinement stack — **GFN2-xTB** optimisation,
symmetry-aware basin de-duplication, a **6 kcal** electronic window, and
**HF-3c + GFN2-xTB mRRHO** free energies — to produce one free-energy-ranked
conformer ensemble per molecule.

```text
SMILES + charge/multiplicity
      │
      ├─ Stage A (GPU)  AvgFlow 64M adaptive generation
      │                  → per-frame stereo gate + global-mirror rescue
      │                  → accepted.xyz
      │
      └─ Stage B (CPU)  GFN2-xTB opt → post-opt stereo re-check
                        → symmetry-aware 0.5 Å de-duplication
                        → 6 kcal electronic window
                        → top100 (+hit guard) HF-3c + mRRHO
                        → conformers.xyz (G-sorted) + best_conformer.xyz
```

> **Status — research software, v0.1.0.** The workflow is implemented and
> tested (offline suite: 205 passed, 3 skipped) and has been smoke-tested on a
> real GPU/xTB/ORCA stack. **Scientific calibration has not been redone in this
> project**: measured numbers quoted in `docs/` are calibration evidence from
> the upstream RPH project, not results of this distribution. There is no
> warranty; APIs and on-disk formats may still change.

**Contents:** [What it does](#1-what-it-does) ·
[Install](#3-install) · [Configure](#4-configure) · [CLI](#5-cli) ·
[Outputs](#6-output-layout) · [Resume](#7-resume-and-recompute) ·
[Smoke](#8-real-smoke-on-the-reference-machine) · [Testing](#9-testing) ·
[FAQ](#10-faq) · [License](#11-license-and-provenance) ·
[Docs map](#12-documentation-map)

---

## 1 What it does

Given a molecule whose stereochemistry is fully specified (including E/Z), the
workflow returns a conformer ensemble whose frames all carry an absolute free
energy

```text
G = E_HF3c + G_RRHO      (298.15 K, gas phase)
```

and are sorted by `G`. Every frame in the final ensemble comes from the same
method stack, so the ranking and Boltzmann weights are directly comparable.
Partial or degraded results are never written as if they were complete.

| Stage | Runtime | What happens |
|---|---|---|
| **A — generate** | GPU + CUDA | Static preflight (paths, SMILES, atom count, element whitelist, explicit stereo). AvgFlow 64M generates rounds until `target_accepted` (default 256) frames pass the stereo gate with global-mirror rescue, or the raw cap (16384) is hit. Mirrored frames are written with mirrored coordinates. Outputs `raw.xyz`, `accepted.xyz`, `stereo.jsonl`, `generation_manifest.json`. |
| **B — search** | CPU only | Consumes `accepted.xyz`, optimises every frame with GFN2-xTB (`normal`), unconditionally re-checks stereochemistry, de-duplicates basins by symmetry-aware heavy-atom RMSD (< 0.5 Å), keeps the 6 kcal electronic window, then runs HF-3c single points and GFN2-xTB mRRHO on the top100 pool (escalated to `all` when the geometry hit count is too low). Writes `conformers.xyz`, `conformers.energies`, `best_conformer.xyz`, `thermo.json`, manifests. |

The design deliberately replaces **conformer search**, not energy evaluation:
AvgFlow provides geometries only; all energies and rankings come from xTB and
ORCA. See [docs/WORKFLOW.md](docs/WORKFLOW.md) for the scientific rationale and
[docs/CALIBRATION.md](docs/CALIBRATION.md) for the measured evidence behind
each choice.

**Scope:** single-fragment organic molecules with `natoms < 100`, elements from
the AvgFlow whitelist, explicit stereochemistry, gas phase, no N stereocentres.

### Non-goals

No CREST or other generator fallback; no DFT; no implicit solvent; no
protonation/tautomer enumeration; no reaction paths, TS or IRC; no
multi-fragment complexes or defined N stereocentres; no downstream feature
extraction, training or reporting beyond `conformers.xyz` / `best_conformer.xyz`.

### Repository layout

```text
avgconf/                     # main (CPU) package; never imports jax
  config.py                  # typed config, deep merge, invariant validation
  molecule.py                # MoleculeSpec, YAML/JSON input loading
  preflight.py               # static GPU preflight (paths, SMILES, atoms, elements, stereo)
  generate.py                # Stage A orchestration: subprocess, lock, validation, reuse
  stereo.py                  # stereo gate, mirror rescue, post-opt re-check
  ensemble.py                # symmetry-aware dedup, 6 kcal window, ensemble writing
  thermo.py                  # HF-3c + mRRHO pool/aggregation, Boltzmann populations
  qc/xtb.py                  # xTB subprocess boundary (GFN2 opt, SPH+mRRHO)
  qc/orca.py                 # ORCA subprocess boundary (HF-3c single point)
  search.py                  # Stage B orchestration
  pipeline.py                # batch orchestration, --class, roll-up, run manifest
  report.py                  # status/report rendering
  doctor.py                  # environment checks
  cli.py                     # argparse entry point
scripts/avgflow_generate.py  # the only jax/flax importer; runs in the AvgFlow venv
MANIFEST.in                  # sdist contents (docs, examples, launcher, licence files)
environment.yml              # conda env (recommended install; Python 3.11)
configs/
  default.yaml               # public defaults (engine paths empty on purpose)
  local.example.yaml         # machine template -> copy to local.yaml (gitignored)
  smoke.yaml                 # tiny non-scientific gates for smoke runs
docs/                        # WORKFLOW, CONTRACTS, CALIBRATION, GPU, SMOKE (+ *.zh-CN.md)
examples/molecules.yaml      # three example inputs
tests/                       # offline suite + marked gpu/qc tests
```

---

## 2 Why this shape (read before optimising anything)

A few decisions are measured, not stylistic. Removing any of them will change
the science:

- **Full GFN2 optimisation is mandatory.** On 200 AvgFlow conformers, GFN2
  single points correlate with GFN2 optimised energies at Spearman **0.566**;
  a `SP ≤ min+3 kcal` preselect recovers only **42%** of the true low-energy
  frames. GFN-FF ranking gives **0.680** with a **1.11 kcal** mean deviation,
  and MMFF pre-optimisation moves **40%** of frames to a different basin.
  A `loose` optimisation shifts energies by **0.88 kcal** on average.
- **Stereochemistry is gated per frame, twice.** AvgFlow is blind to absolute
  configuration and E/Z; roughly half of its frames are global mirror images,
  some are locally inverted. A raw gate with mirror rescue runs on the GPU and
  an unconditional post-opt re-check runs on the CPU. The final ensemble must be
  100% target stereo.
- **Basins are merged after optimisation.** Symmetry-aware heavy-atom
  `GetBestRMS` < 0.5 Å, energy-ascending greedy. Without the symmetry handling,
  phenyl flips and methyl swaps look like new basins.
- **The final ensemble is free-energy-only.** Frames without a complete
  `G = E_HF3c + G_RRHO` are dropped rather than mixed with electronic energies.
  This is why the ensemble is usually ~100 frames, not thousands.
- **No fallback.** No CREST, no DFT, no alternative engine. Missing GPU,
  missing ORCA, low stereo yield or too few basins are hard failures with
  stable codes — the workflow fails visibly instead of returning a weak
  ensemble.

---

## 3 Install

Requirements: Linux, Python ≥ 3.10 (3.11 tested), RDKit. The CPU path and the
offline test suite need no GPU.

There are two supported flows: one **for people** (conda, recommended) and one
**for AI agents / CI** (fully scripted, no prompts). Both install the same
package from this checkout.

### 3.1 For humans — conda recommended

Conda is the recommended install path: RDKit and the scientific stack come from
conda-forge as one consistent binary set, which avoids the usual pip/ABI
surprises. The environment file pins Python 3.11.

```bash
# 1) create and activate the environment
conda env create -f environment.yml
conda activate avgconf

# 2) install this checkout in editable mode
#    (the GPU launcher lives in the checkout and is not part of the wheel)
python -m pip install -e ".[dev]"

# 3) offline test suite — no GPU / xTB / ORCA needed
pytest -q                      # expected: 205 passed, 3 skipped

# 4) configure engine paths, then check the environment
cp configs/local.example.yaml configs/local.yaml
$EDITOR configs/local.yaml     # AvgFlow, xTB, ORCA paths
avgconf --config configs/local.yaml doctor
```

`.[dev]` adds `pytest`. Runtime dependencies are `numpy`, `rdkit`, `pyyaml`;
see `environment.yml`, `requirements.txt` and `pyproject.toml`.

**pip-only alternative** (if conda is not available):

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
pytest -q
```

### 3.2 For AI agents / automation

Non-interactive version of the same steps. Run from the repository root and use
`conda run -n avgconf` so no shell activation is required:

```bash
conda env create -f environment.yml
conda run -n avgconf python -m pip install -e ".[dev]"
conda run -n avgconf avgconf --version          # avgconf 0.1.0
conda run -n avgconf pytest -q                  # 205 passed, 3 skipped

# after configs/local.yaml is filled in:
conda run -n avgconf avgconf --config configs/local.yaml doctor --json
```

Agent notes:

- Read [AGENTS.md](AGENTS.md) first: golden rules, config layout, verification
  commands, repository map and the pitfalls specific to this project.
- `configs/default.yaml` has empty engine paths on purpose; machine paths go in
  `configs/local.yaml` (gitignored). Never commit that file, weights (`*.pkl`),
  run outputs or `runs/`.
- CI uses the pip path on Python 3.10/3.11 (conda is for interactive/GPU
  machines, not required by CI).
- The GPU stage requires a checkout/editable install (next section); wheel-only
  installs can still run `search`/`status`/`report`.

### 3.3 GPU generation requires a checkout / editable install

The GPU launcher is `scripts/avgflow_generate.py`, executed by the **AvgFlow
venv** — never imported by the main environment. It is not part of the `avgconf`
wheel, so a wheel-only install cannot generate conformers: `avgconf doctor`
fails on the `launcher` check and generation stops before touching the GPU.
Install from a source checkout (or `-e .`) when you need Stage A.

### 3.4 External software (not bundled)

| Component | Used for | Licence / terms |
|---|---|---|
| [AvgFlow 64M](https://github.com/NVIDIA/avgflow) | GPU generation (weights from NGC) | NVIDIA Open Model License |
| [xTB](https://github.com/grimme-lab/xtb) 6.x | GFN2 opt, SPH+mRRHO | LGPL-3.0 |
| [ORCA](https://www.faccts.de/orca/) 6.x | HF-3c single points | Free for academic use after registration; commercial licence required |
| RDKit | SMILES/XYZ, stereo, RMSD | BSD-3-Clause |

Weights, binaries and datasets are **not** included. The AvgFlow checkpoint is
about 0.89 GiB; do not commit it (`.gitignore` excludes `*.pkl`).

Stage A needs an NVIDIA GPU supported by the pinned CUDA-12 JAX build:
**compute capability ≥ 5.2** (Maxwell or newer) and **driver ≥ 525** on Linux;
**≥ 8 GiB VRAM** is recommended for the default batch at typical drug-like
sizes. Blackwell and other very new architectures are untested with jax 0.5.0.
Follow [docs/GPU.md](docs/GPU.md) for the full matrix, driver/JAX versions and a
new-machine checklist, and `THIRD_PARTY.md` for the full licence table.

---

## 4 Configure

`configs/default.yaml` is the public template: **engine paths are deliberately
empty**, so a fresh checkout starts unconfigured. Machine paths belong in
`configs/local.yaml` (gitignored):

```bash
cp configs/local.example.yaml configs/local.yaml
$EDITOR configs/local.yaml        # absolute paths to AvgFlow, xTB, ORCA
avgconf --config configs/local.yaml doctor
```

`--config` may be **repeated**; files are deep-merged left to right, later
files win. This is the intended way to combine machine paths with experiment
overrides:

```bash
# machine paths + the non-scientific smoke gates
avgconf --config configs/local.yaml --config configs/smoke.yaml run \
  --smiles 'C[C@H](O)CC' --molecule-id butanol --out runs/smoke
```

`--config` is accepted before or after the subcommand. Path values support `~`
and environment-variable expansion. Loading validates physics-level invariants,
for example: `retention_rule=free_energy_only` requires the thermochemistry
layer; `target_accepted ≤ max_raw_conformers`; `low_yield_ceiling ≥
min_accepted`.

| Section | Key knobs |
|---|---|
| `avgflow` | repo / python / checkpoint / generation_config; `device`, `batch_size` (64 → 32 → 16 fallback), `n_steps`, `max_atoms_exclusive: 100`, `timeout_seconds` |
| `xtb`, `orca` | engine binaries, `LD_LIBRARY_PATH`, extra env |
| `resources` | `total_cores`, `mem_gb`, `max_workers` (batch is serial by design) |
| `generation` | `target_accepted: 256`, `max_raw_conformers: 16384`, `round_raw_size: 2048`, stereo flags |
| `search` | `retention_rule` (`free_energy_only` or `electronic_energy_only`), `energy_window_kcal: 6.0`, `deduplicate`, `stereo`, `relaxation`, `retention`, `thermochemistry` |

Defaults target the production caliber (256 accepted frames, ≥ 20 retained
basins, 6 kcal window, top100 thermo). `configs/smoke.yaml` exists only to make
a real end-to-end run take about a minute — it is **not** a scientific
configuration.

---

## 5 CLI

Global flags: `--config FILE` (repeatable; default `configs/default.yaml`),
`-v/--verbose`, `--version`. Exit codes: `0` all molecules complete (or
`skipped`), `1` any molecule failed/waiting or a required `doctor` check failed,
`2` configuration/input error, `130` interrupted.

### `avgconf doctor`

```text
avgconf doctor [--config FILE] [--json]
```

Checks configuration loading, the AvgFlow checkout/venv/checkpoint/generation
config, the launcher path, `nvidia-smi` (model, driver, memory), the AvgFlow
venv's JAX backend and devices, xTB, ORCA (required only when
`retention_rule=free_energy_only`) and RDKit. Exit 0 only when no required check fails.

### `avgconf run`

```text
avgconf run (--input FILE | --smiles SMILES)
            [--molecule-id ID] [--charge CHARGE] [--multiplicity MULTIPLICITY]
            --out RUN_DIR [--class {all,gpu,cpu}] [--dry-run]
            [--recompute {none,generate,search,thermo,all}] [--limit N] [--json]
```

`--class all` (default) generates all molecules first, then refines them.
`--class gpu` only generates; `--class cpu` only refines and records molecules
whose generation is not complete as `waiting`.

### `avgconf generate`

```text
avgconf generate (--input FILE | --smiles SMILES)
                 [--molecule-id ID] [--charge CHARGE] [--multiplicity MULTIPLICITY]
                 --out RUN_DIR [--dry-run]
                 [--recompute {none,generate,all}] [--limit N] [--json]
```

Writes `<RUN_DIR>/<molecule_id>/00_generate/` plus `molecule.json`,
`molecule_summary.json` and `run_manifest.json`.

### `avgconf search`

```text
avgconf search --out DIR [--accepted XYZ] [--generate-manifest FILE]
               [--input FILE] [--molecule-id ID] [--smiles SMILES]
               [--charge CHARGE] [--multiplicity MULTIPLICITY]
               [--recompute {none,generate,search,thermo,all}]
               [--dry-run] [--json]
```

Directory mode (default) discovers complete generations under `--out`. With
`--accepted PATH` it refines a single `accepted.xyz`; metadata comes from the
sibling `generation_manifest.json`, or from `--input`/`--smiles`.

### `avgconf status` / `avgconf report`

```text
avgconf status  --out RUN_DIR [--molecule-id ID] [--json]
avgconf report  --out RUN_DIR [--format {text,md,csv}] [--molecule-id ID] [--json]
```

Read-only: they return 0 when rendering succeeds, even if molecules failed.

### Examples

```bash
# 0) environment readiness (fails until configs/local.yaml is filled in)
avgconf --config configs/local.yaml doctor

# 1) format-only demo: no backend is touched by --dry-run
avgconf --config configs/local.yaml run \
  --input examples/molecules.yaml --out runs/demo --dry-run

# 2) real single-molecule run: use a flexible molecule
avgconf --config configs/local.yaml generate \
  --smiles 'CCCCCCO' --molecule-id hexanol --out runs/hexanol
avgconf --config configs/local.yaml search --out runs/hexanol

# 3) batch
avgconf --config configs/local.yaml run \
  --input molecules.yaml --out runs/batch

# 4) split the stages across machines
avgconf --config configs/local.yaml run --input molecules.yaml \
  --out /shared/run --class gpu
avgconf --config configs/local.yaml run --input molecules.yaml \
  --out /shared/run --class cpu

# 5) inspect
avgconf --config configs/local.yaml status --out runs/hexanol
avgconf --config configs/local.yaml report --out runs/hexanol --format md

# 6) real end-to-end smoke, ~1 minute, NOT scientific
avgconf --config configs/local.yaml --config configs/smoke.yaml run \
  --smiles 'C[C@H](O)CC' --molecule-id butanol --out /tmp/avgconf_smoke
```

`--dry-run` writes `status="skipped"` artifacts only; it validates inputs and
configuration and never fakes a completed job.

---

## 6 Output layout

```text
<RUN_DIR>/
├── run_manifest.json            # batch summary: config hash, engines, per-molecule status
├── .avgflow_gpu.lock            # one generation process per run root
└── <molecule_id>/
    ├── molecule.json            # input snapshot (id/smiles/charge/multiplicity/...)
    ├── molecule_summary.json    # per-molecule two-stage summary
    ├── 00_generate/
    │   ├── round_0000/{raw.xyz, manifest.json}
    │   ├── round_0001/...
    │   ├── raw.xyz              # every generated frame (audit; no energies)
    │   ├── accepted.xyz         # stereo-gated frames; mirror-rescued coords committed
    │   ├── stereo.jsonl         # per-frame verdicts
    │   ├── generation_manifest.json
    │   ├── decision.json        # adaptive stopping summary
    │   └── avgflow.log
    └── 01_search/
        ├── accepted.xyz         # copy of the generation input
        ├── stereo.jsonl         # raw + post-opt verdicts
        ├── opt/conf_XXXX/       # per-frame GFN2 directory (in.xyz, xtbopt.xyz, ...)
        ├── energies.jsonl
        ├── basins.json
        ├── candidates.xyz / candidates.energies   # 6 kcal candidates (internal)
        ├── thermo/conf_XXXX/    # HF-3c and mRRHO outputs
        ├── thermo.json
        ├── conformers.xyz       # final ensemble: only successful G frames, sorted
        ├── conformers.energies  # "idx  rel_G_kcal"
        ├── best_conformer.xyz   # G-min frame
        ├── search_manifest.json
        └── refine.log
```

Consistency invariants (violations are treated as a corrupted asset, never
silently truncated):

1. `conformers.xyz` frame count == `n_conformers` == `conformers.energies` rows;
2. `accepted.xyz` frame count == upstream manifest `n_accepted`, sha256
   reproducible;
3. every final frame passes the target stereo gate, and `best_conformer.xyz` is
   the G-min of the written ensemble.

`generation_manifest.json` is the completion marker for Stage A: hashes,
seeds, per-round manifests and stereo statistics, plus GPU provenance on CUDA
runs — `gpu` (per-device `name` / `driver_version` / `memory_total`) and
`jax_devices`; the same block is inherited by `search_manifest.json` as
`generator.gpu`.
`search_manifest.json` is the completion marker for Stage B and carries the
stable `failure_type` on error.

---

## 7 Resume and recompute

Completed stages are reused only when their manifests and hashes match — reuse
never touches the GPU.

| Command | Behaviour |
|---|---|
| `--recompute none` (default) | Reuse complete manifests, per-frame `opt/` and `thermo/` artifacts; only missing work is done |
| `--recompute generate` | Force a new seed bank; downstream search is invalidated because `accepted.xyz` changes |
| `--recompute search` | Reuse generation, rerun refinement from `accepted.xyz` |
| `--recompute thermo` | Reuse GFN2 geometries and the candidate pool; rerun only HF-3c/mRRHO and the G ensemble |
| `--recompute all` | Regenerate and refine everything |

`search --recompute thermo` is the cheap path when changing thermochemistry
settings: GFN2 geometries are the most expensive intermediate product.
Partial failures keep their completed stage files for diagnosis; manifests are
written atomically (`.tmp` + `os.replace`), so an interrupted run never leaves a
half-written completion marker.

---

## 8 Real smoke on the reference machine

`docs/SMOKE.md` records a full GPU + xTB + ORCA run on 2026-12-09 (GTX 1070 Ti,
xTB 6.7.1, ORCA 6.1.1) under `configs/smoke.yaml`:

- 2-butanol `C[C@H](O)CC`: 64 generated frames → 64 stereo-accepted → 64/64
  GFN2 optimisations → post-opt pass rate 1.0 → 3 unique basins → 3 free-energy
  frames; `best_conformer.xyz` ≈ **−230.55891 Eh** (two runs differ by
  ~7×10⁻⁶ Eh), about a minute end-to-end.
- `AVGCONF_RUN_QC=1 pytest -q -m qc` runs the real xTB/ORCA unit smoke tests.

These gates are far below production (`8` accepted frames and `3` retained
basins instead of `256`/`20`). The run proves the three backends and the file
contracts work; it is **not** calibration and must not be used as data.

---

## 9 Testing

```bash
pytest -q                          # offline suite: 205 passed, 3 skipped
pytest -q -m gpu                   # real GPU generation tests (needs GPU + checkpoint)
AVGCONF_RUN_QC=1 pytest -q -m qc   # real xTB/ORCA unit smoke tests
pytest -q -m slow                  # long/end-to-end tests
```

| Marker | Meaning |
|---|---|
| `gpu` | needs CUDA + the AvgFlow checkpoint |
| `qc` | needs real xTB/ORCA binaries; also requires `AVGCONF_RUN_QC=1` |
| `slow` | long-running or end-to-end |

The default suite must stay green without a GPU, ORCA or xTB — every backend is
mocked. CI runs only the offline suite. Ported tests keep the upstream RPH
assertions so behaviour parity is testable; see [CONTRIBUTING.md](CONTRIBUTING.md).

**Using a coding agent?** Start with [AGENTS.md](AGENTS.md) — it is the
operational guide (golden rules, environment, config layout, verification
commands, repo map, pitfalls). Humans should read
[CONTRIBUTING.md](CONTRIBUTING.md) first.

---

## 10 FAQ

**Why not rank by GFN2 single points?** Measured on 200 conformers: Spearman
0.566 against optimised energies, and a `SP ≤ min+3 kcal` preselect recovers
only 42% of the true low-energy frames. GFN-FF (0.680, 1.11 kcal) and `loose`
(0.88 kcal) also fail the accuracy bar. See
[docs/WORKFLOW.md §3.1](docs/WORKFLOW.md).

**Why is there no CREST fallback?** The generation engine is a hard dependency.
If the GPU, checkpoint or stereo yield is bad, the molecule fails with a stable
code; silently substituting another engine would mix method stacks and produce
data you cannot compare.

**Why does the final ensemble have only ~100 frames?** The ensemble contains
only frames with a complete `G`; the default pool is the 100 lowest GFN2
electronic frames, escalated to `all` (≤1000) when the geometry hit guard
fires. Mixing electronic and free energies in one sorted ensemble would make
the ranking meaningless.

**Why do small molecules fail with `insufficient_candidates`?** Refinement
requires at least `min_retained` (20) unique basins inside the 6 kcal window.
Ethanol has one heavy-atom basin, so it fails by design — an ensemble of one
conformer has no statistical meaning. Use a flexible molecule for real runs;
do not lower `min_retained` just to make it pass.

**Can I run without a GPU?** Generation needs one. `avgconf search` is pure CPU
and can refine an existing `accepted.xyz`, or `--class cpu` on a run directory
produced elsewhere.

**What does `waiting` mean?** `--class cpu` was asked to refine a molecule whose
generation has not completed. It is neither success nor failure; finish
generation and rerun. `run_manifest.json` counts `n_waiting` separately.

**What does `--dry-run` do?** Validates inputs/configuration and writes
`status="skipped"` placeholders. The artifacts are not scientific data.

**Why must the GPU stage run from a checkout?** The launcher is a repository
script executed by the AvgFlow venv. A wheel-only install lacks it, so
`doctor` reports the `launcher` check as failed and generation stops early.

**Is it reproducible?** Seeds are derived deterministically from
`molecule_id + smiles + checkpoint sha256 + n_steps`, but GPU floating point is
not bit-identical (same-batch frames differ by ~2×10⁻⁶ Å between runs). Validate
with energy tolerances, not file hashes.

**Are the numbers in the docs from this project?** No. Calibration evidence in
`docs/CALIBRATION.md` and `docs/WORKFLOW.md` comes from the upstream RPH project.
The smoke run above is the only measured evidence produced by this
distribution, and it uses a non-scientific configuration.

---

## 11 License and provenance

MIT, Copyright © 2026 KE XIENING — see [LICENSE](LICENSE). The code is derived
from the MIT-licensed
[ReactionProfileHunter](https://github.com/PengYangchao0808/ReactionProfileHunter)
(Copyright © 2026 Peng Yangchao, whose notice is retained); see
[NOTICE](NOTICE) for the file-level provenance of the extraction and
[THIRD_PARTY.md](THIRD_PARTY.md) for external software and assets. No weights, binaries or datasets are redistributed:
AvgFlow weights are under the NVIDIA Open Model License, xTB is LGPL-3.0,
ORCA requires academic registration and a commercial licence for commercial
use, and RDKit is BSD-3-Clause.

This is research software provided **as is**, without warranty of any kind.
It is not a validated production tool: scientific calibration of this
distribution has not been completed, and results should be independently
checked before being used for decisions or publication.

---

## 12 Documentation map

| Document | Contents |
|---|---|
| [docs/WORKFLOW.md](docs/WORKFLOW.md) | Scientific design: two-stage pipeline, stage responsibilities, why GFN2, stereo gate, dedup, 6 kcal, top100 + hit guard, failure matrix, cost model, limits |
| [docs/CONTRACTS.md](docs/CONTRACTS.md) | Frozen interfaces: function signatures, file formats, manifest fields, CLI synopsis |
| [docs/CALIBRATION.md](docs/CALIBRATION.md) | Measured evidence from the upstream RPH calibration runs, plus how to re-measure on this machine |
| [docs/SMOKE.md](docs/SMOKE.md) | Real end-to-end validation record (GPU + xTB + ORCA) for this distribution |
| [docs/GPU.md](docs/GPU.md) | GPU stack, driver/JAX compatibility, new-machine checklist, multi-GPU/dual-node layout |
| [examples/molecules.yaml](examples/molecules.yaml) | Three example inputs with stereo/charge conventions and `reaction_center_bonds` notes |
| [AGENTS.md](AGENTS.md) | Operational guide for AI coding agents: golden rules, environment, verification commands, repository map, pitfalls |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development environment, tests, code principles, PR checklist |
| [CHANGELOG.md](CHANGELOG.md) | Release history |
