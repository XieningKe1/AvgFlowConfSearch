# Real Local Verification Record (2026-12-09)

> English | [简体中文](SMOKE.zh-CN.md)

This file records the **end-to-end verification of this project's code against real backends on this machine**, to separate two things:

- Numbers in this file: real run results of this repository's code (reproduction commands at the end of each section);
- Numbers in `docs/CALIBRATION.md`: from the original RPH V5-L4 calibration runs, **not** produced by this project.

This verification used `configs/smoke.yaml` (`target_accepted=8`, `max_raw_conformers=64`,
`min_accepted=4`, `min_retained=3`). These gates are **far below the production caliber** (256 / 20)
and only serve to verify the pipeline; **they must not be used to produce scientific data**.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1070 Ti, 8192 MiB |
| AvgFlow | 64M checkpoint (0.89 GiB), jax 0.5.0, `backend=gpu` |
| xTB | 6.7.1 (`/opt/xtb-6.7.1/bin/xtb`) |
| ORCA | 6.1.1 (`/opt/orca-6.1.1/orca`) |
| RDKit | 2026.03.6 |
| Python | 3.11 (RPH `.venv`; this project installs no extra dependencies) |

`avgconf doctor` passes all required items:

```text
[OK  ] avgflow.checkpoint   .../avgflow_64m.pkl (0.89 GiB)
[OK  ] gpu.nvidia-smi       NVIDIA GeForce GTX 1070 Ti, 580.178.04, 8192 MiB
[OK  ] gpu.driver           580.178.04 (CUDA-12 JAX needs >= 525)
[OK  ] gpu.memory           8192 MiB per GPU
[OK  ] gpu.jax              0.5.0 backend=gpu devices=cuda:0
[OK  ] xtb                  xTB 6.7.1
[OK  ] orca                 /opt/orca-6.1.1/orca
[OK  ] rdkit                2026.03.6
all required checks passed
```

## 1. GPU generation (real AvgFlow 64M)

Molecule: 2-butanol `C[C@H](O)CC` (15 atoms, 1 stereocentre).

```bash
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  generate --smiles 'C[C@H](O)CC' --molecule-id butanol \
  --out /tmp/avgconf_smoke -v
```

| Metric | Value |
|---|---:|
| Generation frames | 64 (the 64 produced within the 2048 cap of round 1) |
| Passing the stereo gate | 64 (global-mirror rescue took effect as expected; ~50% of frames with a single stereocentre are global mirrors) |
| Target accepted | 8 (reached in the first round, adaptive stopping) |
| wall (including JAX compile + checkpoint hashing) | 56.9 s |
| Artifacts | `raw.xyz`, `accepted.xyz`, `stereo.jsonl`, `generation_manifest.json`, `decision.json`, `avgflow.log` |

`generation_manifest.json` records the checkpoint sha256, the generation-config sha256,
`job_seed`/`np_seed`, the per-round manifests, `raw_sha256`/`accepted_sha256` and `complete=true`;
it also records GPU provenance (`gpu.devices`: model/driver/VRAM, `jax_devices`: e.g. `cuda:0`),
and passes it downstream via the `generator` block of `search_manifest.json`.

## 2. CPU refinement (real GFN2 + HF-3c + mRRHO)

```bash
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  search --out /tmp/avgconf_smoke -v
```

| Metric | Value |
|---|---:|
| Input frames | 64 |
| GFN2 normal opt success | 64/64 |
| post-opt stereo re-check | 64/64 (pass_rate 1.0) |
| Unique basins after symmetry-aware deduplication (0.5 Å) | 3 |
| Candidates retained within 6 kcal | 3 |
| HF-3c success / mRRHO success | 3/3, 3/3 |
| Final `conformers.xyz` | 3 frames, in ascending G order |
| best_conformer | `conf_0039`, G = **-230.55891479 Eh** |
| Relative G (kcal/mol) | 0.0 / 0.377 / 0.490 |
| `thermo_scope_actual` | `top100` (the pool is all 3 candidates) |
| `thermo_status` | `complete` |
| wall | 4.4 s |

The artifact consistency check passes: `conformers.xyz` frame count = `n_conformers` in `search_manifest.json`
= number of lines in `conformers.energies` = 3; the first token of each frame comment is G_total (hartree);
the coordinates of `best_conformer.xyz` equal the G-min frame; `opt/` has 64 per-frame directories and `thermo/` has 3.

> A second real run of the whole pipeline gave best G = `-230.558908 Eh` (about 7e-6 Eh,
> 0.004 kcal/mol, different from this run). The seed is deterministic but GPU floating point is not bitwise
> consistent, which matches the original design caliber of "acceptance by energy tolerance, not file hashes".

## 3. Reuse and layered recomputation

| Operation | Result | wall |
|---|---|---:|
| Repeated `generate` (no GPU) | `reused=true`, manifest/hashes all match | 3.9 s |
| Repeated `search` (default) | `reused=true`, no backend calls | 0.5 s |
| `search --recompute thermo` | 64/64 frames reuse GFN2 geometries (`reused=true` in `energies.jsonl`), only HF-3c/mRRHO reruns | 3.4 s |

## 4. Failure paths (real CLI)

**Molecule has too few conformers at the refinement stage**: with the smoke gate
`min_retained=3`, ethanol (1 heavy-atom backbone basin) fails correctly:

```text
ethanol  partial  complete  64  64  low_yield  failed  0  skipped
  ! only 1 candidate basins survive the 6.0 kcal window (< 3)
```

It returns code 1; the generation assets are retained, and the refinement manifest is recorded as `failed`/`insufficient_candidates`.
This is design behaviour: better to produce no ensemble than to force F2/analysis on 1 conformer.

**Preflight failure isolates one molecule**: `CC(F)Cl` has an unspecified stereocentre:

```bash
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  generate --smiles 'CC(F)Cl' --molecule-id bad --out /tmp/avgconf_bad
# exit=1; both run_manifest and molecule_summary get a failed entry;
# failure_type=stereo_unspecified_stereocentre; other molecules in the same batch keep running
```

## 5. Real QC unit tests (water)

```bash
AVGCONF_RUN_QC=1 pytest -q -m qc   # 3 passed
```

| Calculation | Result |
|---|---|
| xTB GFN2 opt (water) | E = -5.070544378448 Eh |
| xTB enso 298.15 K | G(T)=+0.002503740302 Eh, free G=-5.068040638146 Eh, n_imag=0 |
| ORCA HF-3c SP | E = -75.511744960561 Eh (ORCA 6.1.1) |

There is also a real failure probe (invalid ORCA method): it returns `success=False, rc=4`, keeps the `sp.out`
for diagnostics, raises no exception and does not block the batch.

## 6. Offline suite

```bash
pytest -q
# 205 passed, 3 skipped in ~5 s
```

The 3 skips are real-backend tests marked `@pytest.mark.qc` (skipped by default, run explicitly with
`AVGCONF_RUN_QC=1`). No offline test depends on GPU/ORCA/xTB.

## Reproduction checklist

```bash
# 0) Environment
avgconf doctor

# 1) Real full pipeline (smoke caliber)
rm -rf /tmp/avgconf_smoke
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  generate --smiles 'C[C@H](O)CC' --molecule-id butanol \
  --out /tmp/avgconf_smoke -v
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  search --out /tmp/avgconf_smoke -v
avgconf status --out /tmp/avgconf_smoke
avgconf report --out /tmp/avgconf_smoke --format md

# 2) Real QC unit tests
AVGCONF_RUN_QC=1 pytest -q -m qc

# 3) Offline suite
pytest -q
```
