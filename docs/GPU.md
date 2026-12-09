# GPU Support and Compatibility

> English | [简体中文](GPU.zh-CN.md)

In this project only **Stage A (conformer generation)** uses the GPU; Stage B (GFN2 refinement + thermochemistry) is pure CPU.
The main environment (`avgconf`) deliberately does not install JAX; all GPU computation happens inside AvgFlow's own venv,
interacting through a subprocess + file contract. "GPU compatibility" therefore collapses into a small question in this design:
**how to get the launcher running on the target machine, and to give a clear reason when it fails.**

## 1. Runtime boundary

```text
avgconf (main environment, no jax)
   │  subprocess: <avgflow.python> scripts/avgflow_generate.py ...
   ▼
AvgFlow venv (jax / jaxlib / flax)  ← CUDA compatibility issues exist only at this layer
   ▼
GPU + AvgFlow 64M checkpoint
```

- Changing the main environment's Python/driver/CUDA version does not affect the GPU path;
- A launcher crash only returns an exit code; the main flow records that molecule as `failed` and does not break the other molecules in the same batch;
- A machine without a GPU can still run `avgconf search` (as long as `accepted.xyz` already exists).

## 2. Verified reference stack

Actually run end-to-end on this machine (2026-12-09, see [SMOKE.md](SMOKE.md)):

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1070 Ti, 8192 MiB |
| Driver | 580.178.04 (`nvidia-smi` reports CUDA 13.0) |
| Python | 3.11 |
| jax / jaxlib | 0.5.0 |
| jax-cuda12-plugin / pjrt | 0.5.0 |
| flax | 0.10.2 |
| AvgFlow | official repository + 64M checkpoint (0.89 GiB) |

The jax version follows AvgFlow's official `env.yml`; when upgrading/downgrading jax, **the main environment does not need to change with it** — as long as `jax.default_backend() == "gpu"` in the venv that `avgflow.python` points to.

### 2.1 Supported GPU range

The AvgFlow environment pinned by this project uses **CUDA-12 JAX** (`jax==0.5.0` +
`jax-cuda12-plugin==0.5.0`). Per the official JAX support matrix, the CUDA-12 wheels support
NVIDIA GPUs of **SM 5.2 (Maxwell) and newer**:

| Item | Supported range | Notes |
|---|---|---|
| Vendor | **NVIDIA** | The AvgFlow reference stack is CUDA; AMD ROCm / Apple MPS / Intel oneAPI are not supported paths for this project |
| Compute capability (SM) | **≥ 5.2** (CUDA-12 JAX) | Maxwell 5.x, Pascal 6.x, Volta 7.0, Turing 7.5, Ampere 8.x, Ada 8.9, Hopper 9.0; Pascal 6.1 verified on this machine |
| Driver (Linux) | **≥ 525** | 580.178.04 on this machine; only CUDA-13 JAX requires ≥ 580, which this project does not use |
| VRAM | **≥ 8 GiB recommended** (batch 64, ≤68 atoms measured) | For smaller VRAM, lower `avgflow.batch_size`; OOM falls back 64→32→16 automatically |
| OS | **Linux x86_64** | Both the main environment and the launcher are verified on Linux; WSL2 / aarch64 unverified |
| Unverified | **New architectures such as Blackwell (SM 10.x / 12.x)** | The jax 0.5.0-era wheels do not include these cubins; defer to `jax.devices()` + one smoke run |

Note: the GPU only affects the **speed** of Stage A, not the chemical correctness of the conformers; Stage B can be completed on a machine without a GPU. GPU model/driver/VRAM are written into the `gpu` field of `generation_manifest.json`, so that reproduction can tell which class of hardware the data came from.

## 3. New machine setup steps

```bash
# 0) This project (main environment, no jax) — conda recommended
git clone <this-repo> AvgFlowConfSearch && cd AvgFlowConfSearch
conda env create -f environment.yml && conda activate avgconf
python -m pip install -e ".[dev]"

# 1) AvgFlow official repository (build its environment per its own README/env.yml)
git clone https://github.com/NVIDIA/avgflow.git /data/avgflow
#    Reference environment: python 3.11 + jax==0.5.0 + jax-cuda12-plugin==0.5.0 + flax==0.10.2
#    Check GPU visibility:
/data/envs/avgflow/bin/python -c "import jax; print(jax.devices())"

# 2) Download the 64M checkpoint (NVIDIA Open Model License, not distributed with the repository)
#    https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/resources/avgflow_64m_ckpt
#    Put it at /data/avgflow/checkpoints/avgflow_64m.pkl

# 3) Configure machine paths
cp configs/local.example.yaml configs/local.yaml
$EDITOR configs/local.yaml

# 4) Self-check: should show GPU model/driver, jax backend and devices
avgconf --config configs/local.yaml doctor

# 5) Real small-sample pipeline (~1 minute, non-scientific configuration)
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  generate --smiles 'C[C@H](O)CC' --molecule-id butanol --out /tmp/avgconf_smoke
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  search --out /tmp/avgconf_smoke
```

`doctor` output includes:

```text
[OK] gpu.nvidia-smi   NVIDIA GeForce GTX 1070 Ti, 580.178.04, 8192 MiB
[OK] gpu.driver       580.178.04 (CUDA-12 JAX needs >= 525)
[OK] gpu.memory       8192 MiB per GPU
[OK] gpu.jax          0.5.0 backend=gpu devices=cuda:0
```

The GPU model, driver and `jax.devices()` are also written into the `gpu` /
`jax_devices` fields of `generation_manifest.json`, for traceability during reproduction.

## 4. VRAM and batch

`generation.batch_size` is a sampling-throughput knob and does not affect the scientific caliber; on OOM the launcher falls back automatically:

```yaml
avgflow:
  batch_size: 64
  batch_fallbacks: [32, 16]
```

| VRAM | Suggestion | Notes |
|---|---|---|
| 8 GiB | `batch_size: 64` (default) | measured on this machine, usable up to 68 atoms; OOM drops to 32/16 automatically |
| 12–16 GiB | `batch_size: 128` can be tried | not measured; defer to one smoke run and watch the `batch_size` recorded in the manifest |
| < 8 GiB | lower `batch_size` and keep the fallbacks | if it still OOMs the job `failed` (exit 11) and no bad asset is produced |

Note: batch size changes the floating-point reduction order, and **bitwise consistency is not guaranteed**; acceptance uses energy tolerance (two runs with the same seed differ by about 1e-5 Eh).

## 5. Multi-GPU and clusters

**Multi-GPU**: there is no in-process multi-GPU partitioning. Partition run roots per GPU and run them in parallel:

```bash
CUDA_VISIBLE_DEVICES=0 avgconf --config configs/local.yaml run --input mols.yaml --out runs/gpu0 --class gpu &
CUDA_VISIBLE_DEVICES=1 avgconf --config configs/local.yaml run --input mols.yaml --out runs/gpu1 --class gpu &
wait
# then hand the 00_generate assets from runs/gpu0 and runs/gpu1 to CPU nodes for search
```

Each run root has its own `.avgflow_gpu.lock`, so different run roots can generate at the same time;
one run root allows only one generation process at any moment.

**Two nodes**:

```bash
# GPU node
avgconf --config configs/local.yaml run --input mols.yaml --out /shared/run --class gpu
# CPU node (the generation manifest is the completion commit point; unfinished molecules are recorded as waiting)
avgconf --config configs/local.yaml run --input mols.yaml --out /shared/run --class cpu
```

On shared disks the semantics of `flock` depend on the filesystem: when it is unreliable on NFS, keep the generation stage on local disk, or ensure that a run root has only one generation process.

## 6. Exit codes and troubleshooting

| Exit code | `failure_type` | Meaning | Troubleshooting |
|---:|---|---|---|
| 10 | `avgflow_10:no_gpu` | the launcher cannot see the CUDA backend | `avgflow.python -c "import jax; print(jax.default_backend())"`; check driver/jaxlib |
| 11 | `avgflow_11:oom` / `gpu_busy` | OOM, timeout, lock held, launcher crash | lower `batch_size`; check `avgflow.log`; confirm there is no second generation process |
| 12 | `avgflow_12:atom_limit` | atom-count/element/stereo preflight failure | check `failure_type`; `natoms < 100` is a hard limit |
| 13 | `avgflow_13:checkpoint` | checkpoint/config path or hash problem | verify `avgflow.checkpoint` and the file |
| 14 | `avgflow_14:low_stereo_yield` | still short of `target_accepted` at the raw cap | check `n_accepted/n_frames` and `stereo.jsonl` |

Common symptoms:

- **First round is slow (~20 s with no output)**: JAX compiles per atom count, once for each new `nat`;
  later species with the same `nat` reuse the compilation. This is normal.
- **`Terms are not compatible with solver!`**: usually an atom-count or padding issue;
  this project's preflight fails outright at ≥100 atoms (exit 12) and never reaches diffrax.
- **`RESOURCE_EXHAUSTED`**: insufficient VRAM; check whether `batch_size` in the manifest has already fallen back.
- **`gpu_busy`**: a generation process already exists for the same run root; wait for it to finish or use a new `--out`.
- **jax reports a CUDA/cuDNN version mismatch**: only affects the AvgFlow venv; reinstall the matching
  `jax-cuda12-plugin` version per its `env.yml`; the main environment does not need reinstalling.

## 7. Explicitly unsupported

| Scenario | Status |
|---|---|
| AMD / ROCm | Not supported (the official AvgFlow stack is CUDA) |
| Apple MPS | Not supported |
| CPU production generation | Not supported: ~26 s/conformer, suitable only for 1–2 frame sanity checks (`avgflow.device: cpu`) |
| In-process multi-GPU | Not supported; use separate run roots + `CUDA_VISIBLE_DEVICES` |
| ≥100 atoms | Hard rejection (AvgFlow's ARPACK branch is not reproducible) |
| Refinement without a GPU | Supported: `avgconf search` is pure CPU |
