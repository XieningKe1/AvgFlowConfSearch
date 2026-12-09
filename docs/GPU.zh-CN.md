# GPU 支持与兼容性

> [English](GPU.md) | 简体中文

本项目只有 **Stage A（构象生成）** 使用 GPU；Stage B（GFN2 精修 + 热化学）是纯 CPU。
主环境（`avgconf`）刻意不安装 JAX，GPU 计算全部发生在 AvgFlow 自己的 venv 里，
通过子进程 + 文件契约交互。因此「GPU 兼容性」在这套设计里被收敛成一个很小的问题：
**怎么让 launcher 在目标机器上跑起来，并且失败时能给出明确原因。**

## 1. 运行时边界

```text
avgconf (主环境, 无 jax)
   │  subprocess: <avgflow.python> scripts/avgflow_generate.py ...
   ▼
AvgFlow venv (jax / jaxlib / flax)  ← 只在这一层存在 CUDA 兼容性问题
   ▼
GPU + AvgFlow 64M checkpoint
```

- 主环境换 Python/驱动/CUDA 版本，不影响 GPU 路径；
- launcher 崩了只返回退出码，主流程记为该分子 `failed`，不破坏同批其他分子；
- 没有 GPU 的机器仍然可以 `avgconf search`（只要已有 `accepted.xyz`）。

## 2. 已验证的参考栈

本机真实跑通（2026-12-09，见 [SMOKE.md](SMOKE.zh-CN.md)）：

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce GTX 1070 Ti，8192 MiB |
| 驱动 | 580.178.04（`nvidia-smi` 报告 CUDA 13.0） |
| Python | 3.11 |
| jax / jaxlib | 0.5.0 |
| jax-cuda12-plugin / pjrt | 0.5.0 |
| flax | 0.10.2 |
| AvgFlow | 官方仓库 + 64M checkpoint（0.89 GiB） |

jax 版本以 AvgFlow 官方 `env.yml` 为准；升/降 jax 时**主环境不需要跟着动**，只要
`avgflow.python` 指向的 venv 里 `jax.default_backend() == "gpu"` 即可。

### 2.1 支持的 GPU 范围

本项目 pin 的 AvgFlow 环境使用 **CUDA 12 版 JAX**（`jax==0.5.0` +
`jax-cuda12-plugin==0.5.0`）。按 JAX 官方支持矩阵，CUDA 12 wheels 支持
**SM 5.2（Maxwell）及更新**的 NVIDIA GPU：

| 项 | 支持范围 | 说明 |
|---|---|---|
| 厂商 | **NVIDIA** | AvgFlow 参考栈是 CUDA；AMD ROCm / Apple MPS / Intel oneAPI 不属于本项目支持路径 |
| 计算能力（SM） | **5.2 及以上**（CUDA 12 JAX） | Maxwell 5.x、Pascal 6.x、Volta 7.0、Turing 7.5、Ampere 8.x、Ada 8.9、Hopper 9.0；本机 Pascal 6.1 实测通过 |
| 驱动（Linux） | **≥ 525** | 本机 580.178.04；CUDA 13 版 JAX 才要求 ≥ 580，本项目不用 |
| 显存 | **≥ 8 GiB 推荐**（batch 64、≤68 原子实测） | 更小显存可降 `avgflow.batch_size`；OOM 自动 64→32→16 |
| 系统 | **Linux x86_64** | 主环境与 launcher 均按 Linux 验证；WSL2 / aarch64 未验证 |
| 未验证 | **Blackwell（SM 10.x / 12.x）等新架构** | jax 0.5.0 时代的 wheels 未包含这些 cubin；以 `jax.devices()` + 一次 smoke 为准 |

注意：GPU 只影响 Stage A 的**速度**，不影响构象的化学正确性；Stage B 可以在无 GPU
的机器上完成。GPU 型号/驱动/显存会写入 `generation_manifest.json` 的 `gpu` 字段，
便于复现时判断数据来自哪类硬件。

## 3. 新机器接入步骤

```bash
# 0) 本项目主环境（无 jax）—— 推荐 conda
git clone <this-repo> AvgFlowConfSearch && cd AvgFlowConfSearch
conda env create -f environment.yml && conda activate avgconf
python -m pip install -e ".[dev]"

# 1) AvgFlow 官方仓库（按它自己的 README/env.yml 建环境）
git clone https://github.com/NVIDIA/avgflow.git /data/avgflow
#    参考环境：python 3.11 + jax==0.5.0 + jax-cuda12-plugin==0.5.0 + flax==0.10.2
#    检查 GPU 可见：
/data/envs/avgflow/bin/python -c "import jax; print(jax.devices())"

# 2) 下载 64M checkpoint（NVIDIA Open Model License，不随仓库分发）
#    https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/resources/avgflow_64m_ckpt
#    放到 /data/avgflow/checkpoints/avgflow_64m.pkl

# 3) 配置本机路径
cp configs/local.example.yaml configs/local.yaml
$EDITOR configs/local.yaml

# 4) 自检：应显示 GPU 型号/驱动、jax backend 与 devices
avgconf --config configs/local.yaml doctor

# 5) 小样本真实链路（约 1 分钟，非科学配置）
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  generate --smiles 'C[C@H](O)CC' --molecule-id butanol --out /tmp/avgconf_smoke
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  search --out /tmp/avgconf_smoke
```

`doctor` 的输出会包含：

```text
[OK] gpu.nvidia-smi   NVIDIA GeForce GTX 1070 Ti, 580.178.04, 8192 MiB
[OK] gpu.driver       580.178.04 (CUDA-12 JAX needs >= 525)
[OK] gpu.memory       8192 MiB per GPU
[OK] gpu.jax          0.5.0 backend=gpu devices=cuda:0
```

GPU 型号、驱动、`jax.devices()` 也会写进 `generation_manifest.json` 的 `gpu` /
`jax_devices` 字段，方便复现时回溯。

## 4. 显存与 batch

`generation.batch_size` 是采样吞吐旋钮，不影响科学口径；OOM 时 launcher 自动降级：

```yaml
avgflow:
  batch_size: 64
  batch_fallbacks: [32, 16]
```

| 显存 | 建议 | 说明 |
|---|---|---|
| 8 GiB | `batch_size: 64`（默认） | 本机实测 68 原子以内可用；OOM 自动降 32/16 |
| 12–16 GiB | 可试 `batch_size: 128` | 未实测；以一次 smoke 为准，留意 manifest 记录的 `batch_size` |
| < 8 GiB | 降 `batch_size` 并保留 fallbacks | 仍 OOM 则 job `failed`（exit 11），不会产出坏资产 |

注意：batch 大小会改变浮点结合顺序，**不保证逐位一致**；验收用能量容差
（同种子两次跑约 1e-5 Eh 量级差异）。

## 5. 多卡与集群

**多卡**：没有进程内多卡切分。按卡分 run root 并行即可：

```bash
CUDA_VISIBLE_DEVICES=0 avgconf --config configs/local.yaml run --input mols.yaml --out runs/gpu0 --class gpu &
CUDA_VISIBLE_DEVICES=1 avgconf --config configs/local.yaml run --input mols.yaml --out runs/gpu1 --class gpu &
wait
# 然后把 runs/gpu0、runs/gpu1 的 00_generate 资产分别交给 CPU 节点 search
```

每个 run root 有自己的 `.avgflow_gpu.lock`，因此不同 run root 可以同时生成；
同一个 run root 同一时刻只允许一个生成进程。

**双节点**：

```bash
# GPU 节点
avgconf --config configs/local.yaml run --input mols.yaml --out /shared/run --class gpu
# CPU 节点（生成 manifest 是完成提交点；未完成的分子记为 waiting）
avgconf --config configs/local.yaml run --input mols.yaml --out /shared/run --class cpu
```

共享盘上 `flock` 的语义取决于文件系统：NFS 上不可靠时，让生成阶段落在本地盘，
或保证同一 run root 只有一个生成进程。

## 6. 退出码与排查

| 退出码 | `failure_type` | 含义 | 排查 |
|---:|---|---|---|
| 10 | `avgflow_10:no_gpu` | launcher 看不到 CUDA 后端 | `avgflow.python -c "import jax; print(jax.default_backend())"`；检查驱动/jaxlib |
| 11 | `avgflow_11:oom` / `gpu_busy` | OOM、超时、锁被占、launcher 崩溃 | 降 `batch_size`；看 `avgflow.log`；确认没有第二个生成进程 |
| 12 | `avgflow_12:atom_limit` | 原子数/element/stereo 预检失败 | 看 `failure_type`；`natoms < 100` 是硬限制 |
| 13 | `avgflow_13:checkpoint` | checkpoint/配置路径或哈希问题 | 核对 `avgflow.checkpoint` 与文件 |
| 14 | `avgflow_14:low_stereo_yield` | 到 raw 上限仍不足 `target_accepted` | 看 `n_accepted/n_frames` 与 `stereo.jsonl` |

常见现象：

- **首轮很慢（约 20 s 无输出）**：JAX 按原子数编译，每个新 `nat` 一次；
  同 `nat` 的后续物种复用编译结果。属于正常现象。
- **`Terms are not compatible with solver!`**：通常是原子数或 padding 问题；
  本项目预检在 ≥100 原子时直接失败（exit 12），不会走到 diffrax。
- **`RESOURCE_EXHAUSTED`**：显存不足，观察 manifest 里的 `batch_size` 是否已降级。
- **`gpu_busy`**：同一 run root 已有生成进程；等它结束或用新的 `--out`。
- **jax 报 CUDA/cuDNN 版本不匹配**：只影响 AvgFlow venv；按其 `env.yml` 重装
  `jax-cuda12-plugin` 对应版本，主环境无需重装。

## 7. 明确不支持

| 场景 | 状态 |
|---|---|
| AMD / ROCm | 不支持（AvgFlow 官方栈是 CUDA） |
| Apple MPS | 不支持 |
| CPU 生产生成 | 不支持：约 26 s/构象，只适合 1–2 帧 sanity check（`avgflow.device: cpu`） |
| 进程内多卡 | 不支持；用独立 run root + `CUDA_VISIBLE_DEVICES` |
| ≥100 原子 | 硬拒绝（AvgFlow 的 ARPACK 分支不可复现） |
| 没有 GPU 的精修 | 支持：`avgconf search` 是纯 CPU |
