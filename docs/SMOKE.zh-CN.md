# 本机真实验证记录（2026-12-09）

> [English](SMOKE.md) | 简体中文

本文件记录**本项目代码在本机真实后端上的端到端验证**，用于区分两件事：

- 本文数字：本仓库代码的真实运行结果（可复现命令在每节末尾）；
- `docs/CALIBRATION.md` 数字：来自原 RPH V5-L4 的标定跑，**不是**本项目产出。

本次验证使用 `configs/smoke.yaml`（`target_accepted=8`、`max_raw_conformers=64`、
`min_accepted=4`、`min_retained=3`）。这些门槛**远低于生产口径**（256 / 20），
只用于验证链路，**不能用来产出科学数据**。

## 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce GTX 1070 Ti, 8192 MiB |
| AvgFlow | 64M checkpoint（0.89 GiB），jax 0.5.0，`backend=gpu` |
| xTB | 6.7.1（`/opt/xtb-6.7.1/bin/xtb`） |
| ORCA | 6.1.1（`/opt/orca-6.1.1/orca`） |
| RDKit | 2026.03.6 |
| Python | 3.11（RPH `.venv`，本项目未安装额外依赖） |

`avgconf doctor` 全部必需项通过：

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

## 1. GPU 生成（真实 AvgFlow 64M）

分子：2-丁醇 `C[C@H](O)CC`（15 原子，1 个手性中心）。

```bash
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  generate --smiles 'C[C@H](O)CC' --molecule-id butanol \
  --out /tmp/avgconf_smoke -v
```

| 指标 | 值 |
|---|---:|
| 生成帧数 | 64（1 轮 2048 上限内的 64） |
| 通过立体门 | 64（其中镜像救援按预期生效；单手性中心 ~50% 整体镜像） |
| 目标 accepted | 8（首轮即达到，自适应停轮） |
| wall（含 JAX 编译 + checkpoint 哈希） | 56.9 s |
| 产物 | `raw.xyz`、`accepted.xyz`、`stereo.jsonl`、`generation_manifest.json`、`decision.json`、`avgflow.log` |

`generation_manifest.json` 记录了 checkpoint sha256、generation-config sha256、
`job_seed`/`np_seed`、逐轮 manifest、`raw_sha256`/`accepted_sha256` 与 `complete=true`；
同时记录 GPU provenance（`gpu.devices`：型号/驱动/显存，`jax_devices`：如 `cuda:0`），
并随 `search_manifest.json` 的 `generator` 块向下游透传。

## 2. CPU 精修（真实 GFN2 + HF-3c + mRRHO）

```bash
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  search --out /tmp/avgconf_smoke -v
```

| 指标 | 值 |
|---|---:|
| 输入帧 | 64 |
| GFN2 normal opt 成功 | 64/64 |
| post-opt 立体复检 | 64/64（pass_rate 1.0） |
| 对称性去重（0.5 Å）后的唯一盆地 | 3 |
| 6 kcal 内保留候选 | 3 |
| HF-3c 成功 / mRRHO 成功 | 3/3、3/3 |
| 最终 `conformers.xyz` | 3 帧，按 G 升序 |
| best_conformer | `conf_0039`，G = **-230.55891479 Eh** |
| 相对 G（kcal/mol） | 0.0 / 0.377 / 0.490 |
| `thermo_scope_actual` | `top100`（池即全部 3 个候选） |
| `thermo_status` | `complete` |
| wall | 4.4 s |

产物一致性检查通过：`conformers.xyz` 帧数 = `search_manifest.json` 的 `n_conformers`
= `conformers.energies` 行数 = 3；每帧注释首 token 是 G_total（hartree）；
`best_conformer.xyz` 坐标等于 G-min 帧；`opt/` 有 64 个逐帧目录、`thermo/` 有 3 个。

> 重复整链路的第二次真实跑得到 best G = `-230.558908 Eh`（与本次相差约 7e-6 Eh，
> 0.004 kcal/mol）。种子确定但 GPU 浮点不是逐位一致，这与原设计"验收用能量容差、
> 不用文件哈希"的口径一致。

## 3. 复用与分层重算

| 操作 | 结果 | wall |
|---|---|---:|
| 重复 `generate`（无 GPU） | `reused=true`，manifest/哈希全部匹配 | 3.9 s |
| 重复 `search`（默认） | `reused=true`，不调用后端 | 0.5 s |
| `search --recompute thermo` | 64/64 帧 GFN2 几何复用（`energies.jsonl` 中 `reused=true`），仅重跑 HF-3c/mRRHO | 3.4 s |

## 4. 失败路径（真实 CLI）

**分子在精修阶段构象太少**：乙醇（1 个重原子骨架盆地）在 smoke 门槛下
`min_retained=3` 时正确失败：

```text
ethanol  partial  complete  64  64  low_yield  failed  0  skipped
  ! only 1 candidate basins survive the 6.0 kcal window (< 3)
```

返回码 1，生成资产保留、精修 manifest 记为 `failed`/`insufficient_candidates`。
这是设计行为：宁可不产出系综，也不拿 1 个构象硬做 F2/分析。

**预检失败的单分子隔离**：`CC(F)Cl` 有未指定手性中心：

```bash
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  generate --smiles 'CC(F)Cl' --molecule-id bad --out /tmp/avgconf_bad
# exit=1；run_manifest 与 molecule_summary 均写入 failed 条目；
# failure_type=stereo_unspecified_stereocentre；同批其他分子继续执行
```

## 5. 真实 QC 单测（water）

```bash
AVGCONF_RUN_QC=1 pytest -q -m qc   # 3 passed
```

| 计算 | 结果 |
|---|---|
| xTB GFN2 opt（water） | E = -5.070544378448 Eh |
| xTB enso 298.15 K | G(T)=+0.002503740302 Eh，free G=-5.068040638146 Eh，n_imag=0 |
| ORCA HF-3c SP | E = -75.511744960561 Eh（ORCA 6.1.1） |

另有一次真实失败探针（非法 ORCA 方法）：返回 `success=False, rc=4`，保留 `sp.out`
诊断，不抛异常、不阻塞批次。

## 6. 离线套件

```bash
pytest -q
# 205 passed, 3 skipped in ~5 s
```

3 个 skip 是标记为 `@pytest.mark.qc` 的真实后端测试（默认跳过，`AVGCONF_RUN_QC=1`
显式运行）。全部离线测试不依赖 GPU/ORCA/xTB。

## 复现清单

```bash
# 0) 环境
avgconf doctor

# 1) 真实全链路（smoke 口径）
rm -rf /tmp/avgconf_smoke
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  generate --smiles 'C[C@H](O)CC' --molecule-id butanol \
  --out /tmp/avgconf_smoke -v
avgconf --config configs/local.yaml --config configs/smoke.yaml \
  search --out /tmp/avgconf_smoke -v
avgconf status --out /tmp/avgconf_smoke
avgconf report --out /tmp/avgconf_smoke --format md

# 2) 真实 QC 单测
AVGCONF_RUN_QC=1 pytest -q -m qc

# 3) 离线套件
pytest -q
```
