# AvgFlowConfSearch

**GPU 生成构象系综 + GFN2-xTB / HF-3c 自由能。**

[English](README.md) | 简体中文

本项目是从 [ReactionProfileHunter（RPH）](https://github.com/PengYangchao0808/ReactionProfileHunter)
V5 stage 1、level L4 中抽出的**独立构象搜索工作流**：用 NVIDIA **AvgFlow 64M**
（GPU，JAX）生成构象种子，再用 CPU 侧 **GFN2-xTB** 精修、对称性感知去重、
**6 kcal** 电子窗与 **HF-3c + GFN2-xTB mRRHO** 自由能层，为每个分子产出一个
按自由能排序的构象系综。

```text
SMILES + 电荷/多重度
      │
      ├─ Stage A（GPU）  AvgFlow 64M 自适应生成
      │                  → 逐帧立体门 + 整体镜像救援
      │                  → accepted.xyz
      │
      └─ Stage B（CPU）  GFN2-xTB opt → post-opt 立体复检
                        → 对称性感知 0.5 Å 去重
                        → 6 kcal 电子窗
                        → top100（+hit guard）HF-3c + mRRHO
                        → conformers.xyz（G 升序）+ best_conformer.xyz
```

> **状态 —— v0.1.0 研究软件。** 工作流已实现并通过测试（离线套件：205 passed、
> 3 skipped），也在真实 GPU/xTB/ORCA 栈上做过端到端 smoke。**本项目的科学标定尚未
> 重做**：`docs/` 里引用的实测数字来自上游 RPH 的标定跑，不是本发行版的结果。
> 不提供任何担保；接口与磁盘格式仍可能变化。

**目录：** [它做什么](#1-它做什么) · [设计底线](#2-设计底线改动前必读) ·
[安装](#3-安装) · [配置](#4-配置) · [CLI](#5-cli) · [输出](#6-输出目录) ·
[断点与重算](#7-断点与重算) · [真实 smoke](#8-本机真实-smoke) ·
[测试](#9-测试) · [AI agent/贡献者](#10-给-ai-agent-与贡献者) ·
[FAQ](#11-faq) · [许可](#12-许可与来源) · [文档地图](#13-文档地图)

---

## 1 它做什么

输入一个**立体化学完整指定**（含 E/Z）的分子，输出一个每帧都带绝对自由能

```text
G = E_HF3c + G_RRHO      （298.15 K，气相）
```

并按 `G` 升序排列的构象系综。最终系综里的每一帧都来自同一套方法栈，因此排序和
Boltzmann 权重可以直接比较；部分失败或降级的结果不会被写成"完成"。

| 阶段 | 运行环境 | 做什么 |
|---|---|---|
| **A — generate** | GPU + CUDA | 静态预检（路径、SMILES、原子数、元素白名单、显式立体）→ AvgFlow 64M 逐轮生成，直到 `target_accepted`（默认 256）帧通过立体门（含整体镜像救援），或达到 raw 上限 16384。镜像帧写入镜像后的坐标。产物：`raw.xyz`、`accepted.xyz`、`stereo.jsonl`、`generation_manifest.json`。 |
| **B — search** | 纯 CPU | 读 `accepted.xyz`，对每帧做 GFN2-xTB（`normal`）优化 → 无条件 post-opt 立体复检 → 对称性感知重原子 RMSD（< 0.5 Å）去重 → 6 kcal 电子窗 → 对 top100 池做 HF-3c 单点与 GFN2-xTB mRRHO（几何命中数不足时升级到 `all`）。产物：`conformers.xyz`、`conformers.energies`、`best_conformer.xyz`、`thermo.json` 与 manifest。 |

设计上替换的是**构象搜索**，不是能量计算：AvgFlow 只给几何，所有能量与排序由
xTB/ORCA 层完成。科学依据见 [docs/WORKFLOW.zh-CN.md](docs/WORKFLOW.zh-CN.md)，每一项取舍的
实测证据见 [docs/CALIBRATION.zh-CN.md](docs/CALIBRATION.zh-CN.md)。

**适用范围**：单片段有机小分子（`natoms < 100`）、元素在 AvgFlow 白名单内、
立体化学显式指定、气相、不接受已定义的 N 立体中心。

### 非目标

- 不回退 CREST 或其他生成引擎；不换 DFT；
- 不做隐式溶剂化；不做质子化态/互变异构枚举；
- 不做反应路径、TS 或 IRC；
- 不做多片段复合物；不接受已定义的 N 立体中心；
- 不产出 `conformers.xyz` / `best_conformer.xyz` 之外的下游特征、训练或报表。

### 仓库结构

```text
avgconf/                     # 主（CPU）包；从不 import jax
  config.py                  # 类型化配置、深合并、不变量校验
  molecule.py                # MoleculeSpec、YAML/JSON 输入加载
  preflight.py               # 静态 GPU 预检（路径、SMILES、原子数、元素、立体）
  generate.py                # Stage A 编排：子进程、锁、校验、复用
  stereo.py                  # 立体门、镜像救援、post-opt 复检
  ensemble.py                # 对称性去重、6 kcal 窗、系综写出
  thermo.py                  # HF-3c + mRRHO 池/聚合、Boltzmann 布居
  qc/xtb.py                  # xTB 子进程边界（GFN2 opt、SPH+mRRHO）
  qc/orca.py                 # ORCA 子进程边界（HF-3c 单点）
  search.py                  # Stage B 编排
  pipeline.py                # 批量编排、--class、汇总、run manifest
  report.py                  # status/report 渲染
  doctor.py                  # 环境检查
  cli.py                     # argparse 入口
scripts/avgflow_generate.py  # 唯一 import jax/flax 的文件；跑在 AvgFlow venv 里
MANIFEST.in                  # sdist 内容（docs、examples、launcher、许可文件）
environment.yml              # conda 环境（推荐安装，Python 3.11）
configs/
  default.yaml               # 公开默认值（引擎路径故意留空）
  local.example.yaml         # 机器模板 -> 复制为 local.yaml（已 gitignore）
  smoke.yaml                 # 非科学 smoke 门槛
docs/                        # WORKFLOW、CONTRACTS、CALIBRATION、GPU、SMOKE（含 *.zh-CN.md）
examples/molecules.yaml      # 三个示例输入
tests/                       # 离线套件 + 带标记的 gpu/qc 测试
```

---

## 2 设计底线（改动前必读）

下面这些决定是测量出来的，不是风格问题。去掉任何一条都会改变科学结论：

- **必须做完整的 GFN2 优化。** 200 个 AvgFlow 构象上，GFN2 单点与 GFN2 优化后
  能量的 Spearman 只有 **0.566**；用 `SP ≤ min+3 kcal` 预筛只能召回真低能帧的
  **42%**。GFN-FF 排序的秩相关是 **0.680**、相对能偏差均值 **1.11 kcal**；MMFF
  预优化会把 **40%** 的构象换到不同盆地；`loose` 优化平均偏差 **0.88 kcal**。
- **立体化学逐帧门控、做两次。** AvgFlow 对绝对构型和 E/Z 是盲的：约一半构象是
  整体镜像，还有局部反转。GPU 阶段做 raw 门 + 镜像救援，CPU 阶段做无条件的
  post-opt 复检；最终系综必须 100% 目标立体。
- **盆地合并在优化之后。** 对称性感知重原子 `GetBestRMS` < 0.5 Å、能量升序贪心。
  不做对称性处理时，苯环翻转、甲基互换会被误判成新盆地。
- **最终系综只保留自由能。** 没有完整 `G = E_HF3c + G_RRHO` 的帧会被丢弃，而不是
  与电子能混排。这就是系综通常只有约 100 帧、而不是上千帧的原因。
- **没有回退路径。** 不回退 CREST、不换 DFT、不换引擎。缺 GPU、缺 ORCA、产率过低、
  盆地太少都是带稳定失败码的硬失败——宁可失败可见，也不产出弱系综。

---

## 3 安装

要求：Linux、Python ≥ 3.10（3.11 实测）、RDKit。CPU 路径和离线测试套件不需要 GPU。

推荐 **conda 安装**。本文把安装分成两条路径：**给人用的**（conda，推荐）和
**给 AI agent / CI 用的**（全脚本、无交互）。两条路径装的是同一个 checkout。

### 3.1 给人用 —— 推荐 conda

推荐 conda 的原因：RDKit 与科学计算栈由 conda-forge 提供一套一致的二进制，
避免 pip/ABI 版本错配。`environment.yml` 固定 Python 3.11。

```bash
# 1) 创建并激活环境
conda env create -f environment.yml
conda activate avgconf

# 2) 以 editable 方式安装本 checkout
#    （GPU launcher 在仓库里，不属于 wheel）
python -m pip install -e ".[dev]"

# 3) 离线测试套件 —— 不需要 GPU / xTB / ORCA
pytest -q                      # 预期：205 passed, 3 skipped

# 4) 配置引擎路径，然后自检
cp configs/local.example.yaml configs/local.yaml
$EDITOR configs/local.yaml     # AvgFlow、xTB、ORCA 的绝对路径
avgconf --config configs/local.yaml doctor
```

`.[dev]` 会安装 `pytest`。运行时依赖是 `numpy`、`rdkit`、`pyyaml`；详见
`environment.yml`、`requirements.txt` 与 `pyproject.toml`。

**没有 conda 时的 pip 方案**：

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
pytest -q
```

### 3.2 给 AI agent / 自动化

同样步骤的非交互版本。在仓库根目录执行，用 `conda run -n avgconf` 避免 shell 激活：

```bash
conda env create -f environment.yml
conda run -n avgconf python -m pip install -e ".[dev]"
conda run -n avgconf avgconf --version          # avgconf 0.1.0
conda run -n avgconf pytest -q                  # 205 passed, 3 skipped

# 填好 configs/local.yaml 之后：
conda run -n avgconf avgconf --config configs/local.yaml doctor --json
```

Agent 注意事项：

- 先读 [AGENTS.md](AGENTS.md)：黄金规则、配置布局、验证命令、仓库地图和本项目特有的坑；
- `configs/default.yaml` 的引擎路径故意留空；本机路径放 `configs/local.yaml`（gitignore）。
  不要提交该文件、权重（`*.pkl`）、运行产物或 `runs/`；
- CI 用 pip 路径跑 Python 3.10/3.11（conda 面向交互/GPU 机器，不是 CI 必需）；
- GPU 阶段必须从 checkout/editable 安装（见下一节）；只装 wheel 仍可跑
  `search`/`status`/`report`。

### 3.3 GPU 生成需要 checkout / editable 安装

GPU 启动器是仓库里的 `scripts/avgflow_generate.py`，由 **AvgFlow 自己的 venv**
执行，主环境从不 import 它。它不属于 `avgconf` wheel，所以**只装 wheel 不能生成
构象**：`avgconf doctor` 的 `launcher` 检查会失败，生成在碰 GPU 之前就停止。需要
Stage A 时请从源码 checkout（或 `-e .`）安装。

### 3.4 外部软件（不随仓库分发）

| 组件 | 用途 | 许可 / 条款 |
|---|---|---|
| [AvgFlow 64M](https://github.com/NVIDIA/avgflow) | GPU 生成（权重从 NGC 下载） | NVIDIA Open Model License |
| [xTB](https://github.com/grimme-lab/xtb) 6.x | GFN2 优化、SPH+mRRHO | LGPL-3.0 |
| [ORCA](https://www.faccts.de/orca/) 6.x | HF-3c 单点 | 学术免费（需注册）；商用需授权 |
| RDKit | SMILES/XYZ、立体化学、RMSD | BSD-3-Clause |

权重、二进制与数据集都**不在仓库里**。AvgFlow checkpoint 约 0.89 GiB，**不要提交**
（`.gitignore` 已排除 `*.pkl`）。

Stage A 需要 pinned CUDA-12 JAX 构建支持的 NVIDIA GPU：**计算能力 ≥ 5.2**
（Maxwell 及更新）、Linux 驱动 **≥ 525**；默认 batch 在典型药物分子尺寸下建议
**≥ 8 GiB 显存**。Blackwell 等很新的架构未在 jax 0.5.0 下验证。完整的支持矩阵、
驱动/JAX 版本与接入清单见 [docs/GPU.zh-CN.md](docs/GPU.zh-CN.md)；完整许可表见 `THIRD_PARTY.md`。

---

## 4 配置

`configs/default.yaml` 是公开模板：**引擎路径故意留空**，所以刚 clone 下来的仓库
处于"未配置"状态。机器路径写到 `configs/local.yaml`（已 gitignore）：

```bash
cp configs/local.example.yaml configs/local.yaml
$EDITOR configs/local.yaml        # 填 AvgFlow / xTB / ORCA 的绝对路径
avgconf --config configs/local.yaml doctor
```

`--config` 可以**重复**，文件按从左到右顺序深合并，后面的覆盖前面的。推荐用它把
机器路径和实验覆盖叠起来：

```bash
# 机器路径 + 非科学 smoke 门槛
avgconf --config configs/local.yaml --config configs/smoke.yaml run \
  --smiles 'C[C@H](O)CC' --molecule-id butanol --out runs/smoke
```

`--config` 放在子命令前后都可以。路径值支持 `~` 与环境变量展开。配置加载时会校验
物理级不变量，例如：`retention_rule=free_energy_only` 必须启用热化学层；
`target_accepted ≤ max_raw_conformers`；`low_yield_ceiling ≥ min_accepted`。

| 配置段 | 关键键 |
|---|---|
| `avgflow` | repo / python / checkpoint / generation_config；`device`、`batch_size`（64 → 32 → 16 降级）、`n_steps`、`max_atoms_exclusive: 100`、`timeout_seconds` |
| `xtb`、`orca` | 引擎二进制、`LD_LIBRARY_PATH`、额外环境变量 |
| `resources` | `total_cores`、`mem_gb`、`max_workers`（批量默认串行） |
| `generation` | `target_accepted: 256`、`max_raw_conformers: 16384`、`round_raw_size: 2048`、立体门开关 |
| `search` | `retention_rule`（`free_energy_only` 或 `electronic_energy_only`）、`energy_window_kcal: 6.0`、`deduplicate`、`stereo`、`relaxation`、`retention`、`thermochemistry` |

默认值面向生产口径（256 合法帧、≥ 20 个保留盆地、6 kcal 窗、top100 热化学）。
`configs/smoke.yaml` 只是为了让真实端到端跑起来约一分钟，**不是科学配置**。

---

## 5 CLI

全局参数：`--config FILE`（可重复，默认 `configs/default.yaml`）、`-v/--verbose`、
`--version`。退出码：`0` 全部完成（或 `skipped`）；`1` 有分子失败/等待，或
`doctor` 必需项不通过；`2` 配置/输入错误；`130` 中断。

### `avgconf doctor`

```text
avgconf doctor [--config FILE] [--json]
```

检查配置加载、AvgFlow checkout/venv/checkpoint/generation config、launcher 路径、
`nvidia-smi`（型号/驱动/显存）、AvgFlow venv 的 JAX backend 与 devices、xTB、ORCA
（仅当 retention rule 需要热化学时为必需项）与 RDKit。没有必需项失败才返回 0。

### `avgconf run`

```text
avgconf run (--input FILE | --smiles SMILES)
            [--molecule-id ID] [--charge CHARGE] [--multiplicity MULTIPLICITY]
            --out RUN_DIR [--class {all,gpu,cpu}] [--dry-run]
            [--recompute {none,generate,search,thermo,all}] [--limit N] [--json]
```

`--class all`（默认）先生成全部、再精修全部；`gpu` 只生成；`cpu` 只精修，生成未
完成的分子记为 `waiting`。

### `avgconf generate`

```text
avgconf generate (--input FILE | --smiles SMILES)
                 [--molecule-id ID] [--charge CHARGE] [--multiplicity MULTIPLICITY]
                 --out RUN_DIR [--dry-run]
                 [--recompute {none,generate,all}] [--limit N] [--json]
```

写 `<RUN_DIR>/<molecule_id>/00_generate/`，以及 `molecule.json`、
`molecule_summary.json` 与 `run_manifest.json`。

### `avgconf search`

```text
avgconf search --out DIR [--accepted XYZ] [--generate-manifest FILE]
               [--input FILE] [--molecule-id ID] [--smiles SMILES]
               [--charge CHARGE] [--multiplicity MULTIPLICITY]
               [--recompute {none,generate,search,thermo,all}]
               [--dry-run] [--json]
```

默认目录模式：在 `--out` 下发现所有生成完成的分子并精修。给 `--accepted PATH`
则只精修单个 `accepted.xyz`；元数据来自同目录的 `generation_manifest.json`，或用
`--input` / `--smiles` 提供。

### `avgconf status` / `avgconf report`

```text
avgconf status  --out RUN_DIR [--molecule-id ID] [--json]
avgconf report  --out RUN_DIR [--format {text,md,csv}] [--molecule-id ID] [--json]
```

只读命令：成功渲染即返回 0，不因某个分子失败而返回 1。

### 例子

```bash
# 0) 环境自检（local.yaml 未配好时会明确失败）
avgconf --config configs/local.yaml doctor

# 1) 格式演示：--dry-run 不碰任何后端
avgconf --config configs/local.yaml run \
  --input examples/molecules.yaml --out runs/demo --dry-run

# 2) 真实单分子：用柔性分子
avgconf --config configs/local.yaml generate \
  --smiles 'CCCCCCO' --molecule-id hexanol --out runs/hexanol
avgconf --config configs/local.yaml search --out runs/hexanol

# 3) 批量
avgconf --config configs/local.yaml run \
  --input molecules.yaml --out runs/batch

# 4) 把两个阶段拆到不同机器
avgconf --config configs/local.yaml run --input molecules.yaml \
  --out /shared/run --class gpu
avgconf --config configs/local.yaml run --input molecules.yaml \
  --out /shared/run --class cpu

# 5) 查看与导出
avgconf --config configs/local.yaml status --out runs/hexanol
avgconf --config configs/local.yaml report --out runs/hexanol --format md

# 6) 真实端到端 smoke，约 1 分钟，非科学配置
avgconf --config configs/local.yaml --config configs/smoke.yaml run \
  --smiles 'C[C@H](O)CC' --molecule-id butanol --out /tmp/avgconf_smoke
```

`--dry-run` 只写 `status="skipped"` 的占位产物；它校验输入与配置，不会伪造完成。

---

## 6 输出目录

```text
<RUN_DIR>/
├── run_manifest.json            # 批次汇总：配置哈希、引擎、逐分子状态
├── .avgflow_gpu.lock            # 同一输出根只允许一个生成进程
└── <molecule_id>/
    ├── molecule.json            # 输入快照（id/smiles/charge/multiplicity/...）
    ├── molecule_summary.json    # 该分子两阶段结果汇总
    ├── 00_generate/
    │   ├── round_0000/{raw.xyz, manifest.json}
    │   ├── round_0001/...
    │   ├── raw.xyz              # 全部生成帧（审计；无能量）
    │   ├── accepted.xyz         # 通过立体门的帧；镜像坐标已落盘
    │   ├── stereo.jsonl         # 逐帧判决
    │   ├── generation_manifest.json
    │   ├── decision.json        # 自适应停轮摘要
    │   └── avgflow.log
    └── 01_search/
        ├── accepted.xyz         # 生成输入的副本
        ├── stereo.jsonl         # raw + post_opt 判决
        ├── opt/conf_XXXX/       # 每帧独立 GFN2 目录（in.xyz、xtbopt.xyz、...）
        ├── energies.jsonl
        ├── basins.json
        ├── candidates.xyz / candidates.energies   # 6 kcal 候选（内部）
        ├── thermo/conf_XXXX/    # HF-3c 与 mRRHO 输出
        ├── thermo.json
        ├── conformers.xyz       # 最终系综：只含成功 G 帧，按 G 升序
        ├── conformers.energies  # "idx  rel_G_kcal"
        ├── best_conformer.xyz   # G-min 帧
        ├── search_manifest.json
        └── refine.log
```

一致性硬约束（违反视为资产损坏，不静默截断）：

1. `conformers.xyz` 帧数 == `n_conformers` == `conformers.energies` 行数；
2. `accepted.xyz` 帧数 == 上游 manifest `n_accepted`，sha256 可复算；
3. 最终每一帧都通过目标立体，且 `best_conformer.xyz` 是所写系综的 G-min。

`generation_manifest.json` 是 Stage A 的完成提交点（哈希、种子、逐轮 manifest、
立体统计；GPU 运行时还记录 `gpu` — 每卡的 `name` / `driver_version` /
`memory_total` — 与 `jax_devices`，并会以 `generator.gpu` 继承到
`search_manifest.json`）。
`search_manifest.json` 是 Stage B 的完成提交点，失败时带稳定 `failure_type`。

---

## 7 断点与重算

只有 manifest 与哈希都匹配时才会复用已完成阶段——复用不会碰 GPU。

| 命令 | 行为 |
|---|---|
| `--recompute none`（默认） | 复用完成的 manifest、逐帧 `opt/` 与 `thermo/` 产物，只补缺失部分 |
| `--recompute generate` | 强制重新生成；`accepted.xyz` 变化会让下游精修失效 |
| `--recompute search` | 复用生成，从 `accepted.xyz` 起重跑精修 |
| `--recompute thermo` | 复用 GFN2 几何与候选池，只重跑 HF-3c/mRRHO 与 G 系综 |
| `--recompute all` | 生成 + 精修全部重跑 |

换热化学参数时 `search --recompute thermo` 是最省成本的路径：GFN2 几何是最贵的
中间产物。部分失败会保留已完成阶段文件用于诊断；manifest 均原子写
（`.tmp` + `os.replace`），中断不会留下半截完成标记。

---

## 8 本机真实 smoke

[docs/SMOKE.zh-CN.md](docs/SMOKE.zh-CN.md) 记录了一次真实的 GPU + xTB + ORCA 运行（2026-12-09，
GTX 1070 Ti、xTB 6.7.1、ORCA 6.1.1），配置为 `configs/smoke.yaml`：

- 2-丁醇 `C[C@H](O)CC`：64 帧生成 → 64 帧通过立体门 → 64/64 GFN2 优化 →
  post-opt pass rate 1.0 → 3 个唯一盆地 → 3 个自由能帧；`best_conformer.xyz`
  约 **−230.55891 Eh**（两次运行相差约 7×10⁻⁶ Eh），端到端约一分钟。
- `AVGCONF_RUN_QC=1 pytest -q -m qc` 会运行真实的 xTB/ORCA 单元 smoke。

这些门槛远低于生产口径（`8` 合法帧 / `3` 保留盆地，而生产是 `256` / `20`）。
这次运行证明三个后端和文件契约可用，**不是标定，也不能当数据使用**。

---

## 9 测试

```bash
pytest -q                          # 离线套件：205 passed, 3 skipped
pytest -q -m gpu                   # 真实 GPU 生成测试（需要 GPU + checkpoint）
AVGCONF_RUN_QC=1 pytest -q -m qc   # 真实 xTB/ORCA 单元 smoke
pytest -q -m slow                  # 长测试 / 端到端
```

| 标记 | 含义 |
|---|---|
| `gpu` | 需要 CUDA + AvgFlow checkpoint |
| `qc` | 需要真实 xTB/ORCA 二进制；同时要求 `AVGCONF_RUN_QC=1` |
| `slow` | 长耗时或端到端 |

默认套件必须在没有 GPU/ORCA/xTB 的机器上全绿（所有后端都被 mock），CI 只跑离线
套件。移植测试保留上游 RPH 的断言，用于证明行为一致；详见
[CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 10 给 AI agent 与贡献者

**用 coding agent 开发？** 先读 [AGENTS.md](AGENTS.md)——它是操作手册（黄金规则、
环境、配置布局、验证命令、仓库地图、常见坑）。人类贡献者请先读
[CONTRIBUTING.md](CONTRIBUTING.md)（开发环境、测试命令、代码原则、PR 清单）。

---

## 11 FAQ

**为什么不能用 GFN2 单点排序？** 200 个构象上 Spearman 0.566，`SP ≤ min+3 kcal`
预筛只召回 42% 的真低能帧；GFN-FF（0.680 / 1.11 kcal）和 `loose`（0.88 kcal）也
不够准。见 [docs/WORKFLOW.zh-CN.md §3.1](docs/WORKFLOW.zh-CN.md)。

**为什么没有 CREST 回退？** 生成引擎是硬依赖。GPU/checkpoint/产率有问题时，分子
以稳定失败码失败；静默换引擎会混用方法栈，产出不可比较的数据。

**为什么最终系综只有约 100 帧？** 系综只保留有完整 `G` 的帧；默认池是 GFN2 电子能
最低的 100 帧，几何命中数 guard 触发时升级到 `all`（≤1000）。把电子能与自由能混
在一个排序系综里会让排序失去意义。

**为什么小分子会 `insufficient_candidates` 失败？** 精修要求 6 kcal 窗内至少有
`min_retained`（20）个唯一盆地。乙醇只有 1 个重原子盆地，按设计失败——只有 1 个
构象的系综没有统计意义。真实数据请换柔性分子，不要为了跑通而调低 `min_retained`。

**没有 GPU 能跑吗？** 生成阶段需要 GPU。`avgconf search` 是纯 CPU 的，可以对已有
`accepted.xyz` 精修，也可以在别处生成好的 run 目录上跑 `--class cpu`。

**`waiting` 是什么？** `--class cpu` 时，某个分子的生成还没完成；它既不是成功也不是
失败。补齐生成后重跑即可，`run_manifest.json` 的 `n_waiting` 单独计数。

**`--dry-run` 做什么？** 校验输入/配置并写 `status="skipped"` 占位产物；这些产物
不是科学数据。

**为什么 GPU 阶段必须从源码安装？** 启动器是仓库里的脚本，由 AvgFlow venv 执行。
只装 wheel 时它不存在，`doctor` 的 `launcher` 检查失败，生成会在早期停止。

**结果可复现吗？** 种子由 `molecule_id + smiles + checkpoint sha256 + n_steps`
确定性派生，但 GPU 浮点不是逐位一致（同 batch 帧间约 2×10⁻⁶ Å 差异）。验收请用
能量容差，不要用文件哈希。

**文档里的数字来自本项目吗？** 不是。`docs/CALIBRATION.zh-CN.md` 与 `docs/WORKFLOW.zh-CN.md`
里的标定证据来自上游 RPH 项目；上面那次 smoke 是本发行版唯一的实测证据，而且用的是
非科学配置。

---

## 12 许可与来源

MIT，Copyright © 2026 KE XIENING，见 [LICENSE](LICENSE)。代码派生自 MIT 许可的
[ReactionProfileHunter](https://github.com/PengYangchao0808/ReactionProfileHunter)
（Copyright © 2026 Peng Yangchao，其声明已保留）；文件级抽取来源见
[NOTICE](NOTICE)，外部软件与资产见 [THIRD_PARTY.md](THIRD_PARTY.md)。仓库不重新分发任何权重、二进制或数据集：
AvgFlow 权重受 NVIDIA Open Model License 约束，xTB 是 LGPL-3.0，ORCA 需要学术
注册、商用需授权，RDKit 是 BSD-3-Clause。

本项目是**按原样**提供的研究软件，不附带任何担保。它不是经过验证的生产工具：
本发行版的科学标定尚未完成，结果在用于决策或发表前应独立复核。

---

## 13 文档地图

| 文档 | 内容 |
|---|---|
| [docs/WORKFLOW.zh-CN.md](docs/WORKFLOW.zh-CN.md) | 科学设计：两阶段流水线、阶段职责、为什么必须 GFN2、立体门、去重、6 kcal、top100 + hit guard、失败矩阵、成本模型、限制 |
| [docs/CONTRACTS.zh-CN.md](docs/CONTRACTS.zh-CN.md) | 冻结接口：函数签名、文件格式、manifest 字段、CLI 摘要 |
| [docs/CALIBRATION.zh-CN.md](docs/CALIBRATION.zh-CN.md) | 上游 RPH 标定跑的实测证据，以及在本机重测的方法 |
| [docs/SMOKE.zh-CN.md](docs/SMOKE.zh-CN.md) | 本发行版的真实端到端验证记录（GPU + xTB + ORCA） |
| [docs/GPU.zh-CN.md](docs/GPU.zh-CN.md) | GPU 栈、驱动/JAX 兼容性、新机器接入清单、多卡/双节点布局 |
| [AGENTS.md](AGENTS.md) | AI coding agent 操作手册：黄金规则、环境、验证命令、仓库地图、常见坑 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 开发环境、测试、代码原则、PR 清单 |
| [CHANGELOG.md](CHANGELOG.md) | 版本历史 |
| [examples/molecules.yaml](examples/molecules.yaml) | 三个示例输入，含立体/电荷约定与 `reaction_center_bonds` 说明 |
