# AvgFlowConfSearch

从 RPH V5-L4 抽出的**独立构象搜索项目**：AvgFlow 64M（GPU）生成构象种子，xTB
GFN2 精修，ORCA HF-3c + xTB mRRHO 计算自由能，产出按 `G` 排序的构象系综。

它取代的是"构象搜索"这一步，不是能量计算：生成模型只给几何，能量与排序全部由
xTB/ORCA 层完成。项目不依赖 RPH 的规划层、账本、资产契约或特征层，只保留两阶段
流水线所需的最小实现。

> **状态**：实现完成（2026-12-09），接口契约见 `docs/CONTRACTS.md`；离线测试套件与
> 真实 GPU/xTB/ORCA smoke 均通过，命令细节以 `avgconf <cmd> --help` 为准。
> 标定数字来自原 RPH 标定跑，**不是本项目产出**；本项目首轮标定尚未完成，见
> `docs/CALIBRATION.md`。`configs/smoke.yaml` 的 smoke 只验证链路，不是科学数据。

---

## 1 它做什么

```text
SMILES + 电荷/多重度
      │
      ├─ Stage A（GPU）  AvgFlow 64M 自适应生成 → 立体门 + 镜像救援 → accepted.xyz
      │
      └─ Stage B（CPU）  GFN2 opt → post-opt 立体复检 → 0.5 Å 对称性去重
                         → 6 kcal 电子窗 → top100(+guard) HF-3c + mRRHO
                         → conformers.xyz（G 升序）+ best_conformer.xyz
```

- **输入**：一个或多个分子（YAML/JSON 列表，或单个 `--smiles`），要求立体化学显式；
- **输出**：`conformers.xyz` / `conformers.energies` / `best_conformer.xyz`，以及可
  复算的 `generation_manifest.json`、`search_manifest.json`；
- **失败**：稳定失败码 + 已完成阶段的中间文件，不产出"看起来完成"的低质量系综；
- **重算**：生成、精修、热化学可以分层重算；热化学重算复用 GFN2 几何。

科学细节（为什么必须 GFN2、立体盲区、6 kcal、top100 取舍）见
[`docs/WORKFLOW.md`](docs/WORKFLOW.md)；标定证据与复测方法见
[`docs/CALIBRATION.md`](docs/CALIBRATION.md)；本项目本机的真实端到端验证记录
（GPU + xTB + ORCA，2026-12-09）见 [`docs/SMOKE.md`](docs/SMOKE.md)。

---

## 2 架构

```text
avgconf/
  errors.py          # ConfSearchError / PreflightError / GenerationError / SearchError
  manifest.py        # 原子写、sha256、jsonl
  xyz.py             # 多帧 XYZ 读写、能量表
  config.py          # configs/default.yaml 的类型化加载（深合并 + 不变量校验）
  molecule.py        # MoleculeSpec / load_molecules
  preflight.py       # 静态预检（无 jax）：路径、元素、原子数、立体
  generate.py        # GPU job 编排：launcher 子进程、锁、哈希校验、复用
  stereo.py          # 立体门：目标集合、逐帧判决、镜像救援、post-opt 复检
  ensemble.py        # 去重 / 能量窗 / 排序 / 多帧写出（纯函数）
  thermo.py          # HF-3c + mRRHO 聚合、top100 + hit guard、G 系综
  qc/
    xtb.py           # GFN2 opt / --bhess --enso 子进程封装
    orca.py          # HF-3c 单点封装
  search.py          # CPU job 编排：stereo → opt → post-opt → dedup → 6 kcal → thermo
  pipeline.py        # 批量编排（--class / --recompute / --limit）
  report.py          # status / report
  doctor.py          # 环境自检（avgconf doctor）
  cli.py             # argparse 入口
scripts/
  avgflow_generate.py  # 唯一 import jax/flax 的脚本，跑在 AvgFlow 自己的 venv 里
configs/default.yaml   # 全部路径、方法、数值参数
tests/                 # 离线测试（mock 后端）+ 显式标记的 gpu/qc 测试
examples/molecules.yaml
docs/
  CONTRACTS.md         # 冻结的接口契约（文件、manifest、CLI）
  WORKFLOW.md          # 科学流程与设计取舍
  CALIBRATION.md       # 标定证据与复测方法
```

设计上只有两条硬边界：

1. `scripts/avgflow_generate.py` 是唯一导入 JAX/Flax 的文件，主环境永不导入；
2. `generate.py` / `search.py` 是唯一编排后端的模块，stage 逻辑不直接 `subprocess`。

---

## 3 安装

要求：Linux、Python ≥ 3.10、RDKit；GPU 阶段需要 CUDA 显卡；精修阶段需要 xTB 与
ORCA 可执行文件。

```bash
cd ~/AvgFlowConfSearch
python -m pip install -r requirements.txt
python -m pip install -e .          # 安装 avgconf 命令与包
```

`requirements.txt` 只包含主（CPU）环境依赖：`numpy`、`rdkit`、`pyyaml`、`pytest`。

**AvgFlow 跑在独立的 venv 里**：它的 venv 需要 jax/jaxlib/flax 和官方仓库，主环境
不安装这些。三样东西必须由使用者提供：

| 资产 | 说明 |
|---|---|
| AvgFlow 官方仓库 checkout | 提供 `nn/`、`utils/` 等模块 |
| AvgFlow venv 的 python | 例如 `.../envs/avgflow/bin/python` |
| 64M checkpoint + generation config | checkpoint 约 906 MiB，受 NVIDIA Open Model License；**不进仓库** |

引擎路径默认指向本机安装（`/opt/xtb-6.7.1/bin/xtb`、`/opt/orca-6.1.1/orca`），
请按实际安装位置改配置。

---

## 4 配置

所有路径、方法、数值参数都在 `configs/default.yaml`，代码里不写死。用户配置以
**深合并**方式覆盖默认值，因此本地覆盖文件只需要写改动项（示例文件名
`configs/local.yaml`，没有随仓库提供）：

```yaml
# configs/local.yaml —— 只覆盖本机路径
avgflow:
  repo: /data/avgflow
  python: /data/envs/avgflow/bin/python
  checkpoint: /data/avgflow/checkpoints/avgflow_64m.pkl
  generation_config: /data/avgflow/config/generation_config/avgflow_64m_gen.yaml
xtb:
  binary: /data/xtb/bin/xtb
orca:
  binary: /data/orca/orca
  ld_library_path: /data/orca
```

路径值支持 `~` 与环境变量展开。加载时会校验物理级不变量，例如：

- `retention_rule=free_energy_only` 必须同时启用热化学；
- `target_accepted` 不得超过 `max_raw_conformers`；
- `low_yield_ceiling` 不得小于 `min_accepted`；
- 热化学 `scope` 只能是 `top100` 或 `all`。

主要配置段：

| 段 | 关键键 | 含义 |
|---|---|---|
| `avgflow` | `repo/python/checkpoint/generation_config/device/batch_size/...` | 生成后端与采样参数；`max_atoms_exclusive: 100` 严格 `<` |
| `xtb` / `orca` | `binary`、`env`、`ld_library_path` | 精修引擎路径 |
| `resources` | `total_cores`、`mem_gb`、`max_workers` | 并发与内存；默认串行批量 |
| `generation` | `target_accepted: 256`、`max_raw_conformers: 16384`、`round_raw_size: 2048`、`stereo.*` | 自适应停轮目标、raw 上限、立体门策略 |
| `search` | `retention_rule`、`energy_window_kcal`、`deduplicate`、`solvent`、`stereo`、`relaxation`、`retention`、`thermochemistry` | 精修与选窗；默认自由能口径 |
| `search.thermochemistry` | `scope`、`hit_count_guard`、`electronic`、`mrrho` | HF-3c + mRRHO；`top100` 默认、`min_hit: 5` 升级 |

GPU 生成在**输出根目录**持有文件锁 `<RUN_DIR>/.avgflow_gpu.lock`：同一个 `--out`
同时只允许一个生成进程（拿不到锁会以 `gpu_busy` 失败，不会并发写）。

---

## 5 CLI 速查

全局参数：`--config FILE`（默认 `configs/default.yaml`，深合并）、`-v/--verbose`、
`--version`。所有子命令都会先加载并校验配置；输入错误返回 2。

### 5.1 `run`：一键批量（生成 + 精修）

```text
avgconf run (--input FILE | --smiles SMILES)
            [--molecule-id ID] [--charge CHARGE] [--multiplicity MULTIPLICITY]
            --out RUN_DIR [--class {all,gpu,cpu}] [--dry-run]
            [--recompute {none,generate,search,thermo,all}] [--limit N] [--json]
```

- `--input`（YAML/JSON 列表）与 `--smiles`（单分子）互斥且必填；`--out` 必填；
- `--class all`（默认）：先生成全部，再精修全部；`gpu` 只生成；`cpu` 只精修，
  生成未完成的分子记为 `waiting`；
- `--limit N` 只处理前 N 个分子（用于 smoke / 预算控制）。

### 5.2 `generate`：只做 GPU 生成

```text
avgconf generate (--input FILE | --smiles SMILES)
                 [--molecule-id ID] [--charge CHARGE] [--multiplicity MULTIPLICITY]
                 --out RUN_DIR [--dry-run]
                 [--recompute {none,generate,all}] [--limit N] [--json]
```

写 `<RUN_DIR>/<molecule_id>/00_generate/`（`raw.xyz` / `accepted.xyz` /
`stereo.jsonl` / `generation_manifest.json`），并写分子级 `molecule.json` 与
`run_manifest.json`。`--dry-run` 只做输入/配置检查，写 `status="skipped"` 的占位
manifest，不生成假资产。

### 5.3 `search`：只做 CPU 精修

```text
avgconf search --out DIR [--accepted XYZ] [--generate-manifest FILE]
               [--input FILE] [--molecule-id ID] [--smiles SMILES]
               [--charge CHARGE] [--multiplicity MULTIPLICITY]
               [--recompute {none,generate,search,thermo,all}]
               [--dry-run] [--json]
```

- 目录模式（默认）：`--out` 是 `run|generate` 产出的 run 目录，自动发现
  `<out>/<id>/00_generate/generation_manifest.json`，精修其中所有生成完成的分子；
  `--input` 可显式给分子列表，`--molecule-id` 过滤单个分子；
- 单系综模式：`--accepted PATH` 指定一个 `accepted.xyz`，只精修它；分子元数据来自
  同目录的 `generation_manifest.json`，或用 `--input`/`--smiles` 提供；
- `--recompute thermo` 只重跑 HF-3c/mRRHO 层（复用 GFN2 几何）。

### 5.4 `status` / `report` / `doctor`

```text
avgconf status --out RUN_DIR [--molecule-id ID] [--json]
avgconf report --out RUN_DIR [--format {text,md,csv}] [--molecule-id ID] [--json]
avgconf doctor [--config FILE] [--json]
```

- `status` 读 run 目录的 manifest，打印每个分子的状态与关键计数（`--json` 供脚本
  消费）；`report` 渲染为 text/md/csv，便于贴到 issue 或表格里；
- 两者都是只读命令：渲染成功即返回 0，不会因为某个分子失败而返回 1；
- `doctor` 检查：配置能否加载、AvgFlow repo/python/checkpoint/generation config、
  `nvidia-smi` 与 jax backend 短探针、xTB/ORCA 可执行文件、RDKit 版本。只要没有
  必需项 `fail` 就返回 0；`warn` 可容忍（例如 jax 探针在 CPU 环境下是 warn，ORCA
  缺失也只是一条 warning，不阻塞 GPU 生成）。

### 5.5 退出码

| 退出码 | 含义 |
|---:|---|
| `0` | 分子状态全是 `complete` / `skipped`（dry-run） |
| `1` | 有分子 `failed` / `partial` / `waiting`；或 `doctor` 有必需项不通过 |
| `2` | 配置/输入错误（无法开始） |
| `130` | 用户中断（Ctrl-C） |

`status` / `report` 是只读命令，渲染成功即返回 0，不因某个分子失败而返回 1。
`run_manifest.json` 里 `n_complete` / `n_failed` / `n_waiting` 分开计数；`skipped`
（dry-run）既不算 `complete` 也不算 `failed`。

### 5.6 例子

```bash
# 环境自检
avgconf doctor

# 输入格式演示：--dry-run 不跑后端
# （乙醇只有 1 个重原子盆地，真实精修会按设计在 insufficient_candidates 失败）
avgconf generate --smiles 'CCO' --molecule-id ethanol --out runs/ethanol --dry-run

# 真实生成 + 精修：用柔性分子（1-己醇，粗估约 46 个重原子盆地）
avgconf generate --smiles 'CCCCCCO' --molecule-id hexanol --out runs/hexanol
avgconf search --out runs/hexanol

# 批量输入格式演示（dry-run；真实批量请把分子换成柔性分子）
avgconf run --input examples/molecules.yaml --out runs/demo --dry-run

# 查看与导出
avgconf status --out runs/hexanol
avgconf report --out runs/hexanol --format md

# 只重算热化学（复用 GFN2 几何）
avgconf search --out runs/hexanol --recompute thermo
```

> 精修要求 6 kcal 窗内至少有 `min_retained`(20) 个唯一盆地。乙醇这类只有 1 个重原子
> 盆地的分子会在 `insufficient_candidates` 失败，这是设计行为，不是 bug；真实数据请
> 用更柔性的分子，不建议为了跑通而调低 `min_retained`。

---

## 6 输出目录

```text
<RUN_DIR>/
├── run_manifest.json            # 批次汇总：配置 sha256、引擎版本、每分子状态
├── .avgflow_gpu.lock            # 生成阶段的输出根目录锁（运行结束后可保留）
└── <molecule_id>/
    ├── molecule.json            # 输入化学快照（molecule_id/smiles/charge/...）
    ├── molecule_summary.json    # 该分子两阶段结果的汇总
    ├── 00_generate/
    │   ├── round_0000/{raw.xyz, manifest.json}   # 逐轮检查点（可复用）
    │   ├── round_0001/...
    │   ├── raw.xyz              # 全部原始帧（审计；无能量）
    │   ├── accepted.xyz         # 下游唯一输入：目标立体 + 镜像坐标已落盘
    │   ├── stereo.jsonl         # 逐帧判决
    │   ├── generation_manifest.json
    │   ├── decision.json        # 自适应停轮摘要
    │   └── avgflow.log
    └── 01_search/
        ├── accepted.xyz         # 从 00_generate 复制（便于单目录审计）
        ├── stereo.jsonl         # raw + post_opt 判决
        ├── opt/conf_XXXX/       # 每帧独立目录：in.xyz / xtbopt.xyz / xtb.out
        ├── energies.jsonl
        ├── basins.json
        ├── candidates.xyz / candidates.energies   # 6 kcal 候选（内部）
        ├── thermo/conf_XXXX/    # hf3c 输出、xtb_enso.json
        ├── thermo.json
        ├── conformers.xyz       # 最终系综：只含成功 G 帧，按 G 升序
        ├── conformers.energies  # "idx  rel_G_kcal"
        ├── best_conformer.xyz   # G-min
        ├── search_manifest.json
        └── refine.log
```

`conformers.xyz` 的注释行首 token 是 `G_total`（hartree）；`conformers.energies`
第二列是相对 kcal/mol。三处一致性硬约束：`conformers.xyz` 帧数 =
`n_conformers` = `conformers.energies` 行数；`accepted.xyz` 帧数与上游 manifest 一致；
最终每帧都通过目标立体。

---

## 7 断点与重算

### 7.1 阶段复用（`--recompute none`，默认）

- **生成**：`generation_manifest.json` 的 `complete=true`，且 raw/accepted 的 sha256、
  帧数、符号表、smiles、checkpoint sha256、generation config sha256 全部匹配时，
  直接复用，**不碰 GPU**。
- **精修**：上游未变且该分子精修已完成时跳过；生成的哈希变化会让旧精修结果失效。
- 复用不是"看起来像"：哈希不匹配会重新生成或直接失败，不会静默读取旧系综。

### 7.2 分层重算

| 参数 | 行为 |
|---|---|
| `--recompute none` | 复用所有已完成阶段（默认） |
| `--recompute generate` | 强制重新生成，下游精修随之失效 |
| `--recompute search` | 复用生成，从 `accepted.xyz` 起重跑精修全流程 |
| `--recompute thermo` | 复用 GFN2 几何与候选池，只重跑 HF-3c/mRRHO 与 G 系综 |
| `--recompute all` | 生成 + 精修全部重跑 |

`search --recompute thermo` 是换 ORCA/xTB 热化学参数时最常用的入口：GFN2 几何是最贵
的中间产物，不必重跑。

### 7.3 中断恢复

- 生成本身按轮写 `round_XXXX/`；同一输入重跑会先复用校验通过的轮次；
- 精修逐帧写 `opt/conf_XXXX/` 与 `thermo/conf_XXXX/`，失败时已完成阶段文件保留，
  目录本身就是诊断材料；`--recompute none` 重跑同一分子时会复用已完成的逐帧产物，
  只补缺失部分；
- 所有 manifest/XYZ/能量表原子写（`.tmp` + `os.replace`），崩溃不会留下半截完成标记。

---

## 8 测试

```bash
pytest -q                 # 离线套件：全 mock，不需要 GPU/ORCA/xTB
pytest -q -m gpu          # 真实 GPU 生成（需要卡 + checkpoint）
pytest -q -m qc           # 真实 xTB/ORCA（需要二进制）
pytest -q -m slow         # 端到端/长测试
```

- 默认测试必须全绿且不依赖 GPU/ORCA/xTB；真实后端测试用 marker 显式跳过；
- 移植测试与 RPH 版本保持同一断言（只改 import），用于证明行为一致；
- `pytest -q` 是提交前的最低门槛；
- 真实 GPU/xTB/ORCA 链路已用 `configs/smoke.yaml` 跑通（2-丁醇，非科学配置），
  只证明后端可用，不产出可用数据；正式标定用 `configs/default.yaml`。

---

## 9 FAQ

**Q：为什么不能只算 GFN2 单点，省掉几何优化？**
A：标定中 SP 与 opt 的秩相关只有 0.566，`SP ≤ min+3` 只能召回 42% 的真低能构象；
GFNFF/MMFF 预优化会改变 40–44% 构象的盆地归属。详见 `docs/WORKFLOW.md` §3.1。

**Q：为什么没有 CREST 回退或 DFT？**
A：这是有意的取舍：生成引擎是硬依赖，缺失即失败；方法栈固定为 GFN2 + HF-3c + mRRHO，
不做 DFT、不做溶剂化。需要更高精度时应换项目，而不是在本项目里悄悄降级。

**Q：预检为什么拒绝我的分子？**
A：常见原因：SMILES 未指定手性/E-Z、含已定义 N 立体中心、多片段、元素不在 AvgFlow
35 元素白名单、`AddHs` 后原子数 ≥100。每条都会给出稳定的失败码。

**Q：为什么最终系综只有约 100 帧？**
A：最终文件只保留成功算出自由能的帧（默认 top100；命中数 guard 升级时最多 1000），
每帧都有同一方法栈的 G。`candidates.xyz` 里的 6 kcal 电子候选更多，但它们是内部
记录，不是最终系综。

**Q：为什么乙醇这类小分子精修会失败？**
A：精修要求 6 kcal 窗内至少有 `min_retained`(20) 个唯一盆地；乙醇只有 1 个重原子
盆地，会在 `insufficient_candidates` 失败。这是设计行为：帧数不够的系综没有统计
意义。请换更柔性的分子（如 1-己醇，粗估约 46 个盆地），不要为了跑通而调低
`min_retained`；2-丁醇只有约 3 个盆地，只适合 `configs/smoke.yaml`。

**Q：没有 GPU 能跑吗？**
A：生成阶段默认必须有 CUDA GPU（配置里 `avgflow.device: cpu` 只用于极小样本 sanity，
约 26 s/构象，不能作生产）。已有 `accepted.xyz` 时可以用 `search`（或
`run --class cpu`）在纯 CPU 机器上精修。

**Q：`waiting` 是什么？**
A：`--class cpu` 时，某个分子的生成还没有完成；它既不算成功也不算失败，补齐生成后
重跑即可。批次汇总里 `n_waiting` 单独计数。

**Q：产率低或失败怎么办？**
A：先看 `generation_manifest.json` 的 `n_accepted/n_frames` 与 `stereo.jsonl` 的失败
原因。镜像救援已自动生效；局部反转、低产率是模型对多手性中心物种的固有限制，可以
降低手性中心数、换更简单的目标，或接受 `low_stereo_yield` 失败——不要用少量帧硬做
系综。

**Q：`--dry-run` 的产物能用于分析吗？**
A：不能。dry-run 只写 `status="skipped"` 的占位文件，用于检查输入与配置。

**Q：同一输入重跑结果一样吗？**
A：种子由 `molecule_id + smiles + checkpoint_sha256 + n_steps` 确定性派生，同一
checkpoint/config 下可复现；但 GPU 浮点不是逐位一致（同 batch 前几帧约 2e-6 Å 差异），
验收用能量容差而不是文件哈希。

**Q：换 checkpoint 或采样参数后旧结果还能用吗？**
A：不能。manifest 记录 checkpoint 与 generation config 的 sha256，不匹配即拒绝复用；
需要 `--recompute generate`。

---

## 10 来源与"没有移植什么"

本项目从 RPH `V5-L4`（AvgFlow 64M 版本）抽取，代码与测试的来源如下：

| RPH 源文件 | 行数 | 本项目对应 |
|---|---:|---|
| `rph_core/utils/avgflow_interface.py` | 657 | `avgconf/preflight.py`、`avgconf/generate.py` |
| `scripts/v5/avgflow_generate.py` | 636 | `scripts/avgflow_generate.py` |
| `rph_core/v5/planning/conformer/generate.py` | 95 | `avgconf/generate.py`（编排） |
| `rph_core/utils/stereo_filter.py` | 788 | `avgconf/stereo.py` |
| `rph_core/utils/conformer_ensemble.py` | 555 | `avgconf/ensemble.py` |
| `rph_core/utils/thermo_ensemble.py` | 609 | `avgconf/thermo.py` |
| `rph_core/utils/xtb_runner.py`、`rph_core/steps/conformer_search/xtb_thermo.py` | — | `avgconf/qc/xtb.py` |
| `rph_core/utils/orca_interface.py` | — | `avgconf/qc/orca.py` |
| `rph_core/v5/planning/conformer/refine.py` | 1251 | `avgconf/search.py` |
| `rph_core/utils/qc_jobs.py`（`run_xtb_ensemble` 等批处理部分） | — | `avgconf/search.py`（编排，参考行为） |
| `rph_core/v5/planning/executor.py`（分派/证据部分） | — | 新写的 `avgconf/pipeline.py`、`avgconf/report.py`、`avgconf/cli.py`（只参考行为，未逐行移植） |
| `tests/test_v5_stereo_filter.py`、`test_v5_conformer_ensemble.py`、`test_v5_thermo_ensemble.py`、`test_v5_avgflow_adapter.py` | 191/227/337/506 | `tests/test_stereo_filter.py`、`test_ensemble.py`、`test_thermo.py`、`test_generate.py` |

**明确没有移植**（不属于本项目的职责）：

- 规划层与账本：obligations / job_key / ledger / supersede / dry-run 假资产逻辑；
- `qc_asset.v1` 资产契约与特征层（F2）的消费逻辑；
- `single_point` 独立 job 与 `rph_c` CLI；本项目以 `avgconf` 子命令替代；
- 任何 `rph_core.*` 导入（离线套件用 `grep` 保证零残留）。

许可与资产：AvgFlow 权重受 NVIDIA Open Model License 约束，checkpoint 与生成配置
**不在本仓库**；仓库只包含代码、配置模板、文档与示例输入。
