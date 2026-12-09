# 接口契约（开发协作版）

> [English](CONTRACTS.md) | 简体中文

本文件是拆分并行开发时的**硬接口**：函数签名、文件产物、manifest/evidence 字段先冻结，
再实现。改动接口必须同时改本文件。科学逻辑以 `docs/WORKFLOW.md` 为准，数值参数全部来自
`configs/default.yaml`（不要在代码里写死）。

## 包结构

```text
avgconf/
  __init__.py
  errors.py          # 已冻结：ConfSearchError / PreflightError / GenerationError / SearchError
  manifest.py        # 已冻结：sha256_file / hash_json / atomic_write_json / read_json / write_jsonl_atomic / read_jsonl
  xyz.py             # 已冻结：Frame / read_frames / write_frames / count_frames / relative_energies_kcal / write_energy_table
  config.py          # 已冻结：load_config() -> Config（dataclass 树，见文件）
  molecule.py        # 已冻结：MoleculeSpec / load_molecules
  preflight.py       # GPU 静态预检（无 jax）
  generate.py        # GPU job 编排（subprocess 调 scripts/avgflow_generate.py）
  stereo.py          # 立体化学门（从 RPH utils/stereo_filter.py 移植，逻辑不变）
  ensemble.py        # 去重/能量窗/排序（从 RPH utils/conformer_ensemble.py 移植）
  thermo.py          # HF-3c + mRRHO 聚合（从 RPH utils/thermo_ensemble.py 移植）
  qc/
    __init__.py
    xtb.py           # GFN2 opt / --bhess --enso 子进程封装
    orca.py          # HF-3c 单点封装
  search.py          # CPU job 编排（stereo -> opt -> post-opt -> dedup -> 6 kcal -> thermo）
  pipeline.py        # 批量编排（generate -> search、--class、--recompute）
  report.py          # status/report 读取 manifest
  cli.py             # argparse 入口
scripts/
  avgflow_generate.py  # 唯一 import jax/flax 的脚本，跑在 avgflow venv 里
```

## 归属与写作用域（并行开发）

| 负责人 | 文件 |
|---|---|
| chemistry-core | `avgconf/stereo.py`、`avgconf/ensemble.py`、`avgconf/thermo.py`、`tests/test_stereo*.py`、`tests/test_ensemble.py`、`tests/test_thermo.py` |
| qc-runners | `avgconf/qc/__init__.py`、`avgconf/qc/xtb.py`、`avgconf/qc/orca.py`、`tests/test_qc_xtb.py`、`tests/test_qc_orca.py` |
| gpu-generation | `avgconf/preflight.py`、`avgconf/generate.py`、`scripts/avgflow_generate.py`、`tests/test_preflight.py`、`tests/test_generate.py` |
| lead | `avgconf/{errors,manifest,xyz,config,molecule}.py`、`search.py`、`pipeline.py`、`report.py`、`cli.py`、集成测试、README/docs 收口 |

只写自己范围内的文件；跨范围需求发消息给 lead。所有模块允许 `from avgconf.errors import ...`、
`from avgconf.manifest import ...`、`from avgconf.xyz import ...`、`from avgconf.config import ...`。

## 冻结点 1：`avgconf/stereo.py`（移植）

来源：`~/RPH/rph_core/utils/stereo_filter.py`（788 行）。要求：

- 保持全部公开 API 与行为：`StereoError`、`StereoCenter`、`StereoTargets`、`StereoFrame`、
  `StereoPass`、`RawFrame`、`read_xyz_frames`、`write_xyz_frames_atomic`、
  `extract_stereo_targets`、`evaluate_frame`、`filter_raw_frames`、`filter_post_opt_frames`。
- **不改变科学逻辑**：`AssignStereochemistryFrom3D` + `AssignStereochemistry(cleanIt=True, force=True)`；
  镜像救援写入镜像坐标；E/Z 用同一套标签；N 中心显式定义 -> `StereoError`；
  不确定手性 -> `StereoError`；`post_opt` 不做镜像救援。
- 去掉 docstring 里的 RPH/V5/F2 专有叙述，保留科学解释与契约说明。
- 不 import RPH；只需 numpy + rdkit + 标准库。
- 移植 `~/RPH/tests/test_v5_stereo_filter.py`（191 行）到 `tests/test_stereo_filter.py`，只改 import。

## 冻结点 2：`avgconf/ensemble.py`（移植）

来源：`~/RPH/rph_core/utils/conformer_ensemble.py`（555 行）。保持：

- `XyzEnsembleFrame`、`OptimizedConformer`、`Basin`、`CandidateSelection`、`SymmetryAwareRmsd`、
  `read_ensemble_frames`、`write_ensemble_frames`、`write_energy_table`、`relative_energies_kcal`、
  `select_candidates`、`geometry_rule_hit`、`reaction_center_angle`、`count_geometry_hits`、
  `DEFAULT_GEOMETRY_RULE`、`HARTREE_TO_KCAL`。
- 去重必须是**对称性感知重原子 GetBestRMS、能量升序贪心、0.5 Å**；窗口先作用于唯一盆地再截断；
  `basins` 记录全部唯一盆地（`n_unique_basins` 与 cap 无关）。
- 不 import RPH；只需 numpy + rdkit。
- 移植 `~/RPH/tests/test_v5_conformer_ensemble.py`（227 行）到 `tests/test_ensemble.py`，只改 import。

## 冻结点 3：`avgconf/thermo.py`（移植）

来源：`~/RPH/rph_core/utils/thermo_ensemble.py`（609 行）。保持：

- `ThermoOptions`、`ThermoCandidate`、`ThermoRecord`、`ThermoEnsemble`、`select_thermo_pool`、
  `run_thermo_ensemble`、`write_thermo_artifacts`。
- `top100` + hit-count guard -> `all_escalated`；`G = E_HF3c + G_RRHO`；Boltzmann 布居；
  只保留成功 G 帧；`thermo_status` complete/incomplete；成功 G 帧 < `min_retained` -> `ok=False`。
- 依赖改为 `from avgconf.manifest import atomic_write_json`、`from avgconf.ensemble import ...`。
- 移植 `~/RPH/tests/test_v5_thermo_ensemble.py`（337 行）到 `tests/test_thermo.py`，只改 import；
  删除/改写任何依赖 `rph_core.utils.json_io` 的断言。

## 冻结点 4：`avgconf/qc/xtb.py`

```python
@dataclass
class XtbOptResult:
    success: bool
    energy_hartree: float | None
    coords: np.ndarray | None          # (natoms, 3) 优化后坐标
    symbols: tuple[str, ...]
    output_xyz: Path | None            # <out_dir>/xtbopt.xyz
    log_path: Path | None              # <out_dir>/xtb.out
    returncode: int | None
    error: str | None
    attempts: int
    wall_s: float

def optimize(
    input_xyz: Path, out_dir: Path, *,
    binary: Path, charge: int = 0, multiplicity: int = 1,
    opt_level: str = "normal", cycles: int | None = None,
    nproc: int = 1, gfn_level: int = 2, solvent: str | None = None,
    timeout: float | None = 600.0, env: Mapping[str, str] | None = None,
) -> XtbOptResult

@dataclass
class XtbThermoResult:
    success: bool
    g_rrho_hartree: float | None
    electronic_energy_hartree: float | None
    total_free_energy_hartree: float | None
    ledger_residual_hartree: float | None
    temperature_k: float
    n_imag: int | None
    zpve: float | None
    h_total: float | None
    enso_json: Path | None
    log_path: Path | None
    returncode: int | None
    error: str | None
    wall_s: float

def enso_thermo(
    input_xyz: Path, out_dir: Path, *,
    binary: Path, charge: int = 0, multiplicity: int = 1,
    temperature_k: float = 298.15, sthr: float = 50.0, imagthr: float = -100.0,
    nproc: int = 1, gfn_level: int = 2, bhess_level: str = "normal",
    solvent: str | None = None, max_scc_iterations: int | None = None,
    timeout: float | None = 900.0, omp_stacksize: str | None = None,
    omp_max_active_levels: int | None = 1,
    ledger_tolerance_hartree: float = 1.0e-7,
    env: Mapping[str, str] | None = None,
) -> XtbThermoResult
```

命令必须与 RPH 逐字一致（见 `~/RPH/rph_core/utils/xtb_runner.py:optimize` 与
`~/RPH/rph_core/steps/conformer_search/xtb_thermo.py:run_xtb_enso`）：

- opt：`xtb in.xyz --opt [level] [--cycles N] -P nproc --chrg q [--uhf u] [--gfn 2 --alpb solvent]`，
  cwd=每构象独立目录；能量从 `xtbopt.xyz` 第二行第一个浮点数解析。
- enso：写 `xcontrol`（`$thermo temp/sthr/imagthr` + `$symmetry maxat=1000` + `$end`），
  xyz -> `.coord`（Angstrom -> Bohr），命令
  `xtb enso_input.coord --gfn 2 --bhess normal --enso --chrg q --uhf u --parallel n -I xcontrol`；
  解析 `xtb_enso.json` 的 `G(T)` / `energy` / `free energy` / `number of imags`，校验
  `|free energy - energy - G(T)| <= 1e-7`。`OMP_STACKSIZE` 默认删除（None 时不要继承）。
- 失败是数据不是异常：返回 `success=False` + `error`；超时同理。

## 冻结点 5：`avgconf/qc/orca.py`

```python
@dataclass
class OrcaResult:
    success: bool
    energy_hartree: float | None
    output_file: Path | None
    returncode: int | None
    timed_out: bool
    error: str | None
    version: str | None
    wall_s: float

def single_point(
    input_xyz: Path, out_dir: Path, *,
    binary: Path, method: str = "HF-3c",
    charge: int = 0, multiplicity: int = 1,
    nprocs: int = 1, maxcore_mb: int | None = None,
    extra_route: str = "", timeout: float | None = 900.0,
    ld_library_path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> OrcaResult
```

- 输入：`<out_dir>/sp.inp`，内容
  ```
  ! HF-3c
  %maxcore <mb>
  %pal nprocs <n> end
  * xyz <charge> <spin>
  <坐标行>
  *
  ```
  （`method` 为 `HF-3c` 时不追加 basis；`extra_route` 原样拼在 `!` 行尾。）
- 运行：`<binary> sp.inp`，cwd=`out_dir`，注入 `LD_LIBRARY_PATH`（若配置）。
- 成功判据：进程 rc==0 且输出含 `ORCA TERMINATED NORMALLY` 且能解析最后一个
  `FINAL SINGLE POINT ENERGY`。失败保留 `.out` 诊断。

## 冻结点 6：`avgconf/preflight.py`

```python
@dataclass
class PreflightReport:
    molecule_id: str
    smiles: str
    natoms: int
    symbols: tuple[str, ...]
    n_heavy: int
    checkpoint_sha256: str
    generation_config_sha256: str | None
    n_centres: int
    n_ez_bonds: int
    warnings: tuple[str, ...]

def preflight_molecule(
    spec: MoleculeSpec, config: Config, *,
    require_avgflow: bool = True, check_gpu: bool = False,
) -> PreflightReport
```

- 静态检查（无 jax）：avgflow 路径存在（repo/python/checkpoint/generation_config）；
  SMILES 可解析、单片段、`AddHs` 原子数 `< avgflow.max_atoms_exclusive`、
  元素在 AvgFlow 35 元素白名单内；`extract_stereo_targets(require_explicit=...)` 通过。
- `check_gpu=True` 时用 `nvidia-smi -L` 判断（不 import jax）；失败抛 `PreflightError(code="no_gpu")`。
- 所有失败抛 `PreflightError(code=...)`，code 用短横线小写字符串。

## 冻结点 7：`avgconf/generate.py`

```python
@dataclass
class GenerationResult:
    status: str                      # complete | failed | skipped
    out_dir: Path
    raw_xyz: Path | None
    accepted_xyz: Path | None
    stereo_jsonl: Path | None
    manifest_path: Path | None
    log_path: Path | None
    n_frames: int
    n_accepted: int
    target_accepted: int
    n_mirrored_rescued: int
    yield_tier: str                  # failed | low_yield | normal
    reused: bool
    wall_s: float
    evidence: dict
    error: str | None = None
    failure_type: str | None = None

def run_generation(
    spec: MoleculeSpec, config: Config, out_dir: Path, *,
    dry_run: bool = False, recompute: bool = False,
    lock_dir: Path | None = None,   # default: run root derived from out_dir
) -> GenerationResult
```

- 目录：直接使用 `out_dir`（pipeline 传入 `<out>/<molecule_id>/00_generate`）。
- 复用：`generation_manifest.json` `complete=true` 且 raw/accepted 的 sha256 与帧数、
  symbols、smiles、checkpoint sha、generation-config sha 全部匹配时直接复用（不碰 GPU）。
- 调 launcher：`scripts/avgflow_generate.py`，参数集合与 RPH 适配器一致
  （`--repo/--checkpoint/--smiles/--n-seeds/--target-accepted/--round-size/--seed/--np-seed/
  --device/--batch/--batch-fallbacks/--steps/--solver/--t-schedule/--max-atoms/--out`，
  以及 3 个 stereo boolean flag、`--generation-config`）。
- 退出码映射：10 -> `no_gpu`、11 -> `oom`、12 -> `atom_limit`、13 -> `checkpoint`、
  14 -> `low_stereo_yield`；其余非零按 `oom`。**绝不**把失败写成 `complete`。
- seed：`job_seed = int(sha256(json({molecule_id, smiles, checkpoint_sha, n_steps}))[:8], 16)`，
  `np_seed = job_seed ^ 0x5EED`；同一输入重跑可复现。写入 manifest。
- GPU 文件锁：`<run_root>/.avgflow_gpu.lock` 用 `fcntl.flock` 非阻塞（run_root 是
  `avgconf run/generate` 的 `--out`，不是单个 molecule 目录；同一输出根同一时刻只允许
  一个生成进程）。
  拿不到 -> `GenerationError(..., exit_code=11, reason="gpu_busy")`。
  **不要**在每个 molecule 目录各放一把锁。
- dry-run：写 `generation_manifest.json`（`status="skipped"`, `synthetic=true`,
  `files=[]`, `complete=false`）并返回 `status="skipped"`；不生成假 done 资产。

## 冻结点 8：`avgconf/search.py`

```python
@dataclass
class SearchResult:
    status: str                      # complete | failed | skipped
    out_dir: Path
    accepted_xyz: Path | None
    stereo_jsonl: Path | None
    energies_jsonl: Path | None
    basins_path: Path | None
    candidates_xyz: Path | None
    candidates_energies: Path | None
    thermo_json: Path | None
    conformers_xyz: Path | None
    conformers_energies: Path | None
    best_conformer: Path | None
    manifest_path: Path | None
    n_conformers: int
    n_retained: int
    n_optimized: int
    n_accepted: int
    yield_tier: str
    thermo_status: str
    best_energy: dict         # {basis, hartree, relative_kcal, conf_id}
    reused: bool
    wall_s: float
    evidence: dict
    error: str | None = None
    failure_type: str | None = None

def run_search(
    accepted_xyz: Path, config: Config, out_dir: Path, *,
    generated_manifest: Path | None = None,   # 默认 accepted.xyz 的 sibling
    molecule: MoleculeSpec | None = None,     # 默认从 generation manifest 重建
    recompute: str = "none",                  # none | search | thermo | all
    dry_run: bool = False,
) -> SearchResult
```

- 输入：GPU job 的 `accepted.xyz`（已镜像救援、已立体过滤），必须同时有
  sibling `generation_manifest.json`；校验 accepted sha256 与 manifest 一致。
  `generated_manifest` 里的 smiles/charge/multiplicity 是 search 的输入来源。
- 流程（顺序固定，不猜）：
  `raw accepted 复检（不重复 raw gate，只校验帧/原子序） -> GFN2 opt（每帧独立目录、失败 500 cycles 重试一次）
   -> 无条件 post-opt stereo 复检（<0.95 failed，<0.99 warning） -> 对称性去重 0.5 Å
   -> 6 kcal 电子窗 -> [free_energy_only] top100(+guard) HF-3c + mRRHO -> G 排序系综`
  或 `[electronic_energy_only] 直接 GFN2 排序系综`。
- 产物文件名固定：`accepted.xyz`、`stereo.jsonl`、`opt/conf_XXXX/`、`energies.jsonl`、
  `basins.json`、`candidates.xyz`、`candidates.energies`、`thermo/`、`thermo.json`、
  `conformers.xyz`、`conformers.energies`、`best_conformer.xyz`、`search_manifest.json`、`refine.log`。
- 失败码（`failure_type`）：`low_stereo_yield`、`relaxation_failed`、`post_opt_stereo_failure`、
  `no_optimized_conformers`、`insufficient_candidates`、`thermo_failed`、
  `thermo_insufficient`、`final_stereo_violation`、`raw_hash_mismatch`、`atom_order_mismatch`。
  热化学层的内部 reason（`thermo_failure_strict`、`thermo_no_valid_free_energy`、
  `empty_thermo_pool`）统一归一到 `thermo_failed`；只有 `thermo_insufficient` 单独保留。
- 最终硬断言：`conformers.xyz` 每帧通过目标立体、帧数 == `n_conformers` ==
  `conformers.energies` 行数；`best_conformer` = 最低 G（或最低 E）帧。
- `thermo_status`：complete / incomplete / skipped。

## 冻结点 9：`avgconf/pipeline.py` + `avgconf/cli.py`

```python
@dataclass
class MoleculeRun:
    spec: MoleculeSpec
    generation: GenerationResult | None
    search: SearchResult | None
    status: str          # complete | partial | failed | skipped | waiting
    error: str | None

def run_batch(
    molecules: Sequence[MoleculeSpec], config: Config, out_root: Path, *,
    stage_class: str = "all",       # all | gpu | cpu
    dry_run: bool = False,
    recompute: str = "none",        # none | generate | search | thermo | all
    limit: int | None = None,
    config_path: Path | str | None = None,   # recorded in run_manifest.json
) -> list[MoleculeRun]
```

- `--class gpu` 只跑 generate；`--class cpu` 只跑 search（要求 generation 已完成，否则
  `status="waiting"` 并记录）；`--class all` 先全部 generate 再全部 search（GPU 阶段完全
  结束后再进 CPU，符合串行硬规则）。
- 输出根目录：`<out>/<molecule_id>/00_generate`、`<out>/<molecule_id>/01_search`、
  `<out>/<molecule_id>/molecule.json`（输入快照，`discover_molecules` 依赖）、
  `<out>/<molecule_id>/molecule_summary.json`、`<out>/run_manifest.json`。
- 单分子失败隔离：generate 阶段的 `PreflightError`/`GenerationError`（未真正启动 launcher
  的失败）记为该 molecule `failed`，不中断同批其他分子。
- `run_manifest.json`：schema_version、created/finished、config_sha256、engine versions、
  每个 molecule 的 status 与关键计数。
- CLI 子命令：`run`、`generate`、`search`、`status`、`report`、`doctor`。
  全局：`--config FILE`（可重复，按顺序深合并，后者覆盖前者）、
  `-v/--verbose`、`--version`。默认 `configs/default.yaml` 的引擎路径为空，
  本机路径放 `configs/local.yaml`（gitignore）；`configs/local.example.yaml` 是模板。
  - `run (--input FILE | --smiles S [--molecule-id ID] [--charge N]
    [--multiplicity N]) --out RUN [--class all|gpu|cpu] [--dry-run]
    [--recompute none|generate|search|thermo|all] [--limit N] [--json]`
  - `generate (--input FILE | --smiles S [--molecule-id ID] [--charge N]
    [--multiplicity N]) --out RUN [--dry-run] [--recompute none|generate|all]
    [--limit N] [--json]`
  - `search --out DIR [--accepted XYZ] [--generate-manifest FILE] [--input FILE]
    [--molecule-id ID] [--smiles S] [--recompute none|generate|search|thermo|all]
    [--dry-run] [--json]`
  - `status --out RUN [--molecule-id ID] [--json]`
  - `report --out RUN [--format text|md|csv] [--molecule-id ID] [--json]`
  - `doctor [--json]`
- 退出码：0 全部成功（或无 molecule 失败；`skipped` 也算 0）；1 有 molecule
  失败/等待；2 配置/输入错误；130 中断。`status`/`report`/`doctor` 是只读命令：
  status/report 成功读取即返回 0，doctor 由必需项检查结果决定 0/1。

## 文件契约（必须逐字实现）

### `generation_manifest.json`

```json
{
  "schema_version": "avgflow_generation.v1",
  "molecule_id": "row_034_1",
  "smiles": "<isomeric smiles>",
  "charge": 0,
  "multiplicity": 1,
  "model": "avgflow_64m",
  "checkpoint": "/abs/path/avgflow_64m.pkl",
  "checkpoint_sha256": "sha256:...",
  "generation_config": "/abs/path/avgflow_64m_gen.yaml",
  "generation_config_sha256": "sha256:...",
  "symbols": ["C", "C", ...],
  "natoms": 68,
  "n_seeds": 16384,
  "max_raw_conformers": 16384,
  "target_accepted": 256,
  "n_frames": 4096,
  "n_accepted": 390,
  "n_mirrored_rescued": 200,
  "stereo_filtered": true,
  "stereo": {"stage": "raw", "n_checked": 4096, "n_accepted": 390,
              "n_mirrored_rescued": 200, "n_rejected": 3706, "pass_rate": 0.095},
  "n_steps": 100, "solver": "euler", "t_schedule": "uniform",
  "batch_size": 64, "device": "gpu", "jax_version": "0.5.0",
  "jax_devices": ["cuda:0"],
  "gpu": {"devices": [{"name": "NVIDIA GeForce GTX 1070 Ti",
                        "driver_version": "580.178.04",
                        "memory_total": "8192 MiB"}]},
  "job_seed": 123456789, "np_seed": 123451737,
  "rounds": [{"round": 0, "seed": 1, "np_seed": 1, "n_raw": 2048, "batch": 64,
              "wall_s": 630.1, "raw_sha256": "sha256:...", "complete": true}],
  "raw_sha256": "sha256:...",
  "accepted_sha256": "sha256:...",
  "complete": true,
  "wall_s": 1265.0
}
```

### `search_manifest.json`

```json
{
  "schema_version": "avgconf_search.v1",
  "molecule_id": "...",
  "smiles": "...",
  "status": "complete|failed",
  "error": null,
  "failure_type": null,
  "generator": {"inherited_from": "00_generate", "model": "avgflow_64m",
                 "checkpoint_sha256": "...", "n_seeds_raw": 4096,
                 "n_accepted": 390, "raw_gate_stage": "gpu"},
  "stereo": {"checked": true, "kind": "isomeric", "target_centres": [3, 8],
              "target_ez_bonds": [], "n_checked": 4096, "n_accepted": 390,
              "n_mirrored_rescued": 200, "post_opt_check": true,
              "post_opt_checked": 390, "post_opt_rejected": 2,
              "post_opt_pass_rate": 0.9949, "min_accepted": 256, "pass": true},
  "relaxation": {"method": "GFN2-xTB", "opt_level": "normal", "n_optimized": 388,
                  "n_failed": 2, "failure_fraction": 0.005, "wall_s": 3720.0,
                  "workers": 20},
  "conformer_ensemble": {"geometry_file": "conformers.xyz",
                          "energy_file": "conformers.energies",
                          "energy_method": "HF-3c + GFN2-xTB mRRHO",
                          "energy_basis": "hf3c_plus_mrrho",
                          "n_conformers": 100, "n_seeds_raw": 4096,
                          "n_accepted_stereo": 390, "n_optimized": 388,
                          "n_unique_basins": 340, "n_retained": 100,
                          "retention_rule": "free_energy_only",
                          "energy_window_kcal": 6.0, "deduplicate": true,
                          "thermo_scope_requested": "top100",
                          "thermo_scope_actual": "top100",
                          "atom_order": "identity"},
  "thermochemistry": {"enabled": true, "status": "complete",
                       "thermo_scope_requested": "top100",
                       "thermo_scope_actual": "top100",
                       "n_pool": 100, "n_hf3c_ok": 100, "n_mrrho_ok": 100,
                       "n_valid": 100, "n_rejected": 0, "n_hit": null,
                       "electronic_method": "HF-3c",
                       "thermo_method": "GFN2-xTB SPH+mRRHO",
                       "best_thermo": "conf_0001", "best_electronic": "conf_0001"},
  "yield_tier": "normal",
  "thermo_status": "complete",
  "n_conformers": 100,
  "best_conformer": "best_conformer.xyz",
  "files": {"conformers_xyz": "conformers.xyz", "...": "..."},
  "wall_s": 4200.0
}
```

失败时 `status="failed"`、`failure_type` 写稳定码、`error` 写人话，已完成阶段的文件保留。

### `run_manifest.json`

```json
{
  "schema_version": "avgconf_run.v1",
  "project": "avgflow-conformer-search",
  "created": "2026-12-09T12:00:00+08:00",
  "finished": "...",
  "config_path": "...",
  "config_sha256": "sha256:...",
  "stage_class": "all",
  "molecules": [
    {"molecule_id": "row_034_1", "status": "complete", "error": null,
     "generation_status": "complete", "search_status": "complete",
     "n_frames": 4096, "n_accepted": 390, "n_conformers": 100,
     "yield_tier": "normal", "thermo_status": "complete"}
  ],
  "n_complete": 1, "n_failed": 0, "n_waiting": 0
}
```

## 测试要求

- `pytest -q` 必须全绿且**不依赖 GPU/ORCA/xTB**（全部 mock 或纯函数）。
- 移植测试必须证明与 RPH 行为一致（同一输入同一断言）。
- 标记：`@pytest.mark.gpu`、`@pytest.mark.qc`、`@pytest.mark.slow` 的真实后端测试默认跳过，
  用 `pytest -m gpu` 显式运行。
