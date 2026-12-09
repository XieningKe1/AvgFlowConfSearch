# AvgFlow 构象搜索工作流设计

> [English](WORKFLOW.md) | 简体中文

> 状态：科学口径冻结（2026-12-08 口径），实现完成（2026-12-09），接口契约见
> `docs/CONTRACTS.md`。本文件描述**流程、判定逻辑与取舍**；函数签名、文件名、
> manifest 字段、CLI 一律以 `CONTRACTS.md` 为准，本文不重复冻结细节。
>
> **数值口径声明**：本文出现的所有实测数字都来自原 RPH V5-L4 的标定跑（2026-12-05 至
> 2026-12-08，本机 GTX 1070 Ti + 20 物理核），**不是本项目产出**，也**不是普适保证**。
> 它们的作用是证明设计选择有据可依；换机器、换数据分布后必须按 `docs/CALIBRATION.md`
> 的方法重测。本项目自己的首轮标定尚未完成（见 §9）；首个端到端 smoke 只验证链路。
>
> 实现状态：完成。离线测试套件与真实 GPU/xTB/ORCA smoke 均通过（见 §9）；本文只冻结
> 科学口径。

---

## 1 目标、范围与非目标

### 1.1 目标

给定一个指定绝对构型（含 E/Z）的分子，产出一个**按自由能排序的构象系综**：

- 每个构象都有 `G = E_HF3c + G_RRHO`（298.15 K、气相）；
- 系综里所有帧的方法栈完全一致，能量可直接比较、可做 Boltzmann 加权；
- 产物包含可复算的 manifest、逐帧立体判决与逐步可复用的中间文件；
- 既可以批量跑（`molecules.yaml`），也可以单分子跑（`--smiles`）；
- 失败时给出稳定失败码，而不是一个"看起来完成"的低质量系综。

### 1.2 范围

- 单片段中性/带电有机小分子（`natoms < 100`，严格小于）；
- 元素限定在 AvgFlow 35 元素白名单内；
- 立体化学必须在输入 SMILES 中**显式指定**（未指定的手性中心或 E/Z 直接失败）；
- 允许含 N 的普通胺/酰胺，但**已定义的 N 立体中心**在预检阶段拒绝；
- 生成用 AvgFlow 64M（GPU），精修用 xTB GFN2，电子能用 ORCA HF-3c，熵项用 xTB mRRHO；
- 每个分子一个独立输出目录，互不共享中间状态。

### 1.3 非目标（明确不做）

| 不做的事 | 原因 / 现状 |
|---|---|
| 回退到 CREST 或其他生成引擎 | 生成引擎是硬依赖；缺失即失败，不静默降级 |
| DFT 几何优化或 DFT 电子能 | 方法栈固定为 GFN2 + HF-3c；更高精度不在范围内 |
| 显式溶剂 / 溶剂化自由能 | 固定气相（`solvent: ""`）；ALPB 仅作为引擎参数保留 |
| 质子化态枚举、互变异构枚举 | 输入 SMILES 即目标化学形态；不做形态搜索 |
| 未指定立体化学的自动枚举 | 预检失败，要求调用方写清楚目标构型 |
| N 立体中心 / 多片段 / ≥100 原子 | 预检直接拒绝，不进入 GPU |
| 反应路径、TS、IRC | 只做构象系综；`reaction_center_bonds` 只用于几何命中统计 |
| 多分子复合物 / 团簇 | 只支持单片段 |
| 下游特征提取、训练、报表 | 本项目到 `conformers.xyz` / `best_conformer.xyz` 为止 |

> 一句话：**替换的是"构象搜索"，不是"能量"**。生成模型只给几何，能量与排序由
> xTB/ORCA 层负责，二者不能互相替代（证据见 §3.1）。

---

## 2 两阶段流水线

### 2.1 总览

```text
┌───────────────────────── Stage A：GPU 生成（每分子一次）─────────────────────────┐
│                                                                                  │
│  [A0] preflight（硬门禁，无 GPU 也可跑）                                          │
│        SMILES 可解析 / 单片段 / AddHs 后 natoms < 100 / 35 元素白名单             │
│        立体目标可提取（显式手性 + E/Z；已定义 N 中心 → 失败）                     │
│        AvgFlow repo / python / checkpoint / generation config 存在且可哈希        │
│          └─ 任一失败 → 该分子 failed，不生成、不回退                              │
│                                                                                  │
│  [A1] 自适应生成（AvgFlow 64M，Euler 100 步，uniform schedule）                  │
│        round 0：2048 raw ─┐                                                      │
│        round 1：2048 raw  ├─ 每轮结束立即做立体门（逐帧判目标中心 + E/Z）         │
│        ……                 ┘  合法帧数 ≥ target_accepted(256) → 停轮              │
│        raw 累计到 max_raw_conformers(16384) 仍 < 256 → failed(low_stereo_yield)  │
│                                                                                  │
│  [A2] 立体门与镜像救援（GPU 阶段内完成）                                          │
│        逐帧：AssignStereochemistryFrom3D → AssignStereochemistry(cleanIt, force)  │
│        不匹配 → 尝试整体镜像 x→−x 后再判；通过则**写镜像后的坐标**               │
│        局部反转不可救援 → 丢弃                                                    │
│                                                                                  │
│  [A3] 产物：raw.xyz（审计）/ accepted.xyz（下游唯一输入）/ stereo.jsonl / manifest │
│        generation_manifest.json 是完成提交点（complete + 哈希 + 帧数）            │
└──────────────────────────────────────────────────────────────────────────────────┘
                                   │ accepted.xyz + generation_manifest.json
                                   ▼
┌───────────────────────── Stage B：CPU 精修（每分子一次）─────────────────────────┐
│                                                                                  │
│  [B0] 输入复检：accepted 帧数 / 符号表 / sha256 与上游 manifest 一致              │
│        只做一致性校验，不重跑 raw 立体门                                          │
│                                                                                  │
│  [B1] GFN2-xTB 几何优化（normal，逐帧独立目录，失败 --cycles 500 重试一次）       │
│        失败率 > max_failure_fraction(5%) → failed(relaxation_failed)              │
│                                                                                  │
│  [B2] post-opt 立体复检（无条件，不做镜像救援）                                    │
│        不匹配帧丢弃；pass_rate < 0.95 → failed；0.95–0.99 → warning               │
│                                                                                  │
│  [B3] 对称性感知去重（重原子 GetBestRMS < 0.5 Å，能量升序贪心）                   │
│        输出唯一盆地列表与每个盆地的代表构象                                       │
│                                                                                  │
│  [B4] 6 kcal 电子候选窗（先作用于唯一盆地，再按 1000 截断）                       │
│        保留 < min_retained(20) → failed(insufficient_candidates)                  │
│                                                                                  │
│  [B5] 热化学池选择：默认 GFN2 电子最低 100 帧（top100）                           │
│        目标几何命中数 n_hit < 5 → 升级为 all（≤ max_pool=1000）                   │
│        HF-3c 单点（ORCA）+ mRRHO（xTB GFN2 --bhess --enso）                       │
│        G = E_HF3c + G_RRHO → 相对 ΔG、Boltzmann 布居、G_conf                      │
│                                                                                  │
│  [B6] 最终系综：只保留成功算出 G 的帧，按 G 升序                                   │
│        conformers.xyz（注释首 token = G_total hartree）/ conformers.energies      │
│        best_conformer.xyz = G-min                                                │
│                                                                                  │
│  [B7] 硬断言：帧数 == n_conformers == conformers.energies 行数；100% 目标立体     │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 为什么拆成两个阶段

- **资源模型不同**：GPU 阶段只做生成（一张卡、一个进程）；CPU 阶段只做 xTB/ORCA。
  两者可以分别调度、分别计费，也避免 CPU 满载时 GPU 空转。
- **重算边界不同**：重新生成（换 checkpoint、换目标产率）只需要重跑 A；换电子能/
  熵项口径只需要重跑 B 阶段的热化学层；GFN2 几何（`opt/`）是最贵的中间产物，重算
  热化学时可以复用。
- **失败隔离**：GPU 缺失、OOM、低产率在 A 阶段就失败，不会让 CPU 排队几小时才发现
  输入不合法；B 阶段失败也不会污染 A 的 `accepted.xyz`。
- **接口干净**：两个阶段之间只有 `accepted.xyz` + `generation_manifest.json` 两个
  交换文件，便于人工审计与断点重跑。

### 2.3 阶段职责表

典型耗时按 68 原子、20 物理核、20 并发的标定锚点（设计表）给出；小分子明显更快，
真实锚点见 §6。

| 阶段 | 输入 | 输出 | 失败策略 | 典型耗时（68 原子） |
|---|---|---|---|---|
| A0 preflight | 分子规格 + 配置 | 符号表、checkpoint sha256、`PreflightReport` | 任一硬门禁失败 → `failed`，不生成 | < 10 s（不含首次 JAX 初始化） |
| A1 生成 | mapped SMILES、seed、轮大小 | 逐轮 `round_XXXX/raw.xyz` + 轮 manifest | OOM 降 batch（64→32→16）；畸形帧丢弃并计数；整轮失败重试 | 2048 raw ≈ 10–11 min |
| A2 立体门 + 镜像救援 | raw 帧 + 目标立体集合 | `accepted.xyz`（含镜像坐标）、`stereo.jsonl` | 不可救援帧丢弃；accepted < 256 → `failed` | 4096 帧 ≈ 10–30 s |
| A3 完成提交 | 全部 A 产物 | `generation_manifest.json`（complete + 哈希） | 缺文件/hash 不符 → 不写 complete | 秒级 |
| B0 输入复检 | accepted + 上游 manifest | 校验结果、`generator` evidence | 帧数/符号/hash 不符 → `failed` | 秒级 |
| B1 GFN2 opt | accepted 帧（逐帧独立目录） | `opt/conf_XXXX/xtbopt.xyz`、`energies.jsonl` | 单帧重试 1 次；失败率 > 5% → `relaxation_failed` | 256 帧 ≈ 4 min（20 并发） |
| B2 post-opt 复检 | 优化后坐标 | post-opt 判决、`post_opt_pass_rate` | < 0.95 → `post_opt_stereo_failure`；< 0.99 警告 | 秒级 |
| B3 去重 | 优化构象 | `basins.json`、唯一盆地列表 | 不单独失败（无盆地才失败） | 1–3 min |
| B4 6 kcal 窗 | 唯一盆地 | `candidates.xyz`、`candidates.energies` | 保留 < 20 → `insufficient_candidates` | 秒级 |
| B5 热化学 | 6 kcal 候选（top100 或 all） | `thermo.json`、热化学逐帧记录 | 见 §5；部分失败 → `thermo_status=incomplete` | top100 ≈ 20 min；all ≈ 1.5–2 h |
| B6 最终系综 | 成功 G 帧 | `conformers.xyz`、`conformers.energies`、`best_conformer.xyz` | 成功 G 帧 < 20 → `failed` | 秒级 |
| B7 硬断言 | 最终文件 | 校验通过或失败 | 帧数/立体不一致 → `final_stereo_violation` | 秒级 |

---

## 3 关键设计决策

### 3.1 为什么必须做 GFN2 几何优化

AvgFlow 输出的是**几何**，没有能量；局部几何可信，但键长/环 puckering 未经松弛。
把单点能当排序依据会系统性错杀。标定证据（`row_034_1`，68 原子，200 构象）：

| 方案 | 与 GFN2 opt 的秩相关 | 能量偏差 | 结论 |
|---|---:|---|---|
| GFN2 单点（不优化） | Spearman **0.566** | SP 跨度 12.5 kcal、opt 跨度 7.35 kcal | 不能排序 |
| `SP ≤ min+3` 预筛 | — | 真低能（opt ≤3 kcal）98 个只召回 41 个（**42%**） | 不能预筛 |
| `SP ≤ min+10` 预筛 | — | 保留 96% 构象 | 省不了工作量 |
| GFNFF opt + GFN2 SP | **0.680** | 相对能偏差均值 **1.11 kcal**，仅 32% 在 0.5 kcal 内 | 不能排序 |
| GFNFF 预优化 + GFN2 opt | 0.772 | 中位 13.8 s vs 18.1 s；**44% 构象落到不同盆地**（几何差 > 0.5 Å） | 不能替代 |
| MMFF 预优化 + GFN2 opt | — | 时间不变；**40% 换盆地**，\|ΔE\| 均值 1.32 kcal | 不能预筛 |
| GFN2 `--opt loose` | — | 快 2.2×；\|ΔE\| 均值 **0.88 kcal**、最大 3.5 kcal | 不能作为最终能量 |
| 直接 GFN2 `normal` opt | 1.0 | 基准 | **采用** |

补充事实：

- 原始构象两两重原子 RMSD 最近邻最小 0.62 Å、中位 1.86 Å —— **没有近重复可先聚类**，
  "先聚类再精修"省不了 opt。
- 并发扩展：同一批次 20 workers 25.6 s vs 40 workers 28.5 s（0.90×），20 路是本机拐点；
  成本按**负载中位** 18.25 s/构象（p90 33 s）计，不用 4 帧顺序跑的 9.15 s 空载值。
- 47 原子的 `row_039_1` 空载中位 3.98 s，30 并发 6.0 s；精修成本随原子数近似线性。

**结论**：对（几乎）全部 accepted 帧做 GFN2 opt 是硬要求；省成本只能减 N（目标 256），
不能换成 SP、GFNFF 或 loose。GFN1 是否更接近 GFN2 未经标定，不能默认采用。

### 3.2 立体化学盲区与镜像救援

AvgFlow 64M 对绝对构型和 E/Z **是盲的**：源码里 `chiral_tag` 被计算但没有拼进原子
特征，键特征只编码键级，模型从入口就看不到构型。因此生成结果必然混入错误立体异构体。

标定证据（每物种抽 256 帧；手性体积判据，与 CIP 无关）：

| 物种 | 手性中心 | 全对 | 整体镜像（可救援） | 局部反转（不可救援） | 救援后有效产率 |
|---|---:|---:|---:|---:|---:|
| `034_1` | 1 | 126 | 130 | 0 | 100% |
| `003_1` | 1 | 123 | 133 | 0 | 100% |
| `052_1` | 2 | 99 | 104 | 53（21%） | 79% |
| `039_1` | 3 + 1 E/Z | 52 | 62 | 286 | 手性 28.5%，叠加 E/Z 后 ≈19% |

E/Z 与目标的一致率也只在 50–64% 之间（`003_1` 163/256、`006_1` 128/256、`032_1` 129/256）。
真实 5 中心产物 `sp_row_036_product` 的 raw 产率实测 **2.78%**（10240 raw → 285 合法）。

工作流的规定动作：

1. **逐帧过滤**：`AssignStereochemistryFrom3D` 之后用
   `AssignStereochemistry(cleanIt=True, force=True)` 清掉 Si(Ph)₂、tBu 这类假中心，
   只比较目标中心与 E/Z；E/Z 必须用同一套标签，不能混用其他枚举接口。
2. **整体镜像救援**：不匹配时先试 `x → −x` 再判；通过则把**镜像后的坐标**写进
   `accepted.xyz`，并记录 `mirrored=true` 与坐标哈希。只记标记不换坐标视为实现缺陷。
3. **局部反转不救**：`052_1` 的局部反转无法用整体镜像修复，直接丢弃。
4. **opt 后无条件复检**：用同一过滤器重新判 GFN2 优化后的几何，不做镜像救援；
   `pass_rate < 0.95` → 失败，0.95–0.99 → 警告；最终 `conformers.xyz` 要求 100% 目标
   立体。标定证据：`034_1` 200/200、`039_1` 400/400 帧分类一致，但 E/Z 有 1/400 帧
   在优化后翻转；`039_1` 全体 400 帧的最低能结构是一个**双中心翻转的非对映体**
   （原始记录 -1.876 kcal；而正确立体的最低能只比 CREST 高 0.008 kcal）。
   **只要 1 帧假阳性进入 top100，`best` 就会被错误非对映体劫持**，所以复检不能抽查。
5. **预检失败而不是静默放过**：未指定手性/E-Z → 预检失败；已定义 N 立体中心 →
   预检失败（过滤器排除 N 是基于"N 快速翻转"的假设，不是模型能力）。

**产率是物种属性，不是可调参数**：中心越多、环系越复杂产率越低。纯替换下不靠
"多生成一点"救场，而是靠自适应轮次补到 256；到 16384 上限仍不足就诚实失败。

### 3.3 对称性感知重原子 0.5 Å 去重

**做什么**：把"又收敛回同一个能量盆地"的构象合并成一个代表，只留能量最低的那个。
它去的是重复，不是多样性；低能盆地不会因为 dedup 被删掉。

**为什么必须做**：AvgFlow 生成上千个起点，GFN2 opt 后大量收敛到同一极小。标定证据：
`034_1` 的 600 个优化构象只对应 **430 个不同盆地**（0.5 Å 判据），`039_1` 的 400 个
对应 **307 个**。不去重会让能量均值、命中率、布居统计被"同一盆地的不同起点"灌水。

**算法**：按能量升序贪心；每个构象与所有已保留代表比较，全部 ≥ 0.5 Å 才新建盆地。

```text
# 1) 先发现全部盆地（能量升序，每个盆地保留最低成员）
basins = []
for conf in sorted(conformers, key=energy):
    if all(rmsd(conf, rep) >= 0.5 Å for rep in basin_reps):
        basins.append(conf)
# 2) 6 kcal 窗作用在唯一盆地上
retained = [b for b in basins if E(b) - E_min <= 6.0]
# 3) 最后才按 max_retained(1000) 截断
retained = retained[:1000]
```

**"对称性感知"的含义**：同一个构象，苯环翻转 180°、tBu 的甲基互换、Si 上两个相同
苯基互换时，原子编号不同但化学上是同一盆地。普通 Kabsch 会算成 0.6–0.9 Å；
RDKit `GetBestRMS` 枚举分子图的对称置换取最小 RMSD，这些情况会判成 ~0 Å。
不做对称性感知会让去重严重失效（基准里曾把覆盖度低估约 3 倍）。

**只看重原子**：H 的旋转（甲基、tBu）不构成新盆地。

**为什么在 opt 之后做**：raw 帧之间没有近重复（最近邻最小 0.62 Å、中位 1.86 Å），
提前去重既省不了 xTB，又可能把"同一盆地的不同起点"误删。opt 之后才出现大量重复。

**效率**：不做预筛是 O(n²) 次精确对齐；工程上用重原子距离矩阵的 L∞/排序距离向量
做安全预筛，只有通过预筛的才做精确 `GetBestRMS`。31 个重原子约 1 ms/对（含对称
置换），两物种合计 323k 次精确对齐约 146 s。

**边界**：0.5 Å 与 CREST/CREGEN 的盆地判据一致；1.0 Å 会把相邻盆地合并，0.25 Å 会
把同一盆地的不同环 puckering 当成两个。去重不是能量窗、不是立体过滤、也不是
"只留最好的 1000 个"（截断发生在窗口之后）。

### 3.4 6 kcal 电子候选窗

- 窗作用在 **GFN2 优化后的电子能**上，且**先作用于唯一盆地、再截断 1000**。
  先截断再去重会把"低能但排在后面的盆地"误删。
- 为什么是 6.0 kcal：这是进入昂贵热化学层的候选池上界；`row_039` 既有系综的
  `preorganization_energy = 5.53 kcal`（11/999 命中）是现成边界案例，距 6 只差
  0.47 kcal，因此 6.0 是"先量后定"的下限而非宽松值。注意 CENSO 的 6.0 是 CREST
  搜索窗，与这里"优化后电子候选窗"不是同一层语义。
- 窗内不足 `min_retained = 20` 个唯一盆地 → `insufficient_candidates`，不产出系综。

### 3.5 热化学层：top100 + hit-count guard

**做法**：对 6 kcal 候选按 GFN2 电子能升序取前 100 帧（不足 100 取全部），逐帧做

1. HF-3c 单点（ORCA，气相，1 core/job，20 并发）；
2. mRRHO（xTB `--gfn 2 --bhess normal --enso`，298.15 K，`sthr=50`，`imagthr=-100`）；
3. `G = E_HF3c + G_RRHO`；相对 ΔG、Boltzmann 布居、`G_conf`。

**hit-count guard**：若这 100 帧里满足目标几何规则（`reaction_center_bonds` 描述的
成键距离/角度）的帧数 `n_hit < 5`，自动把池升级为 `all`（仍受 `max_pool=1000` 约束），
并记 `thermo_scope_actual = "all_escalated"`。理由：`row_039` 的 999 帧里只有 11 个
命中（1.1%），100 帧时"0 命中"的概率约 33%；不升级会让几何命中统计静默缺失。
没有提供 `reaction_center_bonds` 时 `n_hit` 记为 `null`，guard 不触发。

**为什么最终系综只有 G**：`conformers.xyz` 只保留成功算出自由能的帧（默认 ≤100，
升级 all 时 ≤1000），按 G 升序，注释首 token 写 `G_total`；6 kcal 内没进热化学池的
帧直接丢弃。这样下游读到的每一帧都是**同一方法栈的自由能**，排序与 Boltzmann 权重
才有意义；代价是系综帧数从"最多 1000 个电子能帧"降到约 100，下游特征分布会变，
必须按新口径重新标定。`best_conformer.xyz` 取成功 G 帧的 G-min。

**热化学失败语义**（见 §5）：

- 单帧失败（HF-3c 无能量 / mRRHO 无 `G(T)` / 有虚频）→ 排除该帧并记录；
- 部分失败但成功帧 ≥ 20 → 只保留成功帧，`thermo_status = "incomplete"`；
- 成功帧 < 20 → `failed`（`thermo_insufficient`），**绝不回退到电子能系综**；
- `failure_policy: strict` 时任一失败即失败；默认 `defer` 与 CENSO-lite 一致。

**top100 的边界**：`row_034_1` 的 150 构象标定显示，按 GFN2 电子能取的 top100 覆盖了
自由能 Boltzmann 布居的 **99.5%**，布居 >1% 的构象 0 个在 top100 之外，最大电子排名
为 25；自由能 top100 与电子 top100 重叠 88/100。但该样本只有 150 帧（生产是"约 640 个
6 kcal 盆地取 100"），**不能直接外推**，所以默认 top100 + guard，并要求本项目首轮标定复核；
不达标自动 escalated 到 all。

**HF-3c 不能省**：HF-3c 与 GFN2 电子能的秩相关为 0.848，mRRHO 的 `G(T)` 在 150 帧上
跨度 3.38 kcal、总 G 跨度 8.73 kcal。只用 GFN2 选 best 会在 1 kcal 量级上排错，
所以需要电子能单点 + 熵项两层。

### 3.6 原子序与哈希

- 输出原子序固定为 `Chem.AddHs(Chem.MolFromSmiles(smiles))`：重原子按 SMILES 解析序，
  H 追加在尾部；全流程零置换。用键长反证：4 物种 × 64 帧 × 全部化学键，平均偏差
  0.023 Å、最大 0.287 Å（存在置换会立刻崩坏）。
- 符号表逐位比对；不匹配即 `atom_order_mismatch`，绝不猜置换。
- 所有 manifest/XYZ/energies 原子写（`.tmp` + `os.replace`），manifest 最后写，作为
  阶段完成提交点。sha256 带 `sha256:` 前缀统一存储，比较前先剥离前缀。

---

## 4 数据契约摘要

完整字段与文件名以 `docs/CONTRACTS.md` 为准；这里只列读者需要建立的心智模型。

| 文件 | 角色 | 关键约束 |
|---|---|---|
| `00_generate/raw.xyz` | 全部生成帧（审计用） | 无能量；帧数 = manifest `n_frames`；≤ 16384 |
| `00_generate/accepted.xyz` | 下游唯一生成输入 | 只含目标立体；镜像帧坐标已翻转；帧数 = `n_accepted` |
| `00_generate/stereo.jsonl` | 逐帧判决 | `ok/mirrored/n_centres/n_inverted/ez_ok/reason/coord_sha256` |
| `00_generate/generation_manifest.json` | 完成提交点 | `complete=true` + raw/accepted 哈希 + 符号表 + 立体统计 |
| `01_search/opt/conf_XXXX/` | GFN2 中间产物 | 每帧独立目录（`xtbopt.xyz` 文件名固定，不能共用） |
| `01_search/energies.jsonl` | 逐帧 opt 结果 | `conf_id/status/energy_hartree/attempts/error` |
| `01_search/basins.json` | 去重盆地 | `n_unique_basins` 与保留上限无关；含成员列表 |
| `01_search/candidates.xyz` + `.energies` | 6 kcal 候选（内部） | 不代表最终系综；不对外声明为能量来源 |
| `01_search/thermo.json` | 热化学聚合 | scope requested/actual、n_hit、n_valid、逐帧 G/布居、`status` |
| `01_search/conformers.xyz` + `.energies` | 最终系综 | 只含成功 G 帧；按 G 升序；注释首 token = `G_total` |
| `01_search/best_conformer.xyz` | G-min 几何 | 必须与最终系综同立体 |
| `01_search/search_manifest.json` | 完成提交点 | 失败时保留已完成阶段文件与稳定失败码 |

三处一致性硬约束（不一致即视为资产损坏，不静默截断）：

1. `conformers.xyz` 帧数 == `n_conformers` == `conformers.energies` 行数；
2. `accepted.xyz` 帧数 == 上游 manifest `n_accepted`，sha256 可复算；
3. 最终每一帧都通过目标立体（不是抽查）。

---

## 5 失败矩阵与稳定失败码

### 5.1 生成阶段（Stage A）

预检与启动器是两个层次：预检失败不进入 GPU，失败码直接来自 `PreflightError`；
启动器失败按退出码映射为稳定 `failure_type`。

| 情况 | 检测 | 结果 |
|---|---|---|
| avgflow 未启用 / repo / python / checkpoint / generation config 缺失 | 静态预检 | `PreflightError`（`avgflow_disabled`、`*_missing`、`generation_config_missing`），不烧 GPU |
| SMILES 不可解析 / 多片段 / 原子数 ≥ 100 / 元素不在白名单 / 立体未指定 / 已定义 N 中心 | 静态预检 | `PreflightError`（`invalid_smiles`、`multi_fragment`、`natoms_exceeds_limit`、`element_not_supported`、`stereo_*`），不烧 GPU |
| 无 CUDA GPU（启动器检查 `jax.default_backend()`） | 启动器退出码 **10** | `failure_type="no_gpu"` |
| 生成 OOM / 启动器硬失败 | 启动器退出码 **11** | `failure_type="oom"`；batch 64→32→16 降级后仍失败即失败 |
| 启动器侧原子数/元素/立体检查失败 | 启动器退出码 **12** | `failure_type="atom_limit"` |
| checkpoint 缺失或无法加载 | 启动器退出码 **13** | `failure_type="checkpoint"` |
| 到 raw 上限仍 `accepted < target_accepted` | 启动器退出码 **14** | `failure_type="low_stereo_yield"`，不产出降级系综 |
| 另一生成进程持有输出根目录锁 | 非阻塞 `flock` 失败 | `failure_type="gpu_busy"`（按 OOM 语义失败），不并发写 |
| 超过 `timeout_seconds` | 子进程超时 | `failure_type="timeout"`；已完成的 `round_XXXX/` 保留 |
| 启动器缺失 / 子进程无法启动 | 编排层 | `failure_type="launcher_missing"` / `"launcher_os_error"` |
| 符号表 / 帧数 / 哈希与 manifest 不符 | 产物校验 | `atom_order_mismatch`、`raw_hash_mismatch`、`accepted_hash_mismatch`、`incomplete_generation` 等；**绝不**写 `complete=true`，也不复用 |

批次隔离：generate 阶段抛出的 `PreflightError`/`GenerationError` 被 pipeline 记为该
分子 `failed`（写 `molecule_summary.json` 与 `run_manifest.json` 的 `n_failed`），
同批其他分子继续。CLI 实测 `CC(F)Cl` → exit 1、
`failure_type="stereo_unspecified_stereocentre"`、`n_failed=1`。

### 5.2 精修阶段（Stage B）

`failure_type` 是稳定码，写入 `search_manifest.json`；失败时已完成阶段文件保留。

| `failure_type` | 触发条件 | 处置 |
|---|---|---|
| `low_stereo_yield` | accepted 帧数 < `min_accepted`(256) | failed；`yield_tier="failed"` |
| `relaxation_failed` | GFN2 批失败率 > `max_failure_fraction`(5%) | failed；保留逐帧错误 |
| `post_opt_stereo_failure` | post-opt 复检 pass_rate < 0.95 | failed；0.95–0.99 仅 warning |
| `no_optimized_conformers` | 没有任何帧通过优化 + 复检 | failed |
| `insufficient_candidates` | 6 kcal 窗内唯一盆地 < `min_retained`(20) | failed |
| `thermo_failed` | 热化学层无法产出可用结果（空池/方法栈不一致等） | failed |
| `thermo_insufficient` | 成功 G 帧 < `min_retained`(20) | failed；不回退电子系综 |
| `final_stereo_violation` | 最终帧未通过目标立体 | failed（实现缺陷或输入损坏） |
| `raw_hash_mismatch` | accepted sha256 与上游 manifest 不符 | failed；拒绝消费被替换的 seed bank |
| `atom_order_mismatch` | accepted 符号表与 `AddHs(smiles)` 不一致 | failed；不猜置换 |

热化学层内部的 reason（`thermo_failure_strict`、`thermo_no_valid_free_energy` 等）
在 search 层归一化：只有 `min_retained` 不足保留为 `thermo_insufficient`，其余统一
记为 `thermo_failed`。批量消费者只需要处理这两个稳定码。

### 5.3 质量分级（正交维度）

| 维度 | 取值 | 含义 |
|---|---|---|
| `yield_tier` | `failed` / `low_yield` / `normal` | accepted < 256 / 256–511 / ≥ 512 |
| `thermo_status` | `complete` / `incomplete` / `skipped` | 全部成功 / 部分失败但成功帧 ≥ 20 / 未启用热化学 |

两者**不混写**：产率低不等于热化学失败，热化学不完整也不改变产率分级。
批次层另有 `complete / partial / failed / skipped / waiting` 五种分子状态（见
`CONTRACTS.md` §9）；`waiting` 表示 `--class cpu` 时上游生成尚未完成，不算失败。

---

## 6 成本模型

### 6.1 单位成本（标定锚点，68 原子、20 物理核、20 并发）

| 项 | 数值 | 说明 |
|---|---:|---|
| AvgFlow 生成 | 0.25–0.31 s/raw 帧 | 4096 帧 ≈21 min；8192 ≈25–41 min；47 原子 4096 ≈11 min |
| 立体门 | 10–30 s / 4096 帧 | 相对总成本可忽略 |
| GFN2 opt | 18.25 s/构象（负载中位，p90 33 s） | 47 原子约 4–6 s/构象；256 帧 / 20 并发 ≈4 min |
| 去重 + 选窗 | 1–3 min | 与 accepted 数近似平方相关，但有安全预筛 |
| HF-3c 单点 | 58 s/构象（68 原子） | 1 core/job，20 并发 |
| mRRHO | 65 s/构象（68 原子） | 1 core/job，20 并发；mRRHO 是主成本 |
| 热化学 top100 | ≈20 min（68 原子）/ ≈9 min（47 原子） | HF-3c + mRRHO |
| 热化学 all（≤1000） | +1.5–2 h（68 原子）/+0.5–1 h（47 原子） | guard 升级时按 all 计 |
| 存储 | raw 4096 帧 ≈15 MB；优化后 ≈20 MB；清理后 <100 MB/分子 | 整批 <5 GB |

### 6.2 单分子包络（自适应口径）

| 场景 | GPU 阶段 | CPU 阶段 | 合计 |
|---|---:|---:|---:|
| 68 原子、高产率（1 轮 2048 raw → ~390 合法） | ≈11 min | opt ≈6 min + 去重 1–3 min + top100 20 min | ≈40 min |
| 54 原子、5 中心低产率（10240 raw → 285 合法，实测） | ≈43 min（2592 s） | ≈14 min（实测，含 285 帧 opt 与 130 帧 escalated 热化学） | ≈1 h |
| 47 原子、低产率（1 轮） | ≈6 min | opt ≈4 min + top100 9 min | ≈20–25 min |

两个真实 LSF 锚点（41/54 原子、20 核、含热化学）：CPU 任务分别 **6.1 min** 与
**14.0 min**；同批 GPU 任务 19.0 min 与 43.2 min。可见小分子的实际成本远低于
68 原子设计表，估预算时应按 `natoms` 与 accepted 池大小缩放，而不是套单点值。

### 6.3 批量

- GPU 与 CPU 可以并行排队（不同节点）；本项目 `--class all` 按"先生成全部、再精修
  全部"串行，避免同一输出根目录下的资源争用。
- 经验包络：0.3–1.5 h/分子（随原子数、产率、是否 escalated 变化）；24 分子批量
  约 8–36 h CPU 时间量级，GPU 约占其中 4–17 h。数量级估算，不作承诺。
- 单个分子没有"跑 12 h"的尾部风险：生成有 16384 raw 硬上限，opt 帧数由 accepted
  决定，热化学有 1000 池上限。

---

## 7 验收与标定判据

> 下列门槛沿用原 RPH pilot 的验收口径，作为本项目**首轮标定**的目标；在标定完成前
> 它们是"待验证判据"，不是已达成的事实。标定方法见 `docs/CALIBRATION.md`。

| 指标 | 判据 | 备注 |
|---|---|---|
| 全局最低能盆地命中（13 物种回放） | **12/13** | `052_1` 例外（最低能首现 raw #7872，4096 帧覆盖不足） |
| CREST ≤1 kcal 盆地召回 | 盆地 ≤10 → ≥90%；11–19 → ≥85%；≥20 → 只记录 | `052_1`（40 盆地）与 `051_1`（22 盆地）是已知弱项 |
| `039_1`（3 中心 + E/Z） | **6/6** | 400 帧探针的 5/6 不算数 |
| top100 布居覆盖率（3 物种，含 `052_1`，vs all） | ≥98% | 不达标 → 该分子自动 escalated |
| 最终 `conformers.xyz` | 每帧有 G；帧数 = `n_conformers` = energies 行数；100% 目标立体 | 硬断言 |
| 热化学成功率 | ≥95%；最终 `n_imag = 0` | 虚频帧按失败处理 |
| `best_conformer.xyz` | 等于成功 G 帧的 G-min | 与最终系综同立体 |

超出 1 kcal 的盆地覆盖不作为硬门槛：13 物种 4096 raw 的实测平均只有 94.2%，达不到
"全部命中"；这些数字只作为观测值记录。低产率分子按 `yield_tier` 标注，不要求全中。

---

## 8 已知限制

1. **原子数上限 100（严格）**：≥100 时 AvgFlow 内部切到 ARPACK（随机起始向量，可能
   不可复现），且 diffrax 报错信息不可读；预检直接拒绝。99 原子的成本按 68 原子的
   1.5–2× 估算。
2. **分布外风险**：AvgFlow 训练于 GEOM-Drugs；含 Si/TBS 保护基的体系属分布外，
   覆盖率可能偏低。标定集是 13 个药物化学物种，不是通用化学空间。
3. **没有 CREST 回退**：GPU 缺失、OOM、checkpoint 问题、低产率都是硬失败；不降级、
   不换引擎。这是有意的取舍，要求调用方看到失败而不是拿到坏数据。
4. **没有 DFT**：HF-3c + GFN2 mRRHO 是"够用的相对能"，不是发表级热化学；气相、
   无溶剂化；虚频帧会被丢弃而不是被校正。
5. **立体化学是硬约束**：未指定立体、已定义 N 中心、多片段、白名单外元素都会预检
   失败；3–5 个手性中心的物种产率可能低到 2–3%，16384 raw 上限也可能不够。
6. **top100 是近似**：只在 `034_1` 的 150 帧上验证过 99.5% 布居覆盖；换数据必须
   复核，不达标时 guard 会升级到 all。
7. **6 kcal 窗会截断**：GFN2 电子能高于 6 kcal 的盆地不进入候选；对"高能但关键"的
   构象（如反应构象）可能不够，需按具体科学问题调窗并重标定。
8. **GPU 显存与 CPU 生成**：8 GB 卡上 batch 64 是实测值；OOM 时依次降 32/16，但降级
   路径本身未实测。一个进程只跑一个分子是稳妥做法。`avgflow.device: cpu` 只用于极小
   样本 sanity（≈26 s/构象），不是生产后端。
9. **确定性边界**：同一 seed 下同 batch 前几帧坐标差约 2e-6 Å，不是逐位复现；
   `manifest` 不记录 GPU 型号/驱动，换卡后的可复现性边界未验证。
10. **热化学熵项**：298 K 下熵项可达数 kcal，电子能排序 ≠ 自由能排序；本项目固定
    用 G 排序，热化学失败或 `incomplete` 时只保留成功 G 帧，系综会变小。

---

## 9 状态与未定事项

| 条目 | 状态 | 说明 |
|---|---|---|
| 模块实现 | 完成（2026-12-09） | 离线测试套件 **205 passed / 3 skipped**；真实 GPU/xTB/ORCA smoke 通过 |
| 本地端到端 smoke | 完成（非标定） | `configs/smoke.yaml`（`target_accepted=8`、`min_retained=3`，**不是科学配置**）；2-丁醇 `C[C@H](O)CC`：64/64 accepted → 64/64 optimized → post-opt 1.0 → 3 basins → 3 个 G 帧，`best G = -230.55891479 Eh`。只证明链路可跑，不能作为数据或标定依据 |
| 批次失败隔离 | 完成 | generate 阶段的 `PreflightError`/`GenerationError` 记为该分子 `failed`，同批继续；CLI 实测 `CC(F)Cl`（未指定手性）→ exit 1、`failure_type="stereo_unspecified_stereocentre"`、`n_failed=1` |
| 本项目首轮标定 | in progress | 尚未做 13 物种回放、top100 覆盖率与盆地召回；`CALIBRATION.md` 给的是 RPH 证据与复测方法 |
| `051_1`/`052_1` 类弱覆盖物种的处置 | 记录 | 按 `yield_tier` 与盆地召回记录，不做单物种特调 |

> smoke 配置的括号值与 `-230.55891479 Eh` 只属于 smoke，不能与 `CALIBRATION.md` 的
> RPH 标定数字混用；正式数据必须用 `configs/default.yaml` 生产口径。口径变更须同时改
> `docs/CONTRACTS.md` 与本文，并在 `CALIBRATION.md` 留重测记录。
