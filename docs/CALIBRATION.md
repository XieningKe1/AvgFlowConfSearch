# Calibration Evidence and Re-measurement Method

> English | [简体中文](CALIBRATION.zh-CN.md)

> **Source statement**: every number in this file comes from the calibration runs of the
> original RPH V5-L4 (2026-12-05 to 2026-12-08; this machine: GTX 1070 Ti 8 GB, 20 physical
> cores, xTB 6.7.1, ORCA 6.1.1). They were **not produced by this project
> (AvgFlowConfSearch)**, and they are no guarantee for new data, new machines or new
> molecules. They serve exactly two purposes:
>
> 1. Explain why each design choice in `docs/WORKFLOW.md` holds;
> 2. Give the magnitudes a re-measurement should reach, as a reference for this project's first calibration round.
>
> This project's own calibration: **in progress**. Until it is complete, every number below
> is cited as "historical calibration evidence" and must not be written up as "measured in this project".

Reading conventions:

- Energy units are kcal/mol unless noted; `SP` = GFN2 single point, `opt` = GFN2 geometry optimisation;
- "Sample" means the number of conformers/species actually used in that experiment, **not the production budget**;
- The last column of each table is the corresponding design conclusion for this project, not a repetition of the measured value.

---

## 1 Why GFN2 optimisation is mandatory

Sample: `row_034_1` (68 atoms, contains Si), 200 AvgFlow conformers drawn at random; `row_039_1` (47 atoms) is used to compare the effect of atom count. Source: RPH design document §2.3 and Appendix A.

| Experiment | Sample | Result | Implication for the workflow |
|---|---|---|---|
| Rank correlation between GFN2 SP and GFN2 opt energies | 200 conformers | Spearman **0.566** | single-point ranking systematically rejects the wrong frames; B1 must do geometry optimisation |
| `SP ≤ min+3` prefilter recall | same | of 98 truly low-energy conformers (opt ≤3 kcal), only **41 recalled (42%)** | SP prefiltering must not decide who enters opt |
| `SP ≤ min+10` prefilter | same | retains 96% of conformers | a wide prefilter saves no work; only `target_accepted` saves work |
| SP time | same | 0.35 s/conformer (1 thread) | SP is cheap but untrustworthy; cost is not the issue, correctness is |
| opt time (loaded) | same | median **18.25 s**, mean 20.6 s, p90 33 s | the cost model uses the loaded median, not the idle 9.15 s |
| opt time (47 atoms) | `row_039_1` | idle median 3.98 s, 6.0 s at 30-way concurrency | cost scales roughly linearly with atom count; budgets must scale with `natoms` |
| MMFF pre-optimisation + GFN2 opt | 50 conformers | time almost unchanged; **40% of conformers land in a different basin**; mean \|ΔE\| 1.32 kcal | force-field pre-optimisation changes basin assignment and cannot serve as a prefilter |
| `--opt loose` | 30 conformers | 2.2× faster; mean \|ΔE\| **0.88 kcal**, max 3.5 kcal | usable only as coarse structure, not as final energy |
| Pairwise heavy-atom RMSD between raw conformers | 20 conformers | nearest-neighbour minimum 0.62 Å, median 1.86 Å | raw frames have no near-duplicates; "cluster then opt" saves no refinement |
| Concurrency scaling | the same 40-job batch | 20 workers 25.6 s vs 40 workers 28.5 s (0.90×) | 20-way is this machine's knee; more concurrency is not worthwhile |
| Counter-test on atom order | 4 species × 64 frames × all chemical bonds | mean deviation 0.023 Å, max 0.287 Å | the `AddHs(smiles)` output order holds; zero permutation throughout the pipeline |
| CPU generation (control) | 68 atoms, 100 steps | ≈26 s/conformer; 8192 frames ≈59 h | GPU is a hard dependency; CPU generation is only for debugging/small samples |

---

## 2 Why cheaper methods fail (the GFNFF route)

Sample: the same batch of 100 `row_034_1` conformers. Source: RPH design document §2.3.1.

| Scheme | Median time/conformer | Rank correlation with GFN2 opt | Relative-energy deviation / basin agreement | Implication for the workflow |
|---|---:|---:|---|---|
| GFNFF opt + GFN2 SP | 0.64 + 0.63 = **1.27 s** | **0.680** | mean relative-energy deviation **1.11 kcal**, only 32% ≤0.5 kcal | 14× faster but the ranking is unusable; rejected |
| GFNFF pre-optimisation + GFN2 opt | 0.64 + 13.15 = **13.8 s** (loaded) | 0.772 | **44% of conformers differ in geometry by >0.5 Å (different basins)** | saves ~25% but changes basins; unacceptable for "keep every low-energy basin" |
| Direct GFN2 opt | **18.25 s** (loaded; p90 33 s) | 1.0 | 0 | adopted |
| GFN2 SP only (no opt) | 0.35 s | 0.57 (0.566) | 42% recall of truly low-energy | already rejected (see §1) |

Conclusion: the GFNFF potential-energy surface differs from GFN2. It pulls the geometry to a
"GFNFF minimum" and then reads a GFN2 energy; both the rank correlation and the relative-energy
deviation are enough to change the ordering within 1 kcal. **The final geometry optimisation/energy
ranking must be GFN2 (or higher)**; the claim that GFN1 is closer to GFN2 has not been calibrated
and must not be assumed.

---

## 3 Stereochemistry blind spot and mirror rescue

Sample: 256 frames per species, using a chirality-volume criterion independent of handedness and CIP. Source: RPH design document §2.4.

| Species | Stereocentres | All correct | Global mirror (rescuable) | Local inversion (not rescuable) | Effective yield after rescue | Implication for the workflow |
|---|---:|---:|---:|---:|---:|---|
| `034_1` | 1 | 126 | 130 | 0 | 100% | about half of single-stereocentre frames are global mirrors; rescue is mandatory |
| `003_1` | 1 | 123 | 133 | 0 | 100% | same as above; mirror rescue is a routine path, not an exception |
| `052_1` | 2 | 99 | 104 | 53 (21%) | 79% | local inversion is not rescuable and can only be discarded; yield already drops clearly at 2 centres |
| `039_1` | 3 + 1 E/Z | 52 | 62 | 286 | chirality 28.5%, ≈19% with E/Z compounded | the yield of 3 centres + E/Z cannot be solved by "generating more" |

| Other evidence | Result | Implication for the workflow |
|---|---|---|
| E/Z consistency | `003_1` 163/256, `006_1` 128/256, `032_1` 129/256 | E/Z is also about 50/50, so it must be filtered per frame together with chirality |
| post-opt re-check consistency | `034_1` 200/200, `039_1` 400/400 frames classified identically; E/Z flips in 1/400 frames | keep the re-check (unconditionally), and do not spot-check only |
| Lowest-energy structure trap | across all 400 frames of `039_1`, the lowest-energy structure is the doubly-inverted diastereomer (original record -1.876 kcal); the lowest energy with the correct stereochemistry is only 0.008 kcal above CREST | 1 false-positive frame in the top100 hijacks `best`; B7 must assert 100% |
| A real 5-stereocentre product | `sp_row_036_product`: 10240 raw → 285 accepted, pass_rate **0.02783** | low yield is a real hard limit; adaptive rounds + the 16384 cap are the fallback |
| A real 3-stereocentre substrate | `sp_row_036_1`: 4096 raw → 435 accepted, mirrored=210, pass_rate 0.1062 | mirror rescue accounts for a substantial fraction of real data |

---

## 4 Deduplication and basins

Source: RPH design document §3.6 and Appendix A.

| Experiment | Sample | Result | Implication for the workflow |
|---|---|---|---|
| Converged duplicates after optimisation | `034_1` | 600 optimised conformers → **430 distinct basins** (0.5 Å) | without deduplication, energy means and hit rates get inflated by "starting-point count" |
| Converged duplicates after optimisation | `039_1` | 400 optimised conformers → **307 distinct basins** | same as above; the ratio differs by molecule, so a fixed compression factor cannot be assumed |
| Symmetry-aware RMSD cost | 31 heavy atoms | about 1 ms/pair (including symmetry permutations); 323k exact alignments for two species ≈146 s | O(n²) is acceptable; a distance-descriptor prefilter is still needed |
| Whether near-duplicates exist among raw frames | 20 conformers | nearest-neighbour minimum 0.62 Å, median 1.86 Å | deduplication must come after opt; deduplicating raw frames gains nothing and may delete valid frames |

Implication: the B3 deduplication is "merge duplicates", not "delete low-energy basins"; ascending
energy order guarantees each basin keeps its lowest member; `n_unique_basins` is a real observable,
independent of the 1000 cutoff.

---

## 5 6 kcal window and top100 thermochemistry

### 5.1 Window and candidates

| Evidence | Result | Implication for the workflow |
|---|---|---|
| `row_039` preorganisation energy | `preorganization_energy = 5.53 kcal` (11/999 hits) | 6.0 kcal is a "just enough" boundary, not a loose value; the window must be recalibrated before changing it |
| Candidate scale within 6 kcal | `row_036`: 113/156 basins → 101/130 candidates (`truncated=true`) | 6 kcal cuts off some basins; the cutoff is a design choice, not a defect |
| Retention floor | `min_retained = 20` unique basins | fail when there are too few candidates, rather than produce a statistically meaningless ensemble |

### 5.2 top100 coverage

Sample: 150 conformers of `row_034_1`, all within 6 kcal, each computed with HF-3c SP + mRRHO.
Source: RPH design document §3.7.5. **Limits: 150 frames, no stereo filtering, top100 accounts for
67%; production is "about 640 basins down to 100", a different statistical problem that cannot be
extrapolated directly.**

| Metric | Result | Implication for the workflow |
|---|---|---|
| mRRHO `G(T)` spread | 3.38 kcal | the entropy term is not negligible; mRRHO must be computed |
| Rank correlation between HF-3c and GFN2 electronic energies | Spearman **0.848** | selecting best from GFN2 alone picks the wrong order; the HF-3c layer is necessary |
| Free-energy `G` spread | 8.73 kcal | `G` ranking and electronic-energy ranking are two different leaderboards |
| Free-energy minimum | GFN2 rank 1, HF-3c rank 2 | the lowest electronic energy and the lowest free energy need not be in the same frame |
| Boltzmann population covered by the electronic top100 | **99.5%** | top100 suffices on the small sample |
| Conformers with population >1% and outside the top100 | **0** | no important conformer is missed (in this sample) |
| Max electronic rank among conformers with population >1% | 25 | top100 has headroom but still needs the guard |
| Overlap between free-energy top100 and electronic top100 | 88/100 | the 12 "new faces" all have tiny populations |

### 5.3 hit-count guard

| Evidence | Result | Implication for the workflow |
|---|---|---|
| `row_039` hit rate | only 11 hits in 999 frames (1.1%) | at 100 frames P(0 hit) ≈33%, so escalation is mandatory |
| guard threshold | `n_hit < 5` → `scope=all` | prevents silent loss of geometry-hit statistics |
| Escalation cap | `max_pool = 1000` | cost is bounded; `all_escalated` must be written into evidence |

### 5.4 Thermochemistry cost

| Item | 68 atoms | 47 atoms | Implication for the workflow |
|---|---:|---:|---|
| HF-3c single point | 58 s/conformer; 100 @20-way concurrency ≈10 min | about 30–40 s; 100 ≈6 min | ORCA is not the main cost |
| mRRHO | 65 s/conformer; 100 ≈9 min | 25 s; 100 ≈3 min | mRRHO is the main cost |
| top100 total | ≈20 min | ≈9 min | acceptable for the default scenario |
| all (~700) | ≈1.5–2 h | ≈0.5–0.8 h | the price of guard escalation |
| xTB convergence | 1000 frames: 998 succeeded in the first round; 2 did not converge at 219 steps, converged after `--cycles 500` | — | 1 retry per frame is a necessary design, not insurance |

---

## 6 Coverage benchmark (AvgFlow 13 species)

Source: `AVGFLOW_BENCHMARK_REPORT` (8192 conformers/species, 1070 Ti), summarised in RPH design
document §2.2/§8.1. "COV-R" = coverage of CREST basins within 1 kcal under the 0.5 Å criterion.

| Conformer count | Mean COV-R | Molecules fully covered | Implication for the workflow |
|---:|---:|---:|---|
| 32 | 12.7% | 0/13 | tiny samples can only scout, not produce |
| 512 | 57.5% | 3/13 | still insufficient |
| 2048 | 87.8% | 8/13 | the scale of the adaptive first round |
| 4096 | 94.2% | 10/13 | the old fixed-budget level |
| 8192 | 97.9% | 11/13 | even then flexible species remain incomplete |

| Other metrics | Result | Implication for the workflow |
|---|---|---|
| First hit of the lowest-energy conformer (raw frame index) | median 343, mean 1108, latest 7872 | at 50% yield this corresponds to accepted ≈170; 256 adaptive is a reasonable starting point |
| Local geometry trustworthiness | C–Si 1.901 vs 1.909 Å; C–H 1.086 vs 1.087 Å; O–Si 1.617 vs 1.638 Å | the model's local geometry is trustworthy; what is missing is relaxation and energy, not bond lengths |
| `052_1` coverage | 40 basins ≤1 kcal, 4096 covers 50%, 8192 reaches 78%; the global minimum first appears at #7872 | flexible species are a known weakness; no universal guarantee |
| `051_1` coverage | 22 basins, 4096 covers 82% | same as above |
| Basin gain from refinement | `034_1` raw 600 frames hit 6/13, 11/13 after refinement; `039_1` raw 384 frames 3/6, 5/6 after refinement | refinement is not only for energy; it also changes basin assignment |
| Global minimum (`034_1`) | hit at K=32, 0.013 kcal above CREST | the minimum is far easier than "all basins" |
| Global minimum (`039_1`) | hit at K=192, +0.008 kcal, no missed basins | same as above |
| First appearance of missing basins | `034_1` #1319/#4120; `039_1` #467 | "collect all basins" requires K≈4096; this project starts from 256 valid frames and does not promise all basins |
| 13-species speed-up | AvgFlow 7.2 h vs CREST 55.1 h ≈ **7.6×**; discounted by ~50% effective yield ≈3.8× | the benefit of replacement lies in variance and ceiling, not in being faster for every molecule |

Generation cost and stability (supplementary anchors):

| Evidence | Result | Implication for the workflow |
|---|---|---|
| AvgFlow generation (68 atoms) | 4096 frames ≈21 min; 8192 frames ≈25.2–41.0 min | adaptive first round of 2048 frames ≈10–11 min; 8192 appears only when low-yield species need extra rounds |
| Batch OOM | 13 species in one process: `RESOURCE_EXHAUSTED` after species 4 (allocation of about 2.19 GB failed); split into 4+9 runs | generation is designed as "one molecule per process"; the batch 64→32→16 fallback path was not measured on all species |
| Single-species cost upper bound | 4096 raw for 68 atoms under the old caliber: about 1.8 h (loaded) / 2.1–2.3 h (budget); under the adaptive caliber, typically 0.3–1 h | this project budgets with the adaptive caliber; do not reuse the old fixed-4096 table |

---

## 7 Real end-to-end anchor (LSF, 2026-12-08)

Source: RPH real LSF job `row_036` (substrate 41 atoms + product 54 atoms), adaptive caliber
(target 256 / raw cap 16384). This is the measurement closest to how this project runs.

| Stage | Substrate `sp_row_036_1` | Product `sp_row_036_product` | Implication for the workflow |
|---|---|---|---|
| GPU generation | 4096 raw / **435 accepted** / 2 rounds / 1139.2 s | 10240 raw / **285 accepted** / 5 rounds / 2592.1 s | at high yield 1–2 rounds suffice; low yield leans on extra rounds and is rescuable within the 16384 cap |
| Mirror rescue | 210 frames | 142 frames | mirror rescue is part of routine throughput |
| CPU opt | 435 → 435 succeeded | 285 → 285 succeeded | a 0% failure rate is achievable, but the design still tolerates 5% |
| post-opt re-check | pass, no anomaly recorded | 1 frame rejected, pass_rate **0.99649** | the re-check really does catch flipped frames |
| Deduplication/candidates | 113 basins → 101 candidates (`truncated=true`) | 156 basins → 130 candidates | the 6 kcal window cuts off some basins |
| Thermochemistry | 101/101 succeeded, but `n_hit=0` → `all_escalated` | 130/130 succeeded, `all_escalated` | the guard fired twice on real data, so it is not paper protection |
| CPU wall clock | 365.0 s (6.1 min) | 837.9 s (14.0 min) | the real cost for small molecules is far below the 68-atom design table |
| `best` | `conf_0118` | `conf_0261` | the G-min frame is traceable |
| `yield_tier` | `low_yield` (435 ∈ 256–511) | `low_yield` (285) | the tier matches the actual yield |

There is also a small-sample smoke (ethanol, 9 atoms, target 4): 8 frames in 1 round already met
the target, and 8/8 passed the stereo gate; the chiral molecule `C[C@H](O)[C@@H](F)C` (15 atoms)
took 2 rounds and 16 frames, 9 valid (pass_rate 0.5625, 3 mirrored frames). This is used to
validate the four-file contract and adaptive stopping, not as cost evidence.

---

## 8 Electronic-energy caliber measurement (cross-caliber comparison)

Source: `V5_L4_ELECTRONIC_ENERGY_CALIBER.md` (RPH's 2026-12-08 CREST GFN-FF generation + GFN2
tight refinement + electronic-energy ranking caliber). This section answers **method-level
questions** (electronic energy vs free energy, whether generated geometries are trustworthy, the
risk of a preselection window); it is **not** a generation/refinement baseline for this project,
and when citing it, do not treat it as a direct comparison run against AvgFlow.

| Experiment | Sample | Result | Implication for the workflow |
|---|---|---|---|
| Trustworthiness of generation-side ranking | `sp_row_035_1` | the GFN-FF rank-1 frame, re-optimised with GFN2, sits **2.18 kcal** above the minimum; the GFN2 global minimum is at GFN-FF rank 5/3 | a single best frame from generation-side/low-level ranking cannot be trusted; the whole pool must be re-ranked |
| Truncation ratio of the 6 kcal preselection | same | 3790 frames → 585 frames (16%) enter GFN2; all three measured GFN2 global minima lie inside the preselection window (ranks 5/1/3) | the preselection window is a risk point; this project has no generation-side preselection, but the lesson that "windows can miss" applies to B4 as well |
| GFN2 tight refinement | 585 frames, 10 cores | 2644.2 s (44 min), whereas HANDOFF estimated 12.5 min from the lowest-energy-frame unit price | high-energy/strained frames inside the 6 kcal window take more steps, so budgets must not be extrapolated as "lowest-energy-frame unit price × frame count" |
| Deduplication + window selection + IO | — | 6.6 s | deduplication is not a cost item |
| ORCA r²SCAN-3c single point | 1 frame | 103.3 s | single points are negligible relative to refinement |
| Total wall clock and speed-up | same | 4593.5 s = 1.28 h; baseline CREST GFN2 search 47603.6 s (13.22 h) → **10.36×** | the method-stack level sets the order of magnitude, the generation engine sets the ceiling |
| Energy difference vs baseline | same | lowest GFN2 electronic energy +0.0037 kcal; best geometry RMSD 0.0195 Å (same basin) | changing the generation engine does not change the chemical conclusion about the "lowest basin"; the difference lies in statistics and individual species |
| Entropy-term magnitude | same | at 298 K the entropy term can reach several kcal, while the electronic-energy difference among the top 5 conformers is <0.1 kcal | electronic-energy optimum ≠ free-energy optimum; this project must keep mRRHO |
| Geometry-level mismatch | same | a high-accuracy single point on a GFN2 geometry: bond-length differences 0.02–0.05 Å, with possible 1–3 kcal systematic bias for strained systems | internal self-consistency of the method stack comes first; do not mix data from different geometry levels |

---

## 9 How to re-measure on this machine

### 9.1 Confirm the environment first

```bash
python -m pip install -e .
avgconf doctor                 # config, AvgFlow paths, GPU, xTB/ORCA, RDKit
pytest -q                      # offline suite; no GPU/ORCA/xTB needed
```

When `doctor` returns an exit code other than 0, fix the environment first; do not run calibration with engines missing.

### 9.2 Run a minimal comparable set

```bash
# 1) Format check (--dry-run does not call backends)
avgconf generate --smiles CCO --out runs/calib/ethanol --dry-run

# 2) Real generation + refinement: use a flexible molecule (1-hexanol, roughly 46 heavy-atom basins)
avgconf generate --smiles 'CCCCCCO' --molecule-id hexanol --out runs/calib/hexanol
avgconf search --out runs/calib/hexanol

# 3) Batch format demo (dry-run; for a real batch, swap in flexible molecules)
avgconf run --input examples/molecules.yaml --out runs/calib/batch --dry-run

# 4) Quick backend-chain check: 2-butanol has only about 3 basins by rough estimate, and only works under the smoke configuration
#    (configs/smoke.yaml is a non-scientific configuration; it only confirms GPU/xTB/ORCA are all reachable)
avgconf generate --smiles 'C[C@H](O)CC' --molecule-id butanol \
    --out runs/calib/smoke --config configs/smoke.yaml
avgconf search --out runs/calib/smoke --config configs/smoke.yaml

# 5) Look at the results
avgconf status --out runs/calib/hexanol
avgconf report --out runs/calib/hexanol --format csv
```

> Molecules such as ethanol, with only 1 heavy-atom basin, cannot pass the `min_retained=20`
> candidate floor and will fail with `insufficient_candidates` — that is design behaviour, not an
> environment problem. Use flexible molecules for calibration; do not lower `min_retained` just to
> make a run pass, or the ensemble loses statistical meaning.

### 9.3 Recompute metrics from artifacts

What can be recomputed without extra code (all frozen artifacts):

| Metric | Data source | How to recompute |
|---|---|---|
| Generation yield / mirror fraction | `00_generate/generation_manifest.json` | `n_accepted / n_frames`, `n_mirrored_rescued` |
| opt failure rate | `01_search/energies.jsonl` | fraction of rows with `status != "ok"` |
| Unique basin count | `01_search/basins.json` + `search_manifest.json` | compare `n_unique_basins` in `basins.json` with `n_optimized` in the manifest |
| Rank difference between G and electronic energy | `conformers[]` in `01_search/thermo.json` | rank `gfn2_energy_hartree` and `g_total_hartree` separately, then compute Spearman |
| top100 population coverage | two runs of the same molecule, top100 and `scope=all` | count how much of the population in the all ensemble falls outside the top100 frame set (align by `conf_id`) |
| Final-ensemble consistency | `conformers.xyz` / `conformers.energies` / `search_manifest.json` | compare frame count, line count and `n_conformers`; sample frames and rerun the stereo decision |
| Thermochemistry completeness | `thermo.json` | `status`, `n_rejected`, `n_imag` distributions |

top100 coverage requires two runs of the same molecule (one with the default `scope: top100`, one
with a user config override to `scope: all`). This is the only re-measurement item that needs a
config change; `--recompute thermo` can reuse GFN2 geometries, so opt does not have to rerun.

### 9.4 Method-level experiments (require extra engine calls)

The three classes of experiments — SP vs opt rank correlation, GFNFF/MMFF substitution, `--opt
loose` bias — are **not inside the frozen CLI** (this project only exposes the two primitives
`xtb.optimize` and `xtb.enso_thermo`), so they must be run directly with engine commands:

```bash
# GFN2 single point (1 thread; run each frame in its own directory)
xtb in.xyz --sp --gfn 2 --chrg 0 --uhf 0 -P 1

# GFN2 optimisation (normal / loose side-by-side)
xtb in.xyz --opt --gfn 2 --chrg 0 --uhf 0 -P 1
xtb in.xyz --opt loose --gfn 2 --chrg 0 --uhf 0 -P 1
```

Requirements: the same batch of frames, the same charge/multiplicity, the same solvation settings;
an independent directory per frame (`xtbopt.xyz` has a fixed file name, so a shared directory
overwrites itself). Use at least 100 frames (the `034_1` calibration used 200), and report
Spearman, the relative-energy deviation distribution, and the fraction "landing in a different basin"
(symmetry-aware RMSD ≥0.5 Å).

### 9.5 Record template

For each re-measurement, write the following items at the end of `docs/CALIBRATION.md` or in a separate record:

| Field | Example |
|---|---|
| Date / machine | 2026-12-xx / this machine |
| GPU model, driver, jax version | taken from `generation_manifest.json` and `nvidia-smi` |
| checkpoint sha256, generation config sha256 | `generation_manifest.json` |
| Config sha256 | `config_sha256` in `run_manifest.json` |
| Molecule (smiles, natoms, number of stereocentres) | the input YAML |
| Yield / basin count / top100 coverage / G–electronic-energy rank correlation | the recomputation in §9.3 |
| Deviation from the historical values in this document | state explicitly "larger/smaller/consistent" and the likely cause |

### 9.6 What not to do

- Do not draw scientific conclusions from `--dry-run` `skipped` artifacts (they are not real ensembles);
- Do not compare wall clocks directly across machines or GPU models; cost is only for order-of-magnitude estimates;
- Do not rank the electronic energies of `candidates.xyz` and the free energies of `conformers.xyz` in one table;
- Do not lower `target_accepted` before the stereo yield is confirmed — a low-yield species should
  fail, not be forced into an ensemble from a handful of frames;
- Do not compare artifacts with different `checkpoint_sha256` / `generation_config_sha256` against
  each other (the manifest refuses reuse, and manual comparison loses meaning too).

---

## 10 Non-extrapolation list

1. **Machine differences**: all wall clocks come from a 1070 Ti + 20 physical cores; changing CPU/GPU changes both cost and the concurrency knee.
2. **Data distribution**: 13 medicinal-chemistry species, including out-of-distribution Si/TBS
   systems; cannot be extrapolated to metal complexes, multi-fragment or strongly solvated systems.
3. **Small-sample statistics**: top100 coverage comes from 150 frames of `034_1`; basin-recovery
   curves come from two species; these are "design evidence", not "universal laws".
4. **Caliber differences**: the absolute wall clocks in `V5_L4_ELECTRONIC_ENERGY_CALIBER.md` belong
   to the CREST GFN-FF caliber and are only valid for order-of-magnitude comparison; do not add
   them directly to AvgFlow generation time.
5. **This project is not yet calibrated**: the implementation and end-to-end pipeline have passed
   the offline suite and the real smoke with `configs/smoke.yaml` (2-butanol, non-scientific
   configuration), but 13-species coverage, top100 coverage and the like have not been re-measured
   in this project; in this project's context every number in this document is still historical
   evidence (in progress).
