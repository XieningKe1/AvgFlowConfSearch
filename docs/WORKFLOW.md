# AvgFlow Conformer-Search Workflow Design

> English | [简体中文](WORKFLOW.zh-CN.md)

> Status: scientific caliber frozen (2026-12-08 caliber), implementation complete
> (2026-12-09); the interface contract is defined in [CONTRACTS.md](CONTRACTS.md).
> This document describes the **pipeline, decision logic and trade-offs**;
> function signatures, filenames, manifest fields and the CLI are governed by
> `CONTRACTS.md`, and this document does not restate the frozen details.
>
> **Numerical-caliber statement**: every measured number in this document comes
> from the original RPH V5-L4 calibration runs (2026-12-05 to 2026-12-08, on the
> reference machine: GTX 1070 Ti + 20 physical cores). **They are not produced
> by this project**, and they are **not universal guarantees**. Their purpose is
> to show that the design choices are evidence-based; after changing machines or
> data distributions, re-measure using the method in
> [CALIBRATION.md](CALIBRATION.md). This project's own first calibration round
> has not been completed (see §9); the first end-to-end smoke only validated the
> pipeline.
>
> Implementation status: complete. The offline test suite and the real
> GPU/xTB/ORCA smoke both pass (see §9); this document freezes only the
> scientific caliber.

---

## 1 Goals, scope and non-goals

### 1.1 Goals

Given a molecule with a fully specified absolute configuration (including E/Z),
produce a **free-energy-sorted conformer ensemble**:

- every conformer carries `G = E_HF3c + G_RRHO` (298.15 K, gas phase);
- every frame in the ensemble uses exactly the same method stack, so the
  energies are directly comparable and usable for Boltzmann weighting;
- the artifacts include a reproducible manifest, per-frame stereo decisions and
  stage-by-stage reusable intermediate files;
- both batch runs (`molecules.yaml`) and single-molecule runs (`--smiles`) are
  supported;
- failures return stable failure codes instead of a low-quality ensemble that
  looks complete.

### 1.2 Scope

- single-fragment neutral or charged organic small molecules (`natoms < 100`,
  strictly less);
- elements restricted to the AvgFlow 35-element whitelist;
- stereochemistry must be **explicitly specified** in the input SMILES
  (unspecified stereocentres or E/Z fail immediately);
- ordinary N-containing amines/amides are allowed, but a **defined N
  stereocentre** is rejected at preflight;
- generation uses AvgFlow 64M (GPU), refinement uses xTB GFN2, electronic
  energies use ORCA HF-3c, and the entropy term uses xTB mRRHO;
- one independent output directory per molecule, with no shared intermediate
  state.

### 1.3 Non-goals (explicitly out of scope)

| Not done | Reason / current state |
|---|---|
| Fallback to CREST or another generation engine | The generation engine is a hard dependency; missing means failure, never silent degradation |
| DFT geometry optimisation or DFT electronic energies | The method stack is fixed to GFN2 + HF-3c; higher accuracy is out of scope |
| Explicit solvent / solvation free energy | Fixed gas phase (`solvent: ""`); ALPB is kept only as an engine parameter |
| Protonation-state or tautomer enumeration | The input SMILES is the target chemical form; no form search |
| Automatic enumeration of unspecified stereochemistry | Preflight fails; the caller must state the target configuration |
| N stereocentres / multiple fragments / ≥100 atoms | Rejected at preflight; never reaches the GPU |
| Reaction paths, TS, IRC | Only conformer ensembles; `reaction_center_bonds` is used only for geometry hit statistics |
| Multi-molecule complexes / clusters | Only single fragments are supported |
| Downstream feature extraction, training, reporting | This project stops at `conformers.xyz` / `best_conformer.xyz` |

> In one sentence: **what is replaced is "conformer search", not "energy
> evaluation"**. The generative model provides geometries only; energies and
> ranking are handled by the xTB/ORCA layer, and the two are not
> interchangeable (evidence in §3.1).

---

## 2 Two-stage pipeline

### 2.1 Overview

```text
┌────────────────────────────────────────────────────────────────────────────────────┐
│                    Stage A: GPU generation (once per molecule)                     │
│                                                                                    │
│ [A0] preflight (hard gates; runs without a GPU)                                    │
│       SMILES ok / single fragment / natoms < 100 after AddHs / 35 elements         │
│       stereo targets extractable (explicit chirality + E/Z; N centre -> fail)      │
│       AvgFlow repo / python / checkpoint / generation config exist and hash        │
│         +- any failure -> molecule failed, no generation, no fallback              │
│                                                                                    │
│ [A1] adaptive generation (AvgFlow 64M, Euler 100 steps, uniform schedule)          │
│       round 0: 2048 raw -+                                                         │
│       round 1: 2048 raw  +- stereo gate after every round                          │
│       ...                 |  (per-frame target centres + E/Z)                      │
│                           +  accepted >= target_accepted(256) -> stop              │
│       raw reaches max_raw_conformers(16384) with < 256 accepted ->                 │
│         failed(low_stereo_yield)                                                   │
│                                                                                    │
│ [A2] stereo gate and global-mirror rescue (inside the GPU stage)                   │
│       per frame: AssignStereochemistryFrom3D ->                                    │
│         AssignStereochemistry(cleanIt=True, force=True)                            │
│       mismatch -> try global mirror x->-x and re-evaluate; if accepted,            │
│         **write the mirrored coordinates**                                         │
│       local inversion cannot be rescued -> discard                                 │
│                                                                                    │
│ [A3] artifacts: raw.xyz (audit) / accepted.xyz (only downstream input) /           │
│       stereo.jsonl / generation_manifest.json (completion marker: complete +       │
│       hashes + frame count)                                                        │
└────────────────────────────────────────────────────────────────────────────────────┘
                                   │ accepted.xyz + generation_manifest.json
                                   ▼
┌────────────────────────────────────────────────────────────────────────────────────┐
│                    Stage B: CPU refinement (once per molecule)                     │
│                                                                                    │
│ [B0] input re-check: accepted frame count / symbol table / sha256 agree with       │
│       the upstream manifest; consistency only, the raw stereo gate is not re-run   │
│                                                                                    │
│ [B1] GFN2-xTB geometry optimisation (normal, per-frame directory, retry once       │
│       with --cycles 500)                                                           │
│       failure fraction > max_failure_fraction(5%) -> failed(relaxation_failed)     │
│                                                                                    │
│ [B2] post-opt stereo re-check (unconditional, no mirror rescue)                    │
│       discard mismatches; pass_rate < 0.95 -> failed; 0.95-0.99 -> warning         │
│                                                                                    │
│ [B3] symmetry-aware de-duplication (heavy-atom GetBestRMS < 0.5 A,                 │
│       energy-ascending greedy)                                                     │
│       output the unique-basin list and one representative per basin                │
│                                                                                    │
│ [B4] 6 kcal electronic candidate window (applied to unique basins, then            │
│       capped at 1000)                                                              │
│       retained < min_retained(20) -> failed(insufficient_candidates)               │
│                                                                                    │
│ [B5] thermochemistry pool selection: default 100 lowest GFN2 electronic            │
│       frames (top100)                                                              │
│       geometry hit count n_hit < 5 -> escalate to all (<= max_pool=1000)           │
│       HF-3c single point (ORCA) + mRRHO (xTB GFN2 --bhess --enso)                  │
│       G = E_HF3c + G_RRHO -> relative dG, Boltzmann populations, G_conf            │
│                                                                                    │
│ [B6] final ensemble: only frames with a complete G, sorted by G ascending          │
│       conformers.xyz (first comment token = G_total hartree) / energies            │
│       best_conformer.xyz = G-min                                                   │
│                                                                                    │
│ [B7] hard assertion: frame count == n_conformers == conformers.energies rows;      │
│       100% target stereochemistry                                                  │
└────────────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Why two stages

- **Different resource models**: the GPU stage only generates (one card, one
  process); the CPU stage only runs xTB/ORCA. The two can be scheduled and
  billed separately, and the GPU does not sit idle while the CPU is saturated.
- **Different recompute boundaries**: regenerating (changing the checkpoint or
  the target yield) only requires rerunning A; changing the electronic-energy
  or entropy caliber only requires rerunning the thermochemistry layer of B;
  GFN2 geometries (`opt/`) are the most expensive intermediate product and can
  be reused when recomputing thermochemistry.
- **Failure isolation**: a missing GPU, OOM or low yield fails in stage A
  instead of letting the CPU queue for hours before discovering invalid input;
  a stage-B failure does not corrupt A's `accepted.xyz`.
- **Clean interface**: the two stages exchange only `accepted.xyz` +
  `generation_manifest.json`, which makes manual auditing and resumable reruns
  straightforward.

### 2.3 Stage responsibilities

Typical timings are given for the 68-atom, 20-physical-core, 20-concurrent
calibration anchors (design table); small molecules are noticeably faster, and
the real anchors are in §6.

| Stage | Input | Output | Failure policy | Typical cost (68 atoms) |
|---|---|---|---|---|
| A0 preflight | molecule spec + config | symbol table, checkpoint sha256, `PreflightReport` | any hard-gate failure → `failed`, no generation | < 10 s (excluding first JAX initialisation) |
| A1 generation | mapped SMILES, seed, round size | per-round `round_XXXX/raw.xyz` + round manifest | OOM lowers batch (64→32→16); malformed frames discarded and counted; whole-round failure retried | 2048 raw ≈ 10–11 min |
| A2 stereo gate + global-mirror rescue | raw frames + target stereo set | `accepted.xyz` (with mirrored coordinates), `stereo.jsonl` | unrescuable frames discarded; accepted < 256 → `failed` | 4096 frames ≈ 10–30 s |
| A3 completion commit | all A artifacts | `generation_manifest.json` (complete + hashes) | missing file/hash mismatch → no `complete` | seconds |
| B0 input re-check | accepted + upstream manifest | validation result, `generator` evidence | frame count/symbols/hash mismatch → `failed` | seconds |
| B1 GFN2 opt | accepted frames (per-frame directory) | `opt/conf_XXXX/xtbopt.xyz`, `energies.jsonl` | one retry per frame; failure rate > 5% → `relaxation_failed` | 256 frames ≈ 4 min (20 concurrent) |
| B2 post-opt re-check | optimised coordinates | post-opt decisions, `post_opt_pass_rate` | < 0.95 → `post_opt_stereo_failure`; < 0.99 warning | seconds |
| B3 dedup | optimised conformers | `basins.json`, unique-basin list | not a separate failure (only no basins fails) | 1–3 min |
| B4 6 kcal window | unique basins | `candidates.xyz`, `candidates.energies` | retained < 20 → `insufficient_candidates` | seconds |
| B5 thermochemistry | 6 kcal candidates (top100 or all) | `thermo.json`, per-frame thermochemistry records | see §5; partial failure → `thermo_status=incomplete` | top100 ≈ 20 min; all ≈ 1.5–2 h |
| B6 final ensemble | successful G frames | `conformers.xyz`, `conformers.energies`, `best_conformer.xyz` | successful G frames < 20 → `failed` | seconds |
| B7 hard assertion | final files | pass or fail | frame-count/stereo mismatch → `final_stereo_violation` | seconds |

---

## 3 Key design decisions

### 3.1 Why GFN2 geometry optimisation is mandatory

AvgFlow outputs **geometries**, not energies; local geometry is reliable, but
bond lengths and ring puckering are not relaxed. Ranking by single-point
energies systematically rejects the wrong conformers. Calibration evidence
(`row_034_1`, 68 atoms, 200 conformers):

| Approach | Rank correlation with GFN2 opt | Energy deviation | Conclusion |
|---|---:|---|---|
| GFN2 single point (no optimisation) | Spearman **0.566** | SP span 12.5 kcal, opt span 7.35 kcal | cannot rank |
| `SP ≤ min+3` preselect | — | only 41 of 98 true low-energy (opt ≤3 kcal) frames recovered (**42%**) | cannot preselect |
| `SP ≤ min+10` preselect | — | keeps 96% of conformers | saves no work |
| GFNFF opt + GFN2 SP | **0.680** | mean relative-energy deviation **1.11 kcal**, only 32% within 0.5 kcal | cannot rank |
| GFNFF pre-optimisation + GFN2 opt | 0.772 | median 13.8 s vs 18.1 s; **44% of conformers land in a different basin** (geometry difference > 0.5 Å) | cannot replace |
| MMFF pre-optimisation + GFN2 opt | — | time unchanged; **40% change basin**, mean \|ΔE\| 1.32 kcal | cannot preselect |
| GFN2 `--opt loose` | — | 2.2× faster; mean \|ΔE\| **0.88 kcal**, max 3.5 kcal | cannot be the final energy |
| Direct GFN2 `normal` opt | 1.0 | baseline | **adopted** |

Additional facts:

- The nearest-neighbour heavy-atom RMSD between raw conformers is 0.62 Å
  (minimum) and 1.86 Å (median) — **there are no near-duplicates to cluster
  first**; "cluster then refine" does not save the opt.
- Concurrency scaling: the same batch takes 25.6 s with 20 workers vs 28.5 s
  with 40 workers (0.90×); 20-way is the knee on this machine. Cost is taken
  from the **loaded median** of 18.25 s/conformer (p90 33 s), not the 9.15 s
  idle value from running 4 frames sequentially.
- The 47-atom `row_039_1` has an idle median of 3.98 s and 6.0 s at 30-way
  concurrency; refinement cost scales roughly linearly with atom count.

**Conclusion**: running GFN2 opt on (almost) every accepted frame is a hard
requirement; the only way to cut cost is to reduce N (target 256), not to
substitute SP, GFNFF or loose. Whether GFN1 is closer to GFN2 has not been
calibrated and must not be assumed.

### 3.2 Stereochemical blindness and global-mirror rescue

AvgFlow 64M is **blind** to absolute configuration and E/Z: in the source,
`chiral_tag` is computed but never concatenated into the atom features, and the
bond features encode bond order only, so the model cannot see the configuration
from its input. Generation therefore inevitably mixes in wrong stereoisomers.

Calibration evidence (256 frames sampled per species; chirality-volume criterion,
independent of CIP):

| Species | Stereocentres | Fully correct | Global mirror (rescuable) | Local inversion (not rescuable) | Effective yield after rescue |
|---|---:|---:|---:|---:|---:|
| `034_1` | 1 | 126 | 130 | 0 | 100% |
| `003_1` | 1 | 123 | 133 | 0 | 100% |
| `052_1` | 2 | 99 | 104 | 53 (21%) | 79% |
| `039_1` | 3 + 1 E/Z | 52 | 62 | 286 | chirality 28.5%, ≈19% after E/Z |

E/Z agreement with the target is also only 50–64% (`003_1` 163/256, `006_1`
128/256, `032_1` 129/256). The real 5-centre product `sp_row_036_product` has a
measured raw yield of **2.78%** (10240 raw → 285 valid).

Required actions in the workflow:

1. **Per-frame filtering**: after `AssignStereochemistryFrom3D`, use
   `AssignStereochemistry(cleanIt=True, force=True)` to clear fake centres such
   as Si(Ph)₂ and tBu, and compare only the target centres and E/Z; E/Z must use
   the same label set and must not mix in other enumeration interfaces.
2. **Global-mirror rescue**: on mismatch, first try `x → −x` and re-evaluate;
   if it passes, write the **mirrored coordinates** into `accepted.xyz` and
   record `mirrored=true` plus the coordinate hash. Recording a flag without
   swapping the coordinates is an implementation defect.
3. **Local inversion is not rescued**: the local inversion in `052_1` cannot be
   fixed by a global mirror and is discarded.
4. **Unconditional post-opt re-check**: re-evaluate GFN2-optimised geometries
   with the same filter, without mirror rescue; `pass_rate < 0.95` → failure,
   0.95–0.99 → warning; the final `conformers.xyz` must be 100% target
   stereochemistry. Calibration evidence: `034_1` 200/200 and `039_1` 400/400
   frames classify identically, but 1/400 E/Z frame flips after optimisation;
   the lowest-energy structure among all 400 `039_1` frames is a **diastereomer
   with two centres inverted** (raw record −1.876 kcal; the correct-stereo
   minimum is only 0.008 kcal above CREST). **A single false positive entering
   the top100 would hijack `best` with the wrong diastereomer**, so the re-check
   cannot be a spot check.
5. **Fail at preflight instead of silently passing**: unspecified chirality/E-Z
   → preflight failure; defined N stereocentre → preflight failure (excluding N
   in the filter is based on the assumption that N inverts rapidly, not on a
   model capability).

**Yield is a property of the species, not a tuning knob**: more centres and more
complex ring systems lower the yield. Under pure replacement, the workflow does
not rely on "generating a bit more" to rescue the run; it relies on adaptive
rounds to reach 256 and fails honestly if the 16384 cap is still insufficient.

### 3.3 Symmetry-aware heavy-atom 0.5 Å de-duplication

**What it does**: merge conformers that "converged back to the same energy
basin" into one representative, keeping the lowest-energy member. It removes
duplicates, not diversity; low-energy basins are never deleted by dedup.

**Why it is mandatory**: AvgFlow generates thousands of starting points, and
after GFN2 opt many of them converge to the same minimum. Calibration evidence:
600 optimised `034_1` conformers correspond to only **430 distinct basins**
(0.5 Å criterion), and 400 `039_1` conformers to **307**. Without dedup, energy
means, hit rates and population statistics are inflated by "different starting
points in the same basin".

**Algorithm**: energy-ascending greedy; each conformer is compared with all
representatives kept so far, and a new basin is created only when it is ≥ 0.5 Å
from all of them.

```text
# 1) discover every basin first (energy ascending, keep the lowest member)
basins = []
for conf in sorted(conformers, key=energy):
    if all(rmsd(conf, rep) >= 0.5 Å for rep in basin_reps):
        basins.append(conf)
# 2) the 6 kcal window applies to the unique basins
retained = [b for b in basins if E(b) - E_min <= 6.0]
# 3) only then truncate to max_retained(1000)
retained = retained[:1000]
```

**What "symmetry-aware" means**: for the same conformer, a phenyl ring flipped
by 180°, tBu methyls swapped, or two identical phenyls on Si exchanged give
different atom numbering but the same chemical basin. A plain Kabsch alignment
would report 0.6–0.9 Å; RDKit `GetBestRMS` enumerates the graph's symmetry
permutations and takes the minimum RMSD, so these cases come out at ~0 Å.
Without symmetry awareness, dedup fails badly (the benchmark once underestimated
coverage by about 3×).

**Heavy atoms only**: H rotations (methyl, tBu) do not constitute a new basin.

**Why after opt**: raw frames have no near-duplicates (nearest neighbour 0.62 Å
minimum, 1.86 Å median); deduplicating early saves no xTB time and may wrongly
delete "different starting points in the same basin". Large-scale duplication
only appears after opt.

**Efficiency**: without a prefilter this is O(n²) exact alignments; in practice
a heavy-atom distance-matrix L∞ / sorted-distance-vector prefilter acts as a
safe screen, and only survivors get an exact `GetBestRMS`. 31 heavy atoms cost
about 1 ms/pair (including symmetry permutations); two species needed 323k exact
alignments in about 146 s.

**Boundary**: 0.5 Å matches the CREST/CREGEN basin criterion; 1.0 Å merges
adjacent basins, while 0.25 Å treats different ring puckering of the same basin
as two. Dedup is not an energy window, not a stereo filter, and not "keep only
the best 1000" (truncation happens after the window).

### 3.4 The 6 kcal electronic candidate window

- The window applies to **GFN2-optimised electronic energies**, and **to unique
  basins first, then truncates to 1000**. Truncating before dedup would wrongly
  drop low-energy basins that happen to be ranked later.
- Why 6.0 kcal: this is the upper bound of the candidate pool entering the
  expensive thermochemistry layer; the existing `row_039` ensemble's
  `preorganization_energy = 5.53 kcal` (11/999 hits) is a ready-made boundary
  case, only 0.47 kcal below 6, so 6.0 is the lower bound of "measure before
  setting" rather than a loose value. Note that CENSO's 6.0 is a CREST search
  window and is not the same semantic layer as the post-optimisation electronic
  candidate window here.
- Fewer than `min_retained = 20` unique basins inside the window →
  `insufficient_candidates`, no ensemble produced.

### 3.5 Thermochemistry layer: top100 + hit-count guard

**What is done**: take the 100 lowest GFN2-electronic frames from the 6 kcal
candidates (all of them if fewer than 100) and, per frame,

1. HF-3c single point (ORCA, gas phase, 1 core/job, 20 concurrent);
2. mRRHO (xTB `--gfn 2 --bhess normal --enso`, 298.15 K, `sthr=50`,
   `imagthr=-100`);
3. `G = E_HF3c + G_RRHO`; relative ΔG, Boltzmann populations, `G_conf`.

**hit-count guard**: if the number of frames in these 100 that satisfy the
target geometry rule (bond distances/angles described by
`reaction_center_bonds`) is `n_hit < 5`, the pool is automatically escalated to
`all` (still bounded by `max_pool=1000`) and `thermo_scope_actual =
"all_escalated"` is recorded. Rationale: only 11 of the 999 `row_039` frames hit
(1.1%), so at 100 frames the probability of "0 hits" is about 33%; not
escalating would silently lose the geometry-hit statistics. Without
`reaction_center_bonds`, `n_hit` is recorded as `null` and the guard does not
fire.

**Why the final ensemble contains only G**: `conformers.xyz` keeps only frames
whose free energy was computed successfully (≤100 by default, ≤1000 when
escalated to all), sorted by G ascending, with `G_total` as the first comment
token; frames inside the 6 kcal window that did not enter the thermochemistry
pool are discarded. This way every frame read downstream is a **free energy from
the same method stack**, so ranking and Boltzmann weights are meaningful. The
cost is that the ensemble shrinks from "up to 1000 electronic-energy frames" to
about 100, so downstream feature distributions change and must be recalibrated
to the new caliber. `best_conformer.xyz` is the G-min of the successful G
frames.

**Thermochemistry failure semantics** (see §5):

- a single-frame failure (HF-3c has no energy / mRRHO has no `G(T)` /
  imaginary frequencies) → exclude that frame and record it;
- partial failure but ≥ 20 successful frames → keep only successful frames and
  set `thermo_status = "incomplete"`;
- successful frames < 20 → `failed` (`thermo_insufficient`), **never fall back
  to the electronic ensemble**;
- with `failure_policy: strict`, any failure fails the molecule; the default
  `defer` matches CENSO-lite.

**Boundary of top100**: the 150-conformer calibration of `row_034_1` showed
that the electronic top100 covers **99.5%** of the free-energy Boltzmann
population, zero conformers with population >1% fall outside the top100, the
maximum electronic rank is 25, and the free-energy top100 overlaps the
electronic top100 by 88/100. But that sample has only 150 frames (production is
"take 100 out of about 640 6 kcal basins"), so it **cannot be extrapolated
directly**; hence the default top100 + guard, with the project's first
calibration round required to re-check it, and automatic escalation to all if it
falls short.

**HF-3c cannot be skipped**: the rank correlation between HF-3c and GFN2
electronic energies is 0.848, and over those 150 frames the mRRHO `G(T)` spans
3.38 kcal while total G spans 8.73 kcal. Selecting `best` with GFN2 alone
misranks at the 1 kcal level, so two layers — electronic single point + entropy
term — are required.

### 3.6 Atom order and hashing

- The output atom order is fixed to
  `Chem.AddHs(Chem.MolFromSmiles(smiles))`: heavy atoms in SMILES parse order,
  H appended at the end; no permutation anywhere in the pipeline. Proof by bond
  lengths: 4 species × 64 frames × all chemical bonds, mean deviation 0.023 Å,
  maximum 0.287 Å (a permutation would break this immediately).
- Symbol tables are compared element by element; a mismatch is
  `atom_order_mismatch`, and permutations are never guessed.
- All manifests/XYZ/energies are written atomically (`.tmp` + `os.replace`),
  with the manifest written last as the stage-completion commit point. sha256
  values are stored uniformly with a `sha256:` prefix; strip the prefix before
  comparing.

---

## 4 Data-contract summary

Full fields and filenames are defined in [CONTRACTS.md](CONTRACTS.md); what
follows is only the mental model a reader needs.

| File | Role | Key constraint |
|---|---|---|
| `00_generate/raw.xyz` | all generated frames (audit) | no energies; frame count = manifest `n_frames`; ≤ 16384 |
| `00_generate/accepted.xyz` | the only generation input downstream | target stereochemistry only; mirrored frames have swapped coordinates; frame count = `n_accepted` |
| `00_generate/stereo.jsonl` | per-frame decision | `ok/mirrored/n_centres/n_inverted/ez_ok/reason/coord_sha256` |
| `00_generate/generation_manifest.json` | completion commit point | `complete=true` + raw/accepted hashes + symbol table + stereo statistics |
| `01_search/opt/conf_XXXX/` | GFN2 intermediate artifacts | one directory per frame (`xtbopt.xyz` has a fixed name and cannot be shared) |
| `01_search/energies.jsonl` | per-frame opt results | `conf_id/status/energy_hartree/attempts/error` |
| `01_search/basins.json` | deduplicated basins | `n_unique_basins` is independent of the retention cap; includes member lists |
| `01_search/candidates.xyz` + `.energies` | 6 kcal candidates (internal) | not the final ensemble; never declared as an energy source |
| `01_search/thermo.json` | thermochemistry aggregation | scope requested/actual, n_hit, n_valid, per-frame G/population, `status` |
| `01_search/conformers.xyz` + `.energies` | final ensemble | successful G frames only; G ascending; first comment token = `G_total` |
| `01_search/best_conformer.xyz` | G-min geometry | must have the same stereochemistry as the final ensemble |
| `01_search/search_manifest.json` | completion commit point | on failure, keeps completed stage files and the stable failure code |

Three hard consistency constraints (a mismatch is treated as a corrupted asset,
never silently truncated):

1. `conformers.xyz` frame count == `n_conformers` == `conformers.energies` rows;
2. `accepted.xyz` frame count == upstream manifest `n_accepted`, sha256
   reproducible;
3. every final frame passes the target stereochemistry (not a spot check).

---

## 5 Failure matrix and stable failure codes

### 5.1 Generation stage (Stage A)

Preflight and launcher are two layers: a preflight failure never reaches the
GPU and its code comes directly from `PreflightError`; launcher failures are
mapped by exit code to a stable `failure_type`.

| Situation | Detection | Result |
|---|---|---|
| avgflow disabled / repo / python / checkpoint / generation config missing | static preflight | `PreflightError` (`avgflow_disabled`, `*_missing`, `generation_config_missing`), no GPU burned |
| SMILES unparseable / multiple fragments / atoms ≥ 100 / element outside the whitelist / stereo unspecified / defined N centre | static preflight | `PreflightError` (`invalid_smiles`, `multi_fragment`, `natoms_exceeds_limit`, `element_not_supported`, `stereo_*`), no GPU burned |
| no CUDA GPU (launcher checks `jax.default_backend()`) | launcher exit code **10** | `failure_type="no_gpu"` |
| generation OOM / launcher hard failure | launcher exit code **11** | `failure_type="oom"`; after batch fallback 64→32→16 still failing means failure |
| launcher-side atom/element/stereo check failure | launcher exit code **12** | `failure_type="atom_limit"` |
| checkpoint missing or unloadable | launcher exit code **13** | `failure_type="checkpoint"` |
| `accepted < target_accepted` at the raw cap | launcher exit code **14** | `failure_type="low_stereo_yield"`, no degraded ensemble |
| another generation process holds the output-root lock | non-blocking `flock` failure | `failure_type="gpu_busy"` (fails with OOM semantics), no concurrent writes |
| `timeout_seconds` exceeded | subprocess timeout | `failure_type="timeout"`; completed `round_XXXX/` kept |
| launcher missing / subprocess cannot start | orchestration layer | `failure_type="launcher_missing"` / `"launcher_os_error"` |
| symbol table / frame count / hash disagrees with the manifest | artifact validation | `atom_order_mismatch`, `raw_hash_mismatch`, `accepted_hash_mismatch`, `incomplete_generation`, etc.; **never** write `complete=true`, never reuse |

Batch isolation: `PreflightError`/`GenerationError` raised during the generate
stage are recorded by the pipeline as that molecule `failed` (written into
`molecule_summary.json` and the `n_failed` count of `run_manifest.json`), and
the rest of the batch continues. CLI measurement: `CC(F)Cl` → exit 1,
`failure_type="stereo_unspecified_stereocentre"`, `n_failed=1`.

### 5.2 Refinement stage (Stage B)

`failure_type` is the stable code written into `search_manifest.json`; on
failure, completed stage files are kept.

| `failure_type` | Trigger | Handling |
|---|---|---|
| `low_stereo_yield` | accepted frame count < `min_accepted`(256) | failed; `yield_tier="failed"` |
| `relaxation_failed` | GFN2 batch failure rate > `max_failure_fraction`(5%) | failed; per-frame errors kept |
| `post_opt_stereo_failure` | post-opt re-check pass_rate < 0.95 | failed; 0.95–0.99 only warns |
| `no_optimized_conformers` | no frame survives optimisation + re-check | failed |
| `insufficient_candidates` | unique basins inside the 6 kcal window < `min_retained`(20) | failed |
| `thermo_failed` | the thermochemistry layer cannot produce a usable result (empty pool, inconsistent method stack, etc.) | failed |
| `thermo_insufficient` | successful G frames < `min_retained`(20) | failed; no electronic fallback |
| `final_stereo_violation` | a final frame fails the target stereochemistry | failed (implementation defect or corrupted input) |
| `raw_hash_mismatch` | accepted sha256 disagrees with the upstream manifest | failed; refuse the replaced seed bank |
| `atom_order_mismatch` | accepted symbol table disagrees with `AddHs(smiles)` | failed; permutations are not guessed |

Internal thermochemistry reasons (`thermo_failure_strict`,
`thermo_no_valid_free_energy`, etc.) are normalised in the search layer: only a
`min_retained` shortfall remains `thermo_insufficient`; everything else becomes
`thermo_failed`. Batch consumers only need to handle these two stable codes.

### 5.3 Quality tiers (orthogonal dimensions)

| Dimension | Values | Meaning |
|---|---|---|
| `yield_tier` | `failed` / `low_yield` / `normal` | accepted < 256 / 256–511 / ≥ 512 |
| `thermo_status` | `complete` / `incomplete` / `skipped` | all successful / partial failure but ≥ 20 successful frames / thermochemistry disabled |

The two are **never mixed**: a low yield does not mean a thermochemistry
failure, and incomplete thermochemistry does not change the yield tier. The
batch layer has five additional molecule states —
`complete / partial / failed / skipped / waiting` (see `CONTRACTS.md` §9);
`waiting` means the upstream generation has not finished under `--class cpu`
and is not a failure.

---

## 6 Cost model

### 6.1 Unit costs (calibration anchors, 68 atoms, 20 physical cores, 20 concurrent)

| Item | Value | Note |
|---|---:|---|
| AvgFlow generation | 0.25–0.31 s/raw frame | 4096 frames ≈ 21 min; 8192 ≈ 25–41 min; 47 atoms 4096 ≈ 11 min |
| Stereo gate | 10–30 s / 4096 frames | negligible relative to the total |
| GFN2 opt | 18.25 s/conformer (loaded median, p90 33 s) | 47 atoms ≈ 4–6 s/conformer; 256 frames / 20 concurrent ≈ 4 min |
| Dedup + selection | 1–3 min | roughly quadratic in the accepted count, with a safe prefilter |
| HF-3c single point | 58 s/conformer (68 atoms) | 1 core/job, 20 concurrent |
| mRRHO | 65 s/conformer (68 atoms) | 1 core/job, 20 concurrent; mRRHO is the main cost |
| Thermochemistry top100 | ≈20 min (68 atoms) / ≈9 min (47 atoms) | HF-3c + mRRHO |
| Thermochemistry all (≤1000) | +1.5–2 h (68 atoms) / +0.5–1 h (47 atoms) | guard escalation is charged as all |
| Storage | 4096 raw frames ≈ 15 MB; optimised ≈ 20 MB; <100 MB/molecule after cleanup | whole batch <5 GB |

### 6.2 Per-molecule envelope (adaptive caliber)

| Scenario | GPU stage | CPU stage | Total |
|---|---:|---:|---:|
| 68 atoms, high yield (1 round of 2048 raw → ~390 valid) | ≈11 min | opt ≈6 min + dedup 1–3 min + top100 20 min | ≈40 min |
| 54 atoms, 5 centres, low yield (10240 raw → 285 valid, measured) | ≈43 min (2592 s) | ≈14 min (measured, incl. 285-frame opt and 130-frame escalated thermochemistry) | ≈1 h |
| 47 atoms, low yield (1 round) | ≈6 min | opt ≈4 min + top100 9 min | ≈20–25 min |

Two real LSF anchors (41/54 atoms, 20 cores, incl. thermochemistry): the CPU
jobs took **6.1 min** and **14.0 min** respectively; the GPU jobs in the same
batch took 19.0 min and 43.2 min. The measured cost of small molecules is well
below the 68-atom design table, so estimate by scaling with `natoms` and the
accepted pool size rather than applying a single-point value.

### 6.3 Batch

- GPU and CPU can queue in parallel (different nodes); `--class all` in this
  project runs "generate everything first, then refine everything" serially to
  avoid resource contention inside the same output root.
- Empirical envelope: 0.3–1.5 h/molecule (varies with atom count, yield and
  whether thermochemistry escalated); a 24-molecule batch is on the order of
  8–36 h of CPU time, with GPU taking about 4–17 h of that. Order-of-magnitude
  estimate, not a promise.
- A single molecule has no "runs for 12 h" tail risk: generation has a hard
  16384-raw cap, the opt frame count is determined by accepted, and
  thermochemistry has a 1000-frame pool cap.

---

## 7 Acceptance and calibration criteria

> These thresholds follow the original RPH pilot acceptance caliber and serve
> as targets for this project's **first calibration round**; until calibration
> is complete they are "criteria to be verified", not established facts. The
> calibration method is in [CALIBRATION.md](CALIBRATION.md).

| Metric | Criterion | Note |
|---|---|---|
| Global-minimum basin hit (13-species replay) | **12/13** | `052_1` is the exception (lowest-energy first appearance at raw #7872; 4096 frames under-cover it) |
| CREST ≤1 kcal basin recall | ≤10 basins → ≥90%; 11–19 → ≥85%; ≥20 → record only | `052_1` (40 basins) and `051_1` (22 basins) are known weak spots |
| `039_1` (3 centres + E/Z) | **6/6** | the 400-frame probe's 5/6 does not count |
| top100 population coverage (3 species incl. `052_1`, vs all) | ≥98% | below target → that molecule escalates automatically |
| Final `conformers.xyz` | every frame has G; frame count = `n_conformers` = energies rows; 100% target stereochemistry | hard assertion |
| Thermochemistry success rate | ≥95%; final `n_imag = 0` | imaginary-frequency frames are treated as failures |
| `best_conformer.xyz` | equals the G-min of the successful G frames | same stereochemistry as the final ensemble |

Basin coverage beyond 1 kcal is not a hard gate: the measured average for the
13 species at 4096 raw is only 94.2%, so "hit everything" is not reachable;
those numbers are recorded as observations only. Low-yield molecules are marked
by `yield_tier` and are not required to hit everything.

---

## 8 Known limitations

1. **Atom-count limit 100 (strict)**: at ≥100, AvgFlow switches internally to
   ARPACK (random starting vectors, possibly non-reproducible) and the diffrax
   error message is unreadable; preflight rejects such molecules directly. The
   cost of 99 atoms is estimated at 1.5–2× that of 68 atoms.
2. **Out-of-distribution risk**: AvgFlow was trained on GEOM-Drugs; systems
   containing Si/TBS protecting groups are out of distribution and coverage may
   be low. The calibration set is 13 medicinal-chemistry species, not general
   chemical space.
3. **No CREST fallback**: missing GPU, OOM, checkpoint problems and low yield
   are all hard failures; no degradation, no engine swap. This is a deliberate
   trade-off: the caller must see the failure instead of receiving bad data.
4. **No DFT**: HF-3c + GFN2 mRRHO is a "good enough relative energy", not
   publication-grade thermochemistry; gas phase, no solvation; imaginary-
   frequency frames are discarded rather than corrected.
5. **Stereochemistry is a hard constraint**: unspecified stereo, defined N
   centres, multiple fragments and out-of-whitelist elements all fail at
   preflight; species with 3–5 stereocentres may have yields as low as 2–3%,
   and even the 16384-raw cap may be insufficient.
6. **top100 is an approximation**: the 99.5% population coverage was verified
   only on 150 frames of `034_1`; it must be re-checked on new data, and if it
   falls short the guard escalates to all.
7. **The 6 kcal window truncates**: basins whose GFN2 electronic energy is more
   than 6 kcal above the minimum never become candidates; for "high-energy but
   important" conformers (e.g. reactive conformations) this may be insufficient,
   and the window must be adjusted and recalibrated for the specific scientific
   question.
8. **GPU memory and CPU generation**: batch 64 is the measured value on an 8 GB
   card; on OOM it drops to 32/16, but the fallback path itself has not been
   measured. One process per molecule is the safe pattern. `avgflow.device: cpu`
   is only for tiny sanity samples (≈26 s/conformer), not a production backend.
9. **Determinism boundary**: with the same seed, the first frames of the same
   batch differ by about 2e-6 Å; this is not bitwise reproducibility. The
   `manifest` does not record the GPU model/driver, so the reproducibility
   boundary after changing cards is unverified.
10. **Thermochemistry entropy term**: at 298 K the entropy term can reach
    several kcal, so electronic-energy ranking ≠ free-energy ranking; this
    project always ranks by G, and when thermochemistry fails or is
    `incomplete`, only successful G frames are kept, shrinking the ensemble.

---

## 9 Status and open items

| Item | Status | Note |
|---|---|---|
| Module implementation | complete (2026-12-09) | offline test suite **205 passed / 3 skipped**; real GPU/xTB/ORCA smoke passed |
| Local end-to-end smoke | complete (not calibration) | `configs/smoke.yaml` (`target_accepted=8`, `min_retained=3`, **not a scientific configuration**); 2-butanol `C[C@H](O)CC`: 64/64 accepted → 64/64 optimized → post-opt 1.0 → 3 basins → 3 G frames, `best G = -230.55891479 Eh`. Only proves the pipeline runs; not data or calibration evidence |
| Batch failure isolation | complete | `PreflightError`/`GenerationError` during generate mark that molecule `failed` and the batch continues; CLI measurement `CC(F)Cl` (unspecified chirality) → exit 1, `failure_type="stereo_unspecified_stereocentre"`, `n_failed=1` |
| This project's first calibration | in progress | 13-species replay, top100 coverage and basin recall not yet done; `CALIBRATION.md` gives RPH evidence and the re-measurement method |
| Handling of weakly covered species such as `051_1`/`052_1` | recorded | recorded via `yield_tier` and basin recall; no per-species tuning |

> The bracketed values and `-230.55891479 Eh` in the smoke configuration belong
> to the smoke run only and must not be mixed with the RPH calibration numbers
> in `CALIBRATION.md`; production data must use the `configs/default.yaml`
> caliber. Any caliber change must update `docs/CONTRACTS.md` and this document
> together and leave a re-measurement record in `CALIBRATION.md`.
