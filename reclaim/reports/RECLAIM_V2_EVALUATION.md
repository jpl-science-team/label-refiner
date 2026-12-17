# RECLAIM v2 — Evaluation report (Bridgit's v2 directive)

Prepared Dec 17, 2026 (America/New_York). Branch **feat/reclaim** (local, not pushed). Everything is under `reclaim/`; no file outside `reclaim/` and nothing on `main` was changed. The v1 report (`RECLAIM_INITIAL_DELIVERABLE.md`), v1 scripts, caches, results and pre-registered negative results are untouched (the v1 candidate script is only pinned so it still reproduces v1 exactly, see §2).

**All feedback below is SIMULATED.** A "correction" is the complete EAGLE human OBB revealed for a queried vehicle. No real human feedback exists yet. No detector was trained and no detector weights were touched.

## 0. Summary
- **Headroom conversion (ranking): positive, but not a fresh validation.** A small shared neural ranker over new candidate-specific diagnostics picks better repair candidates than every other non-oracle method. It recovers **69%** of the oracle headroom (IoU ≥ 0.7), against 32% for the v1 17-descriptor logistic policy and 29% for the best static rule. Pre-registered R1–R5 all PASS. However, all three EAGLE source images were already used in v1. On the only different-campaign image (ex-Pool B), the neural ranker **loses** narrowly to the feature-matched logistic control.
- **What helps is candidate-specific evidence, not the extra objective.** Removing the diagnostics drops the neural ranker to the v1 level (−0.027 mean IoU). The auxiliary absolute-quality head adds **nothing** to selection (Δ −0.0006, CI spans 0), and it is less calibrated than the v1 logistic model (ECE 0.092 vs 0.041).
- **Recovery-deficit acquisition: pre-registered R6 FAIL.** It fixes more errors per unit of effort than the union bound (errors AUC 0.622 vs 0.594), but recovers complete tiles slightly worse (0.416 vs 0.429; ratio 0.97, below the required 1.05). The **simple tile-completion heuristic is best on both** (0.646 / 0.439).
- **The union-bound collapse is confirmed.** 25 of 39 tiles start with P̂(R_j) = 0, and 34% of union-bound queries had a zero immediate-recovery term.
- **SAM colour bug confirmed.** The original Label Refiner and RECLAIM v1 both pass BGR to a SAM that expects RGB. Fixing it in RECLAIM changes the Label Refiner two-pass box by **+0.005 mean IoU, 95% CI [−0.001, +0.011]**. That is small and not significant on EAGLE, and it has no effect on grayscale COWC. A second convention bug (a +1 px PCA extent) was fixed and had a large effect on one procedure.
- **COWC: no COWC training imagery is on the box.** The GUI now opens a Label Refiner **output directory directly** (`--lr-output-dir`). No `needs_refinement` sorting is required.

## 1. COWC staging and fresh source-image-level partitions
Files: `manifests/make_pools_v2.py`, `manifests/pools_v2.json` (+ `.sha256`). `pools_v1.json` was not modified.

**Authorized COWC split** (lab file `scripts/00pure_geographic_splitter.py`, read only):
- training = Toronto_ISPRS, Selwyn_LINZ, Utah_AGRC
- val = Vaihingen_ISPRS
- sealed test = Potsdam_ISPRS, Columbus_CSUAV_AFRL

**What is on the box:**

| Data | Tiles / objects | Geometry |
|---|---|---|
| COWC Vaihingen (val city, v1 Pool C) | 93 tiles at 15/30/60 cm; 249 / 632 / 2,663 centres | dots + pseudo-OBB, **no human geometry** |
| COWC training cities | **none** | — |
| `needs_refinement` folders/logs | **none** | — |
| EAGLE yp3x0909 (ex-Pool B) | 14 / 59 | human OBB |
| EAGLE Tunnel 4K0G0080 (ex-Pool A) | 12 / 140 | human OBB |
| EAGLE Tunnel 4K0G0100 (ex-Pool A) | 13 / 263 | human OBB |

**Sealed data:**
- No sealed image was opened.
- A name-only scan found one repo file, `visuals/COWC_Columbus_1792.png` (a figure on `main`). RECLAIM never reads it.
- Every EAGLE image outside the 3 authorized ones stays sealed (v1 pool D).
- The eagle-audit lists `optional_dev_validation.csv` (24 images) and `optional_dev_calibration.csv` (57) were **not used**. Using them needs Bridgit's explicit unsealing.

**Primary COWC workflow (per Bridgit's clarification).** `needs_refinement` folders were the *output* of the old manual inspection step (`data_exploration/val_yolo_dataset.py`, key M). RECLAIM replaces that step, so they are **not** an input.
```bash
# 1) run the UNCHANGED Label Refiner on authorized COWC training tiles (or use an existing output dir)
/workspace/miniforge3/envs/reclaim/bin/python staging/stage_cowc.py --run-label-refiner --input <COWC_Points_512/train> --out <lr_out>
# 2) (optional) validate + record a staging manifest; images are read in place, nothing is copied or sorted
/workspace/miniforge3/envs/reclaim/bin/python staging/stage_cowc.py --lr-output-dir <lr_out> --gsd-cm 15
# 3) open the GUI directly on the Label Refiner output (images/ + YOLO-OBB labels/ [+ refinement_report.csv])
/workspace/miniforge3/envs/reclaim/bin/python gui/server.py --lr-output-dir <lr_out> --gsd-cm 15     # alias: --dataset-dir
```

What the loader (`staging/lr_output.py`) does:
- Refuses any path or name containing Potsdam, Columbus or final_test.
- Groups tiles by source mosaic.
- Tags each tile's partition by city.
- Uses `refinement_report.csv` flags (fallback / corrected / low_similarity) when present.

A historical `needs_refinement/<split>` folder has the same layout and *can* be opened the same way, but it is optional.

**Files needed from MosaGaming.** This run did not touch it, because another task was deploying there.
- `A:\ISL-Research\label-refiner\datasets\COWC_Points_512\train\{images,labels}` (splitter output; the Toronto/Selwyn/Utah point labels).
- The refined COWC training label set the detectors were trained on (`images/` + YOLO-OBB `labels/`, exact root not recorded on the box). This can be opened directly with `--lr-output-dir`.
- Optional: any old `<root>\needs_refinement\train\` folder.

**Fresh partitions:**
- **On the box, a fresh human-geometry partition is impossible.** Only 3 authorized human-geometry source images exist, and all were used in v1. v2 therefore uses **leave-one-source-image-out (LOSO)** folds over those 3 images, labelled **RE-USED, not fresh**. The fold that holds out yp3x0909 (ex-Pool B) is *not* treated as independent validation.
- **Proposed fresh COWC partition** (in `pools_v2.json`, enforced by the loader):
  - **cowc_dev_feedback** = Toronto + Selwyn
  - **cowc_eval_fresh** = Utah (city-level, stricter than mosaic-level)
  - Feedback on Utah tiles is stored, but `policy_update` **excludes** it.
  - COWC has no human OBBs, so the first fresh numbers will come from Bridgit's complete corrections of Utah tiles.
- Vaihingen opens **read-only** only (`--allow-val`).

## 2. SAM colour format and coordinate-transform audit (run before any v2 result)
Script `experiments/v2/audit_color_coords.py` → `results_v2/audit_color_coords.json`. Tests: `tests/test_v2_color_coords.py`.

**1. Colour (bug confirmed).**
- `refine_labels.py` L464/L476 passes the result of `cv2.imread` (BGR) straight to `predictor.set_image(img)`. SAM's default `image_format` is RGB, so R and B are swapped.
- The PerSAM reference path does the same (L678, L713). DINOv2 correctly converts to RGB (L89).
- RECLAIM v1 replicated this on purpose. v2 converts BGR→RGB in `SamBackend` (`color="rgb"` default) and keeps `bgr_legacy` for reproduction.
- The original Label Refiner was **not edited**. The quirk is documented and pinned by a test.

Impact on the Label Refiner's own two-pass box (EAGLE CLI, 462 vehicles, human OBBs):

| SAM input | mean IoU | IoU ≥ 0.5 | IoU ≥ 0.7 |
|---|---|---|---|
| BGR as-is (original) | 0.7455 | 0.952 | 0.703 |
| RGB (fixed) | 0.7504 | 0.968 | 0.697 |

- Δ mean IoU **+0.0049, 95% CI [−0.0009, +0.0108]** (object bootstrap).
- 226 boxes change by more than 0.01 IoU: 131 better, 95 worse.
- 18 cross up past 0.7 and 21 cross down.
- On the 59 ex-Pool B vehicles the fix goes the other way: ≥0.7 drops 0.712 → 0.661.
- **COWC (grayscale, B = G = R) is unaffected.** RECLAIM's own `gray_to_rgb_variants` view stacks three different stretches, so channel order does matter there.

**2. Pixel convention (bug in `reclaim/`, fixed).** Human OBBs were rasterized by pixel-centre sampling and then re-fitted:
- minAreaRect (RECLAIM and Label Refiner identical): dL −0.39, dW −0.26 px.
- v1 `fit_pca` / `fit_symmetric` added +1 px: dL +0.68, dW +0.81 px, an over-estimate.
- v2 PCA without the +1: −0.32 / −0.19 px.
- A +1 px correction on minAreaRect would overshoot (+0.61 / +0.74), so it was **not** adopted.
- v2 sets `LEGACY_PCA_PLUS_ONE=False`. The v1 script pins it to True.

**3. Other conventions (no bug found).**
- Label Refiner corner order (x-sorted tl/tr/br/bl): 0 invalid or bow-tie polygons over 1,080 rectangles.
- Verified by tests: rect_to_obb ↔ obb_rect ↔ yolo8 round trips; canon idempotence and ±π/side-swap equivalence; Shapely IoU symmetry, winding invariance and the analytic 1/3 case; crop_upscale forward/inverse and obb_to_orig; views keep the pixel grid. No crop offsets are used in the 12 executed procedures (crop_upscale is a tool, not a procedure).

**Before → after on every procedure** (v1 cache vs v2 cache, same 462 vehicles; `results_v2/candidates_v1_vs_v2.json`). The table shows changes beyond ±0.003 mean IoU:

| Procedure | mean IoU v1 → v2 | IoU ≥ 0.7 v1 → v2 |
|---|---|---|
| symmetric_pca_refit | 0.621 → 0.690 | 0.344 → 0.595 |
| shadow_exclusion_refit | 0.708 → 0.722 | 0.649 → 0.684 |
| lr_two_pass@clahe | 0.740 → 0.744 | 0.658 → 0.677 |
| sam_negative_flanks | 0.780 → 0.779 | 0.794 → 0.784 |
| oracle best-of-12 | 0.829 → 0.833 | 0.905 → 0.918 |

## 3. Acquisition: recovery-deficit vs union-bound and baselines
Code: `agent/verification/acquisition_v2.py` (the v1 `acquisition.py` is unchanged and is the union-bound baseline). Experiment: `experiments/v2/acq_eval_v2.py` → `results_v2/acquisition_v2.json`.

**Recovery deficit.** D_j = Σ f_i over the tile's unverified objects, the expected number of remaining incorrect annotations. A query is valued at

value(q) = [f_q + n_j(e^−(D_j−f_q) − e^−D_j)] / C_h(q)

**Setup:**
- All strategies share the same estimates: f_i = 1 − P̂(keep_original succeeds) from each fold's neural ranker. Its AUROC for actually-wrong boxes is 0.797.
- Query cost is 1 if the shown top candidate or the original is ≥ 0.7, otherwise 4 (manual correction).
- Unqueried objects keep the Label Refiner box.

Pooled over the 3 LOSO eval images: 39 tiles, 462 objects, 136 initial errors, 7 initially complete tiles, full budget 651 units.

| Strategy | AUC errors fixed | AUC tiles recovered | @50% budget (errors / tiles) |
|---|---|---|---|
| Recovery-deficit (new) | 0.622 | 0.416 | 90 / 11 |
| Union-bound (v1) | 0.594 | 0.429 | 90 / 13 |
| Random (20 seeds) | 0.500 | 0.272 ± 0.032 | 67.8 / 6.3 |
| Uncertainty f(1−f) | 0.581 | 0.279 | 86 / 7 |
| Tile completion | **0.646** | **0.439** | **96** / 11 |

- **Union-bound collapse:** 25/39 tiles have P̂(R_j) = 0 at the start, and 34.4% of union-bound queries had a zero immediate term.
- **R6 (pre-registered): FAIL.** The tiles AUC ratio is 0.971 (required ≥ 1.05), even though the errors AUC is +0.029 higher. Recovery-deficit beats random and uncertainty, but **not** tile completion.
- **Per fold (tiles AUC, RD vs UB):** yp3x0909 0.397 vs 0.433; Tunnel_0080 0.686 vs 0.585; Tunnel_0100 0.318 vs 0.375.
- **Negative finding preserved:** with these f estimates, a plain "finish the tile with the fewest flagged boxes" rule is the strongest tile-recovery strategy.

## 4. Candidate-specific diagnostics and the shared neural ranker
**Code:**
- `agent/diagnosis/candidate_diagnostics.py` computes 20 features **per candidate**:
  - SAM stability and predicted IoU for the candidate's own box prompt
  - mask–OBB IoU, fill and outside fractions
  - perimeter gradient ratio and normal alignment
  - neighbour max IoU, covered fraction and points inside
  - centre-to-point and centre-to-mask
  - L_m, W_m, aspect, implausibility and in-range flag
  - IoU to the original, area ratio and ok flag
- `agent/policy/neural_ranker.py`: an MLP (64-32) shared across procedures. Loss = ListNet over all 12 candidates (target softmax(IoU/0.05)) + 0.5·MSE(IoU) + 0.5·BCE(IoU ≥ 0.7). Hyper-parameters are pre-registered.
- Experiment: `experiments/v2/rank_eval_v2.py` → `results_v2/ranking_v2.json`.

**Setup:**
- **Identical candidates:** `build_candidates_v2.py` (RGB SAM, 195 encoder passes, 856 s CPU). Every method picks from the same 12 candidates per vehicle.
- **Supervision:** exact polygon IoU of every candidate against the complete human OBB.
- **Pre-registration:** `experiments/v2/prereg_reclaim_v2.json` (sha256 04f34222…), committed in 497f8d1f **before** any v2 result.

LOSO pooled (462 vehicles; neural = mean of 5 seeds; seed s.d. ≤ 0.004):

| Method | mean IoU | IoU ≥ 0.7 | headroom ≥0.7 |
|---|---|---|---|
| Label Refiner (keep original) | 0.751 | 0.706 | 0% |
| Static best fixed (dev-chosen) | 0.767 | 0.766 | 29% |
| Static rules v1 | 0.768 | 0.768 | 30% |
| Stateless consensus v1 | 0.760 | 0.719 | 6% |
| Stateless diagnostics (no training) | 0.777 | 0.773 | 32% |
| Logistic per-procedure v1 (17 desc.) | 0.775 | 0.773 | 32% |
| Logistic + candidate diag. (control) | 0.787 | 0.827 | 57% |
| **Neural ranker (+aux head)** | **0.799** | **0.852** | **69%** |
| Neural, no aux head | 0.800 | 0.854 | 70% |
| Neural, no candidate diag. | 0.772 | 0.771 | 31% |
| Oracle best-of-12 | 0.833 | 0.918 | 100% |

**Ranking quality (pairwise accuracy | NDCG@1):**
- neural 0.859 | 0.959
- logistic + diag 0.787 | 0.943
- stateless diag 0.705 | 0.932
- logistic v1 0.605 | 0.929
- consensus 0.598 | 0.910

**Tiles with every box ≥ 0.7 (of 39):** keep 7, logistic v1 9, logistic + diag 11, neural 13.2, oracle 22.

**Paired tile-bootstrap, neural minus comparator (mean IoU [95% CI]; ≥0.7):**
- vs logistic + diag: **+0.012 [0.008, 0.017]**; +0.026 [0.005, 0.049]
- vs logistic v1: +0.025 [0.016, 0.033]; +0.080
- vs static best fixed: +0.032 [0.023, 0.041]; +0.086
- vs no aux head: −0.0006 [−0.003, +0.002]
- vs no diag: +0.027 [0.019, 0.035]

**Per fold (mean IoU), neural vs best comparator (logistic + diag):**
- yp3x0909 (re-used): **0.784 vs 0.786, a loss**. At ≥0.7 it is 0.810 vs 0.831, and the static best fixed procedure scores 0.814.
- Tunnel_0080: 0.805 vs 0.794
- Tunnel_0100: 0.800 vs 0.783

**Calibration (pooled, all candidates):**
- Success head: ECE 0.092, Brier 0.151.
- v1 logistic: ECE 0.041, Brier 0.184.
- IoU head: MAE 0.077, r = 0.71.

**Learning curve** (simulated corrected vehicles per fold, mean IoU / ≥0.7):

| Feedback | Neural ranker | Logistic v1 |
|---|---|---|
| 25 vehicles | 0.789 / 0.826 | 0.762 / 0.744 |
| 50 vehicles | 0.794 / 0.836 | 0.762 / 0.746 |
| 100 vehicles | 0.798 / 0.845 | 0.768 / 0.760 |
| 200 vehicles | 0.801 / 0.856 | 0.772 / 0.771 |

**Compute (matched budget):**
- All methods share the same 12 candidates (195 SAM encoder passes over 39 tiles).
- The candidate diagnostics add 3,711 SAM decoder calls (≈ 0.40 compute units per vehicle) and 0.20 s CPU per vehicle. They are used by the neural ranker, logistic + diag and stateless diagnostics, so those three are compute-matched with each other.
- Neural training takes 1.6 s per fold and inference 0.15 ms per vehicle. Logistic training takes 0.01 s.

**Pre-registered criteria:**

| Criterion | Result | Verdict |
|---|---|---|
| R1 conversion vs best comparator | +0.012 mIoU, +0.026 ≥0.7, CI > 0 | PASS |
| R2 transfer (≥ 2/3 folds) | 2/3 (loses on yp3x0909) | PASS |
| R3 headroom ≥ 25% | 69% | PASS |
| R4 candidate diagnostics ≥ +0.01 | +0.027 | PASS |
| R5 aux ECE ≤ 0.10 | 0.092 | PASS (narrow) |
| R6 acquisition | ratio 0.971 | **FAIL** |

**Exploratory check (not pre-registered; added after the results).** EAGLE "points" are the exact centres of the human OBBs, so I re-ran the neural ranker without the two centre-consistency features. The result was 0.800 / 0.855, unchanged, so the gain does not come from those features. The broader caveat stays: candidates centred on the point inherit an exact human centre on EAGLE, which real COWC dots will not provide.

## 5. GUI for full-tile COWC inspection, correction and recovery
Files: `gui/server.py`, `gui/static/tile.{html,js,css}`, `agent/core.py` (tile API), `staging/lr_output.py`.

**Opening data:**
- `--lr-output-dir` / `--dataset-dir <Label Refiner output>` with `--gsd-cm`, alongside the existing `--pool`.
- `--allow-val` (Vaihingen sessions are forced read-only) and `--readonly`.
- Each output directory gets its own session state file.

**Full-tile view** (the new default at `/`; the v1 per-vehicle Workbench is still at `/object`):
- **Tile queue** with selectable order: **recovery deficit (default)**, union bound, tile completion or alphabetical. Each entry shows k/N verified, deficit, flagged count and a progress bar. Completed tiles sink to the end.
- **Tile canvas** shows every vehicle at once, colour-coded: red = flagged/suspected, amber = unverified, green dashed = repair candidate, green = verified, cyan = repaired, purple = quarantined. Click a vehicle to select it; zoom with the slider.
- **Vehicle list** in work order (highest f first), with per-vehicle actions: Approve (A), Keep (K), Another repair (R), Quarantine (Q), and manual sliders plus Save (M). Tab cycles vehicles, N goes to the next tile.
- **Tile buttons:** "Generate repairs for tile" (lazy SAM), "Approve shown repairs (checked)" and "Keep originals (unflagged)", each with a confirmation.
- Full-vector supervision on manual correction is unchanged from v1.

**Verification:**
- Headless Chrome against the real Label Refiner COWC 15 cm output (`datasets/baseline/label_refiner_outputs/cowc15`; Vaihingen, 40 tiles, 249 boxes) in **read-only** mode: `reports/figures/gui_v2_tile_recovery_cowc.png`.
- API tests cover the full-tile cycle on a synthetic Toronto/Selwyn/Utah output directory, the batch actions, manual correction, quarantine, the 403 in read-only mode, and refusal of sealed and Vaihingen data.

**Caveat:** before any feedback, the GUI's f is a cold-start heuristic, 0.5·(1 − p_keep) + 0.5·(0.75 if flagged else 0.25). It was **not** evaluated. The evaluated f (neural success head) needs per-candidate SAM diagnostics, which are not yet computed live in the GUI.

## 6. Tests and version control
- `/workspace/miniforge3/envs/reclaim/bin/python -m pytest -q tests` → **46 passed** (27 existing + 19 new: 10 colour/coordinate, 5 acquisition/ranker, 4 GUI/staging).
- `git diff main --name-only` outside `reclaim/` = 0 files.
- Commits: 497f8d1f (pools_v2, pre-registration, fixes; before any result), then the results/GUI/report commit. Not pushed.

## 7. Remaining limitations and negative findings (verbatim)
1. **No fresh independent validation.** All three EAGLE images were already used in v1, and two come from the same flight. On the one different-campaign image, the neural ranker loses to the feature-matched logistic control (0.784 vs 0.786) and to static best-fixed at ≥0.7 (0.810 vs 0.814). The numbers are a re-used screening, not a paper result.
2. **Simulated feedback only.** The "human" is the EAGLE reference OBB. Real correction noise, effort and disagreement are not modelled.
3. **The auxiliary absolute-quality objective did not help.** Selection is unchanged (Δ −0.0006), and calibration is worse than the v1 logistic model (ECE 0.092 vs 0.041). R5 passes only narrowly.
4. **Recovery-deficit acquisition failed its pre-registered criterion** (R6), and tile completion beat it. The union-bound collapse is real (25/39 tiles at 0), but the fix does not improve tile recovery.
5. **The SAM RGB fix is a correctness fix with no demonstrated accuracy gain on EAGLE** (CI spans 0; worse on the 59 ex-Pool B vehicles). It cannot matter for grayscale COWC.
6. **Even the best selector leaves 31% of the ≥0.7 oracle headroom unconverted**, and 22 − 13 = 9 tiles fully recoverable by the oracle stay unrecovered.
7. **EAGLE points are exact human centres.** Centre-on-point candidates are therefore unrealistically good compared with COWC dots, although the ranker gain does not depend on the centre features (exploratory check).
8. **COWC:**
   - no training-city imagery or human geometry is on the box
   - Vaihingen was used only as a read-only GUI demo
   - the Utah fresh-eval partition is a plan until tiles are staged and corrected
9. **The GUI uses an un-evaluated cold-start f.** Live per-candidate diagnostics and the neural ranker are not yet wired into the GUI's candidate choice.
10. CPU only. Candidate generation takes about 2 s per vehicle.

## 8. Files
- Data and pre-registration: `manifests/pools_v2.json`, `experiments/v2/prereg_reclaim_v2.json`
- Scripts: `experiments/v2/{audit_color_coords,build_candidates_v2,rank_eval_v2,acq_eval_v2,compare_candidates_v1_v2,exploratory_center_leak_v2}.py`
- Results: `experiments/results_v2/{audit_color_coords,build_candidates_v2_meta,ranking_v2,acquisition_v2,candidates_v1_vs_v2,exploratory_center_leak_v2}.json`
- Caches (git-ignored): `experiments/cache/candidates_v2_eagle25.pkl`, `oracle_reference_v2_SIMULATION_ONLY.json`, `v2_fold_predictions.pkl`
