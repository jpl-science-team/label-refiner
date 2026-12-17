# RECLAIM — Initial Working Implementation (Section 21 deliverable)

Prepared Dec 17, 2026 (America/New_York). **All feedback results below are SIMULATED FEEDBACK** (an oracle shows the EAGLE human box only when an object is queried). No real human feedback exists yet.

## 1. Exact location and version control
- Repository: `/workspace/label-refiner` (local clone of jpl-science-team/label-refiner, `main` @ 235e49ac)
- Branch: **`feat/reclaim`** (local only, **not pushed**). Commits: `cfd2286a` (scaffold + pre-registration, made **before** any screening) → `e13f6aa8` (baseline, screening, GUI) → final commit with this report.
- `git diff main --name-status` = **only added files under `reclaim/`**. No existing Label Refiner file was edited. A test (`tests/test_agent.py::test_label_refiner_main_files_untouched`) checks the `scripts/refine_labels.py` git blob (f97997b4) and an empty diff outside `reclaim/`.
- The earlier stray copy at `/workspace/reclaim` was moved into the repo; it no longer exists.
- The other copy at `/workspace/ijcnn-audit/label-refiner` (empty worktree with staged deletions) was **not touched**.

## 2. Repository structure (implemented)
See `reclaim/README.md`. Main parts: `configs/`, `manifests/`, `baseline/`, `agent/{tools,diagnosis,memory,policy,learning,verification}`, `agent/core.py`, `gui/`, `evaluation/`, `experiments/`, `tests/`, `reports/`, `datasets/{baseline,candidates,verified,repaired,quarantined}`.
Environment: Miniforge at `/workspace/miniforge3`, env `reclaim` from `reclaim/environment.yml` (Python 3.12, PyTorch CPU, segment-anything 1.0, OpenCV, Shapely, SciPy, pytest). The box has no GPU, so everything ran on CPU. Seeds: 20261217 (global), 0/1/2 (simulation), 0 (k-means).

## 3. How the Label Refiner works (from reading `scripts/refine_labels.py`, Option 0)
- **Input:** a folder with `images/` (PNG/JPG, BGR from cv2.imread) and `labels/` with YOLO point labels `cls cx cy w h` (normalized). w/h is only used for the fallback placeholder box. COWC placeholders are 32×32 px at 15 cm.
- **Preprocessing:** none. The BGR image goes straight to `SamPredictor.set_image`.
- **Segmentation:** SAM ViT-B (`sam_vit_b.pth`; SHA-256 ec2df627…c912, the same file as the lab copy). Prompt modes: point + 4 nudged positives (default); box + 8-negative ring (`--box-prompt`); or `--two-pass` (box mask gives centre/width/angle, point mask gives length).
- **PerSAM similarity:** a reference car mask (`ref_car.png` or the tile with the most labels) gives a SAM/DINOv2 feature signature. Similarity is used only for the **low_similarity review flag** (and optionally snap/negative/pick-mask, all off by default).
- **OBB fitting:** `cv2.minAreaRect` of the largest external contour.
- **Quality filters (per mask):** reject when long side > 3.0×CAR_LENGTH, < 0.2×CAR_LENGTH, or aspect is outside [1.1, 4.5].
- **Fallback:** a rejected mask keeps the axis-aligned placeholder at the point.
- **Correction head:** square placeholders copy the nearest valid car's size and angle; SAM boxes outside [8/30, 1.5]×CAR_LENGTH take a neighbour's size.
- **Export:** YOLO-OBB 8-value normalized polygons, plus `refinement_report.csv` per box (source sam/fallback/corrected, similarity, low_similarity, kept).
- **No image-level rejection exists in code.** Rejection is manual: `data_exploration/val_yolo_dataset.py` (A/D to navigate, **M moves the image + label to a `needs_refinement` folder**). No `needs_refinement` logs exist on the box.
- **RECLAIM's rejection proxy** (defined before the screening): a tile is a rejection candidate if any box is fallback, corrected or low_similarity. Physical implausibility is reported separately.

## 4. Baseline (the unchanged Label Refiner, run live on the box)
Command: `baseline/run_label_refiner.py`, which runs `scripts/refine_labels.py` as a subprocess. Manifest with hashes and runtimes: `datasets/baseline/baseline_manifest.json`. Outputs are chmod a-w and committed (labels + reports).
- EAGLE 25 cm (Pools A+B; frozen benchmark CLI `--car-length 21 --box-half-size 7 --two-pass --center-on-point`): 39 tiles, 462 vehicles, 285 s.
- COWC Vaihingen 15/30/60 cm (Pool C, defaults with car length 30/15/7.5): 93 tiles, 3,544 centres, 325 + 246 + 451 s.
- **Reproducibility check:** compared with the preserved GPU run from the frozen refiner benchmark (her PC), median polygon IoU is **0.953**, 97.8% ≥ 0.7, and 68.8% ≥ 0.9. The differences come from tile context: the benchmark used stride-448 tiles, this run used non-overlapping dev tiles.

| Data | Quality vs human (EAGLE only) | Flagged tiles (proxy) |
|---|---|---|
| EAGLE 25 cm (462) | mean IoU 0.751; 70.6% ≥ 0.7; 96.1% ≥ 0.5 | 9/39 (27/39 incl. implausible) |
| COWC 15 cm (249) | no human geometry | 16/40 |
| COWC 30 cm (632) | no human geometry | 24/25 |
| COWC 60 cm (2,663) | no human geometry | 28/28 |

- **EAGLE error types:** width overestimation > 0.4 m in 213/462 boxes (median dW +0.36 m, matching Report B's "pseudo-labels are wider"); length error > 0.8 m in 56; leakage beyond car range in 75; orientation > 20° in 9.
- **Tile-level recovery at τ=0.7:** only 7/39 EAGLE tiles have every box ≥ 0.7.

**Failure conditions** (`reports/failure_analysis/summary.json`, examples in `worst_examples_red_baseline_orange_human.png`):
- **Grayscale and clipping are different things here.** COWC Vaihingen is 100% grayscale, but only 0.14% of COWC objects have > 5% clipped pixels. EAGLE is 0% grayscale. So in this data, "saturated grayscale" means grayscale, not clipping.
- **EAGLE:** no measured condition was meaningfully associated with failure (IoU < 0.7). All |Spearman ρ| ≤ 0.10, and the only nominally significant one is clipping, ρ = −0.10 (more clipping went with *fewer* failures).
- **COWC:** the flag/implausibility rate is 92% and is dominated by GSD (100% of 60 cm tiles are flagged). Background texture (ρ = 0.25) and neighbour density (ρ = 0.10) go with flags, but these pooled-GSD associations are confounded by GSD.

## 5. Authorized dataset manifest (`manifests/pools_v1.json`, sha256 d876d177…)
The split unit is the source image.
- **A (agent feedback):** EAGLE Tunnel_4K0G0100 + Tunnel_4K0G0080, 25 tiles, 403 vehicles. Caveat: both photos are from the same flight.
- **B (independent validation):** EAGLE Verkehr-mitte yp3x0909 (different campaign, 2008), 14 tiles, 59 vehicles. Never queried.
- **C (downstream detector dev):** COWC Vaihingen val, 93 tiles. It only has pseudo-OBBs, so no annotation-quality claims are made on it.
- **D (sealed):** COWC Potsdam/Columbus and EAGLE final_test, listed by reference only and never opened. `reclaim_io.py` asserts against sealed paths.

## 6. Repair-tool library (implemented, `agent/tools/`)
- **Preprocessing views** (temporary, same pixel grid; `crop_upscale` has exact inverse mapping, tested): original, clahe, percentile_norm, adaptive_contrast, gamma_correction, local_contrast_norm, denoise_bilateral, edge_preserving, gray_to_rgb_variants.
- **Segmentation:** `LabelRefinerAdapter` imports the unchanged `refine_labels.py` and calls its own `two_pass_box`, `sam_mask` and `mask_to_yolo_obb`. There is also SAM multimask, alternative axis point prompts, negative flank prompts, and non-SAM local Otsu contour segmentation.
- **Geometry:** minAreaRect, PCA and symmetry-constrained fits; morphology cleanup; shadow exclusion (luminance drop without chroma change); centre consistency; GSD-scaled physical plausibility; width/length clamp toward the neighbour median.
- **K = 12 executable procedures:** keep_original, lr_two_pass@{clahe, gamma, percentile, gray_to_rgb}, sam_multimask_plausible@clahe, sam_alt_axis_points, sam_negative_flanks, shadow_exclusion_refit, symmetric_pca_refit, contour_local@clahe, size_prior_clamp.
- **Human action schema (GUI):** approve repair, keep original, manual correction (centre/length/width/angle sliders + drag), request another repair (runs a live procedure), quarantine, missing/duplicate flags, failure category, explanation.
- **Planned:** multi-crop upscaled SAM is implemented as a tool (`crop_upscale`) but not yet exposed as a procedure.

## 7. Agent architecture and learning mechanism: Recovery-Aware Procedural Learning (implemented)
1. **Diagnosis** (`agent/diagnosis`): 17 descriptors covering grayscale, chroma, clip hi/lo, high-key, local contrast, dynamic range, shadow ratio, footprint, neighbour density, texture, plus candidate L/W/aspect/centre offset/plausibility/baseline source. Rules give a suspected failure and an explanation.
2. **p_θ(x, a) = P(Q(y_a, y*) ≥ τ | x, a)** (`agent/policy/repair_effectiveness.py`): one L2-logistic model per procedure (IRLS), with a uniform prior (policy_v0 has p = 0.5). Versions are immutable (`agent/policy/versions/policy_vN.json`) and can be rolled back.
3. **Full-vector supervision:** on manual correction, all K candidates are scored against y* (`r_i`) and all K signals update p_θ. This is wired into both the GUI handler and the simulator. Approve/keep gives a partial signal for the shown procedure only.
4. **Procedural memory** (`agent/learning`): each (condition, procedure) pair has a status: uncertain → single_instance → repeated_condition → transfer_validated (≥ 2 successes on each of ≥ 2 source images, rate ≥ 0.6).
   - Auto-accept happens **only** for transfer_validated procedures with p_θ ≥ 0.85.
   - k-NN retrieval provides prior experiences.
   - **Stopping:** after 3 attempts, if the best remaining p_θ < 0.2, the agent suggests quarantine.
5. **Acquisition** (`agent/verification`): recovery-aware `q*` = (immediate ΔU from the union-bound P(R_j) + transfer gain) / (C_h + λ C_c). Random and uncertainty baselines are included.
6. **Memory:** SQLite with every field from Section 7, plus an interaction log (`logs/interactions.jsonl`) with timestamp, sample, candidate version, action, before/after geometry, active time with idle > 30 s excluded, and policy version/round.

## 8. GUI launch
```bash
cd /workspace/label-refiner/reclaim
/workspace/miniforge3/envs/reclaim/bin/python gui/server.py --port 8765
# open the printed http://127.0.0.1:8765/?token=...  (localhost only; token also in gui/session/token.txt, mode 600)
```
- **Security:** binds to 127.0.0.1 and needs a random session token for the page and every API call. Only the static JS/CSS code is served without the token.
- **Remote use:** tunnel with `ssh -L 8765:127.0.0.1:8765`.
- **Layout:** follows the mockup: header with pool and policy badges, Image · Vehicle selectors, Feedback round, red dashed original vs green candidate with yellow centre, zoom/pan, mask/centre/neighbour toggles, 9 preprocessing views, diagnosis panel (suspected failure, reason, attempted sequence, p_θ-ranked alternatives with transfer status, prior experiences), five radio actions, flags, failure category, explanation, and an Update policy button.
- **Dashboard:** counts, recurring categories, procedure table, round chart, version list with rollback.
- **Screenshot** (headless Chrome on the box): `reports/figures/gui_workbench.png`.

## 9. Tests
`/workspace/miniforge3/envs/reclaim/bin/python -m pytest -q tests` → **22 passed** (≈9 s). Coverage:
- metrics: exact IoU incl. the analytic 45° case, matching, duplicates, recovery rules
- tools and coordinate round trip, fitters, shadow exclusion, size clamp
- diagnosis: grayscale vs clipping
- memory persistence
- policy: full-vector update changes condition-specific ranking; immutable versions; rollback
- transfer status and auto-accept gate; union-bound acquisition
- Label Refiner untouched
- GUI API: auth, samples, image, repair, approve, manual correction with full vector, request repair, quarantine, policy update, rollback, resume
- live SAM repair through the agent

## 10. Simulated-feedback screening (pre-registered: `experiments/prereg_reclaim.json`, sha256 in file, committed in cfd2286a before results)
- **Setup:** 4 rounds × 40 human-cost units on Pool A (approve/keep = 1, manual = 4); Pool B measured only; seeds 0–2.
- All policies choose among the **same live-executed candidates** (`experiments/build_candidates.py`, 1,336 s CPU, 195 SAM encoder passes).

Pool B (59 vehicles, 14 tiles), round 4, mean over seeds:

| Variant | mean IoU | IoU ≥ 0.7 | tiles all ≥ 0.7 |
|---|---|---|---|
| B0 original Label Refiner | 0.738 | 0.695 | 4/14 |
| B2 static rules | 0.747 | **0.763** | 6/14 |
| B4 stateless agent | 0.745 | 0.712 | 4/14 |
| B5 uncertainty + learning | 0.701 | 0.627 | 2/14 |
| B6 full RECLAIM | 0.739 | 0.746 | 5/14 |
| B7 B6, partial supervision | 0.730 | 0.627 | 3/14 |
| B8 B6, random queries | 0.746 | 0.723 | 4/14 |

- **B6 by round** (Pool B, IoU ≥ 0.7): 0.712 → 0.729 → 0.712 → 0.729 → 0.746. A difference of 0.017 is one vehicle.
- **Policy behaviour changes.** B6's chosen procedures on Pool B move from the stateless choice to mostly lr_two_pass@gamma / gray_to_rgb by round 4, and procedures reach transfer_validated status. But the change does not reliably improve the held-out image.

**Falsification checks:**
- **F1 (do different procedures win under different conditions?) — FAIL.** 0 of 6 condition clusters have a best procedure that beats the global best (size_prior_clamp, 78.2% success at τ=0.7 vs keep_original 70.7%) by ≥ 0.05. The oracle best-of-K success is 90.1%, so the headroom is real, but descriptor-conditioned selection does not unlock it on these data.
- **F2 (recovery-aware vs random vs uncertainty, matched effort ≈ 161–165 units) — FAIL.** Pool A utility U (vehicles in fully recovered tiles, max 403): recovery-aware 7, random 4.0, uncertainty 0. Recovery-aware ranks first, but well short of the +20-vehicle (5%) margin.

**Pre-registered criteria** (`experiments/results/criteria_evaluation_v1.json`):

| Criterion | Result | Verdict |
|---|---|---|
| C1 flagged-tile recovery | +20 pp (2 of 10 tiles) | PASS (small n) |
| C2 quality, matched coverage | ΔmIoU +0.001, ΔIoU≥0.7 +0.051 | FAIL |
| C3 human effort | ratio 1.00 (0.48 if auto-accepts count) | FAIL (primary) |
| C4 transfer | +0.034, CI [−0.058, 0.120] | FAIL |
| C5 round improvement | 3/4 steps up, but C4 fails | FAIL |
| C6 beyond static rules | −0.017 | FAIL |
| C7 beyond stateless | +0.034 | PASS |
| C8 wrong auto-accept | 2.0% (101 auto-accepts per seed) | PASS |

**Verdict under the pre-registered rule: self-improvement is NOT supported by this screening.** RECLAIM currently works as an interactive repair-and-verification tool. Static rules (B2) were the strongest automatic method on the held-out image.

**Caveats:** Pool B is small (59 vehicles); Pool A is a single flight; the simulated human is an IoU threshold; COWC has no human geometry. These results are a screening, not a paper result.

## 11. Configurations
- `configs/reclaim_config.json` (paths, SAM hash, Label Refiner CLI, physical car ranges, agent limits, seeds)
- `experiments/prereg_reclaim.json`
- `manifests/pools_v1.json`
- `datasets/baseline/baseline_manifest.json`

## 12. Known limitations
- CPU only. The first repair on each tile and view runs the SAM encoder (≈5–15 s).
- COWC training imagery is not on the box (it is on the A: drive, which was off-limits), so real COWC verification needs those tiles staged first.
- The rule-based diagnosis categories are coarse, and EAGLE descriptors barely relate to failure.
- p_θ is a linear-logistic model trained on few examples. B5 shows it can drift with uncertainty sampling.
- The union bound makes P(R_j) = 0 for most dense tiles early on, which limits the immediate-recovery term.
- No real human feedback yet.
- The competitor list (Seg-RSI, CorrMem, A²LC, MISeg-Agent, Contextual Active Model Selection, Box-Level Active Detection, P2RBox) is recorded by name only. Mechanism-level comparison and citations still need verification.

## 13. Implemented vs planned
- **Implemented:** everything in Sections 3–10 above.
- **Planned (not run):**
  - Phase II detector experiments D1–D6 (baseline vs RECLAIM-improved training sets). These need explicit authorization because they involve detector training.
  - Cross-resolution robustness study.
  - Real-human feedback rounds.
  - Multi-crop procedure.
  - Richer learned descriptors (e.g. SAM-embedding features).
  - Empirical-joint P(R_j) once ≥ 5 fully verified tiles per cluster exist.
  - Remote push of `feat/reclaim`.

## 14. How Bridgit can start real human verification
1. On the box: `cd /workspace/label-refiner/reclaim && /workspace/miniforge3/envs/reclaim/bin/python gui/server.py`. From your PC, run `ssh -L 8765:127.0.0.1:8765 <box>` first, then open the printed URL.
2. Work in Pool A (the default). For each vehicle: inspect red vs green and toggle views or mask.
   - **Approve** if green is right.
   - **Keep original** if red is better.
   - **Manually correct** with the sliders or drag. This stores the full K-candidate outcome vector.
   - **Request another repair** to run the next procedure live.
   - **Quarantine** if the vehicle is unresolvable.
   - Set the failure category each time.
3. After about 40 cost units, click **Update policy (next round)**. Check the dashboard; roll back if a version looks worse.
4. Do not open Pool B in the GUI if you want it to stay an independent validation set (the server allows `--pool B_independent_validation` for viewing only; do not submit feedback there).
5. Back up `agent/memory/reclaim_memory.sqlite` and `logs/interactions.jsonl`. They are git-ignored on purpose because they hold your raw feedback.
