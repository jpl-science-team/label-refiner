# RECLAIM v3.3 — Final Implementation & Experimental Readiness Audit Report

**Audit baseline:** `feat/reclaim` commit `83300e5c`  
**Amendment manifest:** `reclaim/manifests/reclaim_v3_3_freeze.json` (version `reclaim-v3.3-audit-amendment`)  
**Canonical partition manifest:** `reclaim/manifests/canonical_partitions.json` (`v3.1-lock-1`, SHA-256 `faa1405aed19314a329bac05fd3b1e614ccb66d2e8fa244a5542937f18097e12` — **UNCHANGED**)  
**Existing pilot log:** `A:\ISL-Research\label-refiner-reclaim\reclaim\logs\v3\pilot_usability\P0__p1.jsonl` (SHA-256 `12db27ef56f945e0…` — **UNCHANGED**, strictly excluded from training and formal analysis)

---

## 1. Metrics Already Implemented and Verified End-to-End

All metrics below are implemented in code and verified end-to-end on synthetic multi-round campaigns in `tests/test_v3_3_e2e_audit.py` (85/85 total tests passing):

- **Point-free reference reconstruction & 1-to-1 point association** (`evaluation/reference_v3.py`):
  - Append-only log replay with supersession/revision deduplication and deletion handling (zero double-counting).
  - Pre-overlay (`pre_overlay_independent`) vs post-overlay (`post_overlay_audit`) phase preservation.
  - Deterministic Hungarian (`linear_sum_assignment`) 1-to-1 association with frozen gate `3.375 m` (`22.5 px` COWC 15 cm, `13.5 px` EAGLE 25 cm) or OBB polygon containment (`+2.0 px` buffer).
  - Explicit preservation of unmatched reference vehicles (missing original points), unmatched original points, duplicate points, and non-vehicle points.
- **Matched-object geometric quality** (`evaluation/complete_image.py:detailed_geometry_summary`, `experiments/v3/eval_human_rounds.py:evaluate`):
  - Mean and median exact Shapely polygon rotated IoU, fraction meeting `IoU >= 0.50` and `>= 0.70`, center localization error (px & m), length/width errors (px & m), and 180°-symmetric orientation error (deg).
- **Complete-image annotation quality** (`evaluation/complete_image.py`):
  - Precision, recall, F1, annotation coverage, missing annotation rate, duplicate annotation rate, incorrect acceptance rate (decision-level & label-level against independent references), complete-tile recovery rate at IoU `0.50` and `0.70`, and count/percentage of previously discarded images recovered.
  - Raw VS Label Refiner baseline filtering (`filter_raw_vs_lr_objects`) retaining actual original outputs (including `lr_unmatched_obb`) and strictly excluding reconstructed placeholders (`lr_dropped_placeholder`, `fallback`).
- **Stratifications** (`experiments/v3/eval_human_rounds.py:evaluate`):
  - Stratified by `source_image`, `city`, `imaging_condition`, `density_stratum` (`sparse<10`, `medium 10–39`, `dense>=40`), `color_mode` (`grayscale`/`color`), `brightness_bin`, `contrast_bin`, and `suspected_failure`.
- **Timing & productivity telemetry** (`evaluation/timing_v3.py`, `agent/core_v3.py`, `gui/static/v3.js`):
  - Independent recording and aggregation of all 11 metrics: `human_decision_ms`, `human_editing_ms`, `human_active_ms`, `candidate_compute_ms`, `blocking_wait_ms`, `background_compute_ms`, `sam_load_ms` (with `cold_start`/`warm_cache`/`uncached`/`disabled` tags), `system_overhead_ms`, `idle_break_ms` (30s inactivity threshold + inter-session gaps), `total_workflow_ms`, `review_throughput` (per human-active hr & per workflow hr), and `recovery_throughput` (repaired annotations & recovered tiles per hr).
  - Revision time preserved across superseded records; session interruptions/resumptions routed to `idle_break_ms`; version-aware replay for legacy pre-v3.3 logs.
- **Cumulative human-feedback learning** (`agent/core_v3.py:collect_cumulative_dev_records`, `fit_and_save_policy`):
  - Operational `policy_update()` and offline `load_dev()` share the exact same cumulative loader across all authorized `cowc_feedback_pool` rounds, retaining latest state per `(tile_id, obj)` while preserving historical interaction costs, distinguishing `manual_correction` / `approve_candidate` / `keep_original`, and recording sample IDs, parent version, model SHA-256 hashes, and training config.
- **All 6 frozen RECLAIM ablations (A–F) & feedback-efficiency curves**:
  - End-to-end execution of Ablations A–F on identical candidate sets and partitions.
  - Count budgets `{0, 25, 50, 100, 200, all}` and time budgets `{0, 300, 600, 1200, 2400, 4800, all}` with unreached budgets explicitly marked `status: "unreached"` (never extrapolated).
- **Paired statistical evaluation & H1–H6** (`experiments/v3/eval_human_rounds.py:paired_cluster_bootstrap`, `evaluate_hypotheses_h1_h6`):
  - Paired source-mosaic cluster bootstrap (2,000 resamples, seeded, 95% CI on `RECLAIM - comparator` over identical objects & mosaics) + `n=2` within-domain small-cluster caveat.
- **Timed 3-arm protocol analysis** (`experiments/v3/eval_human_rounds.py:analyze_protocol_arms`):
  - Separate reporting for `conventional_inspection`, `binary_verification`, and `complete_correction`, strictly separated from offline simulated partial supervision.
- **Downstream 33-run detector manifest & resolution study** (`experiments/v3/export_detector_lists.py`, `experiments/v3/resolution_study.py`):
  - Partition-safe 33-run manifest (`C0`–`C4`, `E0`–`E5` × 3 paired seeds), strict `C3 == C0` identity check, `C4 vs C3` exposure documentation, anti-aliased physical GSD degradation (`15/30/60 cm`, upsampling forbidden), 8 computational input sizes (`256..1024 px`), and 5-RQ comparative analyzer.
- **Fail-closed log integrity** (`evaluation/log_integrity.py`):
  - Hash chain, canonical partition hash, policy hashes, pass_id, supersession chain, candidate-set identity, timing schema, and malformed JSON validation.

---

## 2. Implementation Defects Discovered During Audit (at Commit `83300e5c`)

1. **Point-free reference evaluation mismatch & double-counting bug:**
   - `eval_human_rounds.py:build_eval_candidates()` iterated only over `m["objects"]` (object-indexed records) and ignored `add_independent_ref` tile records produced by the blinded point-free GUI.
   - `load_reference()` appended every `add_independent_ref` to `added` AND also wrote any subsequent `decide()` revision to `objects[obj]`, **double-counting revised independent boxes** and failing to remove deleted (`not_vehicle`) independent boxes.
   - No deterministic 1-to-1 COWC-point-to-independent-OBB association existed to link original input objects to point-free reference OBBs or classify unmatched/duplicate/non-vehicle points.
2. **Cumulative timing bug on point-free annotations & missing workflow telemetry:**
   - `gui/static/v3.js` only reset `tSel = active` inside `select()`; saving consecutive `add_independent_ref` or `add_missing` boxes never reset `tSel`, causing `active_ms` to accumulate quadratically across a tile.
   - Missing instrumentation for `sam_load_ms`, `cache_status` (`cold_start`/`warm_cache`/`uncached`), `blocking_wait_ms`, `background_compute_ms`, `system_overhead_ms`, `idle_break_ms`, `total_workflow_ms`, and throughput metrics.
3. **Non-cumulative operational policy update:**
   - `agent/core_v3.py:policy_update()` read only `self.log.records` (the single active round's JSONL file) instead of aggregating all authorized `cowc_feedback_pool` rounds, so `R2` policy updates would have dropped `R1` feedback.
   - Policy metadata lacked `training_sample_ids`, `supervision_counts`, `source_log_files`, `cumulative_interaction_cost_ms`, and `eagle_init_training_set` SHA-256.
4. **Statistical evaluation bootstrapped individual means instead of paired differences:**
   - `eval_human_rounds.py:evaluate()` computed bootstrap CIs for single-method mean IoUs rather than paired differences (`RECLAIM - comparator`) required by frozen `H1`–`H6`.
5. **Missing quality metrics, stratifications, unreached-budget markers, and timed-arm analyzer:**
   - `evaluate()` omitted median IoU, `IoU >= 0.50`, center/L/W/orientation errors, `previously_discarded_recovery`, and `density`/`color_mode`/`brightness`/`contrast`/`suspected_failure` stratifications.
   - Unreached time/correction budgets ran on saturated subsets without marking `status: "unreached"`.
   - No `analyze_protocol_arms()` function existed for the 3 timed protocol arms.
   - No independent reference OBBs exist on disk for the 18 COWC timed protocol-arm tiles.
6. **Downstream 33-run manifest & resolution study plumbing incomplete:**
   - `export_detector_lists.py` only exported a single train/val list without a 33-run matrix builder, `C3 == C0` identity enforcement, `C4 vs C3` exposure accounting, or seed aggregator.
   - No executable `resolution_study.py` module existed for anti-aliased GSD downsampling and the 5 resolution RQs.
7. **Evaluation entry points lacked centralized fail-closed log integrity & version-aware replay:**
   - `eval_human_rounds.py` used raw `json.loads` without hash-chain, supersession, policy-hash, or version-aware legacy timing validation.

---

## 3. Corrective Changes Made (v3.3)

- Added `reclaim/evaluation/reference_v3.py`: append-only reference reconstruction with supersession deduplication + frozen 1-to-1 Hungarian association (`3.375 m` / `2.0 px` containment).
- Added `reclaim/evaluation/timing_v3.py`: full 11-metric timing & throughput aggregator with revision preservation, session resumption, and version-aware legacy replay.
- Added `reclaim/evaluation/log_integrity.py`: fail-closed validator for hash chains, canonical hashes, policy hashes, pass_id, supersession chains, candidate sets, timing schemas, and malformed JSON.
- Patched `reclaim/agent/core_v3.py`, `reclaim/gui/server_v3.py`, and `reclaim/gui/static/v3.js`:
  - `resetObjTiming()` after every saved annotation (`decide`, `add_independent_ref`, `add_missing`, `complete_tile`, `openTile`, `select`).
  - Full v3.3 client + server timing telemetry (`sam_load_ms`, `cache_status`, `blocking_wait_ms`, `background_compute_ms`, `system_overhead_ms`, `idle_break_ms`, `session_id`, `schema_version="v3.3"`).
  - Shared `collect_cumulative_dev_records()` used identically by operational `AgentV3.policy_update()` and offline `eval_human_rounds.load_dev()`.
  - Enriched policy metadata with sample IDs, supervision provenance counts, cumulative cost, and hashes.
- Upgraded `reclaim/evaluation/complete_image.py`: added `detailed_geometry_summary`, `filter_raw_vs_lr_objects`, and `previously_discarded_recovery`.
- Upgraded `reclaim/experiments/v3/eval_human_rounds.py`: integrated point-free reference reconstruction & association, leak-free all-object candidate generation, paired source-mosaic cluster bootstrap (2,000 resamples) + H1–H6 evaluator, explicit `unreached` budget markers, full stratifications, and `analyze_protocol_arms()`.
- Upgraded `reclaim/experiments/v3/export_detector_lists.py` & added `reclaim/experiments/v3/resolution_study.py`: 33-run manifest builder/aggregator and physical-GSD vs computational-size study scaffolding.
- Added `reclaim/tests/test_v3_3_e2e_audit.py` (5 comprehensive end-to-end campaign regression tests) and versioned amendment `reclaim/manifests/reclaim_v3_3_freeze.json` (+ `.sha256`).

---

## 4. Metrics Still Requiring Experimentation or Implementation

- **Requiring real human annotation (code implemented & verified, zero formal human data yet):**
  - Formal blinded reference evaluations on Utah (54 tiles), Within-Domain Held-Out (20 tiles), EAGLE Blinded Agreement (6 tiles), and Intra-Annotator Repeat Pass (12 tiles, >= 7 days later).
  - Real human feedback learning curves, H1–H6 paired bootstrap results, and Ablations A–F on formal `cowc_feedback_pool` rounds (77 standard tiles).
  - Direct human timed 3-arm comparison (`conventional_inspection`, `binary_verification`, `complete_correction` on 18 disjoint tiles).
  - **Independent OBB geometric quality on the 18 timed protocol-arm tiles:** Currently **unavailable** because those 18 COWC dev tiles have COWC center dots only (usable for point-level completeness auditing, NOT geometric OBB ground truth). See Section 6 & 7 for the proposed protocol pending Bridgit's approval.
- **Requiring authorized detector training (manifests & evaluation code ready, training NOT authorized):**
  - All 33 primary detector runs (`C0`–`C4` × 3 seeds, `E0`–`E5` × 3 seeds) and exact polygon `AP50`/`AP75`/`AP50:95` results.
  - Resolution study grid (physical GSD `15/30/60 cm` × computational input sizes `256..1024 px`, RQ1–RQ5).
- **Historical Label Refiner component experiments inventory (distinct from RECLAIM ablations A–F):**

| Historical LR Component Experiment | Repo Evidence / Scripts | Status & Reuse Verdict |
|---|---|---|
| SAM vs DINOv2 features | `scripts/VS_PerSAM_DINOv2.py`, `scripts/run_vedai_sweep.sh` (`--features dino`) | Script exists; no frozen canonical-partition JSON summary on COWC/EAGLE. **Requires controlled reproduction** if reported in paper alongside RECLAIM. |
| Point vs box prompting | `scripts/run_vedai_sweep.sh` (`SWEEP=boxsize`), `scripts/refine_labels.py` | VEDAI sweep script exists; **reusable as historical VEDAI background** only if explicitly labeled VEDAI; COWC/EAGLE comparison requires controlled run. |
| Single-pass vs two-pass geometric refinement | `agent/tools/library.py` (`lr_two_pass@*`), `scripts/refine_labels.py` | Integrated inside RECLAIM's 12 repair procedures; **reusable / directly measurable** via candidate-level breakdown on frozen candidate caches. |
| Center snapping and anchoring | `scripts/run_vedai_sweep.sh` (`--snap`), `experiments/results_v2/exploratory_center_leak_v2.json` | V2 exploratory audit exists; **reusable as negative/diagnostic evidence** (confirming why blinded references are unanchored). |
| Annotation-point jitter robustness | `scripts/run_vedai_jitter_overnight.sh` (`jitterL3W1`) | VEDAI overnight script exists; **requires controlled reproduction** (or verified archived log) to cite exact numbers. |
| Naive degradation vs scale-normalized inference | `scripts/02sensor_degradation.py`, `reclaim/experiments/v3/resolution_study.py` | Historical script exists; formal paper claims must use the **v3.3 `resolution_study.py`** anti-aliased GSD protocol once detector training is authorized. |

---

## 5. Usability of Existing Human Annotations Without Re-Annotation

- **Usability Pilot `P0` (`pilot_usability/P0__p1.jsonl`, 8 tiles, 161 vehicles):** Preserved byte-for-byte (SHA-256 `12db27ef…`), cleanly readable via version-aware replay, and **strictly excluded** from formal analysis and policy training as designed. No re-annotation needed.
- **Formal blinded reference & feedback annotations:** **Zero formal sessions have been started yet.** Because all v3.3 fixes (point-free reference reconstruction + association, per-object timing reset, full 11-metric telemetry, cumulative policy learning, and fail-closed validation) are now in place **before** Step 2 begins, Bridgit will NOT need to repeat any manual annotation once she starts the formal campaign.

---

## 6. Remaining Human Annotation Requirements

1. **Step 2 — Utah Cross-Domain Blinded Reference:** 54 tiles (~1,356 vehicles), point-free initial view + optional logged COWC-point audit overlay.
2. **Step 3 — Within-Domain Held-Out Blinded Reference:** 20 tiles (~362 vehicles: Toronto 03747 + Selwyn LEFT 0004).
3. **Step 4 — EAGLE Blinded Agreement:** 6 tiles (~58 vehicles; authorized `MUC_region` dev subset).
4. **Step 5 — Randomized ABCCBA Timed Protocol Arms:** 18 disjoint `cowc_feedback_pool` tiles (6 sessions × 3 tiles, frozen `v3_init`).
   - **Independent OBB Reference Proposal for the 18 Arm Tiles (PENDING BRIDGIT'S APPROVAL — DO NOT ADD WITHOUT APPROVAL):** Independent reference OBBs do not exist on disk for these 18 tiles. COWC center dots provide point-level completeness auditing only, not OBB geometry ground truth. To compare geometric quality directly across the 3 arms:
     - *Preferred option:* Have a **separate blinded annotator** draw point-free independent reference OBBs on the 18 arm tiles (zero familiarity with timed-arm outputs).
     - *Fallback if no second annotator is available:* Run a **blinded repeat-reference pass** on the 18 arm tiles after a **>= 7-day washout interval**, preserving the existing 18-tile allocation and explicitly disclosing potential single-annotator memory bias in the paper.
5. **Step 6 — Standard COWC Dev Feedback Rounds:** 77 non-overlapping `cowc_feedback_pool` tiles (18 arm tiles automatically excluded), running `POST /api/v3/policy/update` between rounds.
6. **Step 7 — EAGLE Real-Human Verification:** 5 tiles (~77 vehicles; check only).
7. **Step 8 — Intra-Annotator Repeat Pass (`iaa_repeat`):** 12 reference tiles, at least 7 days after Steps 2–4 (isolated under `logs/v3/iaa_repeat/`).

---

## 7. Outstanding Dataset and Training Authorizations

1. **81 additional EAGLE dev images (`57 dev_calibration` + `24 dev_validation`):** Still **LOCKED / UNOPENED** pending Bridgit's explicit yes/no confirmation.
2. **Sealed final-test imagery:** COWC Potsdam, COWC Columbus, and all remaining EAGLE final-test geo groups remain **SEALED / UNOPENED** (single pre-registered evaluation only after all development completes).
3. **Downstream detector training (33 primary runs + resolution sweep):** **NOT AUTHORIZED** — do not launch until formal human annotation and H1–H6 evaluation complete.
4. **18 timed protocol-arm independent reference OBBs:** Pending Bridgit's approval of either a second blinded annotator or a >= 7-day washout blinded repeat-reference pass.

---

## 8. Paper Figure & Results-Table Plan (IJCNN 2027)

| Paper Element | Proposed Contribution | Supporting Experiment & Code Entry Point |
|---|---|---|
| **Fig. 1** | RECLAIM v3 closed-loop human-in-the-loop architecture & point-free blinded reference workflow | System diagram + `gui/static/v3.html`, `agent/core_v3.py` |
| **Table 1** | Main cross-domain (Utah, 9 mosaics) & within-domain (2 mosaics) annotation quality & complete-image recovery (H1, H5, H6) | `eval_human_rounds.py` -> `reference_lines`, `full_supervision_by_stratum`, `hypotheses_H1_H6` |
| **Fig. 2** | Matched human-time & correction-count learning curves: full-vector vs partial binary, neural vs logistic (H2, H3) | `eval_human_rounds.py` -> `learning_curves_matched_time`, `feedback_efficiency_corrections` |
| **Table 2** | All 6 RECLAIM ablations (A–F) + corrections vs approvals per human hour (H4) | `eval_human_rounds.py` -> `ablations`, `corrections_vs_approvals` |
| **Table 3** | Randomized ABCCBA 3-arm human study (human-active & total-workflow timing, throughput, completeness, independent OBB quality if authorized) | `eval_human_rounds.py:analyze_protocol_arms` + `evaluation/timing_v3.py` |
| **Table 4** | Stratified error & failure-mode analysis (mosaic, density, grayscale/color, brightness, contrast, suspected failure, IAA repeatability) | `eval_human_rounds.py` -> `by_source_image`, `by_density_stratum`, `by_color_mode`, `by_suspected_failure` |
| **Table 5** | Downstream detector polygon `AP50` / `AP75` / `AP50:95` across 33 runs (`C0`–`C4`, `E0`–`E5`, `C4 vs C3` image-recovery control) | `export_detector_lists.py:build_33_run_manifest` & `aggregate_detector_runs` (pending authorization) |
| **Fig. 3** | Physical GSD (`15/30/60 cm`) vs computational input size (`256..1024 px`) detection stability (RQ1–RQ5) | `resolution_study.py` (pending detector training authorization) |

---

## 9. Exact Commands Required for the Remaining Campaign (`MosaGaming` PowerShell)

Start in `cd A:\ISL-Research\label-refiner-reclaim\reclaim`. Run one command at a time:

```powershell
# Step 2 — Utah Cross-Domain Blinded Reference (54 tiles, point-free initial view)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_reference_utah --round R1 --blinded-reference --port 8802

# Step 3 — Within-Domain Held-Out Blinded Reference (20 tiles)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_reference_within_domain --round R1 --blinded-reference --port 8803

# Step 4 — EAGLE Blinded Agreement (6 tiles, authorized MUC_region dev subset)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket eagle_blinded_agreement --round R1 --blinded-reference --port 8804

# Step 5 — Randomized ABCCBA Timed Protocol Arms (6 sessions x 3 tiles, frozen v3_init, updates blocked)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H1_1_BINA --protocol-arm binary_verification --arm-half 1 --port 8805
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H1_2_COMP --protocol-arm complete_correction --arm-half 1 --port 8806
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H1_3_CONV --protocol-arm conventional_inspection --arm-half 1 --port 8807
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H2_4_CONV --protocol-arm conventional_inspection --arm-half 2 --port 8807
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H2_5_COMP --protocol-arm complete_correction --arm-half 2 --port 8806
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H2_6_BINA --protocol-arm binary_verification --arm-half 2 --port 8805

# Step 6 — Main COWC Dev Feedback Rounds (77 remaining non-overlapping tiles; POST /api/v3/policy/update between rounds)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round R1 --port 8808

# Step 7 — EAGLE Real-Human Verification (5 tiles; check only)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket eagle_human_verification --round VERIFY0 --port 8809

# Step 8 — Intra-Annotator Repeat Pass (12 reference tiles, >= 7 days later)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket iaa_repeat --round IAA1 --blinded-reference --port 8810

# Step 9 — Offline Evaluation (after blinded references & feedback rounds complete)
A:\miniforge3\envs\reclaim\python.exe experiments\v3\eval_human_rounds.py --build-eval-candidates --bucket cowc_reference_utah
A:\miniforge3\envs\reclaim\python.exe experiments\v3\eval_human_rounds.py --build-eval-candidates --bucket cowc_reference_within_domain
A:\miniforge3\envs\reclaim\python.exe experiments\v3\eval_human_rounds.py --out experiments\results_v3\human_rounds_R1.json
```

---

## 10. Separate Readiness Verdicts

| Campaign Component | Verdict | Rationale |
|---|---|---|
| **(a) Blinded References** | **READY** | Point-free GUI, per-object timing reset, revision/deletion deduplication, pre/post-overlay logging, deterministic 1-to-1 COWC-point association, and fail-closed log validation are all verified end-to-end. |
| **(b) Timed Protocol Arms** | **READY (for timing, throughput & point-completeness) / NOT READY for direct cross-arm independent OBB geometry** | Frozen `v3_init`, HTTP 403 update block, ABCCBA counterbalancing, disjoint 18-tile allocation, and full 11-metric timing are ready. Direct independent OBB geometric comparison across the 3 arms awaits Bridgit's approval on establishing independent reference OBBs for the 18 arm tiles (second blinded annotator preferred, or >= 7-day washout repeat pass). |
| **(c) Standard Feedback** | **READY** | Auto-excludes the 18 arm tiles (77 non-overlapping tiles), records full v3.3 human + workflow timing, and `policy_update()` cumulatively aggregates all authorized feedback rounds identically to offline evaluation. |
| **(d) Offline Evaluation** | **READY** | Fail-closed integrity checks, point-free reference association, matched-object + complete-image metrics, all 6 ablations (A–F), explicit `unreached` budgets, and 2,000-resample paired source-mosaic cluster bootstrap (H1–H6) are verified end-to-end (awaiting real formal logs). |
| **(e) Detector Training** | **NOT READY (blocked on authorization & human data)** | 33-run partition-safe manifest and resolution-study scaffolding are implemented and verified, but training remains strictly **NOT AUTHORIZED** until formal human annotation, H1–H6 evaluation, and EAGLE dev_calibration/dev_validation authorization complete. |


---

## v3.3.1 Timing Audit Follow-Up (Post-`a2b786a0` Independent Audit `[t666u]`)

Three timing defects identified in the independent audit of `a2b786a0` were fixed and validated in real headless Google Chrome (`tests/test_v3_3_browser_timing.py`):

1. **Root causes fixed:**
   - `gui/static/v3.js`: Replaced ad-hoc accumulators and `resetObjTiming()` (which never incremented `objBlockingWaitMs` and wiped `objSystemOverheadMs` on `select()`, point-free saves, and tile navigation) with a monotonic `performance.now()` **4-state mutually exclusive, non-overlapping interval state machine** (`human_active` = `human_decision_ms` + `human_editing_ms`, `blocking_wait_ms`, `system_overhead_ms`, `idle_break_ms`). Pending overhead and blocking-wait intervals are never erased by `select()`, `openTile()`, or consecutive point-free `add_independent_ref` saves; they are consumed only on confirmed save POSTs (with POST round-trip overhead accruing into pending `system_overhead_ms` for the next event or `timing_flush`).
   - `evaluation/timing_v3.py`: Fixed precedence so a zero-valued client `blocking_wait_ms` never overrides a positive measured server `blocking_compute_ms` (`max(client_block_ms, server_block_ms)`, zero double-counting); prevented double-counting `server_save_ms` when `client_measured_post_overhead=True`; kept `background_compute_ms` strictly separate from `blocking_wait_ms` and `total_workflow_ms`.
2. **Real headless Chrome delay-injection reconciliation (injected 250 ms image load, 500 ms candidate compute, 350 ms save POST, 400 ms background compute):**
   - **Dev feedback (`cowc_feedback_pool`):** external wall `7,809.7 ms` vs logged `total_workflow_ms = 7,763.1 ms` (**0.60% diff**) = `human_active 754.4 ms` (`decision 502.4 ms` + `editing 252.0 ms`) + `blocking_wait 3,132.6 ms` + `system_overhead 3,876.1 ms` + `idle 0.0 ms`; separate `background_compute_ms = 400.0 ms`.
   - **Blinded point-free reference (`cowc_reference_utah`):** external wall `3,253.6 ms` vs logged `total_workflow_ms = 3,228.6 ms` (**0.77% diff**) = `human_active 914.8 ms` (`decision 458.0 ms` + `editing 456.8 ms`) + `blocking_wait 0.0 ms` + `system_overhead 2,313.8 ms` + `idle 0.0 ms`.
