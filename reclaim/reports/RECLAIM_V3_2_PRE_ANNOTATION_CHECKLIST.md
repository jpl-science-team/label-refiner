# RECLAIM v3.2 — Final Pre-Annotation Protocol Checklist ([t656u])

**Canonical partition manifest (UNCHANGED):** `reclaim/manifests/canonical_partitions.json` (version `v3.1-lock-1`, SHA-256 `faa1405aed19314a329bac05fd3b1e614ccb66d2e8fa244a5542937f18097e12`). `partitions.py` is byte-identical to v3.1.
**Freeze amendment:** `reclaim/manifests/reclaim_v3_2_freeze.json` (SHA-256 in `reclaim_v3_2_freeze.sha256`; `reclaim_v3_freeze.json` and `reclaim_v3_1_freeze.json` kept byte-exact).
**Protocol arms manifest:** `reclaim/manifests/protocol_arms_v3_2.json` (SHA-256 `27f48ea824f0698f43ffb7948e1320320f61b489f0ae05a2b47b9d0bd2cb3480`).

## 10-Item Pre-Annotation Confirmation Checklist

1. **Complete COWC C0–C4 and EAGLE E0–E5 detector comparison matrix (33 primary runs):**
   - Restored in `reclaim_v3_2_freeze.json` and `RECLAIM_V3_METHODOLOGY_FREEZE.md`: 5 COWC conditions (`C0` raw VS LR, `C1` best static repair, `C2` RECLAIM `v3_init` no feedback, `C3` RECLAIM human feedback on identical C0 images, `C4` RECLAIM human feedback + recovered imagery) + 6 EAGLE conditions (`E0`–`E5`) × 3 paired seeds `{0, 1, 2}` = **33 primary detector training runs**.
   - Separate image-recovery control: `C4 vs C3` isolates recovered-imagery gain from pure label-quality repair. Detector training remains **NOT AUTHORIZED**.
2. **Polygon `AP75` restored as a primary detector localization metric:**
   - Primary detector metrics are `AP50`, **`AP75`**, and `AP50:95`, implemented in `evaluation/complete_image.py:detector_polygon_ap_suite` using exact Shapely polygon rotated IoU (no ProbIoU), VOC all-point interpolation, all GT in denominator, greedy confidence-descending matching.
3. **Five explicit evaluation endpoints defined and implemented:**
   - `complete_tile_recovery` (primary `tau=0.50`, strict `tau=0.70`), `annotation_coverage` (`tp / n_ref`), `incorrect_acceptance` (decision-level `incorrect_acceptance_from_decisions()` among `approve_candidate`/`keep_original` at `tau=0.70` & `0.50`, plus label-level `fp / n_pred`), `missing_annotations` (`fn_missing`, `missing_rate`), and `duplicate_annotations` (`duplicates`, `duplicate_rate`) in `evaluation/complete_image.py`.
4. **Randomized, timed 3-arm human-feedback comparison + conventional inspection baseline:**
   - 18 comparable tiles drawn strictly from canonical `cowc_feedback_pool` (`cowc_dev_feedback` mosaics only, seed `20261217`), split into 3 strictly disjoint matched-triplet arms (6 tiles each, balanced across all 4 dev mosaics and `sparse`/`medium`/`dense` strata):
     - `binary_verification` (6 tiles, 130 dots): binary approve/reject/keep/flag only; geometry editor disabled.
     - `complete_correction` (6 tiles, 122 dots): full RECLAIM complete OBB correction.
     - `conventional_inspection` (6 tiles, 121 dots): raw unmodified VS Label Refiner boxes only; RECLAIM candidates, rankings, and proposals hidden (`HTTP 403`).
   - Wired via `--protocol-arm` in `gui/server.py`, `server_v3.py`, `core_v3.py`, `v3.html`, `v3.js`; logs `active_ms`, `t_decide_ms`, `t_edit_ms`.
5. **Independent reference mode — point-free initial view + logged completeness-audit point overlay:**
   - Every blinded reference tile opens **point-free** (no COWC dots, no LR boxes, no agent proposals).
   - Annotator draws unanchored independent OBBs (`POST /api/v3/add_independent_ref`, `center_anchored_to_cowc_dot=false`, `point_source="independent_unanchored"`).
   - Optional checkbox **"Show original COWC points (completeness audit)"** logs `point_overlay_shown` / `point_overlay_hidden` (`POST /api/v3/overlay_event`) with `active_ms` and `n_boxes_before_overlay`, and tags every reference box as `pre_overlay_independent` or `post_overlay_audit`. Replays identically on restart.
6. **Clarified statistical endpoints & CI requirements for H1–H6:**
   - Exact primary endpoint, comparator, matched budget, source-mosaic cluster bootstrap (2,000 resamples, 95% CI, with explicit `n=2` small-cluster caveat on within-domain held-out mosaics vs `n=9` Utah mosaics), and density stratification (`sparse <10`, `medium 10-39`, `dense >=40`) frozen in `reclaim_v3_2_freeze.json`.
7. **Raw VS Label Refiner outputs preserved separately from placeholders and RECLAIM outputs:**
   - `classify_baseline_provenance()` in `agent/core_v3.py` strictly tags `raw_vs_lr` (2,789 allocated COWC objects: 2,778 `lr_matched` + 11 `lr_unmatched_obb`), `reconstructed_placeholder` (61 `lr_dropped_placeholder`), and `reclaim_bugfixed`. Raw VS files on disk and `original_obb` are never overwritten.
8. **Ablation reconstructibility & separate randomized sessions confirmed:**
   - All methodological ablations (`a`–`f`, full vs partial supervision, feedback budgets `0/25/50/100/200/all`) are offline-reconstructible from saved hash-chained feedback logs without redundant annotation.
   - Separate randomized sessions are explicitly identified for: (i) `binary_verification` vs `complete_correction` pure timing comparison, (ii) `conventional_inspection` baseline timing, and (iii) any live interactive fatigue/order study.
9. **Candidate generation & cached diagnostics isolated from independent reference geometry:**
   - Blinded reference sessions never create or write candidate caches, never prefetch, return `None` from `f_estimate()`, block `/api/v3/candidates` (`403`), and `_object_features()` is verified invariant to `tile["reference"]`.
10. **Exact 8-size computational resolution sweep & simulated physical GSD degradation protocol restored:**
    - Exact 8 computational input sizes: **`[256, 384, 480, 512, 544, 640, 768, 1024]`**.
    - Simulated physical GSD degradation: `15 / 30 / 60 cm` via anti-aliased area downsampling (`cv2.INTER_AREA`) ONLY where `native_gsd_cm <= target_gsd_cm` (never claiming higher physical resolution than native imagery supports), OBBs proportionally transformed (never regenerated per GSD), and every degraded derivative inherits its source-mosaic canonical partition.

## Authorization Status
- **8-tile usability pilot (`pilot_usability`):** **AUTHORIZED** (`[t656u]`).
- **`MUC_region`:** **EXCLUDED** from untouched EAGLE final-test claims (`[t656u]`).
- **81 additional EAGLE images (`57 dev_calibration` + `24 dev_validation`):** **LOCKED / PENDING** Bridgit's explicit yes/no confirmation (zero images opened).
- **Sealed final evaluation sets (`Potsdam`, `Columbus`, remaining EAGLE final-test):** **SEALED / UNOPENED**.
- **Detector training (33 primary runs):** **NOT AUTHORIZED**.

## Pre-Pilot Verifications ([t657u])
1. **18-Tile Subset Exclusion & Record Handling:** Confirmed that the 18 randomized protocol-arm tiles are a strict subset of the 95-tile `cowc_feedback_pool`. Launching the standard main feedback session (`--bucket cowc_feedback_pool --round R1`) automatically excludes those 18 tiles, loading strictly the **77 non-overlapping tiles** (`excluded_protocol_arm_tiles=18`). Records from `binary_verification` (`supervision_type="partial_binary_only"`) and `conventional_inspection` (`supervision_type="conventional_baseline"`) are tagged `trainable=False` and skipped by `eval_human_rounds.load_dev()` so they can never contaminate full-vector policy updates; `load_protocol_arm_logs()` reads all 3 arms separately.
2. **Frozen Policy, ABCCBA Counterbalancing & Independent Quality Measurement:** All 3 timed arms unconditionally ignore `ACTIVE.json`, pin frozen `v3_init` (SHA-256 verified on load, logged as `frozen_policy_sha256`), and return `HTTP 403` on `POST /api/v3/policy/update`. Session order uses an **ABCCBA mirror-counterbalanced 2-half schedule** (`--arm-half 1/2`, 3 tiles/arm/half, 1 dense + 1 medium + 1 sparse per half; exact mean serial position `3.5/6` per arm). Human approvals (`approve_candidate`/`keep_original`) are **never** treated as proof of geometric correctness: objective point-level completeness uses COWC dots (`point_level_completeness_metrics`), while geometric quality and complete-tile recovery are measured against independent blinded reference OBBs and downstream detector polygon `AP50`/`AP75`/`AP50:95`.
3. **`iaa_repeat` Isolation:** `iaa_repeat` writes strictly to `logs/v3/iaa_repeat/<round>__iaa_repeat.jsonl`, hard-blocks `pass_id="p1"`, leaves original Pass-1 reference logs byte-identical, and is never merged by `load_reference()`.
