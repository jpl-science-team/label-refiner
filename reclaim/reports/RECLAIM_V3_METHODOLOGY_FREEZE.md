# RECLAIM v3 — Methodology Freeze (pre-annotation; v3.1 partition lock)

Frozen on 2026-12-17, before any real human annotation. The machine-readable freeze is `reclaim/manifests/reclaim_v3_freeze.json` (sha256 in `reclaim_v3_freeze.sha256`). It records code hashes, so any later change to v3 code shows up as a mismatch.
v1/v2 results, scripts, manifests, caches and negative findings are preserved unchanged; a unit test checks `git diff` on them.
Scope limits: no new simulated EAGLE experiments, no detector training, and no sealed images opened.

## 0b. v3.2 Pre-Annotation Protocol Amendment (2026-12-17, [t656u])
All v3.1 canonical source-mosaic partitions (`manifests/canonical_partitions.json` `v3.1-lock-1`, SHA-256 `faa1405aed19314a329bac05fd3b1e614ccb66d2e8fa244a5542937f18097e12`) and `partitions.py` are preserved **byte-for-byte unchanged**. Freeze amendment: `reclaim/manifests/reclaim_v3_2_freeze.json` (SHA-256 in `reclaim_v3_2_freeze.sha256`).

- **33 Primary Detector Training Runs (NOT AUTHORIZED yet):**
  - **COWC `C0`–`C4`** (5 conditions × 3 paired seeds `{0,1,2}` = 15 runs, strictly on `cowc_dev_feedback` mosaics; dev val = `Vaihingen`; sealed final eval = `Potsdam` + `Columbus`): `C0` raw unmodified VS LR (`raw_vs_lr` only, no placeholders/RECLAIM/recovered tiles), `C1` best fixed/static repair on C0 images, `C2` RECLAIM `v3_init` (no feedback) on C0 images, `C3` RECLAIM human full-vector feedback on identical C0 images (pure label-quality control), `C4` RECLAIM human full-vector feedback + recovered imagery within `cowc_dev_feedback` (separate image-recovery control `C4 vs C3`).
  - **EAGLE `E0`–`E5`** (6 conditions × 3 paired seeds `{0,1,2}` = 18 runs; pending explicit approval of 81 images): `E0` expert OBBs (reference), `E1` original LR, `E2` best static repair, `E3` RECLAIM no feedback, `E4` RECLAIM partial binary feedback (SIMULATED), `E5` RECLAIM full-vector feedback (SIMULATED).
- **Primary Detector Localization Metrics:** exact Shapely polygon rotated **`AP50`**, **`AP75`**, and **`AP50:95`** (VOC all-point interpolation, all GT in denominator, greedy conf-desc matching; no ProbIoU).
- **Five Explicit Evaluation Endpoints:** `complete_tile_recovery` (`tau=0.50` primary, `0.70` strict), `annotation_coverage` (`tp/n_ref`), `incorrect_acceptance` (decision-level among `approve_candidate`/`keep_original` at `tau=0.70` & `0.50`, plus label-level `fp/n_pred`), `missing_annotations` (`fn_missing`, `missing_rate`), and `duplicate_annotations` (`duplicates`, `duplicate_rate`).
- **Randomized Timed Protocol Arms (`manifests/protocol_arms_v3_2.json`, 18 disjoint `cowc_feedback_pool` tiles, 6 per arm):** `binary_verification` (130 dots, geometry editor disabled), `complete_correction` (122 dots), and `conventional_inspection` baseline (121 dots, raw VS boxes only, no RECLAIM candidates/ranking).
- **Point-Free Blinded Reference Mode:** tiles open completely point-free (no COWC dots/LR/proposals); unanchored independent OBBs (`center_anchored_to_cowc_dot=false`) are drawn first, followed by an optional logged **"Show original COWC points (completeness audit)"** overlay (`point_overlay_shown`/`point_overlay_hidden`, `pre_overlay_independent` vs `post_overlay_audit`).
- **H1–H6 Statistical Endpoints & CIs:** source-mosaic cluster bootstrap (2,000 resamples, 95% CI; explicit `n=2` small-cluster caveat on within-domain held-out mosaics with per-mosaic point estimates + within-mosaic tile-cluster CIs alongside pooled), density strata `sparse(<10)`, `medium(10-39)`, `dense(>=40)`.
- **Provenance Separation:** `raw_vs_lr` (2,789) vs `reconstructed_placeholder` (61) vs `reclaim_bugfixed` strictly tagged and never conflated.
- **Resolution Study:** exact 8-size computational input sweep **`[256, 384, 480, 512, 544, 640, 768, 1024]`**; simulated physical GSD degradation at `15 / 30 / 60 cm` via anti-aliased `cv2.INTER_AREA` downsampling only where `native_gsd_cm <= target_gsd_cm`, OBBs proportionally transformed, source-mosaic partitions inherited.
- **EAGLE Authorization Update:** `MUC_region` is **EXCLUDED** from untouched final-test claims; the 81 EAGLE images (`57 dev_calibration` + `24 dev_validation`) remain **LOCKED / PENDING** Bridgit's explicit confirmation.

## 0. v3.1 partition lock (2026-12-17, authorized [t655u]) — supersedes the v3 partition definitions
**Why:** v3 defined the COWC dev partition by city ("Toronto + Selwyn", no mosaic list). The box smoke-test manifest built by `staging/sample_manifest_v3.py` used that city rule, so a Selwyn LEFT 0004 tile landed in `cowc_feedback_pool`. That manifest is behind the earlier GUI screenshot (`reports/figures/gui_v3_dev.png`). The frozen campaign manifest itself was always correct, and no real human feedback exists anywhere. The partitions are now locked per source mosaic in one canonical manifest.

- **Canonical manifest:** `reclaim/manifests/canonical_partitions.json`, version `v3.1-lock-1`, sha256 `faa1405aed19314a329bac05fd3b1e614ccb66d2e8fa244a5542937f18097e12`. The hash is pinned in `reclaim/partitions.py`.
- **Freeze amendment:** `reclaim/manifests/reclaim_v3_1_freeze.json`, sha256 `a16be4a76de752a26382ea876662f6b03d30bd068be95221f138bc9697cb1be9`. The v3 freeze is kept byte-exact (`3ab34392…6883`). Only partitions, the renamed bucket and code hashes are superseded.
- **Referenced manifests (verified on every load):**
  - `cowc_v3_staged_manifest.json` `3e1f27a1ba218366957e1b607b45412498c452dafd097aa50666564d36e821d0`
  - `reclaim_v3_freeze.json` `3ab3439261c18f8297fee802d82367ea58aeed6529fdf009ea7f7e338b606883`
  - `pools_v1.json`, `pools_v2.json`
  - `reports/partition_audit_v3_1.json`
- **Methodology unchanged:** ablations a–f, E0–E5, feedback budgets, H1–H6, detector controls and the resolution study are all unchanged.

| Partition | Source mosaics | Tiles all / lattice | Vehicles (lattice dots) |
|---|---|---|---|
| cowc_dev_feedback | Toronto 03553, 03559; Selwyn RIGHT 0001, 0003 | 2425 / 622 | 5977 |
| cowc_eval_within_domain | Toronto 03747; Selwyn LEFT 0004 | 2102 / 539 | 4706 |
| cowc_eval_cross_domain | all 9 Utah mosaics | 5187 / 1343 | 19562 |
| cowc_detector_dev_val | Vaihingen (val split) | 1331 / 333 | 2832 |
| sealed_final_eval | Potsdam, Columbus, reserved EAGLE final test (excl. MUC_region) | not inspected | not inspected |
| eagle_authorized_dev | 3 MUC_region images (already accessed) | 3 images | 462 expert OBBs |
| eagle_pending_authorization | dev_calibration 57 / dev_validation 24 images | not loadable | 53384 / 4147 |

"Tiles all" uses a 256 px stride (50% overlap). "Lattice" means non-overlapping 512 px tiles. Vehicle counts are the original COWC dots on lattice tiles, recounted from the files on MosaGaming.

| Campaign bucket | Partition | Tiles | Vehicles |
|---|---|---|---|
| pilot_usability (excluded) | dev mosaics → pilot_excluded | 8 | 160 |
| cowc_feedback_pool | cowc_dev_feedback | 95 | 961 |
| cowc_reference_within_domain | cowc_eval_within_domain | 20 | 362 |
| cowc_reference_utah | cowc_eval_cross_domain | 54 | 1356 |
| iaa_repeat (2nd pass) | within + cross reference | 12 | 217 |
| eagle_human_verification | eagle_authorized_dev | 5 | 77 |
| eagle_blinded_agreement | eagle_authorized_dev | 6 | 58 |

**Audit on MosaGaming** (`reports/partition_audit_v3_1.json`):
- **Inventory and hashes:** all 9,714 training tiles were recounted. All 15 mosaics match the staged manifest, with 0 label-hash mismatches.
- **Duplicates:** 0 exact duplicate images and 0 near-duplicate lattice tiles across mosaics.
- **Geographic overlap:** none found.
  - Method: ORB + RANSAC on 1/4-scale mosaics.
  - Same-city pairs reached at most 43 inliers. The flag threshold is 193; same-mosaic positive controls reached at least 969.
- **Allocation:**
  - 0 non-lattice or overlapping allocated tiles.
  - Object ids are unique.
  - The 12 iaa_repeat tiles are a subset of the reference tiles.
- **Vaihingen:** 0 duplicates with the training split.

**Enforcement** (`partitions.py`, the only gate):
- **Partition resolution:**
  - Partitions are resolved from the source mosaic in any identifier.
  - Degraded or resampled derivatives inherit their source's partition.
  - Unknown or conflicting sources fail closed.
- **Blocked loads:**
  - Sealed data raises `SealedAccessError`.
  - EAGLE images still awaiting approval raise `PendingAuthorizationError`.
- **No overrides:**
  - There is no `--staged-manifest`, environment variable or query-parameter override.
  - A tampered manifest or sidecar fails its hash check.
- **Applies to everything:**
  - GUI sessions, log replay, the per-bucket feature cache, policy refits and the legacy procedural memory.
  - The evaluation harness and detector list exports (`experiments/v3/export_detector_lists.py`).
- **GUI banner:** shows the canonical partition, allowed and loaded mosaics, manifest version and short hash.
- **Quarantine:** `reclaim/quarantine/QUARANTINE_MANIFEST.json` (sha256 `35e3e5ad…4c23`). It preserves the 4 synthetic smoke-test records byte-exact, and they are never replayed or trained on.

## 1. COWC inventory (authorized training cities only)
Source: `manifests/cowc_v3_staged_manifest.json` (images referenced in place on A:, per-tile sha256).
- COWC_Points_512 train split; Potsdam, Columbus and other sealed cities were never listed.
- Tiles are 512 px with a 256 px stride (50% overlap). Only the non-overlapping 512 px lattice tiles are allocated, so a vehicle can never appear in two buckets.
- "Est. vehicles" = original COWC dots, which are kept verbatim as `point_source: cowc_dot`.

| Mosaic (role) | Tiles / non-overlap | Dots = est. vehicles (non-overlap) |
|---|---|---|
| Selwyn LEFT 0004 (within-domain eval) | 1032 / 265 | 4110 (1033) |
| Selwyn RIGHT 0001 (feedback) | 87 / 22 | 168 (41) |
| Selwyn RIGHT 0003 (feedback) | 235 / 57 | 450 (119) |
| Toronto 03553 (feedback) | 970 / 252 | 8584 (2193) |
| Toronto 03559 (feedback) | 1133 / 291 | 13980 (3624) |
| Toronto 03747 (within-domain eval) | 1070 / 274 | 14586 (3673) |
| Utah 12TVK220980-CROP (cross-domain eval) | 488 / 133 | 2308 (709) |
| Utah 12TVL120100-CROP (cross-domain eval) | 80 / 18 | 228 (59) |
| Utah 12TVL160640-CROP (cross-domain eval) | 284 / 78 | 11274 (2857) |
| Utah 12TVL160660-CROP (cross-domain eval) | 213 / 60 | 1956 (515) |
| Utah 12TVL180140 (cross-domain eval) | 557 / 134 | 3080 (802) |
| Utah 12TVL200180 (cross-domain eval) | 414 / 115 | 2889 (748) |
| Utah 12TVL220180-CROP (cross-domain eval) | 174 / 46 | 584 (149) |
| Utah 12TVL220360-CROP (cross-domain eval) | 584 / 145 | 2122 (535) |
| Utah 12TVL240120 (cross-domain eval) | 2393 / 614 | 51505 (13188) |
| **Selwyn_LINZ total (3 mosaics)** | 1354 / 344 | 4728 (1193) |
| **Toronto_ISPRS total (3 mosaics)** | 3173 / 817 | 37150 (9490) |
| **Utah_AGRC total (9 mosaics)** | 5187 / 1343 | 75946 (19562) |

**Label Refiner baseline = VS variant.** It is byte-identical to the labels the detectors were trained on.
- Dots are Hungarian-matched to VS OBB centres with a 22.5 px gate.
- Dots LR dropped become 32 px placeholders (`lr_dropped_placeholder`) and are candidates for missing-vehicle review.
- LR boxes with no dot are tagged `lr_obb_center` and are hidden in blinded mode.
- Dot vs VS centre offset on 2,778 matched allocated vehicles: median 3.96 px (0.59 m), p75 8.2 px, p90 14.5 px (2.18 m).

## 2. Single-campaign allocation (~200 tiles, seed 20261217, density-stratified, no tile reuse)
| Bucket (mode) | Tiles / est. vehicles | Est. h |
|---|---|---|
| pilot_usability (pilot) | 8 / 160 | 0.42 |
| cowc_feedback_pool (dev_feedback) | 95 / 961 | 2.93 |
| cowc_reference_utah (blinded_reference) | 54 / 1356 | 4.97 |
| cowc_reference_within_domain (blinded_reference) | 20 / 362 | 1.37 |
| iaa_repeat (blinded_reference (second pass, pass_id=iaa_repeat)) | 12 / 217 | 0.82 |
| eagle_human_verification (eagle_verification) | 5 / 77 | 0.21 |
| eagle_blinded_agreement (blinded_reference) | 6 / 58 | 0.24 |
| **Total** | 200 / 3191 | 10.96 |

- **Feedback pool:** Toronto 03553 and 03559, Selwyn RIGHT_0001 and RIGHT_0003. RIGHT_0001 has only 20 eligible tiles, so the pool is 95 tiles, not 100.
- **Within-domain evaluation mosaics:** Toronto 03747 and Selwyn LEFT_0004 (`cowc_eval_within_domain`). Blinded reference only; never feedback, policy or detector training.
- **Utah:** all 9 mosaics × 6 tiles (`cowc_eval_cross_domain`). This is the primary blinded reference and never trains.
- **Pilot:** 8 tiles from the 4 dev mosaics only, logged as `pilot_excluded`, excluded from every analysis and policy update.
- **EAGLE:** verification uses 5 authorized tiles and is a check only, not a relabel. Blinded agreement uses 6 different authorized tiles.
- **IAA:** 12 reference tiles repeated ≥7 days later in a separate pass. Pass 1 is never replaced.
- Every annotation is collected once into a hash-chained, replayable JSONL log. Hours are planning estimates (12 s per vehicle blinded, 8 s feedback, 30 s per tile) and the pilot recalibrates them.

## 3. EAGLE weak-supervision benchmark E0–E5 (design only; needs approvals)
- **E0** original expert OBBs (reference, not assumed to be an upper bound).
- **E1** unchanged LR output from points.
- **E2** best fixed/static repair.
- **E3** RECLAIM v3_init (no feedback).
- **E4** RECLAIM with partial binary feedback (SIMULATED).
- **E5** RECLAIM with full-vector feedback (SIMULATED).

**Controls:**
- Identical image identities and tiles, class mapping and object set (matched by point id).
- Identical detector, hyper-parameters, pretrained weights, seeds {0,1,2}, optimisation budget, augmentation and input resolution.
- Identical held-out expert images, with zero image / flight-day / campaign / geo-group overlap.
- Metrics: exact-polygon IoU vs E0, plus rotated AP50 and AP50:95.
- Report the gap (E0−E1) and the fraction closed, (Ek−E1)/(E0−E1).

**Point-perturbation sensitivity:**
- Radial Gaussian offsets with median 0 / 0.3 / 0.6 / 1.2 / 2.2 m (EAGLE px at 25 cm: 0 / 1.2 / 2.4 / 4.8 / 8.8), plus one along-axis variant at 0.6 m.
- Justification: the measured COWC dot-vs-LR-centre offsets above (median 0.59 m, p75 1.23 m, p90 2.18 m). EAGLE points are exact centres.
- One empirical level (median |dot − blinded reference centre| on Utah) is defined now and measured later.

## 4. Ablations (matched candidates and human-time budgets)
- (a) no feedback updates (v3_init)
- (b) no full-vector supervision (partial binary only, matched time)
- (c) no candidate diagnostics
- (d) no neural ranking (feature-matched logistic)
- (e) no prioritized query selection (random/alpha instead of tile completion, in the leak-free replay)
- (f) no adaptive repair selection (single best fixed procedure)

Compute is fixed at 12 procedures + 1 SAM decode per candidate.
**Downstream:** detectors trained on (i) original LR labels, (ii) RECLAIM-recovered labels, (iii) recovered labels plus previously rejected imagery. Sealed sets are used only at the final, single, pre-registered evaluation, and only once detector training is authorized.

## 5. Feedback efficiency
- Budgets: 0 / 25 / 50 / 100 / 200 / all complete corrections.
- **Real COWC:** logged order plus 5 tile permutations. A budget the campaign doesn't reach is reported as NOT REACHED and never extrapolated.
- **Simulated EAGLE:** a separate table labelled SIMULATED.
- Matched time budgets: 0 / 300 / 600 / 1200 / 2400 / 4800 s / all, with order seeds 0–4.

## 6. Cross-dataset transfer and resolution
- **Transfers:**
  - within-COWC: Toronto+Selwyn feedback → Utah and → held-out mosaics
  - within-EAGLE: authorized → approved held-out geo groups
  - COWC→EAGLE
  - EAGLE→COWC: v3_init on the Utah reference
- Zero source-image / flight-day / campaign / geo-group overlap in every transfer.
- **Physical GSD vs input resolution:**
  - COWC native resolution is 15 cm.
  - Degraded 15/30/60 cm copies are made only where native GSD ≤ target.
  - Input resizing is studied separately, and upsampling is never claimed as higher physical resolution.
- Report the expert-vs-weak gap and the fraction RECLAIM closes.

## 7. Evaluation criteria (frozen decision rules)
- Primary metric: exact-polygon rotated IoU vs the blinded human reference, τ=0.70 (secondary 0.50).
- Complete-image metrics at IoU≥0.5: P / R / F1, missing, duplicates.
- Results stratified by mosaic / city / brightness / density, with source-image cluster bootstrap (2000 resamples).
- **H1** full-feedback NeuralRankerV3 beats the best static/stateless/v3_init on Utah by ≥0.010 mean IoU and ≥0.020 frac≥0.7, with CI lower bound >0.
- **H2** full > partial at the largest common budget.
- **H3** neural > logistic at ≥4 of 6 finite budgets and at "all".
- **H4** corrections > approvals per human hour.
- **H5** H1 holds on ≥6 of 9 Utah mosaics and on the held-out mosaics.
- **H6** complete-image F1 ≥ LR (B0).
- Failed rules are reported as failed, and thresholds are not changed after results.

## 8. Acquisition cost-leakage audit
- **Finding:** v1/v2 selection used only predicted f, p_best and C_h, and oracle costs were charged after selection, so there was no selection leakage.
- **The risk:** safety was by convention only.
  - Oracle fields sat in the same dicts that were passed to scorers.
  - The v2 AUC normaliser used the oracle total budget (evaluation-only).
  - The v1 budget could overshoot by one query.
- **v3 fix:** `acquisition_v3` enforces PUBLIC_FIELDS and reveal-after-selection (CostLeakError) and reports overshoot. Tile completion is the operational default, and the other strategies are kept for comparison.

## 9. Request for additional EAGLE images — needs Bridgit's explicit approval
Source: the manifest rows of `/workspace/eagle-audit/manifests/optional_dev_calibration.csv` and `optional_dev_validation.csv`. No image was opened, and `optional_final_test.csv` stays 100% sealed.
**Proposal:** dev_calibration = EAGLE training / policy-development pool; dev_validation = held-out expert evaluation.

| Partition · geo group | Images / small vehicles | GSD cm (median) |
|---|---|---|
| dev_calibration · Augsburg | 3 / 5666 | 23.3 |
| dev_calibration · Bonn | 1 / 749 | 20 |
| dev_calibration · Hungary | 2 / 688 | 25.7 |
| dev_calibration · Kaufbeuren | 2 / 1442 | 13.4 |
| dev_calibration · Kitzingen | 1 / 818 | 14.8 |
| dev_calibration · Magdeburg | 10 / 4266 | 15.5 |
| dev_calibration · Stuttgart | 7 / 10935 | 22.4 |
| dev_calibration · Wacken | 9 / 11907 | 9.6 |
| dev_calibration · Wolfsburg | 22 / 16913 | 4.5 |
| dev_validation · Camargue_FR | 4 / 1512 | 30.8 |
| dev_validation · Chicago | 9 / 1136 | 8.8 |
| dev_validation · Elmau | 7 / 1487 | 13.3 |
| dev_validation · Solsona_ES | 4 / 12 | 7.8 |
| **Total** | 81 / 57531 | — |

**Approve?** ☐ dev_calibration (57 images) ☐ dev_validation (24 images) ☐ neither (E0–E5 and the EAGLE transfers stay design-only)

**Decision needed (MUC_region):** the 3 already-authorized EAGLE dev images belong to geo group MUC_region, which eagle-audit's optional partition assigns to final_test: MUC_region can no longer serve as an untouched final test and must be excluded from any EAGLE final-test claim (decision needed).

## 10. Limitations
- **v3_init is a cold-start prior trained only on simulated EAGLE data.**
  - Centre features (center_to_point, center_to_mask, cand_center_off) and zero-variance descriptors (is_grayscale, clip_lo_frac, high_key, footprint_px) are excluded. They have ~zero variance in EAGLE because EAGLE points are exact centres and box size is fixed, and they made scores degenerate on COWC.
  - This is a pre-result deviation from the v2 feature set. It is justified by the v2 exploratory no-centre result of 0.8000.
- **One annotator:** IAA is intra-annotator unless a second annotator is added.
- **Planning hours are estimates.**
- **No acceptance bar beyond H1–H6 was agreed.**


---

## v3.3 Readiness Audit Amendment (`reclaim-v3.3-audit-amendment`)

Without modifying any frozen hypotheses (H1–H6), thresholds, experimental conditions, stop criteria, or `canonical_partitions.json` (`v3.1-lock-1`, `faa1405a…`), the v3.3 audit (`manifests/reclaim_v3_3_freeze.json`, `reports/RECLAIM_V3_3_READINESS_AUDIT.md`) hardens:
1. **Point-free reference reconstruction & frozen 1-to-1 point association** (`evaluation/reference_v3.py`): deduplicates revised/deleted `add_independent_ref` records, preserves pre/post-overlay phases, and freezes deterministic Hungarian association at `3.375 m` (`22.5 px` COWC 15 cm, `13.5 px` EAGLE 25 cm) or OBB polygon containment (`+2.0 px`).
2. **Full 11-metric timing & workflow telemetry** (`evaluation/timing_v3.py`, `gui/static/v3.js`, `agent/core_v3.py`): resets per-object timers after every save (including `add_independent_ref`), separates human active time from blocking wait, background prefetch, SAM cold-start/warm-cache/uncached compute, system overhead, and 30 s inactivity/inter-session breaks, with version-aware replay for legacy pilot `P0`.
3. **Cumulative multi-round feedback learning**: operational `AgentV3.policy_update()` and offline `eval_human_rounds.load_dev()` share `collect_cumulative_dev_records()`.
4. **Paired source-mosaic cluster bootstrap (2,000 resamples)** for H1–H6, explicit `status: "unreached"` budget markers, fail-closed log integrity (`evaluation/log_integrity.py`), 33-run detector manifest (`export_detector_lists.py`), and resolution-study scaffolding (`resolution_study.py`).
