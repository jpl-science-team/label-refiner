# RECLAIM v3 — Methodology Freeze (pre-annotation)

Frozen on 2026-12-17, before any real human annotation. The machine-readable freeze is `reclaim/manifests/reclaim_v3_freeze.json` (sha256 in `reclaim_v3_freeze.sha256`). It records code hashes, so any later change to v3 code shows up as a mismatch.
v1/v2 results, scripts, manifests, caches and negative findings are preserved unchanged; a unit test checks `git diff` on them.
Scope limits: no new simulated EAGLE experiments, no detector training, and no sealed images opened.

## 1. COWC inventory (authorized training cities only)
Source: `manifests/cowc_v3_staged_manifest.json` (images referenced in place on A:, per-tile sha256).
- COWC_Points_512 train split; Potsdam, Columbus and other sealed cities were never listed.
- Tiles are 512 px with a 256 px stride (50% overlap). Only the non-overlapping 512 px lattice tiles are allocated, so a vehicle can never appear in two buckets.
- "Est. vehicles" = original COWC dots, which are kept verbatim as `point_source: cowc_dot`.

| Mosaic (role) | Tiles / non-overlap | Dots = est. vehicles (non-overlap) |
|---|---|---|
| Selwyn LEFT 0004 (held-out ref) | 1032 / 265 | 4110 (1033) |
| Selwyn RIGHT 0001 (feedback) | 87 / 22 | 168 (41) |
| Selwyn RIGHT 0003 (feedback) | 235 / 57 | 450 (119) |
| Toronto 03553 (feedback) | 970 / 252 | 8584 (2193) |
| Toronto 03559 (feedback) | 1133 / 291 | 13980 (3624) |
| Toronto 03747 (held-out ref) | 1070 / 274 | 14586 (3673) |
| Utah 12TVK220980-CROP (Utah ref) | 488 / 133 | 2308 (709) |
| Utah 12TVL120100-CROP (Utah ref) | 80 / 18 | 228 (59) |
| Utah 12TVL160640-CROP (Utah ref) | 284 / 78 | 11274 (2857) |
| Utah 12TVL160660-CROP (Utah ref) | 213 / 60 | 1956 (515) |
| Utah 12TVL180140 (Utah ref) | 557 / 134 | 3080 (802) |
| Utah 12TVL200180 (Utah ref) | 414 / 115 | 2889 (748) |
| Utah 12TVL220180-CROP (Utah ref) | 174 / 46 | 584 (149) |
| Utah 12TVL220360-CROP (Utah ref) | 584 / 145 | 2122 (535) |
| Utah 12TVL240120 (Utah ref) | 2393 / 614 | 51505 (13188) |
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
| cowc_reference_heldout_dev_mosaics (blinded_reference) | 20 / 362 | 1.37 |
| iaa_repeat (blinded_reference (second pass, pass_id=iaa_repeat)) | 12 / 217 | 0.82 |
| eagle_human_verification (eagle_verification) | 5 / 77 | 0.21 |
| eagle_blinded_agreement (blinded_reference) | 6 / 58 | 0.24 |
| **Total** | 200 / 3191 | 10.96 |

- **Feedback pool:** Toronto 03553 and 03559, Selwyn RIGHT_0001 and RIGHT_0003. RIGHT_0001 has only 20 eligible tiles, so the pool is 95 tiles, not 100.
- **Held-out dev mosaics:** Toronto 03747 and Selwyn LEFT_0004. These are blinded reference only.
- **Utah:** all 9 mosaics × 6 tiles. This is the primary blinded reference and never trains.
- **Pilot:** 8 tiles, excluded from every analysis.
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
