# RECLAIM v3.1 — Partition Integrity Audit and Lock (2026-12-17)

Authorized by Bridgit ([t655u]). Branch `feat/reclaim` (local commits only, nothing pushed, `main` untouched). Sealed data (Potsdam, Columbus, EAGLE `optional_final_test.csv` and sealed images) was not opened.

## Verdict: READY
The data loaded into the running application on MosaGaming matches the frozen partitions in every one of the 7 campaign buckets (live HTTP check below).
- No real human feedback exists anywhere.
- Nothing needs to be repeated.
- Every enforcement path fails closed.

## 1. Root cause
The Selwyn LEFT 0004 tile Bridgit saw came from the assistant's box smoke test, not from the frozen campaign.
- `staging/sample_manifest_v3.py` builds small test manifests, and it assigned buckets by **city** (`{"cowc_feedback_pool": ["Toronto_ISPRS", "Selwyn_LINZ"], …}`).
- Its output, `/workspace/reclaim-v3-work/sample_alloc.json`, therefore put `Selwyn_BX22_Tile_LEFT_15cm_0004_patch_7680_4352` into `cowc_feedback_pool`.
- The GUI verification screenshot was taken from that manifest: `reports/figures/gui_v3_dev.png`, whose log path reads `/workspace/reclaim-v3-work/guiwd/…`. That screenshot was published in the v3 hand-off.

Three code defects made this possible:
- The v3 freeze defined `cowc_dev_feedback` by city (`source_mosaics: null`).
- `core_v3.PARTITION_OF_CITY` stamped every Toronto or Selwyn tile as `cowc_dev_feedback`, so the tile was even logged as `trainable: true`.
- `--staged-manifest` let any manifest be loaded.

Latent paths of the same kind (not exercised; no records):
- The legacy v2 workbench (`--lr-output-dir`) excluded only Utah from policy refits and procedural memory, so held-out Toronto 03747 or Selwyn LEFT 0004 feedback would have trained it.
- `iaa_repeat` tiles from LEFT 0004 were labelled `cowc_dev_feedback`; the bucket itself still blocked training.

The real frozen manifest was always correct. `cowc_v3_staged_manifest.json` (sha256 `3e1f27a1…21d0`) roles and allocation are identical on both machines: LEFT 0004 and 03747 appear only in the within-domain reference bucket and `iaa_repeat`.

## 2. Feedback audit (both machines)
| Location | Files checked | Real human records |
|---|---|---|
| MosaGaming `reclaim/logs` | `interactions.jsonl` (3 `diagnose_pool` events, 12:51–12:52 EST; no decisions); no `logs/v3` | 0 |
| MosaGaming `gui/session/state.json` | 403 EAGLE objects, round 0, `policy_v0`; no decisions | 0 |
| MosaGaming `agent/memory/reclaim_memory.sqlite` | 0 experiences; `policy_v0` only | 0 |
| MosaGaming `agent/policy` | `v3_init` (EAGLE-only, SIMULATED), `policy_v0`; no `v3_r*` | 0 |
| MosaGaming `A:\tmp\reclaim-v3`, `A:\tmp\reclaim-deploy` | bundles, scripts and logs only | 0 |
| MosaGaming running processes | no Python or GUI process was running | — |
| Box `/workspace/reclaim-v3-work/wd` | 3 SYNTHETIC records, LEFT 0004 in `cowc_feedback_pool` | 0 (quarantined) |
| Box `/workspace/reclaim-v3-work/guiwd` | 1 SYNTHETIC Utah reference record | 0 (quarantined) |
| Box `/tmp/reclaim_dp`, `/tmp/reclaim_gui_demo` | 1 `diagnose_pool` event; 0 memory experiences | 0 |
| Box `/tmp/pytest-of-box/*` | unit-test fixtures only | 0 |

## 3. Contamination status: CLEAN (4 synthetic records quarantined)
`quarantine/QUARANTINE_MANIFEST.json` (sha256 `35e3e5ade4ec1157cb1e096df9d8a46f483052fb005d571a940d07e8cc274c23`) holds byte-exact, read-only copies plus record hashes. The originals were left untouched.

- **3 records, box `wd`, LEFT 0004:** partition-contaminated. They were written by the assistant's test harness with the default annotator name "bridgit".
  - Never used in a policy update; no `v3_r*` exists anywhere.
  - Never copied to MosaGaming and never exported.
  - Impact: none.
- **1 record, box `guiwd`, Utah:** synthetic geometry; partition correct. Impact: none.
- **Replay behaviour:** `partitions.py` skips quarantined records in replay, training and evaluation. Any other mismatching record makes the session refuse to start.

## 4. Locked partitions, counts and hashes
See `RECLAIM_V3_METHODOLOGY_FREEZE.md` `0 for the full tables.

| Partition | Source mosaics | Lattice tiles | Vehicles |
|---|---|---|---|
| cowc_dev_feedback | Toronto 03553, 03559; Selwyn RIGHT 0001, 0003 | 622 | 5977 |
| cowc_eval_within_domain | Toronto 03747; Selwyn LEFT 0004 | 539 | 4706 |
| cowc_eval_cross_domain | 9 Utah mosaics | 1343 | 19562 |
| cowc_detector_dev_val | Vaihingen | 333 | 2832 |
| sealed_final_eval | Potsdam, Columbus, EAGLE final test (excl. MUC_region) | sealed | sealed |

**Manifests (identical sha256 on the box and on MosaGaming):**
- Canonical: `reclaim/manifests/canonical_partitions.json` `faa1405aed19314a329bac05fd3b1e614ccb66d2e8fa244a5542937f18097e12` (v3.1-lock-1).
- Freeze amendment: `reclaim_v3_1_freeze.json` `a16be4a76de752a26382ea876662f6b03d30bd068be95221f138bc9697cb1be9`.
- Original v3 freeze: `reclaim_v3_freeze.json` `3ab3439261c18f8297fee802d82367ea58aeed6529fdf009ea7f7e338b606883`.
- Staged manifest: `cowc_v3_staged_manifest.json` `3e1f27a1ba218366957e1b607b45412498c452dafd097aa50666564d36e821d0`.

**Audit results** (`reports/partition_audit_v3_1.json`):
- 0 label-hash mismatches across 9,714 tiles.
- 0 exact or near-duplicate images.
- 0 geographic overlaps (maximum same-city inliers 43, flag threshold 193, positive controls at least 969).
- 0 overlapping allocated crops.
- Object ids are unique.
- 0 Vaihingen/train duplicates.

## 5. Automated tests
- **Results:** box 68 passed; MosaGaming 68 passed.
- **The 7 invariants** (`tests/test_v3_1_partition_lock.py`):
  1. Held-out mosaics cannot enter feedback mode. This includes a root-cause regression on the quarantined smoke manifest, the CLI flag removal and the real 95-tile load.
  2. Reference annotations cannot update the policy, whether by direct fit, forged record, log replay, cached features, procedural memory or a quarantined record.
  3. Sealed and pending imagery cannot be loaded. There is no environment-variable or CLI override, and a tampered manifest fails.
  4. GUI restart preserves partition integrity, and a forged chained record or a foreign manifest hash makes it fail closed.
  5. Every export respects the canonical manifest, including degraded derivatives and pilot exclusion.
  6. Feedback reconstructs from the logs without re-annotation, and quarantine is honoured.
  7. The live GUI runs `NeuralRankerV3` with the frozen artifact sha256, no quality head and auto-accept off; a swapped policy fails closed.
- **Also covered:** canonical manifest completeness and disjointness, and that the v3.1 freeze code hashes match.

## 6. Live verification (real CLI server on MosaGaming, HTTP API)
Source: `reports/live_verification_v3_1.json`.

| Bucket | Tiles loaded = canonical | Loaded sources | Partition |
|---|---|---|---|
| cowc_feedback_pool | 95 = 95 | Toronto 03553/03559, Selwyn RIGHT 0001/0003 | cowc_dev_feedback |
| pilot_usability | 8 = 8 | same 4 dev mosaics | pilot_excluded |
| cowc_reference_within_domain | 20 = 20 | Toronto 03747, Selwyn LEFT 0004 | cowc_eval_within_domain |
| cowc_reference_utah | 54 = 54 | 9 Utah mosaics | cowc_eval_cross_domain |
| iaa_repeat | 12 = 12 | 7 reference mosaics | within + cross |
| eagle_blinded_agreement / eagle_human_verification | 6 / 5 | 3 MUC images | eagle_authorized_dev |

- **Feedback pool:** 0 tiles from LEFT 0004, 03747, Utah, Vaihingen, Potsdam or Columbus.
- **Refused at the CLI:** the old bucket name and `--staged-manifest`.
- **Screenshot:** `reports/figures/gui_v3_dev_locked.png`, from the live MosaGaming server with SAM on.
  - Tile: Selwyn RIGHT 0001.
  - The banner shows the partition, the allowed and loaded mosaics, `v3.1-lock-1` and `faa1405aed19`.
- **Old screenshot:** `gui_v3_dev.png` is kept as evidence of the smoke-test manifest.

## 7. Caveats for Bridgit
- **EAGLE buckets reuse the v3_init images.** The EAGLE human-verification and blinded-agreement tiles come from the same 3 MUC_region images whose expert OBBs pre-trained `v3_init` (simulated). They never train, and they measure timing and human-vs-expert agreement, not ranker accuracy on unseen images.
- **Detector training scope.** When it is authorized, COWC detector training imagery is limited to the 4 dev mosaics (622 lattice tiles / 5,977 vehicles), with Vaihingen as validation. The existing Label Refiner VS detectors were trained on the whole COWC train split, which includes the evaluation mosaics with LR labels. Any downstream comparison therefore has to retrain on the dev-only split.
- **Leftover folders.** Empty `logs/v3/<bucket>` folders and a candidate cache for one vehicle were created on A: by the live check. There are no records in them.
- **Still pending:** the EAGLE `dev_calibration` / `dev_validation` approval (still not loadable) and the MUC_region final-test exclusion (already encoded).
