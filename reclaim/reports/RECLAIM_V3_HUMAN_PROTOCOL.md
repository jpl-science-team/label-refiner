# RECLAIM v3 — Human Feedback Protocol

Branch `feat/reclaim` (local only). Freeze: `reclaim/manifests/reclaim_v3_freeze.json` (sha256 in `reclaim_v3_freeze.sha256`) plus the v3.1 partition-lock amendment `reclaim/manifests/reclaim_v3_1_freeze.json`.
Partitions: `reclaim/manifests/canonical_partitions.json` v3.1-lock-1, sha256 `faa1405aed19314a329bac05fd3b1e614ccb66d2e8fa244a5542937f18097e12` (one manifest for every session; no override flags).
Methodology: `reclaim/reports/RECLAIM_V3_METHODOLOGY_FREEZE.md`. Everything below is fixed before the first annotation.

## 1. One campaign, collected once
Every annotation goes into one append-only, hash-chained JSONL log: `reclaim/logs/v3/<bucket>/<round>__<pass>.jsonl`.
The log is fsynced after each record and checked on load; tampering fails verification. Corrections supersede earlier records and never overwrite them.
Every evaluation and ablation replays these logs, so no tile is annotated twice except in the planned IAA repeat.

| Order | Bucket (mode) | Tiles / est. vehicles | Est. h |
|---|---|---|---|
| 1 | pilot_usability (pilot, excluded) | 8 / 160 | 0.42 |
| 2 | cowc_reference_utah (blinded; all 9 Utah mosaics) | 54 / 1356 | 4.97 |
| 3 | cowc_reference_within_domain (blinded; Toronto 03747 + Selwyn LEFT 0004) | 20 / 362 | 1.37 |
| 4 | eagle_blinded_agreement (blinded) | 6 / 58 | 0.24 |
| 5 | cowc_feedback_pool (dev_feedback; Toronto 03553/03559 + Selwyn RIGHT 0001/0003) | 95 / 961 | 2.93 |
| 6 | eagle_human_verification | 5 / 77 | 0.21 |
| 7 | iaa_repeat (blinded, pass iaa_repeat, ≥7 days later) | 12 / 217 | 0.82 |

The blinded references come first, before you have seen any agent proposals on COWC imagery. The hour figures are planning estimates (12 s per vehicle blinded, 8 s per vehicle feedback, 30 s per tile), not measurements; the pilot calibrates them.

## 2. Launch (PowerShell on MosaGaming)
All sessions run from the A: checkout with the Miniforge env. Open the URL (with token) that the server prints in a browser.

**Before annotating, check the green banner under the header:** it must show the expected canonical partition, the allowed and loaded source mosaics, manifest `v3.1-lock-1` and sha256 `faa1405aed19`. The console prints the same line at startup. If the manifest, a referenced manifest, a log record or a tile fails the partition check, the server refuses to start; report that error instead of working around it.

```powershell
cd A:\ISL-Research\label-refiner-reclaim\reclaim
# 1  pilot (usability/timing only; excluded from all analysis)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket pilot_usability --round P0 --port 8801
# 2  blinded Utah reference (agent proposals hidden; never trains)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_reference_utah --round R1 --blinded-reference --port 8802
# 3  blinded within-domain evaluation mosaics (Toronto 03747 + Selwyn LEFT 0004)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_reference_within_domain --round R1 --blinded-reference --port 8803
# 4  blinded EAGLE agreement tiles
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket eagle_blinded_agreement --round R1 --blinded-reference --port 8804
# 5  Toronto/Selwyn dev feedback rounds (R1, then R2, ... after each policy update)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round R1 --port 8805
# 6  EAGLE human verification
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket eagle_human_verification --round R1 --port 8806
# 7  IAA repeat (>= 7 days after pass 1)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket iaa_repeat --round R1 --pass-id iaa_repeat --blinded-reference --port 8807
```
If you stop a session, relaunch it with the same `--bucket/--round`: the log replays and you continue where you left off. Replay re-checks every record against the canonical partitions and fails closed on any mismatch. The GUI queue defaults to tile completion.

## 3. What you do
**Blinded reference:** you see only the raw tile and the independent points (yellow COWC dots). No LR boxes, candidates, rankings, f or policy are shown, and the server returns 403 for candidates.
- Select a dot, press **R**, drag along the car (front→back), adjust, then **Enter**.
- **D** duplicate dot · **N** not a vehicle · **U** uncertain · **+** add a missing vehicle (draw it).
- **Tile complete ✓** once every vehicle on the tile is boxed.

**Dev feedback:** candidates are ranked by NeuralRankerV3. The logistic p is shown for reference only, and nothing is ever auto-accepted.
- **A** approve the shown candidate (click a row to show an alternative) · **K** keep the original.
- **M** correct the geometry completely (draw it) · **D** duplicate · **N** not a vehicle · **Q** quarantine.
- **+** add a missing vehicle · **Tab** next vehicle · **Tile complete ✓**.

**Box editing:** W/S length · Z/X width · Q/E rotate · arrows move · Enter save · Esc cancel.

**Timing logged per decision:**
- active_ms: idle gaps over 30 s are excluded.
- t_decide_ms: from selecting the vehicle to the decision or edit start.
- t_edit_ms: geometry editing time.
- Each record also logs the full 12-candidate list with diagnostics, neural/logistic/stateless scores and the policy version.

## 4. Policy updates
Only `cowc_feedback_pool` dev_feedback records whose source mosaic is in `cowc_dev_feedback` can update the policy. Every other bucket or mosaic is hard-blocked (PolicyLeakError / PartitionViolation / BlindedViolation, unit-tested), and that includes replay, cached features and procedural memory.
- After a feedback round: `POST /api/v3/policy/update` (the GUI button) refits NeuralRankerV3 and the feature-matched logistic from scratch.
- The refit uses the EAGLE init set plus all trainable COWC records, with the same hyper-parameters and seed 0. It writes `agent/policy/v3_versions/v3_rN` and `ACTIVE.json`.
- Then launch the next round (`--round R2`). The evaluation harness retrains every condition from the logs itself, so these operational updates don't bias it.

## 5. Analysis (after the campaign)
```powershell
cd A:\ISL-Research\label-refiner-reclaim\reclaim
A:\miniforge3\envs\reclaim\python.exe experiments\v3\eval_human_rounds.py --build-eval-candidates --bucket cowc_reference_utah
A:\miniforge3\envs\reclaim\python.exe experiments\v3\eval_human_rounds.py --out experiments\results_v3\human_rounds.json
```
The harness reports:
- Full vs partial supervision at matched human time, with the feature-matched logistic always included.
- Corrections vs approvals per second.
- Feedback efficiency at 0/25/50/100/200/all complete corrections.
- Ablations a–f, results stratified by mosaic / city / imaging condition, and complete-image P/R/F1 with missing and duplicate counts.
- Source-image cluster bootstrap CIs.

Decision rules H1–H6 are frozen in the manifest. A failed rule is reported as failed.
