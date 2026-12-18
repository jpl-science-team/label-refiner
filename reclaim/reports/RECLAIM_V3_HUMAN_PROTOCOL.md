# RECLAIM v3.2 — Human Annotation & Verification Protocol

Branch `feat/reclaim` (local only).
Canonical partitions (UNCHANGED): `reclaim/manifests/canonical_partitions.json` (`v3.1-lock-1`, SHA-256 `faa1405aed19314a329bac05fd3b1e614ccb66d2e8fa244a5542937f18097e12`).
Freeze chain: `reclaim_v3_freeze.json` → `reclaim_v3_1_freeze.json` → `reclaim_v3_2_freeze.json`.

## 1. Exact Annotation Campaign Launch Sequence (MosaGaming PowerShell)
Start in `cd A:\ISL-Research\label-refiner-reclaim\reclaim`. Run **one command at a time** and open the printed `http://127.0.0.1:<port>/?token=...` URL. Always check the green canonical partition banner before annotating.

### Step 1 — Authorized Usability Pilot (8 tiles, ~160 vehicles; excluded from formal analysis)
```powershell
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket pilot_usability --round P0 --port 8801
```

### Step 2 — Independent Blinded Reference: Utah Cross-Domain (54 tiles, ~1,356 vehicles)
Opens **point-free** (no COWC dots, no LR boxes, no proposals). Draw independent unanchored boxes first (`R` + drag front→back, `Enter`), then optionally check **"Show original COWC points (completeness audit)"** (logged).
```powershell
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_reference_utah --round R1 --blinded-reference --port 8802
```

### Step 3 — Independent Blinded Reference: Within-Domain Held-Out (20 tiles, ~362 vehicles: Toronto 03747 + Selwyn LEFT 0004)
```powershell
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_reference_within_domain --round R1 --blinded-reference --port 8803
```

### Step 4 — EAGLE Blinded Agreement (6 tiles, ~58 vehicles; authorized MUC_region dev subset)
```powershell
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket eagle_blinded_agreement --round R1 --blinded-reference --port 8804
```

### Step 5 — Randomized Timed Protocol Arms: ABCCBA Counterbalanced 2-Half Schedule (18 tiles total, 3 tiles/session, frozen `v3_init`)
All 6 sessions pin frozen `v3_init` (no intervening policy updates; `POST /api/v3/policy/update` returns `HTTP 403`). Every arm has exact mean serial position `3.5/6` and balanced dense/medium/sparse strata:
```powershell
# [1/6] Half 1 — Binary verification (3 tiles, 65 dots; geometry editor disabled)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H1_1_BINA --protocol-arm binary_verification --arm-half 1 --port 8805

# [2/6] Half 1 — Complete geometric correction (3 tiles, 58 dots)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H1_2_COMP --protocol-arm complete_correction --arm-half 1 --port 8806

# [3/6] Half 1 — Conventional inspection baseline (3 tiles, 57 dots; raw VS boxes only, no RECLAIM ranking)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H1_3_CONV --protocol-arm conventional_inspection --arm-half 1 --port 8807

# [4/6] Half 2 — Conventional inspection baseline (3 tiles, 64 dots)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H2_4_CONV --protocol-arm conventional_inspection --arm-half 2 --port 8807

# [5/6] Half 2 — Complete geometric correction (3 tiles, 64 dots)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H2_5_COMP --protocol-arm complete_correction --arm-half 2 --port 8806

# [6/6] Half 2 — Binary verification (3 tiles, 65 dots)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_H2_6_BINA --protocol-arm binary_verification --arm-half 2 --port 8805
```

### Step 6 — Main COWC Dev Feedback Rounds (77 remaining non-overlapping `cowc_feedback_pool` tiles; the 18 protocol-arm tiles are automatically excluded)
```powershell
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round R1 --port 8808
```
After completing a round, trigger `POST /api/v3/policy/update` (refits `NeuralRankerV3` + `FeatureMatchedLogistic` from scratch on EAGLE `v3_init` + trainable COWC dev records), then launch `--round R2`, etc.

### Step 7 — EAGLE Real-Human Verification (5 tiles, ~77 vehicles; check only, not relabeling)
```powershell
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket eagle_human_verification --round VERIFY0 --port 8809
```

### Step 8 — Intra-Annotator Repeat Pass (12 reference tiles, ≥7 days later; never replaces pass 1)
```powershell
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket iaa_repeat --round IAA1 --blinded-reference --port 8810
```

## 2. Controls & Keyboard Shortcuts
- **Blinded reference (point-free initial view):**
  - `R` or `+`: draw an independent unanchored OBB anywhere on the image (drag front→back; `W/S` length, `Z/X` width, `Q/E` rotate, arrows move, `Shift` fine, `Enter` save, `Esc` cancel). Centers are **never** anchored to COWC dots.
  - **"Show original COWC points (completeness audit)"** checkbox: optional audit overlay after independent boxing; every show/hide toggle is logged with `active_ms` and pre-overlay box count.
  - `D` duplicate dot · `N` not a vehicle · `U` uncertain · **Tile complete ✓** when done.
- **Dev feedback / `complete_correction`:** `A` approve shown candidate · `K` keep original · `M` correct geometry · `D` duplicate · `N` not a vehicle · `Q` quarantine · `+` add missed vehicle · `Tab` next.
- **`binary_verification` arm:** `A` approve shown · `X` reject candidate · `K` keep original · `D/N/Q` flags (geometry editing disabled).
- **`conventional_inspection` arm:** raw VS boxes only (no RECLAIM candidates/ranking); `K` keep original · `M` correct geometry · `D/N/Q` flags · `+` add missed vehicle.

## 3. Timing & Policy-Update Rules
- Every record logs `active_ms` (idle gaps > 30 s excluded), `t_decide_ms`, `t_edit_ms`, `protocol_arm`, `baseline_provenance`, and `canonical_sha256` into an append-only hash-chained JSONL.
- Only `cowc_feedback_pool` `dev_feedback` records (excluding `conventional_inspection`) on `cowc_dev_feedback` source mosaics can update the policy. Blinded reference, held-out, pilot, and sealed data are hard-blocked.


---

## v3.3 Readiness Audit Amendment (`reclaim-v3.3-audit-amendment`)

Without modifying any frozen hypotheses (H1–H6), thresholds, experimental conditions, stop criteria, or `canonical_partitions.json` (`v3.1-lock-1`, `faa1405a…`), the v3.3 audit (`manifests/reclaim_v3_3_freeze.json`, `reports/RECLAIM_V3_3_READINESS_AUDIT.md`) hardens:
1. **Point-free reference reconstruction & frozen 1-to-1 point association** (`evaluation/reference_v3.py`): deduplicates revised/deleted `add_independent_ref` records, preserves pre/post-overlay phases, and freezes deterministic Hungarian association at `3.375 m` (`22.5 px` COWC 15 cm, `13.5 px` EAGLE 25 cm) or OBB polygon containment (`+2.0 px`).
2. **Full 11-metric timing & workflow telemetry** (`evaluation/timing_v3.py`, `gui/static/v3.js`, `agent/core_v3.py`): resets per-object timers after every save (including `add_independent_ref`), separates human active time from blocking wait, background prefetch, SAM cold-start/warm-cache/uncached compute, system overhead, and 30 s inactivity/inter-session breaks, with version-aware replay for legacy pilot `P0`.
3. **Cumulative multi-round feedback learning**: operational `AgentV3.policy_update()` and offline `eval_human_rounds.load_dev()` share `collect_cumulative_dev_records()`.
4. **Paired source-mosaic cluster bootstrap (2,000 resamples)** for H1–H6, explicit `status: "unreached"` budget markers, fail-closed log integrity (`evaluation/log_integrity.py`), 33-run detector manifest (`export_detector_lists.py`), and resolution-study scaffolding (`resolution_study.py`).
