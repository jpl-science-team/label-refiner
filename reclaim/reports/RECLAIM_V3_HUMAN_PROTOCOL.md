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

### Step 5 — Randomized Timed Protocol Arms on Disjoint `cowc_feedback_pool` Triplets (18 tiles total, 6 per arm)
Run the three disjoint matched-triplet arms in separate sessions to measure pure human-effort timing without confounding:
```powershell
# Arm A: Conventional inspection baseline (raw VS boxes only, no RECLAIM candidates/ranking; 6 tiles, 121 dots)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_CONV --protocol-arm conventional_inspection --port 8805

# Arm B: Binary verification only (geometry editor disabled; 6 tiles, 130 dots)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_BIN --protocol-arm binary_verification --port 8806

# Arm C: Complete geometric correction (full RECLAIM OBB editing; 6 tiles, 122 dots)
A:\miniforge3\envs\reclaim\python.exe gui\server.py --bucket cowc_feedback_pool --round ARM_CORR --protocol-arm complete_correction --port 8807
```

### Step 6 — Main COWC Dev Feedback Rounds (95-tile `cowc_feedback_pool` on Toronto 03553/03559 + Selwyn RIGHT 0001/0003)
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
