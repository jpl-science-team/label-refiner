# RECLAIM — Self-Improving Human-in-the-Loop Agentic Label Refinement

Working paper title: *From Rejection to Recovery: Self-Improving Human-in-the-Loop Agentic Annotation for Robust Neural Object Detection* (IJCNN 2027).

Central algorithm: **Recovery-Aware Procedural Learning**
1. **Repair-effectiveness model** `p_theta(x, a) = P(Q(y_a, y*) >= tau | x, a)` over executable repair procedures `a` (Q = exact Shapely polygon rotated IoU, tau = 0.70). Code: `agent/policy/repair_effectiveness.py`.
2. **Full-vector supervision**: every manual correction `y_i*` scores ALL K generated candidates, giving `r_i = [Q(y_i1, y_i*), ..., Q(y_iK, y_i*)]`, and all K signals update `p_theta`. Used in the learning module and in the GUI's manual-correction handler (`agent/core.py: Agent.feedback`).
3. **Complete-image recovery utility + acquisition**: `R_j = 1[all required annotations in image j meet the criterion]`, `U = sum_j w_j R_j`, and queries are chosen by
   `q* = argmax_q E[U_after - U_before] / (C_h(q) + lambda C_c(q))`, combining immediate image recovery with expected transfer gain after the policy update. `P(R_j)` uses the conservative union bound `max(0, 1 - sum_i f_i)`, which holds under any dependence between object errors (no independence assumption). Code: `agent/verification/acquisition.py`.

Location: this folder sits on branch `feat/reclaim` of the `label-refiner` repository (`/workspace/label-refiner`, branched from `main` @ 235e49ac). **No file outside `reclaim/` is changed**; the original Label Refiner (`scripts/refine_labels.py`, git blob f97997b4) is executed as a subprocess or imported read-only (`agent/tools/segmentation.py: import_label_refiner`).

## Environment (Miniforge)
```bash
# one-time (already done on the Grok Bot box: /workspace/miniforge3, env "reclaim")
bash Miniforge3-Linux-x86_64.sh -b -p /workspace/miniforge3
/workspace/miniforge3/bin/mamba env create -f reclaim/environment.yml
# SAM ViT-B checkpoint (same SHA-256 as the lab's models/sam_vit_b.pth):
curl -L -o reclaim/models/sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
sha256sum reclaim/models/sam_vit_b_01ec64.pth   # ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912
```
Box env: Python 3.12, PyTorch CPU build (the box has no GPU), segment-anything 1.0, OpenCV, Shapely >= 2, SciPy, pytest. Seeds: global 20261217; simulation seeds 0, 1, 2; k-means seed 0 (`configs/reclaim_config.json`).

## Layout
```
reclaim/
  configs/reclaim_config.json     paths, checkpoint hash, Label Refiner CLI per dataset, seeds, agent limits
  manifests/pools_v1.json(+sha256) frozen source-image-level pools A/B/C, D = sealed (reference only)
  baseline/run_label_refiner.py   runs the UNCHANGED refine_labels.py; baseline/failure_analysis.py
  datasets/baseline/              immutable Label Refiner outputs (labels + refinement_report.csv, read-only)
  datasets/{verified,repaired,quarantined,candidates}/  human-verification exports (quarantine is never deleted)
  agent/tools/                    preprocessing, segmentation adapters (SAM + Label Refiner functions), geometry, repair library
  agent/diagnosis/                condition + geometry descriptors, suspected failure + explanation
  agent/memory/                   SQLite repair-experience memory
  agent/policy/                   p_theta model + immutable versions (agent/policy/versions/policy_vN.json)
  agent/learning/                 procedural memory, transfer-validation status, k-NN experience retrieval
  agent/verification/             recovery-aware, uncertainty and random query selection
  agent/core.py                   agent used by the GUI
  gui/server.py + gui/static/     RECLAIM Annotation Workbench (localhost + session token)
  evaluation/metrics.py           exact polygon IoU, matching, errors, complete-image recovery
  experiments/                    prereg_reclaim.json (+sha256), build_candidates.py, simulate_feedback.py, results/
  tests/                          pytest suite
  reports/                        RECLAIM_INITIAL_DELIVERABLE.md, failure analysis
```

## Launch the GUI
```bash
cd /workspace/label-refiner/reclaim
/workspace/miniforge3/envs/reclaim/bin/python gui/server.py --port 8765          # add --no-sam for classical tools only
# prints: http://127.0.0.1:8765/?token=<random>   (localhost only; token also in gui/session/token.txt, mode 600)
```
From your own PC, tunnel the port instead of exposing it: `ssh -L 8765:127.0.0.1:8765 <box>` and open the printed URL.

## Tests
`/workspace/miniforge3/envs/reclaim/bin/python -m pytest -q tests`

## Closest prior work to differentiate from (names as given by the project lead; full citations still to be verified before the paper)
Seg-RSI, CorrMem, A²LC, MISeg-Agent, Contextual Active Model Selection, Box-Level Active Detection, P2RBox.

## Governance
No detector training or weight updates; no Vector or flight configuration changes; no A: drive access; sealed COWC test scenes (Potsdam, Columbus) and EAGLE final-test images are never read (`reclaim_io.py` asserts against sealed paths).


## v2 (Dec 17, 2026) — see reports/RECLAIM_V2_EVALUATION.md
- **Open a Label Refiner output directly (primary COWC workflow, no needs_refinement sorting):**
  `/workspace/miniforge3/envs/reclaim/bin/python gui/server.py --lr-output-dir <refine_labels.py out_dir> --gsd-cm 15`
  ("/" = full-tile Recovery view, default order = recovery deficit; "/object" = v1 per-vehicle Workbench). Helper: `staging/stage_cowc.py`.
- SAM now receives RGB (`SamBackend(color="rgb")`); v1 scripts pin `bgr_legacy`. PCA fitters use the pixel-centre convention.
- New: `agent/diagnosis/candidate_diagnostics.py`, `agent/policy/neural_ranker.py`, `agent/verification/acquisition_v2.py`, `manifests/pools_v2.json`, `experiments/v2/`.
