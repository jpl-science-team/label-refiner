# COWC production annotation workspace

Separate operational campaign for generating and human-verifying COWC OBBs with the frozen RECLAIM v3 ranker. This is **not** a new experiment, independent reference annotation session, or detector training pipeline. No changes to the existing `reclaim/` experimental manifests, policy checkpoints, code, logs, references or result folders. No production labels are automatically accepted or returned to training. No GPU jobs are started by preparation.

The workspace is based on `feat/reclaim` at `564d8a16d610984bd73adce3c1d9f819c9596520`. Every addition lives in `cowc_production/`; generated artifacts live in the git-ignored `cowc_production/runs/` directory. Use a separate Git worktree on your PC so the ongoing experiment checkout is not switched or modified.

## 1. Create a separate worktree (PowerShell)

Run these commands from your **existing RECLAIM Git checkout**. They fetch and create a new worktree; they do not switch the current checkout.

```powershell
git fetch origin feat/cowc-production-annotations
git worktree add -b feat/cowc-production-annotations A:\ISL-Research\label-refiner-cowc-production origin/feat/cowc-production-annotations
Set-Location A:\ISL-Research\label-refiner-cowc-production\cowc_production
conda activate reclaim
```

If your local branch already exists, use `git worktree add A:\ISL-Research\label-refiner-cowc-production feat/cowc-production-annotations` instead; do not force-reset an existing worktree. Check `git status` before starting. Use the existing working RECLAIM environment and Git LFS files. Do not copy or commit the running experiment directory.

## 2. Prepare the original test split first

Set these paths to your actual local files. They are **read-only inputs**: the original point dataset, the original VS Label Refiner output, optional manual rejection folder, and existing immutable ranker. Outputs never go back into these paths.

```powershell
$Points = "A:\PATH\TO\COWC_Points_512"
$Baseline = "A:\PATH\TO\datasets_refined\COWC_512_VS"
$Rejected = "A:\PATH\TO\needs_refinement"
$Policy = "A:\ISL-Research\label-refiner-reclaim\reclaim\agent\policy\v3_versions"
$Sam = "A:\PATH\TO\sam_vit_b.pth"

python campaign.py --run test-full --split test --authorize-test-production --points-root "$Points" --baseline-root "$Baseline" --rejected-root "$Rejected" --policy-dir "$Policy" --policy-version v3_r1 --sam-checkpoint "$Sam" --all-tiles
```

Omit `--rejected-root` if no separate rejection directory is available. Explicit rejected membership is then discovered only in the usual `needs_refinement` locations beneath the chosen baseline root. You can pass multiple `--rejected-root` options, including directories containing the original rejected image and/or OBB file identities. Missing B0 labels are kept as a separate queue rather than claimed as manual rejections.

- `test` permits only the original COWC Potsdam and Columbus cities, with an explicit production authorization flag. This does not modify or unlock any research partition.
- The same command with `--run train-full --split train` and `--run val-full --split val` (no authorization flag needed) sets up the other splits separately.
- `--all-tiles` includes every prepared original 512px patch, even those overlapping at 256px stride; use for exhaustive image review. **Do not count overlapping appearances as unique vehicles.** Omit it for the non-overlapping 512-px lattice (skipped overlapping names are recorded; this does not guarantee full mosaic edge coverage).
- Repeat `--mosaic NAME` to stage one or more exact mosaics as a smaller campaign. Campaigns must not overlap if counts will be combined.
- Production manifests hash every selected original image and point/baseline label. Missing point files and ambiguous conflicting original/rejected baseline labels fail, rather than silently treating them as empty or choosing the better result. Empty point files are valid.
- Ranker weights and metadata are copied into the run and hash-checked. SAM is checked against the evaluated ViT-B hash. There is no automatic fall back to another policy.
- Review priority: explicitly rejected, missing baseline, incomplete baseline, then all others. Original COWC dots are preserved, unmatched points receive the evaluated placeholder, and unmatched LR boxes remain reviewable for possible duplicates or extraneous vehicles.

The manifest is immutable once prepared. Keep each run's source trees unchanged while reviewing. Use a new run name if inputs or policy change.

## 3. Review in the existing RECLAIM v3 UI

```powershell
python review.py serve --run test-full --port 8811 --device cpu
```

Open the localhost URL printed by the server. CPU is the default so you can work while GPU experiments run (candidate generation may be slower than GPU inference). Once the experimental GPU queue is finished, `--device cuda` explicitly uses your GPU. The two devices use separate production cache directories. There is no background prefetch of every image. No automatic training or policy updates are allowed.

Existing workflow: A approves the selected proposal, K retains an actual original OBB, M edits geometry, D marks duplicate, N marks not-vehicle, Q quarantines, + adds a missing vehicle. Complete each reviewed tile only after inspecting the whole image. Quarantines must be resolved before completing a tile; failed candidate boxes and keep-original placeholders cannot be approved as repaired labels. Revision of a completed tile reopens it until explicitly completed again. Decisions are hash-chained, so restarting the same run resumes without losing prior review. Keep a single server per run; Ctrl+C stops it. Verify a server really stopped before removing a stale `review.lock`.

## 4. Export and measure production progress

After stopping the reviewer:

```powershell
python review.py export --run test-full --partial
# After ALL tiles are complete:
python review.py export --run test-full
```

Each export is a new timestamped snapshot under the run. Only fully completed tiles are exported, never unreviewed baseline labels; a full export refuses if any tile remains incomplete. Outputs:
- `reviewed_annotations.json`: original point identity when available, source mosaic, patch, original split/research partition, final reviewed OBB, decision, log sequence, policy and manifest hashes, rejected/missing/incomplete/available cohort counts, final proposal acceptance outcomes and accumulated interaction timings.
- `labels/`: single-class YOLO OBB normalized corners. Out-of-bounds corners are preserved and flagged in the JSON, not independently clamped or silently changed. Do not feed these straight into a detector without a separately audited boundary/loader policy.
- The original image files are referenced, not duplicated. The raw JSONL contains every change including revisions.

The produced OBBs are human-reviewed proposals, **not** independently drawn reference OBBs. A separate masked quality audit is required to estimate their geometric accuracy. A production completion/approval rate is not measured IoU or independent object-detection recall. Full image review is required to catch missing objects without dots.

## Research isolation

The original train/val/test grouping is kept in each record alongside a distinct `cowc_production_only` partition and `production_only` data source. The original sealed test provenance remains in the research-partition field. Feedback records are non-trainable; the server refuses any policy update. No experimental stage or frozen hash changes. Do not import these logs, exports or any newly trained weights into current paper experiments. No publication or dataset redistribution is performed by this workspace.

## Checks

Run `python -m unittest discover -s . -p "test_*.py"` from this directory. Run a small mosaic campaign on your local machine before the full split, especially if your raw datasets have nonstandard file layouts. The code reuses the existing v3 GUI and candidate implementation rather than recreating them.
