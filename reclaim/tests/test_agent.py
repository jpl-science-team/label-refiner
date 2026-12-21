import json, subprocess
from pathlib import Path
import numpy as np, pytest
from agent.diagnosis.descriptors import image_condition, diagnose, descriptor_vector, FEATURE_NAMES
from agent.memory.store import Memory
from agent.policy.repair_effectiveness import RepairEffectivenessModel, next_version
from agent.learning.procedures import procedure_table, can_auto_accept
from agent.verification.acquisition import rhat, recovery_aware_scores, uncertainty_scores, select

ROOT = Path(__file__).resolve().parents[1]

def test_grayscale_vs_clipping_are_distinct():
    rng = np.random.default_rng(0)
    g = rng.integers(60, 180, (64, 64)).astype(np.uint8)
    gray = np.dstack([g, g, g])                           # grayscale, not clipped
    clipped = gray.copy(); clipped[:32] = 255             # grayscale AND clipped
    color = np.dstack([g, (g * 0.5).astype(np.uint8), 255 - g])  # colour, not clipped
    a, b, c = (image_condition(x, (32, 32), 18) for x in (gray, clipped, color))
    assert a["is_grayscale"] == 1 and a["clip_hi_frac"] < 0.01
    assert b["is_grayscale"] == 1 and b["clip_hi_frac"] > 0.2
    assert c["is_grayscale"] == 0

def test_diagnose_flags_leakage():
    img = np.full((64, 64, 3), 120, np.uint8)
    d = diagnose(img, (32, 32), [32, 32, 40, 14, 0], 0.25, 18)
    assert d["suspected_failure"] in ("Segmentation leakage", "Shadow inclusion")
    assert descriptor_vector(d["descriptors"]).shape == (len(FEATURE_NAMES),)

def test_memory_persists(tmp_path):
    m = Memory(tmp_path / "m.sqlite")
    m.add(session="s", feedback_kind="human", tile_id="t", source_image="img1", obj_idx=0, outcome_vector={"a": 0.8}, decision="manual_correction")
    m2 = Memory(tmp_path / "m.sqlite")
    rows = m2.all()
    assert len(rows) == 1 and rows[0]["outcome_vector"] == {"a": 0.8}

def test_full_vector_update_changes_ranking_and_versions(tmp_path):
    acts = ["keep_original", "fix_shadow", "fix_contrast"]
    m = RepairEffectivenessModel(acts, 2, tau=0.7)
    xs, xc = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    p0 = m.predict_all(xs)
    assert abs(p0["fix_shadow"] - p0["fix_contrast"]) < 1e-9
    m.save(tmp_path)
    for _ in range(6):   # each manual correction scores ALL candidates -> K signals
        m.add_full_vector(xs, {"keep_original": 0.4, "fix_shadow": 0.85, "fix_contrast": 0.5})
        m.add_full_vector(xc, {"keep_original": 0.4, "fix_shadow": 0.5, "fix_contrast": 0.9})
    assert m.n_examples() == 36
    m.fit(); m.version = next_version(m.version); m.save(tmp_path)
    assert m.ranking(xs)[0][0] == "fix_shadow" and m.ranking(xc)[0][0] == "fix_contrast"   # condition-dependent
    with pytest.raises(FileExistsError):
        m.save(tmp_path)                                    # versions are immutable
    rb = RepairEffectivenessModel.load(tmp_path / "policy_v0.json")   # rollback
    assert abs(rb.predict(xs, "fix_shadow") - 0.5) < 1e-9

def test_partial_update_only_touches_shown_action():
    m = RepairEffectivenessModel(["a", "b"], 1)
    for _ in range(5):
        m.add_partial([1.0], "a", True)
    m.fit()
    assert m.predict([1.0], "a") > 0.6 and abs(m.predict([1.0], "b") - 0.5) < 1e-9

def test_procedure_transfer_status():
    ex = []
    for img in ("I1", "I2"):
        for _ in range(2):
            ex.append({"source_image": img, "human_failure_category": "Shadow inclusion", "outcome_vector": {"fix": 0.9, "keep": 0.3}})
    t = procedure_table(ex)
    assert t["Shadow inclusion | fix"]["status"] == "transfer_validated"
    assert t["Shadow inclusion | keep"]["status"] == "uncertain"
    one = procedure_table([e for e in ex if e["source_image"] == "I1"] + [{"source_image": "I1", "human_failure_category": "Shadow inclusion", "outcome_vector": {"fix": 0.9}}])
    assert one["Shadow inclusion | fix"]["status"] == "repeated_condition"      # not transferable yet
    assert can_auto_accept(t, "Shadow inclusion", "fix", 0.9, 0.85) and not can_auto_accept(one, "Shadow inclusion", "fix", 0.9, 0.85)

def test_union_bound_and_recovery_aware_selection():
    assert rhat([0.1, 0.2]) == pytest.approx(0.7) and rhat([0.6, 0.6]) == 0.0
    objs = [  # tile T1 nearly recovered (one doubtful object), tile T2 hopeless (many doubtful objects)
        {"id": "T1#0", "image": "T1", "w_image": 3, "f": 0.6, "p_best": 0.4, "cluster": 0, "verified": False, "compute_cost": 5},
        {"id": "T1#1", "image": "T1", "w_image": 3, "f": 0.02, "p_best": 0.98, "cluster": 1, "verified": False, "compute_cost": 5},
        {"id": "T1#2", "image": "T1", "w_image": 3, "f": 0.02, "p_best": 0.98, "cluster": 1, "verified": False, "compute_cost": 5}] + [
        {"id": f"T2#{k}", "image": "T2", "w_image": 4, "f": 0.6, "p_best": 0.4, "cluster": 2, "verified": False, "compute_cost": 5} for k in range(4)]
    ra = recovery_aware_scores(objs)
    un = uncertainty_scores(objs)
    assert select(ra, 1) == ["T1#0"]                         # completes an image
    assert un["T1#0"] == pytest.approx(un["T2#0"])           # uncertainty cannot tell them apart

def test_label_refiner_main_files_untouched():
    repo = ROOT.parent
    blob = subprocess.run(["git", "hash-object", str(repo / "scripts/refine_labels.py")], capture_output=True, text=True).stdout.strip()
    assert blob == json.loads((ROOT / "configs/reclaim_config.json").read_text())["label_refiner"]["git_blob"]
    diff = subprocess.run(["git", "-C", str(repo), "diff", "--name-only", "main", "--", ".", ":(exclude)reclaim"], capture_output=True, text=True).stdout.strip()
    assert diff == ""
