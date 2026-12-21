"""v2 Step 5: GUI opens a Label Refiner OUTPUT directory directly; full-tile API; read-only; sealed refusal."""
import json, socket, urllib.request, urllib.error
from pathlib import Path
import cv2, numpy as np, pytest
from gui.server import serve
from staging.lr_output import load_lr_output_dir, SealedDataError
from evaluation.metrics import obb_corners

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def call(port, path, token, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"X-Reclaim-Token": token, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        b = r.read()
        return json.loads(b) if r.headers["Content-Type"].startswith("application/json") else b

def make_lr_output(root, names):
    """Synthetic Label Refiner output: images/ + YOLO-OBB labels/ + refinement_report.csv."""
    (root / "images").mkdir(parents=True); (root / "labels").mkdir()
    rows = ["image,box,source,similarity,low_similarity,kept"]
    for n, name in enumerate(names):
        img = np.full((256, 256, 3), 60, np.uint8)
        obbs = [[60 + 40 * k, 100 + 10 * n, 30, 14, 0.2 * k] for k in range(4)]
        lines = []
        for k, o in enumerate(obbs):
            cv2.fillPoly(img, [np.round(obb_corners(o)).astype(np.int32)], (200, 200, 200))
            v = (obb_corners(o) / 256.0).ravel()
            lines.append("0 " + " ".join(f"{x:.6f}" for x in v))
            rows.append(f"{name}.png,{k},{'fallback' if k == 3 else 'sam'},0.5,{1 if k == 2 else 0},1")
        cv2.imwrite(str(root / "images" / f"{name}.png"), img)
        (root / "labels" / f"{name}.txt").write_text("\n".join(lines))
    (root / "refinement_report.csv").write_text("\n".join(rows))
    return root

def test_loader_partitions_and_sealed_refusal(tmp_path):
    d = make_lr_output(tmp_path / "out", ["Toronto_ISPRS_03553_patch_0_512", "Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0001_patch_512_0"])
    tiles, man = load_lr_output_dir(d)
    assert man["tiles"] == 2 and man["objects"] == 8 and man["has_refinement_report"]
    parts = {t["city"]: t["partition"] for t in tiles.values()}
    assert parts == {"toronto": "cowc_dev_feedback", "selwyn": "cowc_dev_feedback"}      # v3.1: per source mosaic, never per city
    from partitions import PartitionError, PartitionViolation
    for held in ("Selwyn_LINZ_Selwyn_BX22_Tile_LEFT_15cm_0004_patch_0_0", "Toronto_ISPRS_03747_patch_0_0", "Utah_AGRC_12TVL240120_patch_512_0"):
        h = make_lr_output(tmp_path / ("held_" + held[:20]), [held])
        with pytest.raises(PartitionViolation):          # annotation-evaluation mosaics are refused by the legacy workbench
            load_lr_output_dir(h)
    u = make_lr_output(tmp_path / "unknown", ["Selwyn_LINZ_patch_0_0"])
    with pytest.raises(PartitionError):                  # city-only name: unknown source mosaic -> fail closed
        load_lr_output_dir(u)
    t = next(iter(tiles.values()))
    assert t["report"][3]["source"] == "fallback" and len(t["baseline_obbs"]) == 4
    s = make_lr_output(tmp_path / "sealed", ["Potsdam_ISPRS_patch_0_0"])
    with pytest.raises(SealedDataError):
        load_lr_output_dir(s)
    v = make_lr_output(tmp_path / "val", ["Vaihingen_ISPRS_patch_0_0"])
    with pytest.raises(PermissionError):
        load_lr_output_dir(v)

def test_gui_on_lr_output_dir_full_tile_cycle(tmp_path):
    d = make_lr_output(tmp_path / "lr_out", ["Toronto_ISPRS_03553_patch_0_512", "Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0003_patch_0_0", "Toronto_ISPRS_03559_patch_512_0"])
    port = free_port()
    httpd, agent, tok = serve(port=port, use_sam=False, token="tk", workdir=tmp_path / "wd", block=False, dataset_dir=str(d), gsd_cm=15)
    try:
        assert b"Tile Recovery" in call(port, "/?token=tk", tok)
        assert b"RECLAIM Annotation Workbench" in call(port, "/object?token=tk", tok)
        for order in ("recovery_deficit", "union_bound", "tile_completion", "alpha"):
            r = call(port, f"/api/tiles?order={order}", tok)
            assert len(r["tiles"]) == 3 and r["tiles"][0]["rank"] == 1 and not r["readonly"]
        tid = r["tiles"][0]["tile_id"]
        tv = call(port, f"/api/tile?tile={tid}", tok)
        assert tv["n"] == 4 and tv["verified"] == 0 and len(tv["objects"]) == 4 and tv["recovery_deficit"] > 0
        assert tv["objects"][3]["flagged"] and tv["objects"][2]["flagged"]
        b = call(port, "/api/tile/batch", tok, {"tile": tid, "objs": [0, 1], "decision": "keep_original"})
        assert sorted(b["applied"]) == [0, 1] and b["tile"]["verified"] == 2
        o = tv["objects"][2]["original_obb"]
        f = call(port, "/api/feedback", tok, {"tile": tid, "obj": 2, "decision": "manual_correction", "corrected_obb": [o[0] + 1, o[1], o[2], o[3], o[4]]})
        assert f["status"] == "verified_corrected" and f["outcome_vector"]
        q = call(port, "/api/feedback", tok, {"tile": tid, "obj": 3, "decision": "quarantine"})
        assert q["status"] == "quarantined"
        tv = call(port, f"/api/tile?tile={tid}", tok)
        assert tv["verified"] == 4 and tv["recovery_deficit"] == 0
        r = call(port, "/api/tiles?order=recovery_deficit", tok)
        assert r["tiles"][-1]["tile_id"] == tid          # completed tiles sink to the end of the queue
        png = call(port, f"/api/image?tile={tid}&view=original", tok)
        assert png[:4] == b"\x89PNG"
    finally:
        httpd.shutdown()

def test_readonly_session_blocks_writes(tmp_path):
    d = make_lr_output(tmp_path / "val_demo", ["Vaihingen_ISPRS_patch_0_0"])
    port = free_port()
    httpd, agent, tok = serve(port=port, use_sam=False, token="tk", workdir=tmp_path / "wd", block=False, dataset_dir=str(d), allow_val=True)
    try:
        r = call(port, "/api/tiles", tok)
        assert r["readonly"]
        tid = r["tiles"][0]["tile_id"]
        with pytest.raises(urllib.error.HTTPError) as e:
            call(port, "/api/tile/batch", tok, {"tile": tid, "objs": [0], "decision": "keep_original"})
        assert e.value.code == 403
    finally:
        httpd.shutdown()

def test_default_pool_tile_queue(tmp_path):
    port = free_port()
    httpd, agent, tok = serve(port=port, use_sam=False, token="tk", workdir=tmp_path, block=False)
    try:
        r = call(port, "/api/tiles?order=recovery_deficit", tok)
        assert len(r["tiles"]) == 25 and sum(t["n"] for t in r["tiles"]) == 403
        with pytest.raises(urllib.error.HTTPError):
            call(port, "/api/tiles?order=bogus", tok)
    finally:
        httpd.shutdown()
