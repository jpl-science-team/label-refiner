#!/usr/bin/env python3
"""Write the ONE canonical, immutable RECLAIM partition manifest (manifests/canonical_partitions.json + .sha256).

Authorized by Bridgit ([t655u], 2026-12-17). Inputs are only already-frozen, hash-verified artifacts:
  manifests/cowc_v3_staged_manifest.json   real on-disk COWC training inventory + frozen single-campaign allocation
  manifests/reclaim_v3_freeze.json         EAGLE campaign tiles + EAGLE dev metadata awaiting approval (manifest rows only)
  reports/partition_audit_v3_1.json        MosaGaming re-audit (inventory, duplicates, geographic overlap, Vaihingen counts)
Refuses to overwrite an existing canonical manifest: a change needs a NEW manifest version authorized by Bridgit.
"""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

DEV = ["Toronto_ISPRS_03553", "Toronto_ISPRS_03559", "Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0001", "Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0003"]
WITHIN = ["Toronto_ISPRS_03747", "Selwyn_LINZ_Selwyn_BX22_Tile_LEFT_15cm_0004"]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    out = ROOT / "manifests/canonical_partitions.json"
    if out.exists():
        raise SystemExit("canonical_partitions.json exists and is immutable; write a new version instead")
    S = json.loads((ROOT / "manifests/cowc_v3_staged_manifest.json").read_text())
    F = json.loads((ROOT / "manifests/reclaim_v3_freeze.json").read_text())
    A = json.loads((ROOT / "reports/partition_audit_v3_1.json").read_text())
    inv = S["inventory_by_mosaic"]
    utah = sorted(m for m in inv if inv[m]["city"] == "Utah_AGRC")
    assert len(utah) == 9 and sorted(DEV + WITHIN + utah) == sorted(inv), "every authorized training mosaic must be assigned exactly once"
    assert A["inventory_by_mosaic_on_disk"] == {m: {k: inv[m][k] for k in ("tiles", "lattice_tiles", "dots", "lattice_dots")} for m in inv}
    vai = A["vaihingen"]["inventory_by_mosaic"]
    req = F["eagle_authorization_request"]
    by_role = {"dev_calibration": sorted(i["image"] for i in req["images"] if i["partition"] == "dev_calibration"),
               "dev_validation": sorted(i["image"] for i in req["images"] if i["partition"] == "dev_validation")}
    veh_role = {r: sum(i["n_small"] for i in req["images"] if i["partition"] == r) for r in by_role}
    geo_role = {r: sorted({i["geo_group"] for i in req["images"] if i["partition"] == r}) for r in by_role}
    eagle_dev = F["dataset_partitions"]["eagle_authorized_dev"]["source_images"]

    def cnt(ms, src=inv):
        return {"source_mosaics": len(ms), "tiles_all_256px_stride": sum(src[m]["tiles"] for m in ms),
                "tiles_512px_lattice_non_overlapping": sum(src[m]["lattice_tiles"] for m in ms),
                "vehicles_cowc_dots_on_lattice_tiles": sum(src[m]["lattice_dots"] for m in ms),
                "cowc_dots_all_tiles_overlap_double_counted": sum(src[m]["dots"] for m in ms),
                "by_mosaic": {m: {"tiles": src[m]["tiles"], "lattice_tiles": src[m]["lattice_tiles"], "vehicles_lattice": src[m]["lattice_dots"]} for m in ms}}
    flags = dict(feedback_mode=False, policy_training=False, detector_training=False, detector_validation=False, annotation_evaluation=False, sealed=False)
    P = {
      "cowc_dev_feedback": dict(flags, dataset="COWC_Points_512/train", role="Agent development and feedback (real human feedback; the ONLY data that may update the repair policy; pilot tiles are drawn from here but excluded)",
                                source_mosaics=DEV, feedback_mode=True, policy_training=True, detector_training=True, counts=cnt(DEV)),
      "cowc_eval_within_domain": dict(flags, dataset="COWC_Points_512/train", role="Independent within-domain annotation evaluation (blinded reference only; never feedback, policy training or detector training)",
                                      source_mosaics=WITHIN, annotation_evaluation=True, counts=cnt(WITHIN)),
      "cowc_eval_cross_domain": dict(flags, dataset="COWC_Points_512/train", role="Independent cross-domain annotation evaluation (all nine authorized Utah mosaics; blinded reference only)",
                                     source_mosaics=utah, annotation_evaluation=True, counts=cnt(utah)),
      "cowc_detector_dev_val": dict(flags, dataset="COWC_Points_512/val", role="Downstream detector development validation (Vaihingen); never feedback, policy training or detector training",
                                    source_mosaics=sorted(vai) + ["Vaihingen_ISPRS"], detector_validation=True, counts=cnt(sorted(vai), vai),
                                    note="'Vaihingen_ISPRS' is an alias for legacy v1 pool names (COWC_Vaihingen_ISPRS)"),
      "sealed_final_eval": dict(flags, sealed=True, role="Sealed final evaluation: never loaded without a new canonical manifest version explicitly authorized by Bridgit",
                                cowc_sealed_markers=["Potsdam", "Columbus"], cowc_scenes=["Potsdam_ISPRS (COWC test split)", "Columbus_CSUAV_AFRL (COWC test split)"],
                                eagle="reserved EAGLE final-test imagery = every geo group of eagle-audit optional_final_test.csv EXCEPT MUC_region (previously accessed); file contents NOT opened",
                                eagle_excluded_previously_accessed_geo_groups=["MUC_region"], counts="not inspected (sealed)"),
      "eagle_authorized_dev": dict(flags, dataset="EAGLE (3 already-authorized dev images, geo group MUC_region)", source_images=eagle_dev, geo_group="MUC_region",
                                   role="already-accessed EAGLE dev images: simulated v3_init pre-training + the small EAGLE human verification / blinded agreement subsets; excluded from every EAGLE final-test claim",
                                   simulated_policy_pretraining=True, excluded_from_final_test=True,
                                   counts={"images": 3, "objects_expert_obbs_used_in_v3_init": 462}),
      "eagle_pending_authorization": dict(flags, loadable=False, role="EAGLE dev images awaiting Bridgit's explicit approval (manifest rows only were read; no image opened); loading raises PendingAuthorizationError",
                                          images_by_proposed_role=by_role, proposed_use={"dev_calibration": "EAGLE training / policy-development pool for E0-E5", "dev_validation": "held-out expert evaluation for E0-E5 and COWC->EAGLE transfer"},
                                          geo_groups_by_proposed_role=geo_role,
                                          counts={r: {"images": len(v), "small_vehicles_expert_obbs": veh_role[r]} for r, v in by_role.items()}),
    }
    alloc = S["allocation"]; at = S["allocated_tiles"]
    cb = F["campaign"]["buckets"]
    def cowc_bucket(key, mode, allowed, recp, policy, formal, use):
        names = alloc[key]
        by = {}
        for n in names:
            by.setdefault(at[n]["mosaic"], [0, 0]); by[at[n]["mosaic"]][0] += 1; by[at[n]["mosaic"]][1] += at[n]["n_dots"]
        return {"staged_allocation_key": key, "mode": mode, "allowed_partitions": allowed, "record_partition": recp, "policy_training": policy,
                "formal_analysis": formal, "use": use, "tiles": sorted(names), "n_tiles": len(names), "n_vehicles_cowc_dots": sum(at[n]["n_dots"] for n in names),
                "by_mosaic_tiles_vehicles": by}
    B = {
      "pilot_usability": cowc_bucket("pilot_usability", "pilot", ["cowc_dev_feedback"], "pilot_excluded", False, False,
                                     "GUI usability + timing only; drawn from dev mosaics; EXCLUDED from formal analysis, learning curves and policy updates"),
      "cowc_reference_utah": cowc_bucket("cowc_reference_utah", "blinded_reference", ["cowc_eval_cross_domain"], "from_source", False, True,
                                         "independent cross-domain blinded reference geometry"),
      "cowc_reference_within_domain": cowc_bucket("cowc_reference_heldout_dev_mosaics", "blinded_reference", ["cowc_eval_within_domain"], "from_source", False, True,
                                                  "independent within-domain blinded reference geometry (Toronto 03747, Selwyn LEFT 0004)"),
      "cowc_feedback_pool": cowc_bucket("cowc_feedback_pool", "dev_feedback", ["cowc_dev_feedback"], "cowc_dev_feedback", True, True,
                                        "real human feedback; the only records allowed to update the repair policy"),
      "iaa_repeat": cowc_bucket("iaa_repeat", "blinded_reference", ["cowc_eval_within_domain", "cowc_eval_cross_domain"], "from_source", False, True,
                                "second blinded pass of 12 reference tiles (self-consistency, >= 7 days later); never replaces pass p1; never trains"),
    }
    for b in ("eagle_human_verification", "eagle_blinded_agreement"):
        B[b] = {"staged_allocation_key": None, "mode": "eagle_verification" if b == "eagle_human_verification" else "blinded_reference",
                "allowed_partitions": ["eagle_authorized_dev"], "record_partition": "eagle_authorized_dev", "policy_training": False, "formal_analysis": True,
                "use": cb[b]["use"], "tiles": sorted(cb[b]["tile_ids"]), "n_tiles": len(cb[b]["tile_ids"]), "n_vehicles_expert_obbs": cb[b]["est_vehicles"]}
    # every frozen bucket tile resolves to an allowed partition; COWC buckets are pairwise disjoint except iaa_repeat (subset of reference)
    m2p = {m: p for p, d in P.items() for m in d.get("source_mosaics", [])}
    for b, d in B.items():
        if d["staged_allocation_key"]:
            for n in d["tiles"]:
                assert m2p[at[n]["mosaic"]] in d["allowed_partitions"], (b, n)
    ref = set(B["cowc_reference_utah"]["tiles"]) | set(B["cowc_reference_within_domain"]["tiles"])
    assert set(B["iaa_repeat"]["tiles"]) <= ref
    main4 = ["pilot_usability", "cowc_feedback_pool", "cowc_reference_utah", "cowc_reference_within_domain"]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not set(B[main4[i]]["tiles"]) & set(B[main4[j]]["tiles"])
    refs = {rel: sha(ROOT / rel) for rel in ("manifests/cowc_v3_staged_manifest.json", "manifests/reclaim_v3_freeze.json", "manifests/pools_v1.json",
                                             "manifests/pools_v2.json", "reports/partition_audit_v3_1.json")}
    C = {"version": "reclaim_canonical_partitions", "manifest_version": "v3.1-lock-1", "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
         "authorized_by": ["[t655u]"], "immutable": True,
         "change_policy": "never edited; any change requires a new manifest_version written by a new script run and explicitly authorized by Bridgit",
         "override_policy": "no CLI flag, environment variable, query parameter or alternate manifest path can change a partition or load sealed / pending data",
         "split_unit": "source mosaic (COWC) / source image (EAGLE); tiles, objects, cached features and degraded / resampled derivatives inherit the partition of the source they are derived from",
         "pilot_rule": "pilot tiles come only from cowc_dev_feedback mosaics and are logged with partition 'pilot_excluded' (never formal analysis, never policy training)",
         "referenced_manifests": refs,
         "datasets": {"cowc_points_512_train": {"root_on_MosaGaming": A["points_root"], "tiles": A["n_train_tiles"],
                                                "per_tile_label_sha256": "manifests/cowc_v3_staged_manifest.json (re-verified on disk: 0 mismatches)"},
                      "cowc_points_512_val": {"root_on_MosaGaming": A["vaihingen"]["val_root"], "tiles": A["vaihingen"]["n_vaihingen"]},
                      "label_refiner_lr_variant": S["lr_variant"], "lr_labels_dir_on_MosaGaming": S["lr_labels_dir"]},
         "partitions": P, "buckets": B,
         "audit_summary": {"exact_duplicate_images": A["exact_duplicate_image_groups"], "near_duplicate_lattice_tiles_across_mosaics": A["n_near_duplicates_across_mosaics"],
                           "geographic_overlap_flagged_pairs": len(A["geo_overlap_flagged"]), "geo_flag_threshold_inliers": A["geo_flag_threshold_inliers"],
                           "max_same_city_inliers": max(p["ransac_inliers"] for p in A["geo_overlap_pairs"] if p["same_city"]),
                           "min_positive_control_inliers": min(A["geo_positive_controls_inliers"].values()),
                           "allocated_tiles_non_lattice": len(A["allocation_nonlattice_tiles"]), "allocated_overlapping_tile_pairs": len(A["allocation_overlapping_tile_pairs"]),
                           "allocated_object_ids_unique": A["allocated_object_ids_unique"], "vaihingen_duplicates_with_train": len(A["vaihingen"]["duplicates_with_train"])}}
    txt = json.dumps(C, indent=1) + "\n"
    out.write_text(txt, newline="\n") if sys.version_info >= (3, 10) else out.write_bytes(txt.encode())
    h = sha(out)
    out.with_suffix(".sha256").write_text(f"{h}  canonical_partitions.json\n")
    print(h)

if __name__ == "__main__":
    main()
