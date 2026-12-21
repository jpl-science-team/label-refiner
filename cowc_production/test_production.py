import argparse
import json
import math
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import campaign as c
import review


class ProductionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.canonical = {"partitions":{
            "cowc_dev_feedback":{"source_mosaics":["Toronto_ISPRS_03553"]},
            "cowc_detector_dev_val":{"source_mosaics":["Vaihingen_ISPRS"]}}}

    def tearDown(self):
        self.tmp.cleanup()

    def test_scope(self):
        self.assertEqual(c.partition_for("Toronto_ISPRS_03553","train",self.canonical),"cowc_dev_feedback")
        self.assertEqual(c.partition_for("Vaihingen_ISPRS_Scene","val",self.canonical),"cowc_detector_dev_val")
        with self.assertRaises(PermissionError):
            c.partition_for("Potsdam_ISPRS_scene","test",self.canonical)
        self.assertEqual(c.partition_for("Potsdam_ISPRS_scene","test",self.canonical,True),"sealed_final_eval")
        with self.assertRaises(PermissionError):
            c.partition_for("Potsdam_ISPRS_scene","train",self.canonical,True)
        with self.assertRaises(ValueError):
            c.partition_for("EAGLE_scene","test",self.canonical,True)

    def test_conflicting_baseline(self):
        a,b=self.root/"accepted.txt",self.root/"rejected.txt"
        a.write_text("A");b.write_text("B")
        with self.assertRaises(ValueError):
            c.choose_box_file(a,[b])
        b.write_text("A")
        self.assertEqual(c.choose_box_file(a,[b]),a)

    def test_points(self):
        p=self.root/"p.txt";p.write_text("0 .2 .4 .06 .06\n")
        self.assertEqual(c.read_points(p,512,512),[[102.4,204.8]])
        p.write_text("0 nan 0 0 0")
        with self.assertRaises(ValueError): c.read_points(p,512,512)

    def test_obb_export(self):
        q=review.corners([256,256,30,12,math.pi/4],512,512)
        self.assertAlmostEqual(sum(x for x,y in q)/4,.5)
        self.assertAlmostEqual(math.dist(q[0],q[1])*512,30)
        self.assertAlmostEqual(math.dist(q[1],q[2])*512,12)
        with self.assertRaises(ValueError):review.corners([0,0,-1,2,0],512,512)

    def test_exclusive(self):
        with review.exclusive(self.root):
            with self.assertRaises(RuntimeError):
                with review.exclusive(self.root): pass
        self.assertFalse((self.root/"review.lock").exists())

    def test_preparation_test_split(self):
        stem="Potsdam_ISPRS_testimage_patch_0_0"
        points=self.root/"points"/"test"
        baseline=self.root/"baseline"/"test"/"labels"
        reject=self.root/"rejected"/"test"
        for d in (points/"images",points/"labels",baseline,reject/"images",reject/"labels"):
            d.mkdir(parents=True)
        ip=points/"images"/(stem+".png")
        # The staging helper reads PNG header dimensions. No inference in preparation.
        ip.write_bytes(b"\x89PNG\r\n\x1a\n"+struct.pack(">I",13)+b"IHDR"+struct.pack(">II",512,512))
        lp=points/"labels"/(stem+".txt"); lp.write_text("0 .5 .5 .0625 .0625\n")
        (reject/"images"/ip.name).write_bytes(ip.read_bytes())
        policy=self.root/"policy";policy.mkdir()
        np_=policy/"v3_r1_neural.pt"; np_.write_bytes(b"test-neural")
        lg=policy/"v3_r1_logistic.json";lg.write_bytes(b"test-logistic")
        (policy/"v3_r1_meta.json").write_text(json.dumps({"version":"v3_r1","sha256":{"neural":c.sha(np_),"logistic":c.sha(lg)}}))
        sam=self.root/"sam";sam.write_bytes(b"test-sam")
        rc=self.root/"reclaim";(rc/"configs").mkdir(parents=True)
        (rc/"configs/reclaim_config.json").write_text(json.dumps({"sam_checkpoint":{"sha256_expected":c.sha(sam)}}))
        fake=types.SimpleNamespace(load_canonical=lambda:types.SimpleNamespace(data=self.canonical,sha256="meta"))
        args=argparse.Namespace(run="test-full",split="test",authorize_test_production=True,
             points_root=str(points.parent),baseline_root=str(baseline.parent.parent),
             rejected_root=[str(reject.parent)],policy_dir=str(policy),policy_version="v3_r1",
             sam_checkpoint=str(sam),mosaic=None,all_tiles=True)
        with patch.object(c,"RECLAIM",rc), patch.object(c,"RUNS",self.root/"runs"),patch.dict(sys.modules,{"partitions":fake}):
            c.prepare(args)
            dest,manifest,digest=c.load_run("test-full")
            t=manifest["tiles"][0]
            self.assertEqual(t["queue"],"previously_rejected")
            self.assertEqual(t["partition"],"cowc_production_only")
            self.assertEqual(t["objects"][0]["baseline_source"],"lr_dropped_placeholder")
            self.assertEqual(t["research_partition"],"sealed_final_eval")
            scope=review.ProductionScope(manifest,digest)
            self.assertFalse(scope.banner(c.BUCKET)["policy_training"])
            with self.assertRaises(PermissionError):scope.check_session_tile("cowc_feedback_pool",t["name"],t["source_image"])
            c.verify_inputs(manifest)
            lp.write_text("0 .6 .6 .06 .06")
            with self.assertRaises(ValueError):c.verify_inputs(manifest)

if __name__=="__main__": unittest.main()
