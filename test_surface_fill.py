"""Offline regression checks. No downloads, user files, or VC3D required."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import choose
import surface_fill as sf


def sheet(n=17):
    y,x = np.mgrid[:n, :n].astype(np.float32)
    return np.stack((20*x+80,20*y+100,120+.2*x*y+.1*y*y-.05*x*x),axis=2)


class TestGeometry(unittest.TestCase):
    def test_quadratic_nonrectangular(self):
        q=sheet(10)
        m=np.zeros(q.shape[:2],bool)
        m[3:6,3:5]=True
        m[4:7,5]=True
        ref=q[m].copy()
        q[m]=np.nan
        np.testing.assert_allclose(sf.proposal(q,m),ref,atol=2e-5,rtol=0)
        q[m]=10000
        np.testing.assert_allclose(sf.proposal(q,m),ref,atol=2e-5,rtol=0)

    def test_observed_and_border_unchanged(self):
        q=sheet()
        a=q.copy()
        a[0:2,0:2]=-1
        a[7:10,7:10]=-1
        result,rows=sf.propose(a,"blend")
        mask=sf.valid(a)
        np.testing.assert_array_equal(result[mask],a[mask])
        np.testing.assert_array_equal(result[:2,:2],a[:2,:2])
        np.testing.assert_allclose(result[7:10,7:10],q[7:10,7:10],atol=.00002)
        self.assertEqual([r["status"] for r in rows],["proposed"])

    def test_blocked(self):
        for gaps,why in [([(slice(3,11),7)],"too_large"),([(1,5)],"border"),
                         ([(6,6),(6,9)],"other_gap")]:
            a=sheet()
            for i in gaps:a[i]=-1
            out,rows=sf.propose(a,"blend")
            self.assertTrue(all(r["status"]==why for r in rows))
            np.testing.assert_array_equal(out,a)

    def test_uniform_grid_guard(self):
        a=sheet()
        a[:,:,2]=120
        a[7:10,7:10]=-1
        self.assertEqual(sf.propose(a)[1][0]["status"],"regular_grid")
        self.assertEqual(sf.propose(a,"blend")[1][0]["status"],"proposed")

    def test_stretched_or_invalid(self):
        a=sheet(7)
        m=np.zeros((7,7),bool)
        m[3,3]=True
        self.assertEqual(sf.check_shape(a,m,a[m]+80)[0],"stretch")
        self.assertEqual(sf.check_shape(a,m,np.full((1,3),np.nan))[0],"nonfinite")

    def test_fold_and_collapse(self):
        a=sheet(9)
        a[:,:,2]=120
        m=np.zeros((9,9),bool)
        m[3:6,3:6]=True
        # Fold one row at constant edge length.
        a[4:,:,1]-=40
        self.assertEqual(sf.check_shape(a,m,a[m])[0],"fold")
        a.fill(0)
        self.assertEqual(sf.check_shape(a,m,a[m])[0],"degenerate")


class TestSelection(unittest.TestCase):
    def test_policy(self):
        self.assertTrue(choose.accept([.4,.90],[.56,.94]))
        self.assertFalse(choose.accept([.4,.90],[.45,.94]))
        self.assertFalse(choose.accept([.4,.87],[.56,.89]))
        self.assertFalse(choose.accept([.4,.99],[.56,.96]))

    def test_map_alignment(self):
        m=np.zeros((7,7),bool)
        m[3,3]=True
        a=np.zeros((9,140,140),dtype=np.uint8)
        a[0,35:85,35:85]=128
        self.assertEqual(choose.rates(a,m),[0.,1.])
        a[5,35:85,35:85]=255
        self.assertEqual(choose.rates(a,m),[1.,1.])

    def test_chunk_check(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            spec=dict(chunks=[192]*3,shape=[512]*3,dimension_separator="/")
            a=sheet(7)
            a[:,:,0]+=70
            self.assertFalse(choose.map_available(p,spec,a,a))
            for i in range(2):
                for j in range(2):
                    dest=p/"0"/"0"/str(i)/str(j)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(b"local")
            self.assertTrue(choose.map_available(p,spec,a,a))
            (p/"0"/"0"/"0"/"1").write_bytes(b"")
            self.assertFalse(choose.map_available(p,spec,a,a))


class TestFiles(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.src=self.root/"input grid"
        self.dest=self.root/"output"
        self.a=sheet()
        self.a[4,4]=-1
        self.a[12,12]=-1
        choose.dump(self.src,self.a)

    def test_cli_and_hashes(self):
        before={f.name:f.read_bytes() for f in self.src.iterdir()}
        cp=subprocess.run([sys.executable,str(Path(sf.__file__)),str(self.src),str(self.dest),
                           "--mode","blend","--only","4","4"],timeout=15,check=True,capture_output=True)
        self.assertIn("1 inferred",cp.stdout.decode())
        out,meta=sf.read_grid(self.dest/"surface")
        self.assertTrue(sf.valid(out)[4,4])
        self.assertFalse(sf.valid(out)[12,12])
        self.assertNotEqual(meta["uuid"],self.src.name)
        self.assertEqual(before,{f.name:f.read_bytes() for f in self.src.iterdir()})
        self.assertEqual(int(np.load(self.dest/"inferred.npy",allow_pickle=False).sum()),1)
        prov=json.loads((self.dest/"provenance.json").read_bytes())
        self.assertEqual(prov["inputs"]["x.tif"],sf.hashlib.sha256(before["x.tif"]).hexdigest())

    def test_no_overwrite(self):
        self.dest.mkdir()
        with self.assertRaises(FileExistsError):sf.save(self.src,self.dest,"blend")
        with self.assertRaises(ValueError):sf.save(self.src,self.src/"nested","blend")
        with self.assertRaises(ValueError):sf.save(self.src,self.root/"bogus","blend",{(4,8)})

    def test_channels_and_metadata(self):
        (self.src/"mask.tif").write_bytes(b"")
        with self.assertRaises(ValueError):sf.read_grid(self.src)
        (self.src/"mask.tif").unlink()
        f=self.src/"meta.json"
        meta=json.loads(f.read_bytes())
        meta["scale"]=[1,0]
        f.write_text(json.dumps(meta))
        with self.assertRaises(ValueError):sf.read_grid(self.src)

    def test_missing_map_never_selects(self):
        vol=self.root/"m7"
        (vol/"0").mkdir(parents=True)
        (vol/"0"/".zarray").write_text(json.dumps(dict(dtype="|u1",shape=[512]*3,
                                               chunks=[192]*3,order="C",zarr_format=2)))
        def mock_reference(batch,*args):
            return sf.propose(batch,"blend")[0]
        with patch.object(choose,"reference",side_effect=mock_reference),patch.object(choose,"layers") as render:
            rows=choose.evaluate(self.src,self.dest,vol,"exporter",["renderer"])
            render.assert_not_called()
        self.assertEqual([x["status"] for x in rows],["missing_map","missing_map"])
        self.assertFalse((self.dest/"preview").exists())

    def test_integer_grid_rejected(self):
        Image.fromarray(np.zeros(self.a.shape[:2],dtype="u1")).save(self.src/"x.tif")
        with self.assertRaises(ValueError):sf.read_grid(self.src)


if __name__=="__main__":
    unittest.main()
