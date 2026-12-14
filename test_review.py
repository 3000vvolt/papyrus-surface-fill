"""Regression cases for the contact area in projected native CT sections."""
import unittest
from review import intervals
from audit import audit
from pathlib import Path
class TestReview(unittest.TestCase):
    def test_outside(self):
        self.assertEqual(intervals([0]*643),[])
    def test_one_run(self):
        self.assertEqual(intervals([0,1,1,1,0]),[[1,3]])
    def test_two_islands(self):
        self.assertEqual(intervals([0,1,1,0,0,1,0]),[[1,2],[5,5]])
    def test_boundary(self):
        self.assertEqual(intervals([1,0,1,1]),[[0,0],[2,3]])
    def test_benchmark(self):
        data=audit(Path(__file__).with_name("measurements.csv"))
        self.assertEqual(len(data["locations_by_scroll"]),6)
        self.assertEqual(data["ct_subset"]["worsened"],7)
