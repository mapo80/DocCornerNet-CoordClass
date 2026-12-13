"""
variant_control_halo.select on made-up rows: which images of the halo of the control it admits and why it leaves
the others out.

    python -m unittest splits/test_variant_control_halo.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_v2_1 import Row  # noqa: E402
from variant_control_halo import select  # noqa: E402

DOC = np.array([.4, .4, .5, .4, .5, .5, .4, .5])          # clockwise from argmin(x + y), area 1%


class SelectTest(unittest.TestCase):
    def setUp(self):
        r = lambda split, name, sha: Row(split, name, False, DOC.copy(), sha)
        self.rows = {n: r(split, n, sha) for split, n, sha in (
            ("train", "card_corner_000001.jpg", "good"),
            ("train", "card_corner_000002.jpg", "clean"),       # group with a test_clean image
            ("val", "card_corner_000003.jpg", "t"),             # bytes of a test image
            ("train", "card_corner_000004.jpg", "l"),           # bytes of an image of train.txt
            ("train", "other_000001.jpg", "o"),                 # source not asked for
            ("train", "card_corner_000100.jpg", "l"),           # in train.txt
            ("test", "card_corner_000200.jpg", "clean-test"),
            ("test", "card_corner_000201.jpg", "t"),
        )}
        self.group = {"card_corner_000001.jpg": 1, "card_corner_000002.jpg": 2, "card_corner_000200.jpg": 2,
                      "card_corner_000003.jpg": 3, "card_corner_000004.jpg": 4, "other_000001.jpg": 5,
                      "card_corner_000100.jpg": 6, "card_corner_000201.jpg": 7}
        self.lists = {"train": ["card_corner_000100.jpg"], "val": [], "control": [],
                      "test_clean": ["card_corner_000200.jpg"], "test_seen": ["card_corner_000201.jpg"]}
        self.halo = {"card_corner_000001.jpg", "card_corner_000002.jpg", "card_corner_000003.jpg",
                     "card_corner_000004.jpg", "other_000001.jpg"}

    def test_admits_the_good_one_and_leaves_out_the_others(self):
        admitted, out, seen = select(self.rows, self.group, self.halo, {"card_corner"}, self.lists, set(), set(), 1 / 224)
        self.assertEqual(admitted, ["card_corner_000001.jpg"])
        self.assertEqual(out["group touches test_clean"], {"card_corner_000002.jpg"})
        self.assertEqual(out["same bytes as a test image"], {"card_corner_000003.jpg"})
        self.assertEqual(out["same bytes as an image of train/val/control.txt"], {"card_corner_000004.jpg"})
        self.assertNotIn("other_000001.jpg", set(admitted).union(*out.values()))
        self.assertEqual(seen, set())


if __name__ == "__main__":
    unittest.main()
