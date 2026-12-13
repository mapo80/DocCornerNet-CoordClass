"""reviewed_list.py: the kept images of each folder are appended to the base list; defects stop it."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import reviewed_list  # noqa: E402


def folder(root, name, rows):
    """A folder with names.txt and provenance.jsonl; rows = [(filename, dataset_filename or None)]."""
    path = os.path.join(root, name)
    os.makedirs(path)
    with open(os.path.join(path, "names.txt"), "w") as f:
        f.write("".join(n + "\n" for n, _ in rows))
    with open(os.path.join(path, "provenance.jsonl"), "w") as f:
        for n, old in rows:
            line = {"filename": n}
            if old:
                line["dataset_filename"] = old
            f.write(json.dumps(line) + "\n")
    return path


class ReviewedList(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("SYNTH_TEST_TMP"))
        self.old = folder(self.tmp.name, "old", [("new_1.jpg", "old_1.jpg"), ("new_2.jpg", "old_2.jpg")])
        self.new = folder(self.tmp.name, "new", [("b.jpg", None), ("a.jpg", None), ("c.jpg", None)])
        self.old_verdicts = {"old_1.jpg": {"verdetto": "scarta"}, "old_2.jpg": {"verdetto": "tieni"}}
        self.new_verdicts = {"a.jpg": {"verdetto": "tieni"}, "b.jpg": {"verdetto": "tieni"}, "c.jpg": {"verdetto": "scarta"}}

    def tearDown(self):
        self.tmp.cleanup()

    def test_kept_images_follow_the_base_in_the_order_of_names(self):
        text, added = reviewed_list.build("x.jpg\ny.jpg", [(self.old, self.old_verdicts), (self.new, self.new_verdicts)])
        self.assertEqual(text, "x.jpg\ny.jpg\nnew_2.jpg\nb.jpg\na.jpg\n")
        self.assertEqual([len(kept) for _, kept in added], [1, 2])

    def test_a_missing_verdict_stops(self):
        del self.new_verdicts["c.jpg"]
        with self.assertRaises(SystemExit) as e:
            reviewed_list.build("x.jpg\n", [(self.new, self.new_verdicts)])
        self.assertIn("c.jpg", str(e.exception))

    def test_an_unknown_verdict_stops(self):
        self.new_verdicts["a.jpg"] = {"verdetto": "forse"}
        with self.assertRaises(SystemExit):
            reviewed_list.build("x.jpg\n", [(self.new, self.new_verdicts)])

    def test_a_name_already_listed_stops(self):
        with self.assertRaises(SystemExit) as e:
            reviewed_list.build("a.jpg\n", [(self.new, self.new_verdicts)])
        self.assertIn("a.jpg", str(e.exception))

    def test_names_and_provenance_must_name_the_same_images(self):
        with open(os.path.join(self.new, "names.txt"), "a") as f:
            f.write("d.jpg\n")
        with self.assertRaises(SystemExit):
            reviewed_list.build("", [(self.new, self.new_verdicts)])


if __name__ == "__main__":
    unittest.main()
