"""Tests of the options of a run of the pose "anywhere" of make_synthetic.py (a lot of cards on the scenes of a few
sources, and windows with no document), of empty_pairs.py, and of what pack_synthetic.py and check_synthetic.py do
with them. The fixture is that of test_anywhere_pose.py.

  python -m unittest discover -s synth/tests -v        (python with OpenCV, NumPy, pyarrow, PIL)
"""
import collections, json, os, shutil, subprocess, sys, tempfile, unittest
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from test_anywhere_pose import build_anywhere_fixture, digest
from test_make_synthetic import SCRIPT, run_generator, script_module

USES = 3
REF_MARGIN = 0.03           # make_synthetic.REF_MARGIN: windows keep this far from the scene's document (long side)


def convex_distance(P, Q):
    """Least distance between two convex polygons (n x 2), 0 if they overlap (separating axes)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    for A, B in ((P, Q), (Q, P)):
        for i in range(len(A)):
            e = A[(i + 1) % len(A)] - A[i]
            n = np.array([-e[1], e[0]])
            if (A @ n).max() < (B @ n).min() or (B @ n).max() < (A @ n).min():
                break
        else:
            continue
        break
    else:
        return 0.0

    def seg(p, a, b):
        t = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
        return float(np.hypot(*(p - a - t * (b - a))))
    return min(seg(p, B[j], B[(j + 1) % len(B)]) for A, B in ((P, Q), (Q, P)) for p in A for j in range(len(B)))


def schema_shard(root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.schema([("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("filename", pa.string()),
                        ("is_negative", pa.bool_())] + [(c, pa.float32()) for c in (
                        "corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y", "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y")])
    shard = os.path.join(root, "schema.parquet")
    pq.write_table(schema.empty_table(), shard)
    return shard


def pack(root, syn_dir, name, prefix):
    split = os.path.join(root, name)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "pack_synthetic.py"), syn_dir, split, prefix, schema_shard(root)],
                   check=True, capture_output=True)
    with open(os.path.join(split, "provenance.jsonl")) as fh:
        return split, [json.loads(l) for l in fh]


def check(root, split, labels, *extra):
    allowed = os.path.join(root, f"allowed_{os.path.basename(split)}.txt")
    with open(allowed, "w") as fh:
        fh.write("".join(n + "\n" for n in {l["scene"] for l in labels} | {l["document"] for l in labels if l["document"]}))
    return subprocess.run([sys.executable, os.path.join(HERE, "..", "check_synthetic.py"), split, schema_shard(root), allowed,
                           os.path.join(root, f"sheet_{os.path.basename(split)}.jpg"), *extra], capture_output=True, text=True)


class OptionsFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = os.environ.get("SYNTH_TEST_TMP")
        if base:
            os.makedirs(base, exist_ok=True)
        cls.root = tempfile.mkdtemp(prefix="synth_options_", dir=base)
        cls.work = os.path.join(cls.root, "work")
        cls.src = build_anywhere_fixture(cls.work)
        cls.scenes = {sc["photo"]: sc for sc in cls.src["scenes"]}
        cls.runs = {}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def run_lot(self, name, n, seed, *opts, work=None):
        """Labels of a run of the pose anywhere with these options (made once per name)."""
        if name not in self.runs:
            out = os.path.join(self.root, name)
            self.runs[name] = (out, run_generator(work or self.work, out, n, seed, "--scene_uses", USES, "--pose", "anywhere", *opts))
        return self.runs[name][1]

    def out(self, name):
        return self.runs[name][0]

    def scene_quad(self, l):
        sc = self.scenes[l["scene"]]
        return np.asarray(sc["label"], float).reshape(4, 2) * [sc["width"], sc["height"]]


class TestLotOptions(OptionsFixture):
    def test_defaults_are_the_constants(self):
        """The options at the values of the constants change nothing, byte for byte."""
        plain = self.run_lot("plain", 12, 5, "--empty", 2)
        same = self.run_lot("explicit", 12, 5, "--empty", 2, "--min_window_side", 150, "--near_edge_share", 0.4, "--far_margin", 0.02,
                            "--scene_share", 0.25, "--document_share", 0.25, "--first_index", 0)
        self.assertEqual(plain, same)
        self.assertEqual(digest(self.out("plain")), digest(self.out("explicit")))

    def test_min_window_side(self):
        labels = self.run_lot("side224", 12, 6, "--empty", 0, "--min_window_side", 224)
        self.assertEqual(len(labels), 12)
        self.assertGreaterEqual(min(min(l["window"][2:]) for l in labels), 224)

    def test_near_edge_share_and_far_margin(self):
        """2 of 20 documents near the border (0.5-5%), the 18 others at least 6% from it."""
        labels = self.run_lot("border", 20, 8, "--empty", 0, "--near_edge_share", 0.1, "--far_margin", 0.06)
        self.assertEqual(len(labels), 20)
        self.assertEqual(sum(l["near_edge"] for l in labels), 2)
        for l in labels:
            q = np.array(l["corners"]).reshape(4, 2)
            border = min(q.min(), 1 - q.max())
            if l["near_edge"]:
                self.assertTrue(0.005 - 1e-4 <= border <= 0.05 + 1e-4, (l["file"], border))
            else:
                self.assertGreaterEqual(border, 0.06 - 1e-4, (l["file"], border))

    def test_scene_share_apart_from_the_document_share(self):
        """Scenes of 2 sources only: with the shared cap (25% each) a run ends short; with --scene_share 1 it makes every
        image, and a document source still gives at most 25% of them."""
        work = os.path.join(self.root, "work_two_sources")
        shutil.copytree(self.work, work, symlinks=True)
        src = dict(self.src, scenes=[sc for sc in self.src["scenes"] if sc["source"] in ("fixture_desk", "fixture_wall")])
        with open(os.path.join(work, "sources.json"), "w") as fh:
            json.dump(src, fh)
        capped = self.run_lot("two_capped", 16, 9, "--empty", 0, work=work)
        free = self.run_lot("two_free", 16, 9, "--empty", 0, "--scene_share", 1.0, work=work)
        self.assertLessEqual(len(capped), 8)
        self.assertEqual(len(free), 16)
        self.assertEqual({l["scene_source"] for l in free}, {"fixture_desk", "fixture_wall"})
        self.assertLessEqual(max(collections.Counter(l["document_source"] for l in free).values()), 4)

    def test_first_index(self):
        labels = self.run_lot("index", 4, 10, "--empty", 0, "--first_index", 500000)
        self.assertEqual([l["file"] for l in labels], [f"syn_{500000 + i:06d}.jpg" for i in range(4)])

    def test_options_refused_in_the_physical_pose(self):
        for opt in (["--min_window_side", "224"], ["--empty_like_documents"], ["--scene_share", "1"]):
            r = subprocess.run([sys.executable, SCRIPT, self.work, "no_sam.pth", os.path.join(self.root, "physical"), "4", "1", *opt],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, opt)


class TestEmptyWindows(OptionsFixture):
    def test_empty_like_documents(self):
        """Windows with no document drawn as for a document: nothing pasted (the image is the window of the scene photo),
        the document it was drawn for recorded, the windows of the lot (short side 224), no forbidden cell."""
        labels = self.run_lot("like", 12, 11, "--empty", 12, "--empty_like_documents", "--min_window_side", 224)
        m = script_module()
        self.assertEqual(len(labels), 12)
        docs = {d["file"] for d in self.src["docs"]}
        for l in labels:
            self.assertIsNone(l["corners"])
            self.assertIsNone(l["document"])
            self.assertIn(l["window_document"], docs)
            self.assertGreaterEqual(min(l["window"][2:]), 224)
            sc = self.scenes[l["scene"]]
            x0, y0, ww, wh = l["window"]
            crop = cv2.imread(os.path.join(self.work, "scenes", sc["file"]))[y0:y0 + wh, x0:x0 + ww].astype(float)
            img = cv2.imread(os.path.join(self.out("like"), "images", l["file"])).astype(float)
            self.assertLess(np.abs(img - crop).mean(), 3.0, l["file"])
            geo = m.scene_geometry(sc, 224)
            c = geo["cell"]
            self.assertFalse(geo["forbid"][int(y0 // c):int(np.ceil((y0 + wh) / c)), int(x0 // c):int(np.ceil((x0 + ww) / c))].any())
        # the same draw for the positives of the lot: a share of the windows near the border as asked, bands as for documents
        self.assertEqual(sum(1 for l in labels if l.get("window_document")), 12)

    def test_windows_keep_off_the_scene_document(self):
        """On the labels: the quadrilateral of the scene's own document never meets the window, and stays at least the
        margin (REF_MARGIN of the long side of the photo, less two grid cells) from it; windows of empty_window and
        windows drawn as for a document."""
        plain = self.run_lot("empties", 12, 12, "--empty", 12)
        like = self.run_lot("like", 12, 11, "--empty", 12, "--empty_like_documents", "--min_window_side", 224)
        for l in plain + like:
            sc = self.scenes[l["scene"]]
            x0, y0, ww, wh = l["window"]
            win = np.array([[x0, y0], [x0 + ww, y0], [x0 + ww, y0 + wh], [x0, y0 + wh]], float)
            cell = max(sc["width"], sc["height"]) / 480
            gap = convex_distance(self.scene_quad(l), win)
            self.assertGreaterEqual(gap, REF_MARGIN * max(sc["width"], sc["height"]) - 2 * cell, (l["file"], gap))


class TestEmptyPairs(OptionsFixture):
    def test_pairs_are_the_window_without_the_document(self):
        positives = self.run_lot("positives", 10, 13, "--empty", 0)
        split, prov = pack(self.root, self.out("positives"), "packed_pos", "testsmallsynth")
        names = os.path.join(self.root, "pos_names.txt")
        with open(names, "w") as fh:
            fh.write("".join(p["filename"] + "\n" for p in prov))
        out = os.path.join(self.root, "pairs")
        r = subprocess.run([sys.executable, os.path.join(HERE, "..", "empty_pairs.py"), self.work, split, names, out, "5", "3",
                            "--first_index", "200000"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(os.path.join(out, "labels.json")) as fh:
            pairs = json.load(fh)
        self.assertEqual([l["file"] for l in pairs], [f"syn_{200000 + i:06d}.jpg" for i in range(5)])
        self.assertEqual(len({l["scene"] for l in pairs}), 5, "one pair per scene photo")
        by_name = {p["filename"]: p for p in prov}
        for l in pairs:
            p = by_name[l["paired_with"]]
            self.assertIsNone(l["corners"])
            self.assertEqual((l["scene"], l["window"], l["jpeg_quality"], l["width"], l["height"]),
                             (p["scene_photo"], p["scene_window"], p["jpeg_quality"], p["width"], p["height"]))
            pos = cv2.imread(os.path.join(self.out("positives"), "images", p["generated_as"])).astype(float)
            emp = cv2.imread(os.path.join(out, "images", l["file"])).astype(float)
            h, w = emp.shape[:2]
            q = np.round(np.array(next(x for x in positives if x["file"] == p["generated_as"])["corners"]).reshape(4, 2) * [w, h] - 0.5)
            foot = np.zeros((h, w), np.uint8)
            cv2.fillPoly(foot, [q.astype(np.int32)], 1)
            near = cv2.dilate(foot, np.ones((33, 33), np.uint8)) > 0
            diff = np.abs(pos - emp).mean(2)
            self.assertLess(diff[~near].mean(), 1.5, l["file"])               # the same background, but for the JPEG
            self.assertGreater(diff[foot > 0].mean(), 10.0, l["file"])        # the document is gone
        split_e, prov_e = pack(self.root, out, "packed_pairs", "testemptysynth")
        self.assertTrue(all(p["filename"].startswith("testemptysynthempty_2") and p["paired_with"] in by_name for p in prov_e))
        r = check(self.root, split_e, pairs)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TestPackCheckOptions(OptionsFixture):
    def test_check_with_the_options_of_the_lot(self):
        """check_synthetic.py: the defaults refuse a lot with few documents near the border and one with scenes of two
        sources; --near_share, --far_margin and --scene_source_cap check them as made."""
        labels = self.run_lot("border", 20, 8, "--empty", 0, "--near_edge_share", 0.1, "--far_margin", 0.06)
        split, _ = pack(self.root, self.out("border"), "packed_border", "testtargetsynth")
        r = check(self.root, split, labels)
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("FAIL at least a third of the documents with a corner within 5%", r.stdout)
        r = check(self.root, split, labels, "--near_share", "0.1", "--far_margin", "0.06")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("ok   10% (+-13%) of the documents with a corner within 5% of the border", r.stdout)   # 2 sqrt(0.09 / 20)
        r = check(self.root, split, labels, "--near_share", "0.4", "--far_margin", "0.06")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("FAIL 40% (+-22%) of the documents with a corner within 5% of the border", r.stdout)
        r = check(self.root, split, labels, "--near_share", "0.1", "--far_margin", "0.08")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("FAIL documents near the border within 0.5-5% of it, the others at least 0.08", r.stdout)

    def test_check_an_empty_only_split(self):
        """A split of windows with no document drawn as for a document: packed with window_document, checked."""
        labels = self.run_lot("like", 12, 11, "--empty", 12, "--empty_like_documents", "--min_window_side", 224)
        split, prov = pack(self.root, self.out("like"), "packed_like", "testemptysynth")
        self.assertTrue(all(p["filename"].startswith("testemptysynthempty_") and p["window_document"] and p["document_photo"] is None
                            for p in prov))
        r = check(self.root, split, labels, "--scene_source_cap", "1.0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("window drawn for a document (window_document): 12", r.stdout)

    def test_review_sheets_of_empty_images(self):
        """review_sheets.py --empty: the images with no document, 12 per sheet, each whole, under their packed name."""
        from PIL import Image
        self.run_lot("like", 12, 11, "--empty", 12, "--empty_like_documents", "--min_window_side", 224)
        sheets = os.path.join(self.root, "fogli_vuote")
        r = subprocess.run([sys.executable, os.path.join(HERE, "..", "review_sheets.py"), self.out("like"), sheets, "testemptysynth", "--empty"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(os.path.join(sheets, "indice.json")) as fh:
            index = json.load(fh)
        self.assertEqual(list(index), ["foglio_001"])
        self.assertEqual(index["foglio_001"], [f"testemptysynthempty_{i:06d}.jpg" for i in range(12)])
        with Image.open(os.path.join(sheets, "foglio_001.jpg")) as im:
            self.assertEqual(im.size, (3 * (2 * 352 + 8) + 4 * 14, 4 * (46 + 352) + 5 * 14))   # the sheets of old_synthetic.py


if __name__ == "__main__":
    unittest.main()
