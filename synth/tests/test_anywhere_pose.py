"""Tests of the pose "anywhere" of make_synthetic.py (small documents, 2-10% of the frame, on any background).

The fixture is that of test_make_synthetic.py (scenes with an A4 reference in magenta, keyboards on the desks), plus
scenes with no scale (the photo's own document in saturated green, unknown size) and more physical documents, so
that the caps of a source (25% of the images) leave room for the images asked.

  python -m unittest discover -s synth/tests -v        (python with OpenCV and NumPy)
"""
import collections, hashlib, json, os, shutil, subprocess, sys, tempfile, unittest
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from test_make_synthetic import A4, CARD, REF_PX, build_fixture, keyboard_pixels, polygon_area, reference_pixels, run_generator, script_module

N_IMAGES, USES = 20, 3
OWN_DOC_BGR = (40, 200, 40)          # the labelled document of the scenes with no scale


def own_document_pixels(img):
    b, g, r = (img[..., k].astype(int) for k in range(3))
    return (g > 160) & (b < 90) & (r < 90)


def build_anywhere_fixture(root):
    """build_fixture, then: the bench photo loses its scale; 3 wall photos (640 x 640, a green document of unknown
    size, no scale); 4 more physical documents (sheets with other patterns), each its own source."""
    build_fixture(root)
    with open(os.path.join(root, "sources.json")) as fh:
        src = json.load(fh)
    for sc in src["scenes"]:
        if sc["source"] == "fixture_bench":
            sc["ref"] = None
    rng = np.random.default_rng(1)
    for j in range(3):
        w = h = 640
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        img = np.stack([c + 15 * np.sin(xx / 61.0 + i) * np.cos(yy / 83.0) for i, c in enumerate((140, 120, 100))], -1)
        img += rng.normal(0, 2, img.shape)
        x0, y0 = 40 + 30 * j, 30
        img[y0:y0 + 180, x0:x0 + 140] = OWN_DOC_BGR
        name = f"fixture_wall_{j:06d}.jpg"
        cv2.imwrite(os.path.join(root, "scenes", name), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        label = [x0 / w, y0 / h, (x0 + 140) / w, y0 / h, (x0 + 140) / w, (y0 + 180) / h, x0 / w, (y0 + 180) / h]
        src["scenes"].append({"file": name, "photo": name, "source": "fixture_wall", "width": w, "height": h,
                              "label": [round(v, 6) for v in label], "ref": None, "paper_rgb": [40.0, 200.0, 40.0]})
    good = next(d for d in src["docs"] if d["file"] == "good.png")
    photo = cv2.imread(os.path.join(root, "docs", "good.png"))
    mask = cv2.imread(os.path.join(root, "masks", "docs_good.png"), cv2.IMREAD_GRAYSCALE)
    inside = mask > 0
    for j in range(4):
        img = photo.copy()
        pattern = np.zeros_like(img)
        pattern[...] = 225
        r = np.random.default_rng(10 + j)
        for _ in range(12):                                  # dark blocks at random places: another document
            x, y = int(r.integers(250, 700)), int(r.integers(200, 760))
            cv2.rectangle(pattern, (x, y), (x + int(r.integers(20, 90)), y + int(r.integers(10, 50))), (50, 50, 50), -1)
        img[inside] = pattern[inside]
        name = f"extra{j}.png"
        cv2.imwrite(os.path.join(root, "docs", name), img)
        cv2.imwrite(os.path.join(root, "masks", "docs_" + f"extra{j}.png"), mask)
        src["docs"].append(dict(good, file=name, source=f"fixture_extra{j}"))
    with open(os.path.join(root, "sources.json"), "w") as fh:
        json.dump(src, fh)
    return src


def digest(d):
    h = hashlib.sha256()
    for f in sorted(os.path.join("images", f) for f in os.listdir(os.path.join(d, "images"))) + ["labels.json"]:
        with open(os.path.join(d, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


class AnywhereFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = os.environ.get("SYNTH_TEST_TMP")
        if base:
            os.makedirs(base, exist_ok=True)
        cls.root = tempfile.mkdtemp(prefix="synth_anywhere_", dir=base)
        cls.work = os.path.join(cls.root, "work")
        cls.src = build_anywhere_fixture(cls.work)
        cls.out = os.path.join(cls.root, "out")
        cls.labels = run_generator(cls.work, cls.out, N_IMAGES, 7, "--empty", 0, "--scene_uses", USES, "--pose", "anywhere")
        cls.docs = [l for l in cls.labels if l["corners"] is not None]
        cls.scenes = {sc["photo"]: sc for sc in cls.src["scenes"]}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def image(self, l):
        return cv2.imread(os.path.join(self.out, "images", l["file"]))


class TestAnywhereOutput(AnywhereFixture):
    def test_all_images_made_with_a_document(self):
        self.assertEqual(len(self.labels), N_IMAGES)
        self.assertEqual(len(self.docs), N_IMAGES)
        self.assertTrue(all(l["pose_mode"] == "anywhere" for l in self.labels))

    def test_area_in_the_two_bands(self):
        """2-10% of the frame (label and corners agree), 60% of the documents below 5%."""
        for l in self.docs:
            a = polygon_area(np.array(l["corners"]).reshape(4, 2))
            self.assertAlmostEqual(a, l["area"], delta=2e-3, msg=l["file"])
            self.assertTrue(0.02 <= l["area"] <= 0.10, (l["file"], l["area"]))
        self.assertEqual(sum(l["area"] < 0.05 for l in self.docs), round(0.6 * len(self.docs)))

    def test_never_on_or_against_the_scene_document(self):
        """The window holds neither the scene's document (A4 in magenta, or the green one) nor the margin around it."""
        m = script_module()
        shown, touching = [], []
        for l in self.labels:
            img = self.image(l)
            n = int(reference_pixels(img).sum() + own_document_pixels(img).sum())
            if n:
                shown.append((l["file"], n))
            sc = self.scenes[l["scene"]]
            geo = m.scene_geometry(sc, m.MIN_SIDE_ANYWHERE)
            x0, y0, ww, wh = l["window"]
            c = geo["cell"]
            if geo["forbid"][int(y0 // c):int(np.ceil((y0 + wh) / c)), int(x0 // c):int(np.ceil((x0 + ww) / c))].any():
                touching.append(l["file"])
        self.assertEqual(shown, [], "the scene's own document is visible")
        self.assertEqual(touching, [], "the window reaches the margin around the scene's document")

    def test_window_never_too_small(self):
        for l in self.labels:
            self.assertGreaterEqual(min(l["window"][2:]), 150, l["file"])
            self.assertEqual((l["width"], l["height"]), tuple(l["window"][2:]), "windows of the fixture are never reduced")

    def test_size_against_the_scale_of_the_scene(self):
        """With a scale (A4 of REF_PX pixels): the pasted card measures 0.4..1.3 times its physical size (length),
        as recorded; without one, scale_ratio is None. Both kinds of scene are used."""
        ref_mm = float(np.sqrt(A4["area"][0] * A4["area"][1]))
        px_per_mm2 = REF_PX[0] * REF_PX[1] / ref_mm                 # the fixture's plane is frontal: one scale everywhere
        bad, kinds = [], collections.Counter()
        for l in self.docs:
            kinds[l["scene_scale"]] += 1
            if not l["scene_scale"]:
                self.assertIsNone(l["scale_ratio"], l["file"])
                continue
            a = polygon_area(np.array(l["corners"]).reshape(4, 2) * [l["width"], l["height"]])
            lo = np.sqrt(a / (CARD["area"][1] * px_per_mm2))
            hi = np.sqrt(a / (CARD["area"][0] * px_per_mm2))
            exact = np.sqrt(a / (l["doc_area_mm2"] * px_per_mm2))
            if lo < 0.4 * 0.995 or hi > 1.3 * 1.005 or abs(exact / l["scale_ratio"] - 1) > 0.01:
                bad.append((l["file"], round(lo, 3), round(hi, 3), round(exact, 3), l["scale_ratio"]))
        self.assertEqual(bad, [], "pasted size off 0.4..1.3 x the physical size, or not as recorded")
        self.assertGreater(kinds[True], 0, kinds)
        self.assertGreater(kinds[False], 0, kinds)

    def test_corner_order(self):
        from make_synthetic import first_corner_margin
        for l in self.docs:
            q = np.array(l["corners"]).reshape(4, 2)
            area2 = sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4))
            self.assertEqual(int(np.argmin(q.sum(1))), 0, l["file"])
            self.assertGreater(area2, 0, l["file"])
            self.assertGreaterEqual(first_corner_margin(q), 10.0, l["file"])
            self.assertLessEqual(abs(l["tilt"]), 45.0)

    def test_border_rules(self):
        for l in self.docs:
            q = np.array(l["corners"]).reshape(4, 2)
            border = min(q.min(), 1 - q.max())
            if l["near_edge"]:
                self.assertTrue(0.005 - 1e-4 <= border <= 0.05 + 1e-4, (l["file"], border))
            else:
                self.assertGreaterEqual(border, 0.02 - 1e-4, l["file"])

    def test_variety_caps(self):
        cap = int(np.ceil(0.25 * N_IMAGES))
        photo = collections.Counter(l["scene"] for l in self.labels)
        self.assertLessEqual(max(photo.values()), USES, photo)
        src = collections.Counter(l["scene_source"] for l in self.labels)
        self.assertLessEqual(max(src.values()), cap, src)
        doc_src = collections.Counter(l["document_source"] for l in self.docs)
        self.assertLessEqual(max(doc_src.values()), cap, doc_src)
        self.assertNotIn("loose.png", {l["document"] for l in self.docs})

    def test_busy_share_recorded(self):
        """busy_share in [0, 1]; a document with keyboard keys close around it lies on busy cells."""
        for l in self.docs:
            self.assertTrue(0.0 <= l["busy_share"] <= 1.0, l["file"])
            img = self.image(l)
            h, w = img.shape[:2]
            q = np.round(np.array(l["corners"]).reshape(4, 2) * [w, h] - 0.5).astype(np.int32)
            ring = np.zeros((h, w), np.uint8)
            cv2.fillPoly(ring, [q], 1)
            ring = cv2.dilate(ring, np.ones((9, 9), np.uint8)) - cv2.dilate(ring, np.ones((3, 3), np.uint8))
            if (keyboard_pixels(img) & (ring > 0)).sum() > 20:
                self.assertGreater(l["busy_share"], 0.0, l["file"])

    def test_same_seed_same_bytes(self):
        out2 = os.path.join(self.root, "out_again")
        run_generator(self.work, out2, N_IMAGES, 7, "--empty", 0, "--scene_uses", USES, "--pose", "anywhere")
        self.assertEqual(digest(self.out), digest(out2))

    def test_parts_are_disjoint_and_repeatable(self):
        outs = []
        for k in range(2):
            o = os.path.join(self.root, f"part{k}")
            outs.append(run_generator(self.work, o, 6, 11 + k, "--empty", 0, "--scene_uses", USES, "--pose", "anywhere", "--part", f"{k}/2"))
            self.assertTrue(all(l["file"].startswith(f"syn_{k}") for l in outs[-1]), [l["file"] for l in outs[-1]])
        again = run_generator(self.work, os.path.join(self.root, "part1_again"), 6, 12, "--empty", 0, "--scene_uses", USES,
                              "--pose", "anywhere", "--part", "1/2")
        self.assertEqual(digest(os.path.join(self.root, "part1")), digest(os.path.join(self.root, "part1_again")))
        self.assertEqual(outs[1], again)
        a, b = outs
        self.assertFalse({l["scene"] for l in a} & {l["scene"] for l in b}, "a scene photo in both parts")
        self.assertFalse({l["document_group"] for l in a if l["corners"]} & {l["document_group"] for l in b if l["corners"]},
                         "a physical document in both parts")


class TestPackCheckSheets(AnywhereFixture):
    """pack_synthetic.py, check_synthetic.py and review_sheets.py on a run of the pose anywhere (pyarrow, PIL)."""

    def pack(self, name):
        import pyarrow as pa
        import pyarrow.parquet as pq
        schema = pa.schema([("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("filename", pa.string()),
                            ("is_negative", pa.bool_())] + [(c, pa.float32()) for c in (
                            "corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y", "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y")])
        shard = os.path.join(self.root, "schema.parquet")
        pq.write_table(schema.empty_table(), shard)
        split = os.path.join(self.root, name)
        subprocess.run([sys.executable, os.path.join(HERE, "..", "pack_synthetic.py"), self.out, split, "testsmallsynth", shard], check=True,
                       capture_output=True)
        allowed = os.path.join(self.root, "allowed.txt")
        with open(allowed, "w") as fh:
            fh.write("".join(n + "\n" for n in {l["scene"] for l in self.labels} | {l["document"] for l in self.docs}))
        return split, shard, allowed

    def check(self, split, shard, allowed):
        return subprocess.run([sys.executable, os.path.join(HERE, "..", "check_synthetic.py"), split, shard, allowed,
                               os.path.join(self.root, "sheet.jpg")], capture_output=True, text=True)

    def test_pack_and_check(self):
        split, shard, allowed = self.pack("packed")
        with open(os.path.join(split, "provenance.jsonl")) as fh:
            prov = [json.loads(l) for l in fh]
        self.assertEqual(len(prov), N_IMAGES)
        for p in prov:
            self.assertTrue(p["filename"].startswith("testsmallsynthdoc_"), p["filename"])
            for k in ("pose_mode", "scene_scale", "scale_ratio", "busy_share", "area", "scene_photo", "document_photo"):
                self.assertIn(k, p)
        r = self.check(split, shard, allowed)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("ok   pose anywhere: with a scale", r.stdout)
        # a document made 1.5 x its physical size must fail the check
        bad = next(p for p in prov if p["scene_scale"])
        bad["px_per_mm"] = bad["px_per_mm"] * 1.5 / bad["scale_ratio"]
        bad["scale_ratio"] = 1.5
        with open(os.path.join(split, "provenance.jsonl"), "w") as fh:
            fh.write("".join(json.dumps(p) + "\n" for p in prov))
        r = self.check(split, shard, allowed)
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("FAIL pose anywhere: with a scale", r.stdout)

    def test_review_sheets_lot_by_lot(self):
        from review_sheets import add_lot
        from PIL import Image
        sheets = os.path.join(self.root, "fogli")
        lot2 = os.path.join(self.root, "lot2")
        n2 = sum(l["corners"] is not None for l in run_generator(self.work, lot2, 5, 3, "--empty", 0, "--scene_uses", USES,
                                                                  "--pose", "anywhere", "--part", "1/2"))
        self.assertGreater(n2, 0)
        self.assertEqual(add_lot(self.out, sheets, "trainsmallsynth"), ["foglio_001", "foglio_002"])      # 12 + 8
        self.assertEqual(add_lot(lot2, sheets, "trainsmallsynth"), ["foglio_003"])
        with self.assertRaises(SystemExit):
            add_lot(lot2, sheets, "trainsmallsynth")                                                       # a lot added twice
        with open(os.path.join(sheets, "indice.json")) as fh:
            index = json.load(fh)
        self.assertEqual([len(v) for v in index.values()], [12, 8, n2])
        self.assertEqual(index["foglio_001"][0], "trainsmallsynthdoc_000000.jpg")
        self.assertEqual(index["foglio_003"][0], "trainsmallsynthdoc_100000.jpg")
        with Image.open(os.path.join(sheets, "foglio_001.jpg")) as im:
            self.assertEqual(im.size, (3 * (2 * 352 + 8) + 4 * 14, 4 * (46 + 352) + 5 * 14))   # the sheets of old_synthetic.py


class TestAnywhereUnits(unittest.TestCase):
    def test_frontal_quad(self):
        m = script_module()
        q = m.frontal_quad((200.0, 100.0), 0.0, 0.0, 0.0, 1000.0)
        np.testing.assert_allclose(q, [[-100, -50], [100, -50], [100, 50], [-100, 50]], atol=1e-6)
        for t in (-30.0, 7.0, 40.0):
            q = m.frontal_quad((200.0, 100.0), t, 20.0, 8.0, 800.0)
            self.assertAlmostEqual(m.top_angle(q), t, delta=0.05)
        q = m.frontal_quad((200.0, 100.0), 0.0, 20.0, 0.0, 800.0)
        self.assertLess(np.hypot(*(q[1] - q[0])), np.hypot(*(q[2] - q[3])), "pitch > 0: the top side is farther")

    def test_free_window_holds_no_forbidden_cell(self):
        m = script_module()
        sc = {"width": 1200, "height": 900, "ref": None, "label": [0.30, 0.20, 0.60, 0.22, 0.58, 0.70, 0.28, 0.68]}
        geo = m.scene_geometry(sc, m.MIN_SIDE_ANYWHERE)
        rng = np.random.default_rng(0)
        c, found = geo["cell"], 0
        for ww, wh in ((150, 200), (300, 300), (400, 300), (900, 500)):
            for _ in range(20):
                xy = m.free_window(geo, ww, wh, rng)
                if xy is None:
                    continue
                found += 1
                x0, y0 = xy
                self.assertTrue(0 <= x0 <= 1200 - ww and 0 <= y0 <= 900 - wh)
                self.assertFalse(geo["forbid"][int(y0 // c):int(np.ceil((y0 + wh) / c)), int(x0 // c):int(np.ceil((x0 + ww) / c))].any())
        self.assertGreater(found, 40)

    def test_small_fits(self):
        """A scene where a card at 0.4 x its size still covers more than 10% of every window gives no small card."""
        m = script_module()
        geo = {"ref_scale": 10.0, "min_scale": 1.0, "max_window": 100000.0}
        self.assertTrue(m.small_fits(geo, 4450.0))          # 0.16 * 44500 = 7120 <= 10000
        self.assertFalse(m.small_fits(dict(geo, max_window=50000.0), 4450.0))


if __name__ == "__main__":
    unittest.main()
