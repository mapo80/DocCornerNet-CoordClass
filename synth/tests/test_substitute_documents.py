"""Tests of substitute_documents.py on a small fixture built here (no HQ-SAM: the masks are put in its caches).

The module under test can be another copy of it (to see a test fail on a version without one of its rules):
  SUBST_SCRIPT=<path of substitute_documents.py> python -m unittest ...
Temporary folders go under $SYNTH_TEST_TMP when it is set.

  python -m unittest discover -s synth/tests -v        (python with OpenCV and NumPy)
"""
import collections, hashlib, importlib.util, json, os, shutil, subprocess, sys, tempfile, unittest
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.environ.get("SUBST_SCRIPT", os.path.join(HERE, "..", "substitute_documents.py"))
sys.path.insert(0, os.path.join(HERE, ".."))

CARD = {"name": "card", "area": [4450.0, 5050.0], "aspect": 1.65}
A4 = {"name": "a4", "area": [60000.0, 62500.0], "aspect": 1.38}
W, H = 640, 480                                   # scene photos: kept whole in the output (below make_synthetic.MAX_SIDE)
BG = (70, 95, 120)                                # BGR of the surface of the colour scene photos
PAPER = (216, 226, 236)                           # BGR of paper (slightly warm: a photographed sheet is not grey)


def receipt(aspect):
    return {"name": "receipt", "area": [4900.0 * aspect, 6400.0 * aspect], "aspect": aspect}


def module():
    spec = importlib.util.spec_from_file_location("subst_under_test", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def to_rect(wr, hr):
    return np.float32([[-0.5, -0.5], [wr - 0.5, -0.5], [wr - 0.5, hr - 0.5], [-0.5, hr - 0.5]])


def quad(cx, cy, w, h, deg):
    """Corners (OpenCV coordinates, outer edge) of a w x h rectangle centred at (cx, cy) turned by deg: top-left first."""
    a = np.radians(deg); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) @ R.T + [cx, cy]).astype(np.float32)


def grow(q, d):
    """The quadrilateral q with every side moved outward by d pixels."""
    q = np.asarray(q, float); c = q.mean(0); lines = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        t = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array([t[1], -t[0]])
        if n @ (p0 - c) < 0:
            n = -n
        lines.append((p0 + d * n, t))
    out = []
    for i in range(4):
        (a, u), (b, v) = lines[i - 1], lines[i]
        s = np.linalg.solve(np.c_[u, -v], b - a)
        out.append(a + s[0] * u)
    return np.float32(out)


def pattern(kind, wr, hr, seed, grey=False):
    """A document: paper with a plain margin (5%) and inside it coloured blocks (card) or paragraphs of dark words
    in some cells of a 4 x 6 grid (the layout differs from one document to another, as on real ones)."""
    rng = np.random.default_rng(seed)
    img = np.empty((hr, wr, 3), np.float32); img[:] = PAPER
    mx, my = int(0.05 * wr), int(0.05 * hr)
    if kind == "card":
        g = rng.integers(20, 235, (6, 8, 3)).astype(np.float32)
        if grey:
            g = np.repeat(g.mean(2, keepdims=True), 3, 2)
        img[my:hr - my, mx:wr - mx] = cv2.resize(g, (wr - 2 * mx, hr - 2 * my), interpolation=cv2.INTER_NEAREST)
    else:
        cw, ch = (wr - 2 * mx) / 4, (hr - 2 * my) / 6
        for cy in range(6):
            for cx in range(4):
                if rng.random() < 0.5:
                    continue
                x0, y0 = int(mx + cx * cw), int(my + cy * ch)
                for y in range(y0 + 2, int(y0 + ch) - 5, 8):
                    x = x0 + 2
                    while x < x0 + cw - 6:
                        L = int(rng.integers(4, 20))
                        img[y:y + 4, x:min(x + L, int(x0 + cw) - 2)] = 40
                        x += L + 4
    return np.clip(img, 0, 255).astype(np.uint8)


def paste(canvas, pat, q):
    """canvas with pat warped onto q (outer edge), and the exact mask of q."""
    hr, wr = pat.shape[:2]
    M = cv2.getPerspectiveTransform(to_rect(wr, hr), np.float32(q))
    a = cv2.warpPerspective(np.full((hr, wr), 255, np.uint8), M, canvas.shape[1::-1], flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255
    layer = cv2.warpPerspective(pat, M, canvas.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpPerspective(np.full((hr, wr), 255, np.uint8), M, canvas.shape[1::-1], flags=cv2.INTER_NEAREST) > 127
    return (canvas * (1 - a) + layer * a).astype(np.uint8), mask


def surface(seed, grey=False):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.stack([c + 10 * np.sin(xx / 53.0 + i) * np.cos(yy / 71.0) for i, c in enumerate(BG)], -1) + rng.normal(0, 2, (H, W, 3))
    if grey:
        img = np.repeat(img.mean(2, keepdims=True), 3, 2)
    return np.clip(img, 0, 255).astype(np.uint8)


def label_of(q):
    return [round(float(v), 6) for v in ((np.asarray(q, float) + 0.5) / [W, H]).ravel()]


def shade(pat, k=0.6):
    """A sharp shadow edge across the document: the part below its diagonal darker."""
    hr, wr = pat.shape[:2]
    yy, xx = np.mgrid[0:hr, 0:wr]
    out = pat.astype(np.float32)
    out[yy * wr > xx * hr * 0.6 + 0.3 * hr * wr] *= k
    return out.astype(np.uint8)


# scene photos: name -> (format, document kind, width, height, tilt, options)
SCENES = {
    "card_good":      (CARD, "card", 230, 140, 6, {}),
    "card_grey":      (CARD, "card", 230, 140, -4, {"grey": True}),          # a black-and-white photo
    "card_hole":      (CARD, "card", 230, 140, 3, {"hole": 0.2}),            # an object on the document: the mask has a hole
    "card_notch":     (CARD, "card", 230, 140, -3, {"notch": 0.04}),         # a finger over one side
    "card_halo2":     (CARD, "card", 230, 140, 5, {"halo": 2.0}),            # the label 2 px inside the document
    "card_halo5":     (CARD, "card", 230, 140, -5, {"halo": 5.0}),
    "card_blur":      (CARD, "card", 230, 140, 4, {"blur": 2.5}),            # a blurred photo
    "card_shadow":    (CARD, "card", 230, 140, -2, {"shadow": True}),        # cards: the light rule does not apply
    "card_52":        (CARD, "card", 220, 150, 52, {}),                      # first corner 1.2 degrees from changing (normalised)
    "card_unordered": (CARD, "card", 230, 140, 8, {"roll": 2}),             # its label starts from another corner
    "receipt_plain":  (receipt(2.0), "text", 120, 240, 3, {}),
    "receipt_shadow": (receipt(2.0), "text", 120, 240, -3, {"shadow": True}),
    "receipt_long":   (receipt(3.0), "text", 96, 288, 2, {}),
    "a4_plain":       (A4, "text", 180, 248, -2, {}),
    "a4_shadow":      (A4, "text", 180, 248, 2, {"shadow": True}),
}
# documents to paste: name -> (format, kind, seed, options); card_good_same is the document of card_good
POOL = {
    "c1": (CARD, "card", 11, {}), "c2": (CARD, "card", 12, {}), "c3": (CARD, "card", 13, {}), "c4": (CARD, "card", 14, {}),
    "c5": (CARD, "card", 15, {}), "g1": (CARD, "card", 16, {"grey": True}), "card_good_same": (CARD, "card", 100, {}),
    "r2a": (receipt(2.0), "text", 21, {}), "r2b": (receipt(2.05), "text", 22, {}), "r3": (receipt(3.0), "text", 23, {}),
    "a1": (A4, "text", 31, {}), "a2": (A4, "text", 32, {}),
}


def build_fixture(root):
    work, pool = os.path.join(root, "work"), os.path.join(root, "pool")
    for d in (os.path.join(work, "photos"), os.path.join(work, "masks"), os.path.join(pool, "docs"), os.path.join(pool, "masks")):
        os.makedirs(d, exist_ok=True)
    cands = []
    for k, (name, (fmt, kind, wr, hr, deg, o)) in enumerate(SCENES.items()):
        pat = pattern(kind, wr, hr, 100 + k)
        if o.get("shadow"):
            pat = shade(pat)
        q = quad(W / 2 + 15, H / 2 - 10, wr, hr, deg)
        img, mask = paste(surface(k, o.get("grey", False)), pat, grow(q, o.get("halo", 0.0)))
        if o.get("grey"):
            img = np.repeat(img.mean(2, keepdims=True), 3, 2).astype(np.uint8)
        if o.get("blur"):
            img = cv2.GaussianBlur(img, (0, 0), o["blur"])
        if o.get("hole"):                                       # a hole in the middle of the mask
            hm = np.zeros((H, W), np.uint8); c = q.mean(0); s = o["hole"]
            cv2.fillPoly(hm, [np.round(c + s * (q - c)).astype(np.int32)], 1)
            mask &= hm == 0
        if o.get("notch"):                                      # a bite into the middle of the top side
            r = o["notch"] * np.sqrt(wr * hr)
            t = q[1] - q[0]; n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
            n = n if n @ (q.mean(0) - q[0]) > 0 else -n
            a, b = q[0] + 0.42 * t, q[0] + 0.58 * t
            nm = np.zeros((H, W), np.uint8)
            cv2.fillPoly(nm, [np.round(np.array([a - 3 * n, b - 3 * n, b + r * n, a + r * n])).astype(np.int32)], 1)
            mask &= nm == 0
        lab = q if not o.get("roll") else np.roll(q, o["roll"], 0)
        cv2.imwrite(os.path.join(work, "photos", name + ".png"), img)
        cv2.imwrite(os.path.join(work, "masks", "docs_" + name + ".png"), mask.astype(np.uint8) * 255)
        cands.append(dict(file=name + ".png", source="fixture_" + name.split("_")[0], width=W, height=H, label=label_of(lab),
                          area=0.1, format=fmt, native=True))
    with open(os.path.join(work, "candidates.json"), "w") as fh:
        json.dump(cands, fh)
    docs = []
    for name, (fmt, kind, seed, o) in POOL.items():
        a = fmt["aspect"]
        wr, hr = (330, int(330 / a)) if kind == "card" else (int(420 / a), 420)
        pat = pattern(kind, wr, hr, seed, o.get("grey", False))
        if name == "card_good_same":
            pat = pattern("card", wr, hr, 100 + list(SCENES).index("card_good"))
        q = quad(W / 2, H / 2, wr * 0.9 if kind == "card" else wr * 0.8, hr * 0.9 if kind == "card" else hr * 0.8, 4)
        img, mask = paste(np.full((H, W, 3), 45, np.uint8), pat, q)
        cv2.imwrite(os.path.join(pool, "docs", name + ".png"), img)
        cv2.imwrite(os.path.join(pool, "masks", "docs_" + name + ".png"), mask.astype(np.uint8) * 255)
        docs.append(dict(file=name + ".png", source="pool_" + name, label=label_of(q), area=0.3, format=fmt))
    with open(os.path.join(pool, "sources.json"), "w") as fh:
        json.dump({"docs": docs, "scenes": []}, fh)
    return work, pool


def run_make(work, pool, out, seed=5, extra=()):
    r = subprocess.run([sys.executable, SCRIPT, "make", work, os.path.join(work, "no_sam.pth"), out, "--pools", pool, "--seed", str(seed), *extra],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    with open(os.path.join(out, "labels.json")) as fh, open(os.path.join(out, "refused.json")) as fr:
        return json.load(fh), json.load(fr)


def digest(d):
    """One hash of the images, labels.json and refused.json of an output folder."""
    h = hashlib.sha256()
    for f in sorted(os.listdir(os.path.join(d, "images"))) + ["labels.json", "refused.json"]:
        with open(os.path.join(d, "images", f) if f.endswith(".jpg") else os.path.join(d, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = os.environ.get("SYNTH_TEST_TMP")
        if base:
            os.makedirs(base, exist_ok=True)
        cls.root = tempfile.mkdtemp(prefix="subst_test_", dir=base)
        cls.work, cls.pool = build_fixture(cls.root)
        cls.out = os.path.join(cls.root, "out")
        cls.labels, cls.refused = run_make(cls.work, cls.pool, cls.out)
        cls.by_scene = collections.defaultdict(list)
        for l in cls.labels:
            cls.by_scene[l["scene"][:-4]].append(l)
        cls.why = {r["file"][:-4]: r["why"] for r in cls.refused}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def image(self, l):
        return cv2.imread(os.path.join(self.out, "images", l["file"]))


class TestOriginal(Fixture):
    """Which originals are used: the mask on the label, the halo, the light on the paper."""

    def test_mask_covers_the_label(self):
        """An object on the document (a hole in the mask: coverage below 98%) refuses the photo."""
        self.assertIn("card_good", list(self.by_scene))
        self.assertNotIn("card_hole", list(self.by_scene), "a document with something on it (mask coverage 96%) was replaced")

    def test_mask_never_inside_the_label_by_more_than_2_percent(self):
        """A bite into one side (4% of sqrt(w x h), coverage still above 98%) refuses the photo."""
        self.assertNotIn("card_notch", list(self.by_scene), "a document with a finger over its side was replaced")

    def test_halo_up_to_3_px_is_filled(self):
        """The document 2 px beyond its label: the strip outside the label shows the surface, not the old paper."""
        ls = self.by_scene.get("card_halo2")
        self.assertTrue(ls, f"refused: {self.why.get('card_halo2')}")
        for l in ls:
            img = cv2.cvtColor(self.image(l), cv2.COLOR_BGR2GRAY).astype(np.float32)
            q = np.array(l["corners"]).reshape(4, 2) * [W, H]
            inside = np.zeros((H * 8, W * 8), np.uint8)                 # distance from the label, 1/8 px grid
            cv2.fillPoly(inside, [np.round(q * 8).astype(np.int32)], 1)
            d = cv2.resize(cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5) / 8.0, (W, H), interpolation=cv2.INTER_AREA)
            ring, far = img[(d >= 1.0) & (d <= 1.8)].mean(), img[(d >= 6) & (d <= 10)].mean()
            self.assertLess(ring, far + 30, f"{l['file']}: strip outside the label {ring:.0f}, surface {far:.0f}")

    def test_halo_above_3_px_refused(self):
        self.assertNotIn("card_halo5", list(self.by_scene))
        self.assertEqual(self.why.get("card_halo5", "")[:4], "halo")

    def test_uneven_light_on_receipts_and_sheets_refused(self):
        self.assertIn("receipt_plain", list(self.by_scene), f"refused: {self.why.get('receipt_plain')}")
        self.assertIn("a4_plain", list(self.by_scene), f"refused: {self.why.get('a4_plain')}")
        self.assertNotIn("receipt_shadow", list(self.by_scene), "a receipt with a shadow edge across was replaced (the edge would vanish)")
        self.assertNotIn("a4_shadow", list(self.by_scene), "a sheet with a shadow edge across was replaced")
        self.assertIn("card_shadow", list(self.by_scene), "the light rule is for receipts and sheets only")


class TestPasted(Fixture):
    """The new document: format, colour, sharpness, physical document, variants."""

    def test_same_physical_format(self):
        bad = [(l["scene"], l["document"]) for l in self.labels if l["document_format"] != l["scene_format"]]
        self.assertEqual(bad, [])
        with open(os.path.join(self.work, "candidates.json")) as fh:
            aspect = {c["file"]: c["format"]["aspect"] for c in json.load(fh)}
        bad = [(l["scene"], l["document"]) for l in self.labels
               if l["scene_format"] == "receipt" and abs(l["document_aspect"] / aspect[l["scene"]] - 1) > 0.12]
        self.assertEqual(bad, [], "receipts of other proportions")

    def test_no_black_and_white_document_on_a_colour_photo(self):
        bad = [(l["scene"], l["document"]) for l in self.labels if l["colour_photo"] and l["document"] == "g1.png"]
        self.assertEqual(bad, [])
        m = module()
        grey = {"file": "g.png", "format": CARD, "grey": True, "rect": (165, 100), "thumb": m.thumb(pattern("card", 165, 100, 7, True))}
        cand = {"file": "x.png", "format": CARD}
        other = m.thumb(pattern("card", 165, 100, 8))
        self.assertFalse(m.compatible(grey, cand, other, colour_photo=True))
        self.assertTrue(m.compatible(grey, cand, other, colour_photo=False), "on a black-and-white photo it may be used")

    def test_pasted_edge_at_most_sigma_1(self):
        """The edge of the original measured blurred (sigma 2.5): the pasted document is blurred at most sigma 1.0."""
        m = module()
        ls = self.by_scene.get("card_blur")
        self.assertTrue(ls, f"refused: {self.why.get('card_blur')}")
        self.assertGreater(ls[0]["edge_sigma"], 2.0)
        self.assertTrue(all(l["paste_sigma"] <= 1.0 for l in ls), [l["paste_sigma"] for l in ls])
        canvas = np.full((300, 400, 3), 60, np.uint8)            # on its own: the edge as pasted, measured
        d = {"flat": pattern("card", 330, 200, 3), "alpha": np.full((200, 330), 255, np.uint8), "paper": np.array(PAPER, float)}
        q = quad(200, 150, 230, 140, 5).astype(float) + 0.5
        out = m.compose(canvas, d, q, np.array(PAPER, float), np.full((140, 230, 3), PAPER, np.uint8), 2.5)
        s = m.edge_sigma(out, q - 0.5)
        self.assertLessEqual(s, 1.3, f"pasted edge sigma {s:.2f} (1.0 pasted, measured with the warp and the blur of the layer)")

    def test_never_the_same_physical_document(self):
        self.assertNotIn("card_good_same.png", [l["document"] for l in self.by_scene["card_good"]])

    def test_variants_per_photo(self):
        n = {k: len(v) for k, v in self.by_scene.items()}
        self.assertEqual(n.get("card_good"), 3, n)
        self.assertEqual(n.get("receipt_plain"), 2, n)           # r2a and r2b fit
        self.assertEqual(n.get("receipt_long"), 1, n)            # only r3 fits
        self.assertEqual(n.get("a4_plain"), 1, n)
        for k, v in self.by_scene.items():
            self.assertEqual(len({l["document_group"] for l in v}), len(v), f"{k}: one physical document twice")


class TestVariantsOption(Fixture):
    """--variants: more images per photo for the formats named; without it, or with the same numbers, nothing changes."""

    def test_more_variants_for_the_format_named(self):
        labels, _ = run_make(self.work, self.pool, os.path.join(self.root, "out_v10"), extra=["--variants", "card=10"])
        by = collections.defaultdict(list)
        for l in labels:
            by[l["scene"][:-4]].append(l)
        n = {k: len(v) for k, v in by.items()}
        self.assertEqual(n.get("card_good"), 5, n)                 # c1-c5: all the colour cards that are not its own document
        self.assertEqual(n.get("receipt_plain"), 2, n)             # the formats not named keep their numbers
        self.assertEqual(n.get("receipt_long"), 1, n)
        self.assertEqual(n.get("a4_plain"), 1, n)
        for k, v in by.items():
            self.assertEqual(len({l["document_group"] for l in v}), len(v), f"{k}: one physical document twice")
            self.assertGreaterEqual(len(v), len(self.by_scene[k]), k)
        self.assertEqual(set(by), set(self.by_scene))              # the same photos are used or refused

    def test_a_lower_count_too(self):
        labels, _ = run_make(self.work, self.pool, os.path.join(self.root, "out_v2"), extra=["--variants", "card=2,receipt=1"])
        n = collections.Counter(l["scene"][:-4] for l in labels)
        self.assertEqual((n["card_good"], n["receipt_plain"]), (2, 1))

    def test_the_default_counts_give_the_same_bytes(self):
        out = os.path.join(self.root, "out_v3")
        run_make(self.work, self.pool, out, extra=["--variants", "card=3"])
        self.assertEqual(digest(out), digest(self.out))

    def test_bad_values_refused(self):
        for bad in ("card=0", "card", "card=x", "passport=2", "card=3,,a4=2"):
            r = subprocess.run([sys.executable, SCRIPT, "make", self.work, "no_sam.pth", os.path.join(self.root, "out_bad"),
                                "--pools", self.pool, "--variants", bad], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, bad)
            self.assertIn("--variants", r.stderr + r.stdout, bad)


class TestLabel(Fixture):
    """The label: the original quadrilateral, corners in the convention, with a margin."""

    def test_corner_convention_with_margin(self):
        from make_synthetic import first_corner_margin
        bad = []
        for l in self.labels:
            q = np.array(l["corners"]).reshape(4, 2)
            area2 = sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4))
            if int(np.argmin(q.sum(1))) != 0 or area2 <= 0 or first_corner_margin(q) < 10.0:
                bad.append((l["file"], l["scene"], round(first_corner_margin(q), 2)))
        self.assertEqual(bad, [])
        self.assertNotIn("card_52", list(self.by_scene))
        self.assertEqual(self.why.get("card_52"), "corner order margin")

    def test_label_is_the_original_permuted(self):
        self.assertIn("card_unordered", list(self.by_scene))
        for l in self.labels:
            o = np.array(l["original_label"]).reshape(4, 2)
            np.testing.assert_allclose(np.array(l["corners"]).reshape(4, 2), o[l["label_permutation"]], atol=1e-6)
        self.assertEqual(self.by_scene["card_unordered"][0]["label_permutation"], [2, 3, 0, 1])


class TestRepeatable(Fixture):
    def test_same_seed_same_bytes(self):
        out2 = os.path.join(self.root, "out_again")
        run_make(self.work, self.pool, out2)
        self.assertEqual(digest(self.out), digest(out2))


    def test_drop_list(self):
        """Pool photos named in --drop are never pasted."""
        drop = os.path.join(self.root, "drop.txt")
        with open(drop, "w") as fh:
            fh.write("# mirrored\nc1.png\nr2b.png\n")
        out = os.path.join(self.root, "out_drop")
        r = subprocess.run([sys.executable, SCRIPT, "make", self.work, "no_sam.pth", out, "--pools", self.pool, "--drop", drop],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(out, "labels.json")) as fh:
            used = {l["document"] for l in json.load(fh)}
        self.assertFalse(used & {"c1.png", "r2b.png"})
        self.assertIn("c2.png", used)


class TestUnits(unittest.TestCase):
    def test_new_label(self):
        m = module()
        o = np.array([[0.6, 0.6], [0.2, 0.6], [0.2, 0.2], [0.6, 0.2]])      # counter-clockwise from the bottom right
        q, perm = m.new_label(o)
        np.testing.assert_allclose(q, [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]])
        self.assertEqual(perm, [2, 3, 0, 1])

    def test_paste_sigma(self):
        m = module()
        self.assertEqual(m.paste_sigma(2.34), 1.0)
        self.assertEqual(m.paste_sigma(0.1), 0.4)
        self.assertEqual(m.paste_sigma(None), 0.6)


if __name__ == "__main__":
    unittest.main()
