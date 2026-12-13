"""Tests of make_synthetic.py (and physical.py) on a small fixture built here (no HQ-SAM: the masks are put in its cache).

The black-box tests run the generator as a script, so they can be run against any version of it:
  SYNTH_SCRIPT=<path of make_synthetic.py> python -m unittest ...
The fixture carries the fields of both scene formats (an older generator read "file" as the scene crop and
"box"/"paper_rgb"; the current one reads the whole photo, its label and the format of its reference document).
Temporary folders go under $SYNTH_TEST_TMP when it is set.

  python -m unittest discover -s synth/tests -v        (python with OpenCV and NumPy; torch only for an old script)
"""
import collections, hashlib, json, os, shutil, subprocess, sys, tempfile, unittest
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.environ.get("SYNTH_SCRIPT", os.path.join(HERE, "..", "make_synthetic.py"))
sys.path.insert(0, os.path.join(HERE, ".."))

A4 = {"name": "a4", "area": [60000.0, 62500.0], "aspect": 1.38}
CARD = {"name": "card", "area": [4450.0, 5050.0], "aspect": 1.65}
REF_PX = (200, 276)                      # the A4 reference of every scene photo, pixels (w, h): 200 x 276 = 55200 px^2
N_IMAGES, N_EMPTY = 40, 4


def script_module():
    """The generator under test (SYNTH_SCRIPT), imported as a module."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("synth_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cv(corners, w, h):
    """Normalised label (edge coordinates) -> OpenCV pixel coordinates."""
    return np.asarray(corners, float).reshape(4, 2) * [w, h] - 0.5


def polygon_area(q):
    q = np.asarray(q, float).reshape(-1, 2)
    return 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1))))


def keyboard_pixels(img):
    """The keys of the fixture's keyboard: saturated blue."""
    b, g, r = (img[..., k].astype(int) for k in range(3))
    return (b > 150) & (g < 90) & (r < 90)


def reference_pixels(img):
    """The fixture's reference sheet: saturated magenta."""
    b, g, r = (img[..., k].astype(int) for k in range(3))
    return (b > 170) & (r > 170) & (g < 90)


def build_fixture(root):
    """Scene photos (4 sources: desk 6 photos, table 2, floor 1, bench 1): a smooth coloured surface, an A4 reference
    sheet (magenta, REF_PX pixels, frontal) and, on the desk and the table, a keyboard (blue keys, dark gaps).
    Documents: a sheet (paper 225, text away from the edges) on a dark background, with its exact label, as cards;
    their masks, already in the cache:
      good  : the exact sheet;
      loose : misses a strip 1.5% of the width along the left side (the paper does reach the label there);
      slight: misses 1.6 px (0.25% of the height) along the top side;
    good, loose and slight are the same photo (one physical document under three names, as the dataset has);
      other : a different sheet (a dark block and columns), exact mask."""
    rng = np.random.default_rng(0)
    for sub in ("scenes", "docs", "masks"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    src = {"scenes": [], "docs": []}
    kinds = [("fixture_desk", 6, True), ("fixture_table", 2, True), ("fixture_floor", 1, False), ("fixture_bench", 1, False)]
    k = 0
    for source, n, keyboard in kinds:
        for j in range(n):
            w, h = (900, 700) if k % 3 else (700, 900)
            bgr = ((70, 110, 150), (120, 100, 80), (90, 130, 100), (110, 120, 130))[k % 4]
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            img = np.stack([c + 12 * np.sin(xx / 97.0 + i) * np.cos(yy / 131.0) for i, c in enumerate(bgr)], -1)
            img += rng.normal(0, 2, img.shape)
            rx, ry = (60 + 37 * k) % (w - REF_PX[0] - 60), 50 + (23 * k) % 80
            img[ry:ry + REF_PX[1], rx:rx + REF_PX[0]] = (235, 60, 235)
            if keyboard:                                     # a keyboard on the right half, below the reference
                kx0, ky0 = w // 2 + 20, h // 2
                img[ky0:ky0 + 200, kx0:kx0 + 300] = (25, 25, 25)
                for y in range(ky0 + 6, ky0 + 190, 32):
                    for x in range(kx0 + 6, kx0 + 290, 32):
                        img[y:y + 26, x:x + 26] = (210, 40, 40)
            name = f"{source}_{j:06d}.jpg"
            cv2.imwrite(os.path.join(root, "scenes", name), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
            label = [rx / w, ry / h, (rx + REF_PX[0]) / w, ry / h, (rx + REF_PX[0]) / w, (ry + REF_PX[1]) / h, rx / w, (ry + REF_PX[1]) / h]
            src["scenes"].append({"file": name, "photo": name, "source": source, "width": w, "height": h,
                                  "label": [round(v, 6) for v in label], "ref": A4, "paper_rgb": [200.0, 200.0, 200.0],
                                  "box": [0, 0, w, h]})
            k += 1
    wr, hr = 500, 650
    sheet = np.full((hr, wr, 3), 225, np.uint8)
    for y in range(int(0.15 * hr), int(0.85 * hr), 22):
        cv2.line(sheet, (int(0.15 * wr), y), (int(0.85 * wr), y), (60, 60, 60), 3)
    W, H = 1000, 900
    lab = np.float32([[230, 140], [760, 170], [740, 820], [210, 790]])          # OpenCV coordinates
    M = cv2.getPerspectiveTransform(np.float32([[-0.5, -0.5], [wr - 0.5, -0.5], [wr - 0.5, hr - 0.5], [-0.5, hr - 0.5]]), lab)
    photo_bg = np.full((H, W, 3), 40, np.uint8)
    a = cv2.warpPerspective(np.full((hr, wr), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255
    photo = (photo_bg * (1 - a) + cv2.warpPerspective(sheet, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * a).astype(np.uint8)
    sheet2 = np.full((hr, wr, 3), 225, np.uint8)
    cv2.rectangle(sheet2, (int(0.2 * wr), int(0.15 * hr)), (int(0.8 * wr), int(0.4 * hr)), (50, 50, 50), -1)
    for x in range(int(0.15 * wr), int(0.85 * wr), 30):
        cv2.line(sheet2, (x, int(0.5 * hr)), (x, int(0.85 * hr)), (60, 60, 60), 4)
    photo2 = (photo_bg * (1 - a) + cv2.warpPerspective(sheet2, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * a).astype(np.uint8)

    def mask_of(left=0.0, top=0.0):
        r = np.ones((hr, wr), np.uint8) * 255
        r[:, :int(round(left * wr))] = 0
        r[:int(round(top * hr)), :] = 0
        return (cv2.warpPerspective(r, M, (W, H), flags=cv2.INTER_NEAREST) > 127).astype(np.uint8)

    for name, mask, img in (("good", mask_of(), photo), ("loose", mask_of(left=0.015), photo), ("slight", mask_of(top=0.0025), photo),
                            ("other", mask_of(), photo2)):
        cv2.imwrite(os.path.join(root, "docs", name + ".png"), img)
        cv2.imwrite(os.path.join(root, "masks", "docs_" + name + ".png"), mask * 255)
        src["docs"].append({"file": name + ".png", "source": "fixture_" + name, "label": [round(float(v), 6) for v in ((lab + 0.5) / [W, H]).ravel()],
                            "area": 0.4, "format": CARD})
    with open(os.path.join(root, "sources.json"), "w") as fh:
        json.dump(src, fh)


def run_generator(work, out, n, seed, *extra):
    r = subprocess.run([sys.executable, SCRIPT, work, os.path.join(work, "no_sam.pth"), out, str(n), str(seed), *map(str, extra)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    with open(os.path.join(out, "labels.json")) as fh:
        return json.load(fh)


def visible_edge_offsets(img, corners):
    """Per side of the label, where the visible edge of the document lies (pixels of the image, positive = inside
    the label): median over 15 positions between 20% and 80% of the side of the mid-level crossing of the
    luminance profile across the side."""
    h, w = img.shape[:2]
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    q = _cv(corners, w, h); c = q.mean(0); out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        u = (b - a) / np.hypot(*(b - a)); n = np.array([-u[1], u[0]])
        if np.dot(c - (a + b) / 2, n) < 0:
            n = -n
        s = np.arange(-6, 6.0001, 0.1); offs = []
        for t in np.linspace(0.2, 0.8, 15):
            xy = (a + t * (b - a))[None] + s[:, None] * n[None]
            if xy.min() < 0 or (xy[:, 0] > w - 1).any() or (xy[:, 1] > h - 1).any():
                continue                                    # the profile leaves the frame: the frame border is not the document's edge
            prof = cv2.remap(lum, xy[:, :1].astype(np.float32), xy[:, 1:].astype(np.float32), cv2.INTER_LINEAR).ravel()
            lo, hi = np.median(prof[s < -3]), np.median(prof[s > 3])
            if abs(hi - lo) < 30:
                continue
            mid = (lo + hi) / 2
            sgn = np.sign(prof - mid)
            k = np.flatnonzero(sgn[:-1] != sgn[1:])
            if len(k):
                j = k[np.argmin(np.abs(s[k]))]
                offs.append(s[j] + (mid - prof[j]) / (prof[j + 1] - prof[j]) * 0.1)
        out.append(float(np.median(offs)) if len(offs) >= 8 else None)
    return out


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = os.environ.get("SYNTH_TEST_TMP")
        if base:
            os.makedirs(base, exist_ok=True)
        cls.root = tempfile.mkdtemp(prefix="synth_test_", dir=base)
        cls.work = os.path.join(cls.root, "work")
        build_fixture(cls.work)
        cls.out = os.path.join(cls.root, "out")
        cls.labels = run_generator(cls.work, cls.out, N_IMAGES, 5, "--empty", N_EMPTY, "--scene_uses", 20)   # an older script ignores the option
        cls.docs = [l for l in cls.labels if l["corners"] is not None]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def image(self, l):
        return cv2.imread(os.path.join(self.out, "images", l["file"]))


class TestCornerOrder(Fixture):
    """D8: the labels follow the convention of the real labels in NORMALISED coordinates, with a margin."""

    def test_first_corner_is_argmin_x_plus_y_normalised_and_clockwise(self):
        from make_synthetic import first_corner_margin
        bad = []
        for l in self.docs:
            q = np.array(l["corners"]).reshape(4, 2)
            area2 = sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4))
            if int(np.argmin(q.sum(1))) != 0 or area2 <= 0 or first_corner_margin(q) < 10.0:
                bad.append((l["file"], int(np.argmin(q.sum(1))), round(first_corner_margin(q), 2)))
        n_first = sum(b[1] != 0 for b in bad)
        self.assertEqual(bad, [], f"{len(bad)} labels break the order convention ({n_first} start from another corner); (file, argmin, margin): {bad[:6]}")


class TestVisibleEdge(Fixture):
    """D9: the visible edge of every pasted document lies on its label, and a mask that misses a strip of
    the document is not accepted."""

    def test_visible_edge_on_label(self):
        worst = []
        for l in self.docs:
            offs = [o for o in visible_edge_offsets(self.image(l), l["corners"]) if o is not None]
            self.assertGreaterEqual(len(offs), 3, l["file"])
            worst.append((max(abs(o) for o in offs), l["file"], l.get("document")))
        worst.sort(reverse=True)
        print(f"\n  visible edge vs label, worst |offset| per image (px): max {worst[0][0]:.3f}, median {worst[len(worst) // 2][0]:.3f}; worst: {worst[:3]}")
        self.assertLess(worst[0][0], 0.5, f"visible edge off the label by more than 0.5 px: {worst[:5]}")

    def test_physical_document_drawn_once_per_round(self):
        """good and slight are one physical document: it must not take twice the images of other."""
        used = [l["document"] for l in self.docs]
        same, other = sum(u in ("good.png", "slight.png") for u in used), used.count("other.png")
        self.assertLessEqual(abs(same - other), 1, f"good+slight {same}, other {other}")

    def test_loose_mask_rejected(self):
        used = {l.get("document") for l in self.docs}
        self.assertNotIn("loose.png", used)
        self.assertIn("good.png", used)


class TestPhysicalScale(Fixture):
    """Defect 1: a document is pasted at the size its physical format has at the scale of the scene photo, given by
    the reference document of that photo (an A4 sheet of 55,200 px^2 here: a card of 4450..5050 mm^2 covers
    55,200 x 4450..5050 / 61,237 = 4,011..4,552 px^2 of the photo, about 1/13 of the sheet)."""

    def test_pasted_area_follows_the_reference(self):
        ref_px, ref_mm = REF_PX[0] * REF_PX[1], float(np.sqrt(A4["area"][0] * A4["area"][1]))
        lo, hi = ref_px * CARD["area"][0] / ref_mm, ref_px * CARD["area"][1] / ref_mm
        bad = []
        for l in self.docs:
            win = l.get("window")
            f = (l["width"] / win[2]) * (l["height"] / win[3]) if win else 1.0      # output pixels per photo pixel (area)
            a = polygon_area(np.array(l["corners"]).reshape(4, 2) * [l["width"], l["height"]]) / f
            if not 0.98 * lo <= a <= 1.02 * hi:
                bad.append((l["file"], round(a), round(a / (0.5 * (lo + hi)), 2)))
        self.assertEqual(bad, [], f"{len(bad)}/{len(self.docs)} documents not at the scale of their scene "
                                  f"(expected {lo:.0f}..{hi:.0f} px^2 of the photo); (file, px^2, ratio): {bad[:6]}")

    def test_reference_document_never_in_the_frame(self):
        """The window never shows the reference document, which has no label (with a document or without)."""
        seen = [(l["file"], int(reference_pixels(self.image(l)).sum())) for l in self.labels]
        seen = [s for s in seen if s[1] > 0]
        self.assertEqual(seen, [], f"{len(seen)}/{len(self.labels)} images show the unlabelled reference document: {seen[:6]}")


class TestFreeFlatPlace(Fixture):
    """Defect 2: a document lies on a free, flat part of the surface: never on or against the keyboard."""

    def test_no_object_around_the_document(self):
        bad = []
        for l in self.docs:
            img = self.image(l)
            h, w = img.shape[:2]
            q = np.round(_cv(l["corners"], w, h)).astype(np.int32)
            inner, outer = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
            cv2.fillPoly(inner, [q], 1)
            cv2.fillPoly(outer, [q], 1)
            inner = cv2.dilate(inner, np.ones((5, 5), np.uint8))
            outer = cv2.dilate(outer, np.ones((17, 17), np.uint8))
            n = int((keyboard_pixels(img) & (outer > 0) & (inner == 0)).sum())
            if n:
                bad.append((l["file"], n))
        self.assertEqual(bad, [], f"{len(bad)}/{len(self.docs)} documents lie on or against the keyboard (keyboard pixels within 8 px): {bad[:6]}")


class TestSceneVariety(Fixture):
    """Defect 3: no scene source dominates. The desk has 6 photos, the table 2, the floor and the bench 1 each:
    sources are taken in turn, so each gives about a quarter of the images and none more than 30%."""

    def test_sources_take_turns(self):
        c = collections.Counter(l.get("scene_source") for l in self.labels)
        share = {s: round(n / len(self.labels), 3) for s, n in c.items()}
        self.assertEqual(len(c), 4, share)
        self.assertLessEqual(max(share.values()), 0.30 + 1.0 / len(self.labels), share)
        self.assertGreaterEqual(min(share.values()), 0.15, share)


class TestPhysical(unittest.TestCase):
    """Formats of the documents (physical.py)."""

    def test_formats(self):
        import physical as P
        card = np.array([[100, 100], [265, 100], [265, 200], [100, 200]], float)             # 1.65
        passport = np.array([[100, 100], [242, 100], [242, 200], [100, 200]], float)         # 1.42
        a4 = np.array([[100, 100], [241, 100], [241, 300], [100, 300]], float)               # 1.42 portrait
        receipt = np.array([[100, 100], [180, 100], [180, 300], [100, 300]], float)          # 2.5
        self.assertEqual(P.document_format("card_4_class", card, 768, 432)["name"], "card")
        self.assertEqual(P.document_format("midv500", card, 1080, 1920)["name"], "card")
        self.assertEqual(P.document_format("midv500", passport, 1080, 1920)["name"], "passport_page")
        self.assertEqual(P.document_format("bienban", a4, 675, 900)["name"], "a4")
        r = P.document_format("receipt_detection", receipt, 768, 1024)
        self.assertEqual(r["name"], "receipt")
        np.testing.assert_allclose(r["area"], (70 * 70 * 2.5, 80 * 80 * 2.5))
        self.assertIsNone(P.document_format("receipt_occam", receipt, 640, 640))              # stretched photo: no proportions
        self.assertIsNone(P.document_format("business_cards_n3hbf", np.array([[0, 0], [105, 0], [105, 100], [0, 100]], float), 640, 640))
        self.assertIsNone(P.document_format("book_book_reader", a4, 640, 640))                 # books: any size
        self.assertIsNone(P.reference("business_cards_n3hbf", card, 640, 640))                 # a stretched photo has no single scale
        self.assertEqual(P.reference("idcard_final_polygon", card, 800, 800)["name"], "card")


class TestGenerator(unittest.TestCase):
    """Units of the generator."""

    def test_canonical_uses_normalised_coordinates(self):
        from make_synthetic import canonical
        W, H = 1000, 400                                    # a wide frame: pixel and normalised argmin(x + y) differ
        px = np.array([[560, 20], [800, 180], [540, 380], [300, 200]], float)
        self.assertEqual(int(np.argmin(px.sum(1))), 3)
        q = canonical(px / [W, H])
        np.testing.assert_allclose(q, px / [W, H])          # first = (560, 20), then clockwise

    def test_first_corner_margin(self):
        from make_synthetic import first_corner_margin
        sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        self.assertAlmostEqual(first_corner_margin(sq), 45.0, places=6)
        for deg in (5, 20, 40):
            a = np.radians(deg); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            q = sq @ R.T
            k = int(np.argmin(q.sum(1)))
            self.assertAlmostEqual(first_corner_margin(np.roll(q, -k, 0)), 45.0 - deg, places=6)

    def test_edge_agreement(self):
        m = script_module(); accepted, edge_agreement, to_rect = m.accepted, m.edge_agreement, m.to_rect
        wr, hr = 400, 300
        lab = to_rect(wr, hr, 50)                           # axis-aligned label inside a 500 x 400 image
        mask = np.zeros((400, 500), np.uint8); mask[50:350, 50:450] = 1
        e = edge_agreement(mask, lab)
        self.assertEqual(e["coverage"], 1.0)
        self.assertEqual(max(e["inset"]), 0.0); self.assertEqual(max(e["outset"]), 0.0)
        mask[50:350, 50:58] = 0                             # 8 px missing on the left
        e = edge_agreement(mask, lab)
        self.assertAlmostEqual(e["inset"][3], 8 / np.sqrt(wr * hr), places=4)
        self.assertEqual(e["inset"][:3], [0.0, 0.0, 0.0])
        thin = np.zeros((400, 500), np.uint8); thin[50:350, 52:450] = 1   # 2 px missing: coverage 0.995, inset 0.0058
        t = edge_agreement(thin, lab)
        self.assertIs(accepted(t), False)                   # a plain bool, rejected on the inset alone
        json.dumps(dict(t, accepted=accepted(t)))           # documents.json must be writable
        mask[40:50, 50:450] = 1                             # 10 px beyond the top
        self.assertAlmostEqual(edge_agreement(mask, lab)["outset"][0], 10 / hr, places=4)

    def test_alpha_is_the_label_rectangle_but_corners_follow_the_mask(self):
        from make_synthetic import document_alpha
        m = np.full((200, 300), 255, np.uint8)
        m[:, :3] = 0                                        # mask short of the label on the left
        m[100:110, 100:110] = 0                             # a hole
        cv2.circle(m, (0, 0), 1, 0, -1)
        m[:12, :12] = 0; cv2.circle(m, (12, 12), 12, 255, -1)   # rounded top-left corner
        a = document_alpha(m)
        self.assertTrue((a[25:175, :] == 255).all())        # sides: the label itself
        self.assertTrue((a[100:110, 100:110] == 255).all())  # no hole
        self.assertEqual(a[0, 0], 0)                        # the rounded corner is kept

    def test_pose_keeps_the_document_upright(self):
        """Hand-held photo: the top side of the document (q[0] -> q[1]) stays within 45 degrees of horizontal,
        most within 30 (no quarter turns, no uniform rotation), also on an oblique plane."""
        m = script_module()
        sc = {"width": 1600, "height": 1200, "ref": A4,
              "label": [0.40, 0.30, 0.55, 0.30, 0.58, 0.52, 0.37, 0.52]}            # a sheet seen at an angle
        geo = m.scene_geometry(sc)
        busy = np.zeros((geo["gh"], geo["gw"]), bool)
        surface = m.surface_cells(busy, geo["forbid"])
        d = {"format": CARD, "rect": (165, 100)}
        rng = np.random.default_rng(3); angles, why = [], collections.Counter()
        for i in range(300):
            p = m.place_document(geo, busy, surface, d, i % 2 == 0, rng, why)
            if p is not None:
                q = p[0]
                angles.append(abs(np.degrees(np.arctan2(*(q[1] - q[0])[::-1]))))
        angles = np.array(angles)
        self.assertGreater(len(angles), 250, dict(why))
        self.assertLessEqual(angles.max(), 45.0, f"{(angles > 45).sum()} documents turned beyond 45 degrees")
        self.assertGreater((angles <= 30).mean(), 0.9)

    def test_coloured_paper_of_the_scene_does_not_tint_the_document(self):
        """The paper of a scene photo can be a pink card: a white sheet pasted there takes its brightness
        and at most a mild cast, not its colour."""
        compose = script_module().compose
        scene = np.zeros((300, 400, 3), np.uint8); scene[..., 0], scene[..., 1], scene[..., 2] = 90, 110, 140
        sc = {"paper": np.array([187.0, 189.0, 250.0])}                      # BGR of a pink card
        d = {"flat": np.full((200, 150, 3), 225, np.uint8), "alpha": np.full((200, 150), 255, np.uint8), "paper": np.array([225.0, 225.0, 225.0])}
        q = np.array([[100, 50], [250, 50], [250, 250], [100, 250]], float)
        out = compose(scene, sc, d, q, np.random.default_rng(0))
        c = out[120:180, 140:210].reshape(-1, 3).mean(0)
        self.assertLess(c.max() / c.min(), 1.2, f"pasted white sheet became {c.round(1)} (BGR)")

    def test_flat_bands_are_cut_off_the_scene_photo(self):
        """Some sources add black or white bars around the photo (id_detections, documento): a window there would be
        a flat fill, not a scene. content_box finds the photo inside them."""
        content_box = script_module().content_box
        rng = np.random.default_rng(0)
        img = np.zeros((400, 300, 3), np.uint8)
        img[60:330, 25:300] = rng.integers(40, 200, (270, 275, 3))          # the photo, black bars above, below, left
        img[:, :10] = 255                                                   # a white bar on the left edge
        self.assertEqual(content_box(img), (25, 60, 300, 330))
        photo = rng.integers(0, 255, (200, 300, 3)).astype(np.uint8)
        self.assertEqual(content_box(photo), (0, 0, 300, 200))

    def test_same_document_groups_never_span_formats(self):
        """Groups are connected components of 'looks the same': chains of similar thumbnails merged cards, receipts
        and A4 sheets into one physical document (train v2.1: a group of 102 photos, 61 cards, 31 receipts, 10 sheets).
        One physical document has one format."""
        m = script_module()
        rng = np.random.default_rng(0)
        base = rng.integers(0, 255, (60, 90, 3)).astype(np.uint8)
        fmt = {"card": dict(CARD), "receipt": {"name": "receipt", "area": [11000.0, 14000.0], "aspect": 2.5}}
        docs = [{"flat": base, "format": fmt["card"]}, {"flat": base.copy(), "format": fmt["card"]},
                {"flat": base.copy(), "format": fmt["receipt"]}]
        self.assertEqual(m.same_document_groups(docs), [[0, 1], [2]])

    def test_plan(self):
        from make_synthetic import plan
        p = plan(600, 100, np.random.default_rng(1))
        docs = [x for x in p if x[0] == "doc"]
        self.assertEqual(len(p), 700)
        self.assertEqual(len(docs), 600)
        self.assertEqual(sum(x[1] for x in docs), 240)


class TestOutput(Fixture):
    """Composition and repeatability of a run of the generator."""

    def test_composition(self):
        self.assertEqual(len(self.docs), N_IMAGES - N_EMPTY)
        self.assertEqual(sum(l["corners"] is None for l in self.labels), N_EMPTY)
        self.assertTrue(all("area" in l for l in self.labels), "pack_synthetic.py reads the area of every image, empty ones too")
        for l in self.docs:
            q = np.array(l["corners"])
            self.assertTrue((q > 0).all() and (q < 1).all(), l["file"])
            self.assertTrue(0.02 <= l["area"] <= 0.20 + 1e-6, (l["file"], l["area"]))
            self.assertLessEqual(abs(l["tilt"]), 45.0)
            if l["near_edge"]:
                self.assertTrue(0 < l["border"] < 0.05, l["file"])
        self.assertGreaterEqual(sum(l["border"] < 0.05 for l in self.docs), len(self.docs) / 3)

    def test_same_seed_same_bytes(self):
        out2 = os.path.join(self.root, "out_again")
        run_generator(self.work, out2, N_IMAGES, 5, "--empty", N_EMPTY, "--scene_uses", 20)

        def digest(d):
            h = hashlib.sha256()
            for f in sorted(os.path.join("images", f) for f in os.listdir(os.path.join(d, "images"))) + ["labels.json"]:
                with open(os.path.join(d, f), "rb") as fh:
                    h.update(fh.read())
            return h.hexdigest()
        self.assertEqual(digest(self.out), digest(out2))


if __name__ == "__main__":
    unittest.main()
