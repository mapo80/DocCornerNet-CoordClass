"""Tests of old_synthetic.py: selection of the candidates (sources resolved to their canonical photo of train.txt by
identical bytes and label, area recomputed from the corners), corner order of v2.1, pack, context box, sheets.
Temporary folders go under $SYNTH_TEST_TMP when it is set.

    python -m unittest discover -s synth/tests -p 'test_old_synthetic.py'
"""
import gzip
import io
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import old_synthetic as osy  # noqa: E402

# A convex quadrilateral in the convention: TL, TR, BR, BL (clockwise on screen, y downwards).
TL, TR, BR, BL = (0.20, 0.10), (0.70, 0.15), (0.75, 0.60), (0.15, 0.55)
CANON = [*TL, *TR, *BR, *BL]


def flat(*pts):
    return [float(v) for p in pts for v in p]


def edges(gt):
    q = [tuple(p) for p in np.asarray(gt, float).reshape(4, 2)]
    return {frozenset((q[i], q[(i + 1) % 4])) for i in range(4)}


def check_v2_1_order_ok(gt):
    """The test of splits/check_v2_1.py, copied: the reference the reordering must satisfy."""
    q = np.asarray(gt, float).reshape(4, 2)
    area2 = sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4))
    return int(np.argmin(q.sum(1))) == 0 and area2 > 0


def tmpdir():
    return tempfile.TemporaryDirectory(dir=os.environ.get("SYNTH_TEST_TMP"))


def square(area, x0=0.1, y0=0.1):
    """A square document of the given area (fraction of the frame), in the convention."""
    s = math.sqrt(area)
    return flat((x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s))


def build_world(root, reals, synths, lists, groups, halo=()):
    """A dataset (folders train/val/test, provenance.jsonl), an extra folder with no synthetic of its own, the lists
    of v2.1 and the relations, under root. reals: [(folder, name, bytes, gt)]; synths: [(name, bytes, gt,
    provenance area, scene_photo, document_photo, label)] in the dataset's train folder; lists: {list: [names]}
    (missing lists are empty); groups: {real name: group}; halo: [(a, b)]. Returns {dataset, extra, splits,
    relations}."""
    p = {k: os.path.join(root, k) for k in ("dataset", "extra", "splits", "relations")}
    for d in p.values():
        os.makedirs(d)
    by_folder = {}
    for folder, name, data, gt in reals:
        by_folder.setdefault(folder, []).append(dict(filename=name, neg=gt is None, bytes=data, gt=gt))
    for name, data, gt, _, _, _, _ in synths:
        by_folder.setdefault("train", []).append(dict(filename=name, neg=gt is None, bytes=data, gt=gt))
    for folder, rows in by_folder.items():
        os.makedirs(os.path.join(p["dataset"], folder))
        write_shard(os.path.join(p["dataset"], folder, "data-00000.parquet"), rows)
    with open(os.path.join(p["dataset"], "provenance.jsonl"), "w") as f:
        for folder, name, _, gt in reals:
            f.write(json.dumps({"split": folder, "filename": name, "label": "original" if gt else "original_none"}) + "\n")
        for name, _, _, area, scene, doc, label in synths:
            f.write(json.dumps({"split": "train", "filename": name, "label": label, "area": area, "scene_photo": scene,
                                "scene_source": "x", "document_photo": doc, "document_source": "y"}) + "\n")
    for k in osy.LISTS:
        with open(os.path.join(p["splits"], f"{k}.txt"), "w") as f:
            f.write("".join(n + "\n" for n in lists.get(k, [])))
    with open(os.path.join(p["splits"], "excluded.tsv"), "w") as f:
        f.write("filename\treason\n" + "".join(f"{n}\tsome reason\n" for n in lists.get("excluded", [])))
    folder_of = {name: folder for folder, name, _, _ in reals}
    with open(os.path.join(p["relations"], "groups.tsv"), "w") as f:
        f.write("split\tfilename\tgroup\tgroup_size\n")
        for n, g in groups.items():
            f.write(f"{folder_of[n]}\t{n}\t{g}\t{sum(v == g for v in groups.values())}\n")
    with gzip.open(os.path.join(p["relations"], "halo.tsv.gz"), "wt") as f:
        f.write("filename_a\tfilename_b\n" + "".join(f"{a}\t{b}\n" for a, b in halo))
    return p


def candidates(paths, out):
    osy.main(["candidates", "--dataset", paths["dataset"], "--extra", paths["extra"], "--splits", paths["splits"],
              "--relations", paths["relations"], "--out", out])
    with open(out) as f:
        return [json.loads(x) for x in f]


class Rules(unittest.TestCase):
    """Which small synthetics of the old generator are taken back, and from which canonical sources."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tmpdir()
        img = lambda k: jpeg(64, 48, (k * 23 % 255, k * 41 % 255, 120))  # noqa: E731  distinct bytes per k
        lab = square(0.3, 0.2, 0.2)
        other = square(0.3, 0.21, 0.2)                                  # one coordinate apart
        reals = [("train", "s.jpg", img(1), lab), ("train", "d.jpg", img(2), lab),
                 ("train", "canon.jpg", img(3), lab), ("train", "copy.jpg", img(3), lab),          # same bytes, same label
                 ("train", "canon2.jpg", img(4), lab), ("train", "relabel.jpg", img(4), other),    # same bytes, other label
                 ("train", "canon3.jpg", img(5), lab), ("val", "nearval.jpg", img(5), lab),        # same bytes, group in val
                 ("val", "v.jpg", img(6), lab),
                 ("train", "canon4.jpg", img(7), lab), ("train", "halo.jpg", img(7), lab),        # same bytes, halo of control
                 ("train", "c.jpg", img(8), lab),
                 ("train", "lone.jpg", img(9), lab),                                              # no copy in train.txt
                 ("test", "t.jpg", img(10), lab)]
        cls.v_bytes = img(6)
        syn = lambda i, scene, doc, area=0.05, prov_area=None, data=None: (  # noqa: E731
            f"synthdoc_{i:06d}.jpg", data or img(100 + i), square(area), area if prov_area is None else prov_area,
            scene, doc, "synthetic_exact")
        synths = [syn(1, "s.jpg", "d.jpg"),
                  syn(2, "copy.jpg", "d.jpg", area=0.03),
                  syn(3, "s.jpg", "relabel.jpg"),
                  syn(4, "nearval.jpg", "d.jpg"),
                  syn(5, "halo.jpg", "d.jpg"),
                  syn(6, "lone.jpg", "d.jpg"),
                  syn(7, "s.jpg", "d.jpg", area=0.09996, prov_area=0.1),     # the rounded area hid it
                  syn(8, "s.jpg", "d.jpg", area=0.12, prov_area=0.05),       # the provenance says small, the corners not
                  syn(9, "s.jpg", "d.jpg", data=cls.v_bytes),                # the bytes of an image of val.txt
                  syn(10, "s.jpg", "copy.jpg"),
                  syn(11, "copy.jpg", "d.jpg", data=img(102))]               # the bytes of synthdoc_000002
        lists = {"train": ["s.jpg", "d.jpg", "canon.jpg", "canon2.jpg", "canon3.jpg", "canon4.jpg"], "val": ["v.jpg"],
                 "control": ["c.jpg"], "test_clean": ["t.jpg"]}
        groups = {"s.jpg": 1, "d.jpg": 2, "canon.jpg": 3, "copy.jpg": 3, "canon2.jpg": 4, "relabel.jpg": 4,
                  "canon3.jpg": 5, "nearval.jpg": 6, "v.jpg": 6, "canon4.jpg": 7, "halo.jpg": 8, "c.jpg": 9,
                  "lone.jpg": 10, "t.jpg": 11}
        cls.paths = build_world(cls.tmp.name, reals, synths, lists, groups, halo=[("c.jpg", "halo.jpg")])
        cls.lines = candidates(cls.paths, os.path.join(cls.tmp.name, "candidati.jsonl"))
        cls.by_name = {x["filename"]: x for x in cls.lines}
        sources = osy.load_sources(cls.paths["dataset"], cls.paths["extra"], cls.paths["splits"], cls.paths["relations"])
        cls.selected, cls.left = osy.select_candidates(osy.read_provenance(os.path.join(cls.paths["dataset"],
                                                                                        "provenance.jsonl")), sources)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_selected(self):
        self.assertEqual([x["filename"] for x in self.lines],
                         [f"synthdoc_{i:06d}.jpg" for i in (1, 2, 7, 10)])
        self.assertEqual([x["filename"] for x in self.selected], [x["filename"] for x in self.lines])

    def test_source_in_train_by_name(self):
        x = self.by_name["synthdoc_000001.jpg"]
        self.assertEqual((x["scene_photo"], x["document_photo"]), ("s.jpg", "d.jpg"))
        self.assertNotIn("scene_photo_original", x)
        self.assertNotIn("document_photo_original", x)

    def test_source_taken_back_by_identical_bytes_and_label(self):
        x = self.by_name["synthdoc_000002.jpg"]
        self.assertEqual((x["scene_photo"], x["scene_photo_original"]), ("canon.jpg", "copy.jpg"))
        self.assertEqual(x["document_photo"], "d.jpg")
        self.assertNotIn("document_photo_original", x)
        y = self.by_name["synthdoc_000010.jpg"]
        self.assertEqual((y["document_photo"], y["document_photo_original"]), ("canon.jpg", "copy.jpg"))
        self.assertNotIn("scene_photo_original", y)

    def test_same_bytes_other_label_is_left_out(self):
        self.assertIn("synthdoc_000003.jpg", self.left)
        self.assertIn("another label", self.left["synthdoc_000003.jpg"])

    def test_source_whose_group_touches_val_is_left_out(self):
        self.assertIn("synthdoc_000004.jpg", self.left)
        self.assertIn("val.txt", self.left["synthdoc_000004.jpg"])

    def test_source_in_the_halo_of_the_control_is_left_out(self):
        self.assertIn("halo of the control", self.left["synthdoc_000005.jpg"])

    def test_source_with_no_copy_in_train_is_left_out(self):
        self.assertIn("no copy", self.left["synthdoc_000006.jpg"])

    def test_area_recomputed_from_the_corners(self):
        x = self.by_name["synthdoc_000007.jpg"]                 # provenance 0.1, corners 0.09996: small
        self.assertLess(x["area"], 0.10)
        self.assertAlmostEqual(x["area"], 0.09996, places=5)
        self.assertAlmostEqual(self.by_name["synthdoc_000002.jpg"]["area"], 0.03, places=5)
        self.assertNotIn("synthdoc_000008.jpg", self.by_name)     # provenance 0.05, corners 0.12: not small
        self.assertNotIn("synthdoc_000008.jpg", self.left)        # not a candidate at all

    def test_synthetic_with_the_bytes_of_another_list_is_left_out(self):
        self.assertIn("val.txt", self.left["synthdoc_000009.jpg"])

    def test_synthetic_with_the_bytes_of_another_candidate_is_left_out(self):
        self.assertIn("another candidate", self.left["synthdoc_000011.jpg"])

    def test_every_small_one_is_selected_or_has_a_reason(self):
        small = {f"synthdoc_{i:06d}.jpg" for i in range(1, 12)} - {"synthdoc_000008.jpg"}
        self.assertEqual({x["filename"] for x in self.selected} | set(self.left), small)
        self.assertFalse({x["filename"] for x in self.selected} & set(self.left))


class Order(unittest.TestCase):
    def test_already_in_convention(self):
        got, changed = osy.to_convention(CANON)
        self.assertEqual(got, CANON)
        self.assertFalse(changed)

    def test_rotations_of_clockwise(self):
        pts = [TL, TR, BR, BL]
        for k in range(1, 4):
            gt = flat(*(pts[k:] + pts[:k]))
            got, changed = osy.to_convention(gt)
            self.assertEqual(got, CANON, k)
            self.assertTrue(changed)

    def test_anticlockwise_all_starts(self):
        anti = [TL, BL, BR, TR]
        for k in range(4):
            gt = flat(*(anti[k:] + anti[:k]))
            self.assertFalse(check_v2_1_order_ok(gt))
            got, changed = osy.to_convention(gt)
            self.assertEqual(got, CANON, k)
            self.assertTrue(changed)

    def test_rotated_document(self):
        # A document turned by 40 degrees: the corner with the smallest x + y is not its "top left" on paper.
        c, a = np.array([0.5, 0.5]), np.radians(40)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        paper = np.array([[-0.2, -0.15], [0.2, -0.15], [0.2, 0.15], [-0.2, 0.15]])  # clockwise on screen
        q = paper @ rot.T + c
        for k in range(4):
            for qq in (np.roll(q, k, 0), np.roll(q[::-1], k, 0)):
                got, _ = osy.to_convention(qq.reshape(8))
                self.assertTrue(check_v2_1_order_ok(got))
                self.assertEqual(int(np.argmin(np.asarray(got).reshape(4, 2).sum(1))), 0)
                self.assertEqual(edges(got), edges(qq.reshape(8)))

    def test_polygon_unchanged_on_random_convex_and_concave(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            # 4 points by increasing angle around a centre, random radii: simple polygons, convex or not.
            ang = np.sort(rng.uniform(0, 2 * np.pi, 4))
            r = rng.uniform(0.05, 0.4, 4)
            q = np.c_[0.5 + r * np.cos(ang), 0.5 + r * np.sin(ang)]
            if rng.random() < 0.5:
                q = q[::-1]
            q = np.roll(q, int(rng.integers(4)), 0)
            if osy.is_self_intersecting(q) or osy.signed_area2(q) == 0:
                continue
            got, changed = osy.to_convention(q.reshape(8))
            self.assertTrue(check_v2_1_order_ok(got))
            self.assertTrue(osy.in_convention(got))
            self.assertEqual(edges(got), edges(q.reshape(8)))          # same sides: same quadrilateral
            self.assertEqual(sorted(got), sorted(q.reshape(8).tolist()))  # same values, only moved
            self.assertEqual(changed, got != q.reshape(8).tolist())

    def test_concave_is_not_reshaped(self):
        # A dart: sorting by angle around the centroid would turn it into another polygon; reversing keeps it.
        dart = [(0.1, 0.1), (0.9, 0.1), (0.5, 0.3), (0.5, 0.9)]
        gt = flat(*dart[::-1])  # anticlockwise
        got, changed = osy.to_convention(gt)
        self.assertTrue(changed)
        self.assertEqual(edges(got), edges(gt))
        self.assertEqual(got, flat(*dart))

    def test_bowtie_and_flat_refused(self):
        with self.assertRaises(ValueError):
            osy.to_convention(flat(TL, BR, TR, BL))
        with self.assertRaises(ValueError):
            osy.to_convention(flat((0.1, 0.1), (0.2, 0.2), (0.3, 0.3), (0.4, 0.4)))

    def test_in_convention_matches_check_v2_1(self):
        rng = np.random.default_rng(1)
        for _ in range(300):
            gt = rng.uniform(0, 1, 8)
            self.assertEqual(osy.in_convention(gt), check_v2_1_order_ok(gt))


def write_shard(path, rows):
    """A shard with the schema of the dataset (image.path is the file name there)."""
    image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    cols = {"image": pa.array([{"bytes": r["bytes"], "path": r["filename"]} for r in rows], image),
            "filename": [r["filename"] for r in rows], "is_negative": [r["neg"] for r in rows]}
    for i, c in enumerate(osy.CORNER_COLUMNS):
        cols[c] = pa.array([None if r["gt"] is None else r["gt"][i] for r in rows], pa.float32())
    pq.write_table(pa.table(cols), path)


def jpeg(w, h, color):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG")
    return buf.getvalue()


# A small quadrilateral in the convention (CANON scaled down: area about 0.04) and the same anticlockwise.
SMALL = [v * 0.4 for v in CANON]
SMALL_ANTI = flat(*[tuple(SMALL[2 * k:2 * k + 2]) for k in (0, 3, 2, 1)])


def simple_world(root, n, gt_of, area_of=lambda i: None, extra_reals=(), source_of=None):
    """n synthetics synthdoc_000000.jpg... with sources s<i>.jpg, d<i>.jpg (real, in train.txt), corners gt_of(i)."""
    reals = [("train", f"{p}{i}.jpg", jpeg(40 + i, 30, (i * 7 % 255, 10 if p == "s" else 200, 30)), CANON)
             for i in range(n) for p in ("s", "d")] + list(extra_reals)
    synths = [(f"synthdoc_{i:06d}.jpg", jpeg(200 + i, 150, (i * 9 % 255, 90, 90)), gt_of(i), area_of(i) or 0.05,
               *(source_of(i) if source_of else (f"s{i}.jpg", f"d{i}.jpg")), "synthetic_exact") for i in range(n)]
    train = [f"{p}{i}.jpg" for i in range(n) for p in ("s", "d")]
    groups = {name: k for k, (_, name, _, _) in enumerate(reals)}
    for _, name, data, gt in extra_reals:                        # a copy is in the group of its canonical
        canon = next(r[1] for r in reals if r[2] == data and r[1] in train)
        groups[name] = groups[canon]
    return build_world(root, reals, synths, {"train": train}, groups), synths


class EndToEnd(unittest.TestCase):
    def test_candidates_pack_and_sheets(self):
        with tmpdir() as tmp:
            # 14 synthetics, every fifth anticlockwise, the last not small by its corners
            paths, _ = simple_world(tmp, 14, lambda i: square(0.2) if i == 13 else SMALL_ANTI if i % 5 == 0 else SMALL)
            q32 = lambda g: [float(np.float32(v)) for v in g]  # noqa: E731  (the parquet stores float32)
            out = os.path.join(tmp, "o", "candidati.jsonl")
            lines = candidates(paths, out)
            self.assertEqual([x["filename"] for x in lines], [f"synthdoc_{i:06d}.jpg" for i in range(13)])
            self.assertEqual([x["riordinato"] for x in lines], [i % 5 == 0 for i in range(13)])
            for x in lines:
                self.assertEqual(x["gt_corretto"], q32(SMALL))
                self.assertEqual(x["gt_originale"], q32(SMALL_ANTI if x["riordinato"] else SMALL))
                self.assertEqual(set(x), {"filename", "area", "scene_photo", "document_photo", "gt_originale",
                                          "gt_corretto", "riordinato"})

            folder = os.path.join(tmp, "extra", "train_oldsynth2")
            osy.main(["pack", "--dataset", paths["dataset"], "--candidates", out, "--out", folder])
            sheets = os.path.join(tmp, "o", "fogli")
            osy.main(["sheets", "--folder", folder, "--out_dir", sheets])
            with open(os.path.join(sheets, "indice.json")) as f:
                index = json.load(f)
            self.assertEqual(list(index), ["foglio_001", "foglio_002"])
            self.assertEqual(index["foglio_001"], [f"trainoldsynthdoc_{i:06d}.jpg" for i in range(12)])
            self.assertEqual(index["foglio_002"], ["trainoldsynthdoc_000012.jpg"])   # the names of the packed rows
            with Image.open(os.path.join(sheets, "foglio_001.jpg")) as img:
                self.assertLessEqual(max(img.size), 2200)
                self.assertEqual(img.format, "JPEG")

    def test_missing_row_is_an_error(self):
        with tmpdir() as tmp:
            write_shard(os.path.join(tmp, "data-00000.parquet"),
                        [dict(filename="a.jpg", neg=False, bytes=jpeg(10, 10, (0, 0, 0)), gt=CANON)])
            with self.assertRaises(ValueError):
                osy.read_rows(tmp, {"a.jpg", "b.jpg"}, ["is_negative"])


class PackAndLists(unittest.TestCase):
    """pack: the folder of extra data with the candidates not packed yet; lists: the variant lists of a reviewed
    folder (verdicts in its provenance, as train_oldsynth)."""

    def setUp(self):
        self.tmp = tmpdir()
        tmp = self.tmp.name
        # synthdoc_000007 has a scene that is a copy (same bytes, same label) of s0.jpg, not in train.txt
        s0 = jpeg(40, 30, (0, 10, 30))
        self.paths, self.synths = simple_world(
            tmp, 8, lambda i: SMALL_ANTI if i % 3 == 0 else SMALL, area_of=lambda i: 0.01 * (i + 1),
            extra_reals=[("train", "s0copy.jpg", s0, CANON)],
            source_of=lambda i: ("s0copy.jpg" if i == 7 else f"s{i}.jpg", f"d{i}.jpg"))
        self.ds = self.paths["dataset"]
        self.cand = os.path.join(tmp, "candidati.jsonl")
        self.lines = candidates(self.paths, self.cand)
        self.extra = os.path.join(tmp, "extra")
        self.out = os.path.join(self.extra, "train_oldsynth2")

    def tearDown(self):
        self.tmp.cleanup()

    def pack(self, cand=None, out=None):
        osy.main(["pack", "--dataset", self.ds, "--candidates", cand or self.cand, "--out", out or self.out])

    def read_folder(self, folder):
        shards = sorted(f for f in os.listdir(folder) if f.endswith(".parquet"))
        got = []
        for s in shards:
            got += pq.ParquetFile(os.path.join(folder, s)).read().to_pylist()
        with open(os.path.join(folder, "provenance.jsonl")) as f:
            prov = [json.loads(x) for x in f]
        with open(os.path.join(folder, "names.txt")) as f:
            names = f.read()
        return shards, got, prov, names

    def write_candidates(self, path, lines):
        with open(path, "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in lines)

    def test_pack(self):
        shard_bytes = osy.SHARD_BYTES
        osy.SHARD_BYTES = sum(len(s[1]) for s in self.synths) // 4 + 1                   # 4 shards of about 2 images
        try:
            self.pack()
        finally:
            osy.SHARD_BYTES = shard_bytes
        shards, got, prov, names_txt = self.read_folder(self.out)
        self.assertEqual(shards, [f"data-{k:05d}.parquet" for k in range(4)])
        ref = pq.read_schema(os.path.join(self.ds, "train", "data-00000.parquet"))
        sizes = []
        for s in shards:
            pf = pq.ParquetFile(os.path.join(self.out, s))
            self.assertTrue(pf.schema_arrow.equals(ref, check_metadata=True))
            self.assertEqual(pf.metadata.num_row_groups, 1)
            sizes.append(pf.metadata.num_rows)
        self.assertLessEqual(max(sizes) - min(sizes), 1)                     # rows spread evenly over the shards
        names = [f"trainoldsynthdoc_{i:06d}.jpg" for i in range(8)]
        self.assertEqual([r["filename"] for r in got], names)
        for r, c, src in zip(got, self.lines, self.synths):
            self.assertEqual(r["image"]["bytes"], src[1])                     # the very bytes of the dataset
            self.assertEqual(r["image"]["path"], r["filename"])
            self.assertFalse(r["is_negative"])
            self.assertEqual([r[k] for k in osy.CORNER_COLUMNS], c["gt_corretto"])
            self.assertTrue(osy.in_convention([r[k] for k in osy.CORNER_COLUMNS]))
        self.assertEqual(names_txt, "".join(n + "\n" for n in names))
        self.assertEqual([p["filename"] for p in prov], names)
        for i, (p, c) in enumerate(zip(prov, self.lines)):
            expected = {"split": "train_oldsynth2", "filename": names[i], "dataset_filename": c["filename"],
                        "label": "synthetic_exact", "scene_photo": f"s{i}.jpg", "document_photo": f"d{i}.jpg",
                        "area": c["area"], "riordinato": c["riordinato"]}
            if i == 7:                                                       # the canonical name, and the one cited
                expected["scene_photo_original"] = "s0copy.jpg"
                expected["scene_photo"] = "s0.jpg"
            self.assertEqual(p, expected)                                    # no verdict: the review comes later
            self.assertAlmostEqual(p["area"], osy.quad_area(c["gt_corretto"]), places=12)
        self.assertEqual(sum(p["riordinato"] for p in prov), 3)

    def test_pack_leaves_out_what_another_folder_holds(self):
        first = os.path.join(self.tmp.name, "first.jsonl")
        self.write_candidates(first, self.lines[:3])
        self.pack(cand=first, out=os.path.join(self.extra, "train_oldsynth"))
        self.pack()
        _, got, prov, _ = self.read_folder(self.out)
        self.assertEqual([r["filename"] for r in got], [f"trainoldsynthdoc_{i:06d}.jpg" for i in range(3, 8)])
        self.assertEqual([p["dataset_filename"] for p in prov], [c["filename"] for c in self.lines[3:]])

    def test_pack_refuses_a_folder_that_holds_another_content(self):
        first = os.path.join(self.tmp.name, "first.jsonl")
        self.write_candidates(first, self.lines[:3])
        self.pack(cand=first, out=os.path.join(self.extra, "train_oldsynth"))
        moved = [dict(c) for c in self.lines]
        moved[1]["gt_corretto"] = [v + 0.001 for v in moved[1]["gt_corretto"]]   # still in the convention
        other_source = [dict(c) for c in self.lines]
        other_source[2]["document_photo"] = "d5.jpg"
        for k, lines in enumerate((moved, other_source)):
            path = os.path.join(self.tmp.name, f"changed{k}.jsonl")
            self.write_candidates(path, lines)
            with self.assertRaises(SystemExit):
                self.pack(cand=path)
            self.assertFalse(os.path.exists(self.out))

    def test_pack_refuses(self):
        os.makedirs(self.out)
        with open(os.path.join(self.out, "x"), "w") as f:
            f.write("x")
        with self.assertRaises(SystemExit):                                   # not an empty folder
            self.pack()
        bad = [dict(c) for c in self.lines]
        bad[0]["gt_corretto"] = bad[0]["gt_originale"] = flat(*[tuple(SMALL[2 * k:2 * k + 2]) for k in (1, 2, 3, 0)])
        path = os.path.join(self.tmp.name, "bad.jsonl")
        self.write_candidates(path, bad)
        out = os.path.join(self.extra, "other")
        with self.assertRaises(SystemExit):                                   # corners not in the convention
            self.pack(cand=path, out=out)
        self.assertFalse(os.path.exists(out))

    def reviewed(self):
        """The folder packed, with the verdicts of a review in its provenance (as train_oldsynth was packed)."""
        self.pack()
        path = os.path.join(self.out, "provenance.jsonl")
        with open(path) as f:
            prov = [json.loads(x) for x in f]
        with open(path, "w") as f:
            for i, p in enumerate(prov):
                f.write(json.dumps({**p, "verdetto": "tieni" if i % 2 else "scarta", "motivo": ""}) + "\n")

    def test_lists(self):
        self.reviewed()
        variants = os.path.join(self.tmp.name, "variants")
        os.makedirs(variants)
        base = os.path.join(variants, "train_subst.txt")
        with open(base, "w") as f:
            f.write("b.jpg\na.jpg\ntrainsubstdoc_000000.jpg\n")
        osy.main(["lists", "--base", base, "--folder", self.out, "--out_dir", variants])
        with open(os.path.join(variants, "train_subst_oldsynth.txt")) as f:
            kept = f.read()
        with open(os.path.join(variants, "train_subst_oldsynth_tutti.txt")) as f:
            every = f.read()
        head = "b.jpg\na.jpg\ntrainsubstdoc_000000.jpg\n"
        self.assertEqual(kept, head + "".join(f"trainoldsynthdoc_{i:06d}.jpg\n" for i in (1, 3, 5, 7)))
        self.assertEqual(every, head + "".join(f"trainoldsynthdoc_{i:06d}.jpg\n" for i in range(8)))

    def test_lists_refuse_a_name_already_in_the_base(self):
        self.reviewed()
        base = os.path.join(self.tmp.name, "train_subst.txt")
        with open(base, "w") as f:
            f.write("a.jpg\ntrainoldsynthdoc_000003.jpg\n")
        with self.assertRaises(SystemExit):
            osy.main(["lists", "--base", base, "--folder", self.out, "--out_dir", self.tmp.name])


class Sheets(unittest.TestCase):
    def test_context_box(self):
        # A 10% x 10% document in the middle of 1000 x 800: 4 times as wide and tall = 400 x 320.
        gt = flat((0.45, 0.45), (0.55, 0.45), (0.55, 0.55), (0.45, 0.55))
        self.assertEqual(osy.context_box(gt, 1000, 800), (300, 240, 700, 560))

    def test_context_box_minimum_and_border(self):
        # A tiny document in the top-left corner: at least 30% of each side, moved inside the image.
        gt = flat((0.01, 0.01), (0.03, 0.01), (0.03, 0.03), (0.01, 0.03))
        self.assertEqual(osy.context_box(gt, 1000, 500), (0, 0, 300, 150))
        # A large document: never more than the image.
        gt = flat((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9))
        self.assertEqual(osy.context_box(gt, 640, 480), (0, 0, 640, 480))

    def test_pages(self):
        names = [f"n{i:02d}" for i in range(25)]
        p = osy.pages(names)
        self.assertEqual(list(p), ["foglio_001", "foglio_002", "foglio_003"])
        self.assertEqual([len(v) for v in p.values()], [12, 12, 1])
        self.assertEqual(sum(p.values(), []), names)

    def test_panels_draw_only_on_the_whole_image(self):
        img = Image.new("RGB", (400, 300), (128, 128, 128))
        a, b = osy.candidate_panels(img, CANON)
        self.assertEqual(a.size, (osy.PANEL, osy.PANEL))
        self.assertEqual(b.size, (osy.PANEL, osy.PANEL))
        arr_a, arr_b = np.asarray(a), np.asarray(b)
        self.assertTrue(((arr_a[..., 1] > 200) & (arr_a[..., 0] < 50)).any())   # green line
        self.assertFalse(((arr_b[..., 1] > 200) & (arr_b[..., 0] < 50)).any())  # context: no drawing


if __name__ == "__main__":
    unittest.main()
