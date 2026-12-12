"""Tests of old_synthetic.py: selection of the candidates, corner order of v2.1, context box, sheets.

    python -m unittest discover -s synth/tests -p 'test_old_synthetic.py'
"""
import io
import json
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


class Selection(unittest.TestCase):
    def prov(self, name, split="train", label="synthetic_exact", area=0.05, scene="a.jpg", doc="b.jpg"):
        return {"split": split, "filename": name, "label": label, "area": area, "scene_photo": scene, "document_photo": doc}

    def test_rules(self):
        train = {"a.jpg", "b.jpg"}
        rows = [
            self.prov("synthdoc_000003.jpg"),                                  # yes
            self.prov("synthdoc_000001.jpg", area=0.0999),                     # yes
            self.prov("synthdoc_000002.jpg", area=0.10),                       # area not < 0.10
            self.prov("synthdoc_000004.jpg", split="val_synth"),               # not the train folder
            self.prov("synthempty_000005.jpg", label="synthetic_none"),        # no document
            self.prov("synthdoc_000006.jpg", scene="c.jpg"),                   # scene not in train.txt
            self.prov("synthdoc_000007.jpg", doc="c.jpg"),                     # document not in train.txt
            self.prov("realdoc_000008.jpg"),                                   # not synthetic
            {"split": "train", "filename": "synthdoc_000009.jpg", "label": "synthetic_exact", "area": 0.05},  # no sources
        ]
        got = [r["filename"] for r in osy.select_candidates(rows, train)]
        self.assertEqual(got, ["synthdoc_000001.jpg", "synthdoc_000003.jpg"])  # sorted by name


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


class EndToEnd(unittest.TestCase):
    def test_candidates_and_sheets(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = os.path.join(tmp, "ds")
            os.makedirs(os.path.join(ds, "train"))
            anti = flat(TL, BL, BR, TR)
            q32 = lambda g: [float(np.float32(v)) for v in g]  # noqa: E731  (the parquet stores float32)
            rows = [dict(filename=f"synthdoc_{i:06d}.jpg", neg=False, bytes=jpeg(200, 150, (i * 9 % 255, 90, 90)),
                         gt=anti if i % 5 == 0 else CANON) for i in range(14)]
            rows.append(dict(filename="real_000001.jpg", neg=False, bytes=jpeg(50, 50, (0, 0, 0)), gt=CANON))
            write_shard(os.path.join(ds, "train", "data-00000.parquet"), rows[:7])
            write_shard(os.path.join(ds, "train", "data-00001.parquet"), rows[7:])
            with open(os.path.join(ds, "provenance.jsonl"), "w") as f:
                for i in range(14):
                    f.write(json.dumps({"split": "train", "filename": f"synthdoc_{i:06d}.jpg", "label": "synthetic_exact",
                                        "area": 0.05 if i != 13 else 0.2, "scene_photo": "s.jpg",
                                        "document_photo": "d.jpg"}) + "\n")
            train = os.path.join(tmp, "train.txt")
            with open(train, "w") as f:
                f.write("s.jpg\nd.jpg\n")
            out = os.path.join(tmp, "o", "candidati.jsonl")
            osy.main(["candidates", "--dataset", ds, "--train_list", train, "--out", out])
            with open(out) as f:
                lines = [json.loads(x) for x in f]
            self.assertEqual([x["filename"] for x in lines], [f"synthdoc_{i:06d}.jpg" for i in range(13)])
            self.assertEqual([x["riordinato"] for x in lines], [i % 5 == 0 for i in range(13)])
            for x in lines:
                self.assertEqual(x["gt_corretto"], q32(CANON))
                self.assertEqual(x["gt_originale"], q32(anti if x["riordinato"] else CANON))
                self.assertEqual(set(x), {"filename", "area", "scene_photo", "document_photo", "gt_originale",
                                          "gt_corretto", "riordinato"})

            sheets = os.path.join(tmp, "o", "fogli")
            osy.main(["sheets", "--dataset", ds, "--candidates", out, "--out_dir", sheets])
            with open(os.path.join(sheets, "indice.json")) as f:
                index = json.load(f)
            self.assertEqual(list(index), ["foglio_001", "foglio_002"])
            self.assertEqual(len(index["foglio_001"]), 12)
            self.assertEqual(index["foglio_002"], ["synthdoc_000012.jpg"])
            img = Image.open(os.path.join(sheets, "foglio_001.jpg"))
            self.assertLessEqual(max(img.size), 2200)
            self.assertEqual(img.format, "JPEG")

    def test_missing_row_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_shard(os.path.join(tmp, "data-00000.parquet"),
                        [dict(filename="a.jpg", neg=False, bytes=jpeg(10, 10, (0, 0, 0)), gt=CANON)])
            with self.assertRaises(ValueError):
                osy.read_rows(tmp, {"a.jpg", "b.jpg"}, ["is_negative"])


class PackAndLists(unittest.TestCase):
    """pack: the folder of extra data with every candidate; lists: the variant lists of the kept ones and of all."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tmp = self.tmp.name
        self.ds = os.path.join(tmp, "ds")
        os.makedirs(os.path.join(self.ds, "train"))
        anti = flat(TL, BL, BR, TR)
        self.rows = [dict(filename=f"synthdoc_{i:06d}.jpg", neg=False, bytes=jpeg(120 + i, 90, (i * 17 % 255, 60, 90)),
                          gt=anti if i % 3 == 0 else CANON) for i in range(7)]
        self.rows.append(dict(filename="real_000001.jpg", neg=False, bytes=jpeg(50, 50, (0, 0, 0)), gt=CANON))
        write_shard(os.path.join(self.ds, "train", "data-00000.parquet"), self.rows[:4])
        write_shard(os.path.join(self.ds, "train", "data-00001.parquet"), self.rows[4:])
        with open(os.path.join(self.ds, "provenance.jsonl"), "w") as f:
            for i in range(7):
                f.write(json.dumps({"split": "train", "filename": f"synthdoc_{i:06d}.jpg", "label": "synthetic_exact",
                                    "area": 0.01 * (i + 1), "scene_photo": f"s{i}.jpg", "document_photo": f"d{i}.jpg"}) + "\n")
        train = os.path.join(tmp, "train.txt")
        with open(train, "w") as f:
            f.write("".join(f"s{i}.jpg\nd{i}.jpg\n" for i in range(7)))
        self.cand = os.path.join(tmp, "candidati.jsonl")
        osy.main(["candidates", "--dataset", self.ds, "--train_list", train, "--out", self.cand])
        self.verdicts = os.path.join(tmp, "verdetti.json")
        self.verdict = {f"synthdoc_{i:06d}.jpg": {"foglio": 1, "n": i + 1, "verdetto": "tieni" if i % 2 else "scarta",
                                                  "motivo": "" if i % 2 else "sfondo finto"} for i in range(7)}
        with open(self.verdicts, "w") as f:
            json.dump(self.verdict, f)
        self.out = os.path.join(tmp, "extra", "train_oldsynth")

    def tearDown(self):
        self.tmp.cleanup()

    def pack(self, **kw):
        osy.main(["pack", "--dataset", self.ds, "--candidates", kw.get("cand", self.cand),
                  "--verdicts", kw.get("verdicts", self.verdicts), "--out", kw.get("out", self.out)])

    def test_pack(self):
        shard_bytes = osy.SHARD_BYTES
        osy.SHARD_BYTES = 2 * sum(len(r["bytes"]) for r in self.rows[:7]) // 7   # about 2 images per shard
        try:
            self.pack()
        finally:
            osy.SHARD_BYTES = shard_bytes
        shards = sorted(f for f in os.listdir(self.out) if f.endswith(".parquet"))
        self.assertEqual(shards, [f"data-{k:05d}.parquet" for k in range(4)])
        ref = pq.read_schema(os.path.join(self.ds, "train", "data-00000.parquet"))
        sizes = []
        got = []
        for s in shards:
            pf = pq.ParquetFile(os.path.join(self.out, s))
            self.assertTrue(pf.schema_arrow.equals(ref, check_metadata=True))
            self.assertEqual(pf.metadata.num_row_groups, 1)
            sizes.append(pf.metadata.num_rows)
            got += pf.read().to_pylist()
        self.assertLessEqual(max(sizes) - min(sizes), 1)                     # rows spread evenly over the shards
        names = [f"trainoldsynthdoc_{i:06d}.jpg" for i in range(7)]
        self.assertEqual([r["filename"] for r in got], names)
        dataset_names = {r["filename"] for r in self.rows}
        self.assertFalse(dataset_names & set(names))                         # no name is also a row of the dataset
        with open(self.cand) as f:
            cand = [json.loads(x) for x in f]
        for r, c, src in zip(got, cand, self.rows):
            self.assertEqual(r["image"]["bytes"], src["bytes"])               # the very bytes of the dataset
            self.assertEqual(r["image"]["path"], r["filename"])
            self.assertFalse(r["is_negative"])
            self.assertEqual([r[k] for k in osy.CORNER_COLUMNS], c["gt_corretto"])
            self.assertTrue(osy.in_convention([r[k] for k in osy.CORNER_COLUMNS]))
        with open(os.path.join(self.out, "names.txt")) as f:
            self.assertEqual(f.read(), "".join(n + "\n" for n in names))
        with open(os.path.join(self.out, "provenance.jsonl")) as f:
            prov = [json.loads(x) for x in f]
        self.assertEqual([p["filename"] for p in prov], names)
        for p, c in zip(prov, cand):
            v = self.verdict[c["filename"]]
            self.assertEqual(p, {"split": "train_oldsynth", "filename": p["filename"], "dataset_filename": c["filename"],
                                 "label": "synthetic_exact", "scene_photo": c["scene_photo"],
                                 "document_photo": c["document_photo"], "area": c["area"], "riordinato": c["riordinato"],
                                 "verdetto": v["verdetto"], "motivo": v["motivo"]})
        self.assertEqual(sum(p["riordinato"] for p in prov), 3)

    def test_pack_refuses(self):
        os.makedirs(self.out)
        with open(os.path.join(self.out, "x"), "w") as f:
            f.write("x")
        with self.assertRaises(SystemExit):                                   # not an empty folder
            self.pack()
        out = os.path.join(self.tmp.name, "other")
        for bad in ({k: v for k, v in list(self.verdict.items())[1:]},       # a candidate with no verdict
                    {**self.verdict, "synthdoc_000099.jpg": {"verdetto": "tieni", "motivo": ""}},   # a verdict of no candidate
                    {**self.verdict, "synthdoc_000001.jpg": {"verdetto": "forse", "motivo": ""}}):  # neither tieni nor scarta
            path = os.path.join(self.tmp.name, "bad.json")
            with open(path, "w") as f:
                json.dump(bad, f)
            with self.assertRaises(SystemExit):
                self.pack(verdicts=path, out=out)
            self.assertFalse(os.path.exists(out))

    def test_lists(self):
        self.pack()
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
        self.assertEqual(kept, head + "".join(f"trainoldsynthdoc_{i:06d}.jpg\n" for i in (1, 3, 5)))
        self.assertEqual(every, head + "".join(f"trainoldsynthdoc_{i:06d}.jpg\n" for i in range(7)))

    def test_lists_refuse_a_name_already_in_the_base(self):
        self.pack()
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
