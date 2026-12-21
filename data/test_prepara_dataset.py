"""
What data/manifest.py, data/prepara_dataset.py and data/midvholo/rebuild.py must do, written with them (each test names what it
catches; a defect introduced on purpose must be refused, red, and the copy as it is accepted, green).

  rules       the folders a training list reads are those of train_fast.py (LIST_FOLDERS, read from its source: no TensorFlow);
              a corner written in a manifest reads back to the same float32
  tiny        on a tiny generated dataset: the manifest of a list is written and the copy passes; then one defect at a time is
              refused with its name: other image bytes, a corner one float32 step away, the negative flag, a missing row, a name in
              a folder the training reads first with other contents, a list changed after its manifest, a manifest edited by hand
  local       the manifests against the local copy, on the small folders only (the extra folders under 100 MB: the rows of the
              lists in them): every row equal (needs --dataset and --extra)
  midvholo    N frames of the batch train_midvholo rebuilt from images.tar of MIDV-Holo (FTP, by byte range: about 0.5 MB each):
              the same bytes as the batch (or, with another Pillow, the same image within the tolerance); the tolerance accepts the
              same frame resized by another filter and re-encoded by another JPEG encoder at a lower quality, and refuses the same
              frame moved by 2 pixels and the next frame of the clip; a label changed in the record is refused
  select      with --midvholo-ann (markup/ and metadata/ of MIDV-Holo, from markup.tar and metadata.tar of the FTP folder, 31 MB):
              holo_select.py chooses again the 1,386 frames, and those not dropped for a relation with the protected sets
              (midvholo/dropped.tsv) are the batch, name for name and in order; the control identities are control_identities.txt
  prepare     prepara_dataset.prepare from nothing into a scratch folder, on a small subset: the folder control_synth from Hugging
              Face at the fixed commit (plus the small files of the root, about 5 MB) and N frames of MIDV-Holo from the FTP file,
              checked against their manifests

    python data/test_prepara_dataset.py [--dataset <dir> --extra <dir>] [--midvholo-ann <dir>] [--scratch <dir>] [--frames 8] [test ...]
"""
import argparse
import ast
import copy
import io
import json
import math
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE / "midvholo"))
import manifest as M  # noqa: E402
import prepara_dataset as P  # noqa: E402
import rebuild as R  # noqa: E402
from common import read_member  # noqa: E402
from pack import dataset_row, write_shards  # noqa: E402

FAILED = []


def expect(ok, what, detail=""):
    print(f"{'GREEN' if ok else 'RED  '}  {what}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(what)


def refused(fn, *needles):
    """(refused with a message holding every needle, the message) for a call that must raise M.Mismatch."""
    try:
        fn()
    except M.Mismatch as e:
        return all(n in str(e) for n in needles), str(e)
    return False, "accepted"


# ---------------------------------------------------------------------------------------------------------------- rules


def test_rules(args):
    tree = ast.parse((HERE.parent / "train_fast.py").read_text())
    value = next(ast.literal_eval(n.value) for n in ast.walk(tree)
                 if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "LIST_FOLDERS" for t in n.targets))
    expect(tuple(value) == M.TRAINING_FOLDERS, "the folders a training list reads are those of train_fast.LIST_FOLDERS", str(value))
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.random(20000, dtype=np.float32), np.array([0, 1, 1e-8, 0.1, 1 / 3, -0.0], np.float32)])
    back = np.array([np.float32(float(M.corner_text(v))) for v in values], np.float32)
    expect(np.array_equal(back.view(np.uint32), values.view(np.uint32)), "a corner written in a manifest reads back to the same float32",
           f"{len(values)} values, bit for bit")
    expect(M.corner_text(float("nan")) == "nan" and math.isnan(float(M.corner_text(float("nan")))), "no corner is written nan")


# ---------------------------------------------------------------------------------------------------------------- tiny


def jpeg(seed, size=(40, 30)):
    rng = np.random.default_rng(seed)
    b = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(b, "JPEG", quality=90)
    return b.getvalue()


def tiny_copy(root):
    """dataset/{train,val}, extra/{x_synth}: 6 + 3 + 2 rows; train_000003 is empty (negative)."""
    dataset, extra = root / "DocCornerDataset", root / "DocCornerDataset_v2_1_extra"
    label = [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9]

    def rows(prefix, n, seed):
        out = []
        for i in range(n):
            r = dataset_row(f"{prefix}_{i:06d}.jpg", jpeg(seed + i), np.array(label) + i / 1000)
            if prefix == "train" and i == 3:
                r.update(is_negative=True, **{c: float("nan") for c in M.CORNERS})
            out.append(r)
        return out

    write_shards(str(dataset / "train"), rows("train", 6, 0))
    write_shards(str(dataset / "val"), rows("val", 3, 100))
    write_shards(str(extra / "x_synth"), rows("xsynth", 2, 200))
    return dataset, extra


def rewrite(directory, name, change):
    """Rewrites the shards of `directory` with the row `name` changed by change(row) (None: the row removed)."""
    import pyarrow.parquet as pq
    rows = [r for shard in sorted(Path(directory).glob("*.parquet")) for r in pq.read_table(shard).to_pylist()]
    for shard in Path(directory).glob("*.parquet"):
        shard.unlink()
    out = []
    for r in rows:
        if r["filename"] == name:
            r = change(copy.deepcopy(r))
        if r is not None:
            out.append(r)
    write_shards(str(directory), out)


def test_tiny(args):
    root = Path(tempfile.mkdtemp(prefix="tiny_", dir=args.scratch))
    saved = dict(M.SETS)
    try:
        repo, manifests = root / "repo", root / "manifests"
        (repo / "lists").mkdir(parents=True)
        names = ["train_000000.jpg", "train_000003.jpg", "val_000001.jpg", "xsynth_000001.jpg", "train_000005.jpg"]
        (repo / "lists" / "t.txt").write_text("\n".join(names) + "\n")
        M.SETS["tiny/t"] = ("lists/t.txt", "training")
        dataset, extra = tiny_copy(root)
        M.write(dataset, extra, ["tiny/t"], repo=repo, manifests=manifests)
        index = json.loads((manifests / "index.json").read_text())
        rows = M.read_manifest("tiny/t", manifests)
        expect([r[0] for r in rows] == names and [r[1] for r in rows] == ["train", "train", "val", "extra/x_synth", "train"]
               and rows[1][2][1:] == ["1"] + ["nan"] * 8, "the manifest has every name, in the order of the list, with its folder")

        def check():
            return M.check("tiny/t", M.Catalog(dataset, extra), repo=repo, manifests=manifests, index=index)

        try:
            check()
            expect(True, "the copy the manifest was written from passes")
        except M.Mismatch as e:
            expect(False, "the copy the manifest was written from passes", str(e))
        pristine = root / "pristine"
        shutil.copytree(dataset, pristine / "d")
        shutil.copytree(extra, pristine / "e")

        def restore():
            shutil.rmtree(dataset)
            shutil.rmtree(extra)
            shutil.copytree(pristine / "d", dataset)
            shutil.copytree(pristine / "e", extra)

        defects = [
            ("other image bytes", "val", "val_000001.jpg", lambda r: {**r, "image": {"bytes": jpeg(999), "path": r["filename"]}},
             ("val_000001.jpg", "sha256")),
            ("a corner one float32 step away", "train", "train_000005.jpg",
             lambda r: {**r, "corner_br_y": float(np.nextafter(np.float32(r["corner_br_y"]), np.float32(2)))}, ("train_000005.jpg", "br_y")),
            ("the negative flag", "train", "train_000000.jpg", lambda r: {**r, "is_negative": True}, ("train_000000.jpg", "is_negative")),
            ("a missing row", "extra/x_synth", "xsynth_000001.jpg", lambda r: None, ("xsynth_000001.jpg", "not a row")),
        ]
        for what, folder, name, change, needles in defects:
            rewrite(M.folder_path(folder, dataset, extra), name, change)
            ok, msg = refused(check, *needles)
            expect(ok, f"refused: {what}", msg)
            restore()
        # a name of extra/x_synth also a row of val (read first by the training) with other contents
        rewrite(dataset / "val", "val_000000.jpg", lambda r: {**r, "filename": "xsynth_000001.jpg",
                                                                "image": {"bytes": jpeg(7), "path": "xsynth_000001.jpg"}})
        ok, msg = refused(check, "xsynth_000001.jpg", "also a row of val")
        expect(ok, "refused: a name the training would read from an earlier folder with other contents", msg)
        restore()
        (repo / "lists" / "t.txt").write_text("\n".join(reversed(names)) + "\n")
        ok, msg = refused(check, "is not the list the manifest was written from")
        expect(ok, "refused: a list changed after its manifest", msg)
        (repo / "lists" / "t.txt").write_text("\n".join(names) + "\n")
        path = manifests / "tiny" / "t.tsv"
        path.write_text(path.read_text().replace("val_000001.jpg\tval\t", "val_000001.jpg\tval\t0"))
        ok, msg = refused(check, "changed by hand")
        expect(ok, "refused: a manifest edited by hand", msg)
    finally:
        M.SETS.clear()
        M.SETS.update(saved)
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------- local


def test_local(args):
    if not (args.dataset and args.extra):
        print("SKIP   local: give --dataset and --extra")
        return
    small = {M.EXTRA + p.name for p in Path(args.extra).iterdir() if p.is_dir() and M.has_shards(p)
             and sum(f.stat().st_size for f in p.glob("*.parquet")) < 100e6}
    catalog = M.Catalog(args.dataset, args.extra)
    index = json.loads(M.INDEX.read_text())
    checked, sets = 0, 0
    for set_id in index["manifests"]:
        rows = [r for r in M.read_manifest(set_id) if r[1] in small]
        sets += bool(rows)
        for name, folder, fields in rows:
            got = catalog.rows(folder).get(name)
            if got != fields:
                expect(False, "the manifests agree with the local copy (small folders)",
                       f"{set_id}: {name} ({folder}): " + (M.describe(fields, got) if got else "not a row"))
                return
            checked += 1
    expect(checked > 0, "the manifests agree with the local copy (small folders)",
           f"{checked} rows of {sets} sets in {', '.join(sorted(small))}")


# ---------------------------------------------------------------------------------------------------------------- midvholo


def sample_names(n):
    every = [r["filename"] for _, r in R.provenance()]
    return [every[i] for i in np.linspace(0, len(every) - 1, n).round().astype(int)]


def holo_rows():
    return {name: fields for name, folder, fields in M.read_manifest("v2_1/variants/train_midvholo") if folder == "extra/train_midvholo"}


def test_midvholo(args):
    out = Path(tempfile.mkdtemp(prefix="midvholo_", dir=args.scratch)) / "train_midvholo"
    try:
        names = sample_names(args.frames)
        R.build(out, args.midvholo_source, names=names, progress=None)
        try:
            result = R.compare(out, holo_rows())
            ok = result["exact"] + result["equivalent"] == len(names)
            expect(ok, f"{len(names)} frames rebuilt from {args.midvholo_source} are those of the batch",
                   f"{result['exact']} byte for byte, {result['equivalent']} equivalent (Pillow {Image.__version__}; the batch: {R.PILLOW})")
        except ValueError as e:
            expect(False, f"{len(names)} frames rebuilt from the source are those of the batch", str(e))
        # the tolerance: the same frame resized by another filter and encoded by another JPEG encoder 10 steps of quality lower (more
        # than a new Pillow or libjpeg-turbo would change) passes; the same frame moved by 2 pixels does not, nor the next frame of the clip
        records = {r["filename"]: r for _, r in R.provenance()}
        reference = R.reference_thumbs()
        r = records[names[0]]
        offsets = R.member_offsets({r["source_member"]})
        source = read_member(args.midvholo_source, *offsets[r["source_member"]])
        import cv2
        im = Image.open(io.BytesIO(source)).convert("RGB")
        other = np.asarray(im.resize((r["width"], r["height"]), Image.BICUBIC))
        other_jpeg = cv2.imencode(".jpg", cv2.cvtColor(other, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, r["jpeg_quality"] - 10])[1].tobytes()
        largest, mean = R.thumb_distance(R.thumbnail(other_jpeg), reference[r["filename"]])
        expect(largest <= R.THUMB_MAX and mean <= R.THUMB_MEAN,
               "the tolerance accepts the same frame resized bicubic and encoded by OpenCV 10 steps of quality lower",
               f"largest {largest} (max {R.THUMB_MAX}), mean {mean:.2f} (max {R.THUMB_MEAN})")
        moved = io.BytesIO()
        Image.fromarray(np.roll(np.asarray(im.resize((r["width"], r["height"]), Image.LANCZOS)), 2, axis=1)).save(moved, "JPEG", quality=r["jpeg_quality"])
        largest, mean = R.thumb_distance(R.thumbnail(moved.getvalue()), reference[r["filename"]])
        expect(largest > R.THUMB_MAX or mean > R.THUMB_MEAN, "the tolerance refuses the same frame moved by 2 pixels",
               f"largest {largest}, mean {mean:.2f}")
        clip, frame = r["source_member"].rsplit("/img_", 1)
        k = int(frame[:4])
        neighbour = None
        for step in (1, -1, 2, -2):
            member = f"{clip}/img_{k + step:04d}.jpg"
            try:
                neighbour = member, R.member_offsets({member})[member]
                break
            except SystemExit:
                continue
        data = read_member(args.midvholo_source, *neighbour[1])
        jpg_next, _ = R.render(r, data)
        largest, mean = R.thumb_distance(R.thumbnail(jpg_next), reference[r["filename"]])
        expect(largest > R.THUMB_MAX or mean > R.THUMB_MEAN, "the tolerance refuses the next frame of the same clip",
               f"{neighbour[0]}: largest {largest}, mean {mean:.2f}")
        # a label changed in the record: the rebuilt row differs from the manifest
        bad = Path(tempfile.mkdtemp(prefix="midvholo_bad_", dir=args.scratch))
        shutil.copytree(R.BATCH, bad / "batch")
        lines = (bad / "batch" / "provenance.jsonl").read_text(encoding="utf-8").splitlines()
        rec = json.loads(lines[0])
        rec["source_quad"][0][0] += 4
        lines[0] = json.dumps(rec, ensure_ascii=False)
        (bad / "batch" / "provenance.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        R.build(bad / "out", args.midvholo_source, names=[rec["filename"]], batch=bad / "batch", progress=None)
        try:
            R.compare(bad / "out", holo_rows(), batch=bad / "batch")
            expect(False, "refused: a frame rebuilt with a changed label", "accepted")
        except ValueError as e:
            expect(rec["filename"] in str(e), "refused: a frame rebuilt with a changed label", str(e))
        shutil.rmtree(bad, ignore_errors=True)
    finally:
        shutil.rmtree(out.parent, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------- select


def test_select(args):
    if not args.midvholo_ann:
        print("SKIP   select: give --midvholo-ann")
        return
    import subprocess
    out = Path(tempfile.mkdtemp(prefix="select_", dir=args.scratch))
    try:
        run = subprocess.run([sys.executable, "-I", str(HERE / "midvholo" / "holo_select.py"), str(args.midvholo_ann), str(R.INDEX), str(out)],
                             capture_output=True, text=True)
        if run.returncode:
            expect(False, "holo_select.py runs", run.stderr[-500:])
            return
        chosen = json.loads((out / "holo_selection.json").read_text())
        dropped = {line.split("\t")[0] for line in (HERE / "midvholo" / "dropped.tsv").read_text().splitlines()[1:]}
        kept = [n for n in (f"trainmidvholodoc_{i:06d}.jpg" for i in range(len(chosen))) if n not in dropped]
        batch = (R.BATCH / "names.txt").read_text().split()
        expect(kept == batch, "the frames chosen again, less those dropped, are the batch", f"{len(chosen)} chosen, {len(dropped)} dropped, "
               f"{len(kept)} kept, batch {len(batch)}")
        records = {r["filename"]: r for _, r in R.provenance()}
        same = all(records[f"trainmidvholodoc_{i:06d}.jpg"]["source_member"] == c["member"]
                   for i, c in enumerate(chosen) if f"trainmidvholodoc_{i:06d}.jpg" in records)
        expect(same, "each image of the batch is the frame chosen under its number")
        expect((out / "ext_midvholo_ctrl.txt").read_text() == (HERE / "midvholo" / "control_identities.txt").read_text(),
               "the control identities chosen again are control_identities.txt")
    finally:
        shutil.rmtree(out, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------- prepare


def test_prepare(args):
    root = Path(tempfile.mkdtemp(prefix="prepare_", dir=args.scratch))
    saved = dict(M.SETS)
    try:
        # a set of N frames of MIDV-Holo (a check: the whole batch is 1,251 frames) next to the real set control_synth
        manifests = root / "manifests"
        (manifests / "v2_1").mkdir(parents=True)
        shutil.copyfile(M.MANIFESTS / "v2_1" / "control_synth.tsv", manifests / "v2_1" / "control_synth.tsv")
        names = set(sample_names(args.frames))
        rows = [r for r in M.read_manifest("v2_1/variants/train_midvholo") if r[0] in names]
        (manifests / "sample").mkdir()
        (manifests / "sample" / "midvholo.tsv").write_text(
            "\n".join(["\t".join(M.HEADER)] + ["\t".join([n, f, *fields]) for n, f, fields in rows]) + "\n")
        index = json.loads(M.INDEX.read_text())
        index["manifests"] = {"v2_1/control_synth": index["manifests"]["v2_1/control_synth"],
                              "sample/midvholo": {"names_from": None, "names_sha256": None, "resolve": ["extra/train_midvholo"],
                                                  "rows": len(rows), "manifest": "sample/midvholo.tsv",
                                                  "manifest_sha256": M.file_sha256(manifests / "sample" / "midvholo.tsv")}}
        (manifests / "index.json").write_text(json.dumps(index))
        M.SETS["sample/midvholo"] = (None, ("extra/train_midvholo",))
        out = root / "work"
        report = P.prepare(["v2_1/control_synth", "sample/midvholo"], out / P.DATASET_DIR, out / P.EXTRA_DIR,
                           midvholo_source=args.midvholo_source, index=index, manifests=manifests, progress=lambda s: None)
        holo = report["folders"]["extra/train_midvholo"]["rebuilt"]
        expect(set(report["sets"]) == {"v2_1/control_synth", "sample/midvholo"}
               and report["folders"]["extra/control_synth"]["action"] == "fetched",
               "prepare from nothing: control_synth from Hugging Face and the MIDV-Holo frames from the FTP file equal their manifests",
               f"control_synth {report['sets']['v2_1/control_synth']['rows']} rows (revision {report['huggingface']['revision'][:12]}), "
               f"MIDV-Holo {holo['exact']} byte for byte + {holo['equivalent']} equivalent, {report['seconds']} s")
        again = P.prepare(["v2_1/control_synth"], out / P.DATASET_DIR, out / P.EXTRA_DIR, check_only=True, index=index,
                          manifests=manifests, progress=lambda s: None)
        expect(again["folders"]["extra/control_synth"]["action"] == "already in place", "a second run fetches nothing and checks")
    except (M.Mismatch, P.Stop) as e:
        expect(False, "prepare from nothing on a small subset", str(e))
    finally:
        M.SETS.clear()
        M.SETS.update(saved)
        shutil.rmtree(root, ignore_errors=True)


TESTS = {"rules": test_rules, "tiny": test_tiny, "local": test_local, "midvholo": test_midvholo, "select": test_select, "prepare": test_prepare}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tests", nargs="*", help=f"some of {', '.join(TESTS)} (default: all)")
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--extra", type=Path)
    ap.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()))
    ap.add_argument("--frames", type=int, default=8, help="frames of MIDV-Holo rebuilt from the source")
    ap.add_argument("--midvholo-source", default=R.SOURCE_URL)
    ap.add_argument("--midvholo-ann", type=Path, help="markup/ and metadata/ of MIDV-Holo (test select)")
    args = ap.parse_args()
    unknown = set(args.tests) - set(TESTS)
    if unknown:
        ap.error(f"unknown tests {', '.join(sorted(unknown))}")
    args.scratch.mkdir(parents=True, exist_ok=True)
    for name in args.tests or TESTS:
        try:
            TESTS[name](args)
        except Exception:
            expect(False, f"{name}: an error", traceback.format_exc(limit=3))
    print(f"\n{'FAILED: ' + ', '.join(FAILED) if FAILED else 'all tests passed'}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
