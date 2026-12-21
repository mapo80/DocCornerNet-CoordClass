"""
The batch extra/train_midvholo rebuilt from its source. Every image is the frame `source_member` of images.tar of MIDV-Holo
(ftp://smartengines.com/midv-holo/, CC BY-SA 2.5), read by byte range (data/midvholo/images_tar_index.tsv.gz gives its offset and
size: 1,251 frames, about 570 MB, not the 14 GB of the file), resized and re-encoded as when the batch was made (common.export_frame:
long side 1280, Lanczos, JPEG of the quality drawn from the name, optimize), with its label recomputed from the annotated quad and the
frame size of provenance.jsonl (common.to_label, rounded to 6 decimals as holo_select.py stores it). The shards are written as
pack.py writes them, in the order of provenance.jsonl.

The record of the batch is data/midvholo/batch/: provenance.jsonl (one line per image, in shard order), names.txt,
excluded_documents.txt (copied as they are into the rebuilt folder) and thumbs.tsv.gz (a 32x32 grey thumbnail of every image as made
on 2026-12-21, for the check when the bytes differ).

A rebuilt image is checked against the original:
  - exact: the same bytes (the sha256 of the manifest). Expected with Pillow 12.1.1, the version the batch was made with: its wheels
    carry their own libjpeg-turbo, and the resize is Pillow's own code.
  - equivalent: the bytes differ (another Pillow or libjpeg-turbo): same size, same label (exact, it does not depend on the image), and
    the 32x32 grey thumbnail within THUMB_MAX of the reference in every cell and within THUMB_MEAN on average. Measured on 2026-12-21
    (test_prepara_dataset.py midvholo): the same frame resized bicubic or bilinear instead of Lanczos, encoded by OpenCV or 10 steps
    of quality lower, differs by at most 1 level (mean 0.12); moved by 2 pixels, by 12 to 19 (mean 0.9 to 1.5); the next frame of
    the clip (a fifth of a second later), by about 100 (mean 7).
  Anything else is a failure.

    python data/midvholo/rebuild.py build <out_dir> [--source URL|images.tar] [--names a.jpg b.jpg ... | --sample N] [--workers 4]
    python data/midvholo/rebuild.py record <packed batch dir>     # writes data/midvholo/batch/ from the batch as packed
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


import numpy as np
import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import manifest as M  # noqa: E402  data/manifest.py
from common import SOURCE_URL, export_frame, open_text, read_member, to_label  # noqa: E402
from pack import dataset_row, write_shards  # noqa: E402

BATCH = HERE / "batch"
INDEX = HERE / "images_tar_index.tsv.gz"
FOLDER = "train_midvholo"
PILLOW = "12.1.1"                   # the Pillow the batch was made with (macOS arm64, Python 3.11.14)
THUMB = 32
THUMB_MAX = 3                       # grey levels, any cell of the 32x32 thumbnail
THUMB_MEAN = 0.5                    # grey levels, mean over the cells


def thumbnail(data):
    """32x32 grey thumbnail (uint8) of a JPEG: decoded whole, to grey, box filter."""
    im = Image.open(io.BytesIO(data))
    im.load()
    return np.asarray(im.convert("L").resize((THUMB, THUMB), Image.BOX), np.uint8)


def thumb_text(t):
    return base64.b64encode(t.tobytes()).decode()


def thumb_of_text(s):
    return np.frombuffer(base64.b64decode(s), np.uint8).reshape(THUMB, THUMB)


def thumb_distance(a, b):
    """(largest, mean) absolute difference of two thumbnails, grey levels."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return int(d.max()), float(d.mean())


def provenance(batch=BATCH):
    """The lines of provenance.jsonl of the batch, as they are, and parsed: [(line, record)], in shard order."""
    return [(line, json.loads(line)) for line in (Path(batch) / "provenance.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def reference_thumbs(batch=BATCH):
    with gzip.open(Path(batch) / "thumbs.tsv.gz", "rt") as fh:
        return {name: thumb_of_text(t) for name, t in (line.rstrip("\n").split("\t") for line in fh)}


def member_offsets(members, index=INDEX):
    """{member: (offset, size)} of the tar members named, from the index of images.tar."""
    found = {}
    for line in open_text(index):
        f = line.rstrip("\n").split("\t")
        if f[0] in members:
            found[f[0]] = (int(f[1]), int(f[2]))
    missing = sorted(set(members) - set(found))
    if missing:
        raise SystemExit(f"{len(missing)} members are not in {index}: {', '.join(missing[:3])}")
    return found


def label_of(record):
    """The label of an image from its record: the annotated quad and the frame size, as holo_select.py made it (6 decimals)."""
    W, H = record["source_size"]
    lab, kind = to_label(record["source_quad"], W, H)
    if lab is None or kind != record["label_conversion"]:
        raise ValueError(f"{record['filename']}: the label of the quad is {kind}, the record says {record['label_conversion']}")
    return lab.round(6)


def render(record, data):
    """(JPEG bytes, label) of one image from the bytes of its source frame; checks size and quality against the record."""
    W, H = record["source_size"]
    jpg, w, h, quality, _ = export_frame(data, W, H, record["filename"])
    if (w, h, quality) != (record["width"], record["height"], record["jpeg_quality"]):
        raise ValueError(f"{record['filename']}: exported {w}x{h} at quality {quality}, the record says "
                         f"{record['width']}x{record['height']} at {record['jpeg_quality']}")
    return jpg, label_of(record)


def build(out_dir, source=SOURCE_URL, names=None, workers=4, batch=BATCH, index=INDEX, progress=print):
    """Writes the batch (or only `names`, for a check: such a folder is not the batch) into out_dir: shards, provenance.jsonl,
    names.txt, excluded_documents.txt. Returns the number of images."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty")
    lines = provenance(batch)
    if names is not None:
        wanted = set(names)
        lines = [(line, r) for line, r in lines if r["filename"] in wanted]
        if len(lines) != len(wanted):
            raise SystemExit(f"{len(wanted) - len(lines)} of the names asked are not images of the batch")
    offsets = member_offsets({r["source_member"] for _, r in lines}, index)

    def one(item):
        _, r = item
        offset, size = offsets[r["source_member"]]
        return render(r, read_member(source, offset, size))

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, ((_, r), (jpg, label)) in enumerate(zip(lines, pool.map(one, lines))):
            rows.append(dataset_row(r["filename"], jpg, label))
            if progress and (k % 100 == 0 or k == len(lines) - 1):
                progress(f"  {FOLDER}: {k + 1}/{len(lines)} {r['filename']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_shards(str(out_dir), rows)
    (out_dir / "provenance.jsonl").write_text("".join(line + "\n" for line, _ in lines), encoding="utf-8")
    (out_dir / "names.txt").write_text("".join(r["filename"] + "\n" for _, r in lines))
    shutil.copyfile(Path(batch) / "excluded_documents.txt", out_dir / "excluded_documents.txt")
    return len(rows)


def compare(rebuilt_dir, manifest_rows, batch=BATCH):
    """Each image of a rebuilt folder against the manifest (rows {name: fields after the folder}): {"exact": n, "equivalent": n,
    "worst": (largest, mean) thumbnail difference of the equivalent ones, "substitute": {actual sha256: manifest sha256}}.
    Raises ValueError at the first image that is neither exact nor equivalent, or whose label or size differs."""
    thumbs = reference_thumbs(batch)
    records = {r["filename"]: r for _, r in provenance(batch)}
    result = {"exact": 0, "equivalent": 0, "worst": (0, 0.0), "substitute": {}}
    for shard in sorted(Path(rebuilt_dir).glob("*.parquet")):
        table = pq.read_table(shard)
        for i, name in enumerate(table.column("filename").to_pylist()):
            if name not in manifest_rows:
                continue
            data = table.column("image")[i].as_py()["bytes"]
            corners = [table.column(c)[i].as_py() for c in M.CORNERS]
            got = M.row_fields(hashlib.sha256(data).hexdigest(), table.column("is_negative")[i].as_py(), corners)
            want = manifest_rows[name]
            if got[1:] != want[1:]:
                raise ValueError(f"{FOLDER}: {name}: {M.describe(want, got)}")
            if got[0] == want[0]:
                result["exact"] += 1
                continue
            im = Image.open(io.BytesIO(data))
            if im.size != (records[name]["width"], records[name]["height"]):
                raise ValueError(f"{FOLDER}: {name}: rebuilt {im.size}, the record says {records[name]['width']}x{records[name]['height']}")
            largest, mean = thumb_distance(thumbnail(data), thumbs[name])
            if largest > THUMB_MAX or mean > THUMB_MEAN:
                raise ValueError(f"{FOLDER}: {name}: other bytes (sha256 {got[0][:12]} instead of {want[0][:12]}) and not the same "
                                 f"image: thumbnail difference {largest} (max {THUMB_MAX}), mean {mean:.2f} (max {THUMB_MEAN})")
            result["equivalent"] += 1
            result["worst"] = (max(result["worst"][0], largest), max(result["worst"][1], mean))
            result["substitute"][got[0]] = want[0]
    return result


def record(packed, batch=BATCH):
    """Writes data/midvholo/batch/ from the packed batch: provenance.jsonl, names.txt, excluded_documents.txt as they are, and the
    thumbnail of every image (thumbs.tsv.gz, deterministic gzip)."""
    Path(batch).mkdir(parents=True, exist_ok=True)
    for f in ("provenance.jsonl", "names.txt", "excluded_documents.txt"):
        shutil.copyfile(Path(packed) / f, Path(batch) / f)
    lines = []
    for shard in sorted(Path(packed).glob("*.parquet")):
        for b in pq.ParquetFile(shard).iter_batches(batch_size=100, columns=["filename", "image"]):
            for name, image in zip(b.column("filename").to_pylist(), b.column("image").field("bytes").to_pylist()):
                lines.append(f"{name}\t{thumb_text(thumbnail(image))}\n")
    with open(Path(batch) / "thumbs.tsv.gz", "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as fh:
        fh.write("".join(lines).encode())
    print(f"{len(lines)} images recorded in {batch}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build")
    b.add_argument("out_dir", type=Path)
    b.add_argument("--source", default=SOURCE_URL, help="images.tar: its URL (read by byte range with curl) or a local copy")
    b.add_argument("--names", nargs="+", help="only these images (a check: the folder is then not the batch)")
    b.add_argument("--sample", type=int, help="only N images spread over the batch (a check)")
    b.add_argument("--workers", type=int, default=4)
    r = sub.add_parser("record")
    r.add_argument("packed", type=Path)
    args = ap.parse_args()
    if args.action == "record":
        record(args.packed)
        return
    names = args.names
    if args.sample:
        every = [r["filename"] for _, r in provenance()]
        names = [every[i] for i in np.linspace(0, len(every) - 1, args.sample).round().astype(int)]
    print(f"{build(args.out_dir, args.source, names, args.workers)} images written in {args.out_dir}")


if __name__ == "__main__":
    main()
