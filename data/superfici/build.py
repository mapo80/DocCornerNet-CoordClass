"""
Builds the batch extra/train_superfici: plain surfaces with no document (tables, walls, cloth, floors), cut out of the photos the
model already trains on. Why: every empty scene of the training is a COCO photo, full of objects, and the model learned that a frame
with little detail holds a document: on a phone it draws outlines on a bare table (MIGLIORAMENTO-MODELLO.md of the application, 22 December).

  source    the names of --lista (a training list: no test, no validation image is read) that are real photos: the background around the
            labelled document, or any part of an empty scene
  window    portrait like a phone's frame (9:16, 3:4) four times out of five, else 1:1 or 4:3; its long side 10 to 45% of the photo's and at
            least MIN_PX; away from the document by MARGIN of its box
  classes   by the detail left at 224 px (variance of the Laplacian): PIATTA < 60, POCO < 300, the rest; QUOTE says how many of each
  output    the window enlarged to OUT_LONG px, as a surface seen from close by is; JPEG, quality from the name
  a window is refused when the detector --lib/--modello (one that finds nothing on blurred empty scenes) sees a document in it

Everything is drawn from the name of the photo: the same inputs give the same batch.

  build.py --dataset <DocCornerDataset, the version of data/sources.json> --lista <train list> --uscita <folder> --lib <liblive> --modello <.tflite> --banco <tools/model-eval>
           [--n 2000] [--scartate <file with the names of the photos refused by eye>] [--processi 4]
"""
import argparse
import collections
import hashlib
import io
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

MIN_PX, OUT_LONG, MARGIN = 110, 640, 0.10
CLASSES = (("piatta", 60.0, 0.55), ("poco", 300.0, 0.30), ("ricca", 1e12, 0.15))     # name, upper bound of the detail, share
SYNTHETIC = ("train", "syn")                                                        # prefixes of generated images: pasted documents
PER_SOURCE = 0.18                                                                    # at most this share of the batch from one collection
CORNERS = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]


def seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def collection(name):
    return name.rsplit(".", 1)[0].rstrip("0123456789").rstrip("_")


def detail(rgb):
    grey = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (224, 224), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def windows(name, W, H, quad, tries=60):
    """Windows of the photo with no pixel of the document's enlarged box, in the order drawn from the name."""
    rng = random.Random(seed("superfici", name))
    box = None
    if quad is not None:
        x, y = quad[:, 0] * W, quad[:, 1] * H
        mx, my = MARGIN * (x.max() - x.min()), MARGIN * (y.max() - y.min())
        box = (x.min() - mx, y.min() - my, x.max() + mx, y.max() + my)
    for _ in range(tries):
        aspect = rng.choice((9 / 16, 9 / 16, 3 / 4, 3 / 4, 1.0, 4 / 3)) if rng.random() < 0.9 else 9 / 16
        long = rng.uniform(0.10, 0.45) * max(W, H)
        w, h = (long * aspect, long) if aspect <= 1 else (long, long / aspect)
        if long < MIN_PX or w > W or h > H:
            continue
        x0, y0 = rng.uniform(0, W - w), rng.uniform(0, H - h)
        if box and x0 < box[2] and x0 + w > box[0] and y0 < box[3] and y0 + h > box[1]:
            continue
        yield tuple(int(round(v)) for v in (x0, y0, x0 + w, y0 + h))


def candidates(job):
    """At most one window per class for every photo of a shard."""
    shard, wanted = job
    out = []
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=100):
        for r in batch.to_pylist():
            if r["filename"] not in wanted:
                continue
            im = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), 1)
            if im is None:
                continue
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            H, W = im.shape[:2]
            quad = None if r["is_negative"] else np.array([r[c] for c in CORNERS], float).reshape(4, 2)
            seen = set()
            for w in windows(r["filename"], W, H, quad):
                cut = im[w[1]:w[3], w[0]:w[2]]
                d = detail(cut)
                k = next(c for c, top, _ in CLASSES if d < top)
                if k in seen or cut.mean() < 12 or (cut.std() < 1.0):          # black bars and flat fills are not surfaces
                    continue
                seen.add(k)
                s = OUT_LONG / max(cut.shape[:2])
                big = cv2.resize(cut, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
                q = 80 + seed("q", r["filename"], k) % 16
                b = io.BytesIO()
                Image.fromarray(big).save(b, "JPEG", quality=q, optimize=True)
                out.append(dict(photo=r["filename"], window=w, photo_size=[W, H], classe=k, detail=round(d, 1), quality=q, bytes=b.getvalue(), size=[big.shape[1], big.shape[0]]))
                if len(seen) == len(CLASSES):
                    break
    return out


def clean(job):
    """The candidates in which the detector sees no document."""
    rows, lib, model, bench = job
    sys.path[:0] = [str(Path(bench) / "live"), str(bench)]
    import replay
    m = replay.Modulo(str(lib), str(model), etichetta="superfici")
    keep = []
    for r in rows:
        im = cv2.cvtColor(cv2.imdecode(np.frombuffer(r["bytes"], np.uint8), 1), cv2.COLOR_BGR2RGB)
        m.azzera()
        keep.append(not m.dal_vivo(np.dstack([im, np.full(im.shape[:2], 255, np.uint8)]).copy(), 1000.0)["det"])
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--dataset", "--lista", "--uscita", "--lib", "--modello", "--banco"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--scartate", type=Path)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--processi", type=int, default=4)
    args = ap.parse_args()
    names = [n for n in args.lista.read_text().split() if not n.startswith(SYNTHETIC)]
    names = set(sorted(names, key=lambda n: seed("ordine", n))[:9 * args.n // 2])      # enough photos, whatever their collection
    shards = sorted((args.dataset / "train").glob("*.parquet")) + sorted((args.dataset / "val").glob("*.parquet"))
    with ProcessPoolExecutor(args.processi) as ex:
        found = [r for part in ex.map(candidates, [(s, names) for s in shards]) for r in part]
        # val/ holds validation documents some lists train on, never empty scenes: only the names of the list are read above
        parts = [found[i::args.processi] for i in range(args.processi)]
        keeps = list(ex.map(clean, [(p, args.lib, args.modello, args.banco) for p in parts]))
    ok = [r for p, k in zip(parts, keeps) for r, good in zip(p, k) if good]
    print(f"{len(names)} foto lette, {len(found)} finestre, {len(found) - len(ok)} scartate perché il rilevatore vede un documento")
    refused = set(args.scartate.read_text().split()) if args.scartate and args.scartate.exists() else set()
    ok = [r for r in ok if r["photo"] not in refused]
    ok.sort(key=lambda r: seed("scelta", r["photo"], r["classe"]))
    chosen, per, used = [], collections.Counter(), set()
    for k, _, share in CLASSES:
        n = 0
        for r in ok:
            c = collection(r["photo"])
            if n >= round(share * args.n):
                break
            if r["classe"] != k or r["photo"] in used or per[c] >= PER_SOURCE * args.n:
                continue
            chosen.append(r); per[c] += 1; used.add(r["photo"]); n += 1
        print(f"  {k}: {n}")
    chosen.sort(key=lambda r: seed("nome", r["photo"], r["classe"]))
    args.uscita.mkdir(parents=True, exist_ok=True)
    out_names, rows = [], []
    with open(args.uscita / "provenance.jsonl", "w") as log:
        for i, r in enumerate(chosen):
            n = f"trainsuperficiempty_{i:06d}.jpg"
            out_names.append(n)
            rows.append(dict(image=dict(bytes=r["bytes"], path=n), filename=n, is_negative=True, **{c: None for c in CORNERS}))
            log.write(json.dumps(dict(split="train_superfici", filename=n, label="background_none", scene_photo=r["photo"], scene_window=r["window"], scene_size=r["photo_size"],
                                      classe=r["classe"], detail_224=r["detail"], width=r["size"][0], height=r["size"][1], jpeg_quality=r["quality"])) + "\n")
    schema = pa.schema([("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("filename", pa.string()), ("is_negative", pa.bool_())] + [(c, pa.float32()) for c in CORNERS])
    for old in args.uscita.glob("*.parquet"):
        old.unlink()
    for j in range(0, len(rows), 1000):
        pq.write_table(pa.Table.from_pylist(rows[j:j + 1000], schema=schema), args.uscita / f"data-{j // 1000:05d}.parquet")
    (args.uscita / "names.txt").write_text("\n".join(out_names) + "\n")
    print(f"{len(rows)} immagini in {args.uscita}; raccolte: {per.most_common(12)}")


if __name__ == "__main__":
    main()
