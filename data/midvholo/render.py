"""Render the chosen frames: read each member's bytes from the tar by offset (a local images.tar, or its URL read by byte range:
nothing extracted, no code of the archive run), resize to the dataset's size, re-encode, estimate the hand (skin beside a side),
and fingerprint the exported image exactly as splits/hash_images.py does (full and rectified-document pHash and 16x16 thumbnails).
usage: python3 -I render.py SELECTION_JSON TAR_OR_URL INDEX_TSV STAGING_DIR PREFIX [WORKERS=2]
writes STAGING_DIR/images/<PREFIX>doc_NNNNNN.jpg, STAGING_DIR/render.json, STAGING_DIR/fp.npz"""
import io
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import export_frame, open_text, order_ok, read_member, skin_share  # noqa: E402

N = 32
_k = np.arange(N)
DCT = np.sqrt(2.0 / N) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * N))
DCT[0] /= np.sqrt(2.0)


def phash(g):
    d = DCT @ g.astype(np.float64) @ DCT.T
    low = d[:8, :8].ravel()
    return np.packbits(low > np.median(low[1:])).view(">u8")[0]


def fingerprint(data, lab):
    """As hash_images.py: draft L 256, 32x32 BOX pHash and 16x16 thumb of the frame and of the document rectified to 64x64."""
    im = Image.open(io.BytesIO(data))
    im.draft("L", (256, 256))
    im = im.convert("L")
    sw, sh = im.size
    g32 = np.asarray(im.resize((N, N), Image.BOX), np.float32)
    g16 = np.asarray(im.resize((16, 16), Image.BOX), np.uint8)
    q = np.asarray(lab, float) * [sw, sh]
    doc = im.transform((64, 64), Image.QUAD, (*q[0], *q[3], *q[2], *q[1]), Image.BILINEAR)
    d32 = np.asarray(doc.resize((N, N), Image.BOX), np.float32)
    return phash(g32), g16, phash(d32), np.asarray(doc.resize((16, 16), Image.BOX), np.uint8)


TAR = OFFS = STAGE = None


def init(tar, offs, stage):
    global TAR, OFFS, STAGE
    TAR, OFFS, STAGE = tar, offs, stage


def work(job):
    name, r = job
    off, size = OFFS[r["member"]]
    data = read_member(TAR, off, size)
    jpg, w, h, qual, rgb = export_frame(data, r["W"], r["H"], name)
    lab = np.asarray(r["label"])
    if not order_ok(lab):
        raise ValueError(f"{name}: label not in the order convention")
    with open(os.path.join(STAGE, "images", name), "wb") as fh:
        fh.write(jpg)
    fp = fingerprint(jpg, lab)
    return name, w, h, qual, len(jpg), skin_share(rgb, lab), fp


def main(sel_json, tar, index_tsv, stage, prefix, workers=2):
    sel = json.load(open(sel_json))
    want = {r["member"] for r in sel}
    offs = {}
    for line in open_text(index_tsv):
        f = line.rstrip("\n").split("\t")
        if f[0] in want:
            offs[f[0]] = (int(f[1]), int(f[2]))
    missing = want - set(offs)
    if missing:
        raise SystemExit(f"{len(missing)} members not in the index, e.g. {sorted(missing)[:3]}")
    os.makedirs(os.path.join(stage, "images"), exist_ok=True)
    jobs = [(f"{prefix}doc_{i:06d}.jpg", r) for i, r in enumerate(sel)]
    out, fph, fth, dph, dth = [], [], [], [], []
    with Pool(int(workers), initializer=init, initargs=(tar, offs, stage)) as pool:
        for k, (name, w, h, qual, nbytes, skin, fp) in enumerate(pool.imap(work, jobs, chunksize=8)):
            r = dict(jobs[k][1])
            r.update(filename=name, width=w, height=h, jpeg_quality=qual, bytes=nbytes, skin=round(skin, 4))
            out.append(r)
            fph.append(fp[0]); fth.append(fp[1]); dph.append(fp[2]); dth.append(fp[3])
            if k % 500 == 0:
                print(k, name, flush=True)
    json.dump(out, open(os.path.join(stage, "render.json"), "w"))
    np.savez_compressed(os.path.join(stage, "fp.npz"), names=np.array([r["filename"] for r in out]), full_phash=np.array(fph, np.uint64),
                        full_thumb=np.stack(fth), doc_phash=np.array(dph, np.uint64), doc_thumb=np.stack(dth))
    print("rendered", len(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
