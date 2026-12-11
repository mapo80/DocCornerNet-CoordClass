"""
Perceptual fingerprints of every real image of train, val and test (synthetics skipped; test_reviewed is a
subset of test). One shard at a time, one image decoded at a time (JPEG draft mode: reduced-size decoding).

Per image:
  full_phash  64-bit DCT hash of the whole frame (32x32 gray)            -> near-duplicates of the photo
  full_thumb  16x16 gray of the whole frame                              -> same scene between neighbouring indices
  doc_phash   64-bit DCT hash of the document rectified to 64x64 gray    -> same physical document in another scene
  doc_thumb   16x16 gray of the rectified document
  width, height of the stored image

    python hash_images.py <dataset_dir> <out.npz>
"""
import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

CORNERS = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
N = 32
_k = np.arange(N)
DCT = np.sqrt(2.0 / N) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * N))
DCT[0] /= np.sqrt(2.0)


def phash(gray32):
    """Classic pHash: 8x8 low frequencies of the 32x32 DCT (DC excluded from the median), one bit each."""
    d = DCT @ gray32.astype(np.float64) @ DCT.T
    low = d[:8, :8].ravel()
    bits = low > np.median(low[1:])
    return np.packbits(bits).view(">u8")[0]


def main(root, out):
    root = Path(root)
    names, splits, fph, fth, dph, dth, wh = [], [], [], [], [], [], []
    for split in ("train", "val", "test"):
        for shard in sorted((root / split).glob("*.parquet")):
            t = pq.read_table(shard, columns=["filename", "image", "is_negative"] + CORNERS)
            fn = t["filename"].to_pylist()
            neg = t["is_negative"].to_numpy(zero_copy_only=False)
            xy = np.stack([t[c].to_numpy(zero_copy_only=False) for c in CORNERS], axis=1)
            images = t["image"]
            for i, name in enumerate(fn):
                if name.startswith("synth"):
                    continue
                data = images[i].as_py()["bytes"]
                im = Image.open(io.BytesIO(data))
                w, h = im.size
                im.draft("L", (256, 256))
                im = im.convert("L")
                sw, sh = im.size
                g32 = np.asarray(im.resize((N, N), Image.BOX), np.float32)
                g16 = np.asarray(im.resize((16, 16), Image.BOX), np.uint8)
                if not neg[i]:
                    q = xy[i].reshape(4, 2) * [sw, sh]
                    # PERSPECTIVE maps output (x, y) to input; with QUAD PIL computes it from the 4 corners
                    # (order: upper-left, lower-left, lower-right, upper-right).
                    quad = (*q[0], *q[3], *q[2], *q[1])
                    doc = im.transform((64, 64), Image.QUAD, quad, Image.BILINEAR)
                    d32 = np.asarray(doc.resize((N, N), Image.BOX), np.float32)
                    dph.append(phash(d32))
                    dth.append(np.asarray(doc.resize((16, 16), Image.BOX), np.uint8))
                else:
                    dph.append(np.uint64(0))
                    dth.append(np.zeros((16, 16), np.uint8))
                names.append(name); splits.append(split)
                fph.append(phash(g32)); fth.append(g16); wh.append((w, h))
            del t, images
            print(split, shard.name, len(names), flush=True)
    np.savez_compressed(out, names=np.array(names), splits=np.array(splits),
                        full_phash=np.array(fph, np.uint64), full_thumb=np.stack(fth),
                        doc_phash=np.array(dph, np.uint64), doc_thumb=np.stack(dth), wh=np.array(wh, np.int32))


if __name__ == "__main__":
    main(*sys.argv[1:])
