"""
Which real images of the dataset are related: the base of every split built in this folder.

From the perceptual fingerprints of the real images of train, val and test (hashes.npz, made by
hash_images.py: one shard and one image at a time, about 8 minutes and 1.4 GB) and the image bytes, it writes:

  relations/groups.tsv     split, filename, group, group_size, one row per real image (the rows in the order
                           of hashes.npz). A group is a connected component of three relations, across splits
                           and sources:
                             - same bytes (SHA-1 of the stored file);
                             - near-duplicate frame: pHash of the frame at most 4 bits apart and correlation
                               of the 16x16 thumbnails at least 0.90;
                             - same physical document in another photo: pHash of the document rectified by
                               its label at most 4 bits apart and thumbnail correlation at least 0.95
                               (this is what ties the frames of one MIDV-500 document together).
                           The group id is the smallest row index of the component.
  relations/halo.tsv.gz    pairs of images of different groups that only look alike (frame pHash at most 12
                           and thumbnail correlation at least 0.80, or document pHash at most 6 and correlation
                           at least 0.80). Looked at by eye: about a third of such pairs are the same document
                           or session. Splits keep the halo of a protected set out of training, one hop.

The thresholds were checked by eye on 32 pairs per band (work/gradino0/controllo/soglie.jpg, residui.jpg), not
measured on a labelled sample. Synthetic images are not here: provenance.jsonl ties them to their sources.

    python splits/relations.py <dataset_dir> <hashes.npz>         # writes splits/relations/
"""
import argparse
import collections
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], np.uint8)
STRICT_FRAME, STRICT_FRAME_CORR = 4, 0.90
STRICT_DOC, STRICT_DOC_CORR = 4, 0.95
HALO_FRAME, HALO_DOC, HALO_CORR = 12, 6, 0.80


def hamming_to_all(a, b):
    """Hamming distances between the 64-bit hashes a[i] (n,) and every b (m,): (n, m) uint8."""
    x = (a[:, None] ^ b[None, :]).view(np.uint16).reshape(len(a), len(b), 4)
    return POP16[x].sum(axis=2, dtype=np.uint8)


def zthumb(t):
    t = t.reshape(len(t), -1).astype(np.float32)
    t -= t.mean(axis=1, keepdims=True)
    t /= np.sqrt((t ** 2).sum(axis=1, keepdims=True)) + 1e-6
    return t


def pairs(hashes, rows, max_dist):
    """Pairs (i < j) of `rows` whose hashes differ by at most max_dist bits, with the distance."""
    h = hashes[rows]
    A, B, D = [], [], []
    for s in range(0, len(rows), 256):
        dist = hamming_to_all(h[s:s + 256], h)
        ii, jj = np.nonzero(dist <= max_dist)
        keep = jj > ii + s
        A.append(rows[ii[keep] + s]); B.append(rows[jj[keep]]); D.append(dist[ii[keep], jj[keep]])
    return np.concatenate(A), np.concatenate(B), np.concatenate(D)


def image_facts(dataset, wanted):
    """(split, filename) -> (SHA-1 of the image bytes, is_negative), one shard at a time, in batches."""
    out = {}
    for split in sorted({s for s, _ in wanted}):
        for shard in sorted((dataset / split).glob("*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=250, columns=["filename", "is_negative", "image"]):
                names = batch.column("filename").to_pylist()
                neg = batch.column("is_negative").to_pylist()
                data = batch.column("image").field("bytes").to_pylist()
                for n, g, b in zip(names, neg, data):
                    if (split, n) in wanted:
                        out[(split, n)] = (hashlib.sha1(b).hexdigest(), bool(g))
    missing = wanted - out.keys()
    if missing:
        raise SystemExit(f"{len(missing)} images of hashes.npz are not in {dataset}, e.g. {sorted(missing)[:3]}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("hashes", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "relations")
    args = ap.parse_args()

    h = np.load(args.hashes)
    name, split = h["names"].tolist(), h["splits"].tolist()
    n = len(name)
    facts = image_facts(args.dataset, set(zip(split, name)))
    sha = [facts[k][0] for k in zip(split, name)]
    neg = np.array([facts[k][1] for k in zip(split, name)])
    z, zd = zthumb(h["full_thumb"]), zthumb(h["doc_thumb"])

    fa, fb, fd = pairs(h["full_phash"], np.arange(n), HALO_FRAME)
    fc = (z[fa] * z[fb]).sum(axis=1)
    pos = np.nonzero(~neg)[0]
    da, db, dd = pairs(h["doc_phash"], pos, HALO_DOC)
    dc = (zd[da] * zd[db]).sum(axis=1)

    parent = np.arange(n)

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)              # the root is the smallest row of the component

    first = {}
    for k, s in enumerate(sha):
        union(first.setdefault(s, k), k)
    strict_f = (fd <= STRICT_FRAME) & (fc >= STRICT_FRAME_CORR)
    strict_d = (dd <= STRICT_DOC) & (dc >= STRICT_DOC_CORR)
    for a, b in zip(np.r_[fa[strict_f], da[strict_d]], np.r_[fb[strict_f], db[strict_d]]):
        union(a, b)
    group = np.array([find(i) for i in range(n)])
    size = collections.Counter(group.tolist())

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "groups.tsv", "w") as f:
        f.write("split\tfilename\tgroup\tgroup_size\n")
        for k in range(n):
            f.write(f"{split[k]}\t{name[k]}\t{group[k]}\t{size[group[k]]}\n")

    loose = np.r_[(fd <= HALO_FRAME) & (fc >= HALO_CORR), (dd <= HALO_DOC) & (dc >= HALO_CORR)]
    A, B = np.r_[fa, da][loose], np.r_[fb, db][loose]
    other = group[A] != group[B]
    halo = sorted({tuple(sorted((name[a], name[b]))) for a, b in zip(A[other].tolist(), B[other].tolist())})
    # mtime 0: the same pairs give the same bytes
    with open(args.out / "halo.tsv.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as f:
        f.write(b"filename_a\tfilename_b\n")
        f.write("".join(f"{a}\t{b}\n" for a, b in halo).encode())
    print(f"{n} images, {len(size)} groups ({sum(v > 1 for v in size.values())} with more than one image), "
          f"{len(halo)} halo pairs -> {args.out}")


if __name__ == "__main__":
    main()
