"""Relations of the rendered frames of a batch with the protected sets, with the thresholds of splits/relations.py.
Protected: the names of v2_1 val, control, test_clean, test_seen, crit28/val, crit28_valdocs/val; extended with every
member of their groups (relations/groups.tsv) and their halo (relations/halo.tsv.gz, one hop). A frame is dropped if it
is strictly related (same frame: pHash <= 4 and corr >= 0.90; same document: doc pHash <= 4 and corr >= 0.95) or in the
halo (frame pHash <= 12 and corr >= 0.80, or doc pHash <= 6 and corr >= 0.80) of any of them.
Also reported (not dropped): the same relations with the training list (crit28_valdocs/train.txt).
HASHES_NPZ: the fingerprints of the real images of the dataset (splits/hash_images.py <dataset_dir> <out.npz>).
usage: python3 -I relcheck.py FP_NPZ HASHES_NPZ OUT_PREFIX [SPLITS_DIR=the splits folder of this repository]
writes OUT_PREFIX_drop.tsv (name, kind, protected image, its list, distances) and OUT_PREFIX_rel.json"""
import collections
import gzip
import json
import os
import sys

import numpy as np

SPLITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "splits")
LISTS = {"val": "v2_1/val.txt", "control": "v2_1/control.txt", "test_clean": "v2_1/test_clean.txt", "test_seen": "v2_1/test_seen.txt",
         "crit28_val": "v2_1/crit28/val.txt", "crit28_valdocs_val": "v2_1/crit28_valdocs/val.txt"}
TRAIN = "v2_1/crit28_valdocs/train.txt"
POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], np.uint8)


def ham(a, b):
    x = (np.uint64(a) ^ b).view(np.uint16).reshape(len(b), 4)
    return POP16[x].sum(1)


def z(t):
    t = t.reshape(len(t), -1).astype(np.float32)
    t -= t.mean(1, keepdims=True)
    t /= np.sqrt((t ** 2).sum(1, keepdims=True)) + 1e-6
    return t


def main(fp_npz, hashes_npz, out_prefix, S=SPLITS):
    H = np.load(hashes_npz)
    names = [str(n) for n in H["names"]]
    pos = {n: i for i, n in enumerate(names)}
    where = {}
    for k, p in LISTS.items():
        for n in open(f"{S}/{p}").read().split():
            where.setdefault(n, k)
    group, members = {}, collections.defaultdict(list)
    for line in open(f"{S}/relations/groups.tsv").read().splitlines()[1:]:
        sp, fn, g, _ = line.split("\t")
        group[fn] = g
        members[g].append(fn)
    prot = {n: f"{k}" for n, k in where.items() if n in pos}
    for n, k in list(prot.items()):
        for m in members.get(group.get(n), []):
            prot.setdefault(m, f"gruppo di {k}")
    with gzip.open(f"{S}/relations/halo.tsv.gz", "rt") as fh:
        next(fh)
        for line in fh:
            a, b = line.rstrip("\n").split("\t")
            if a in where and b not in prot:
                prot[b] = f"alone di {where[a]}"
            if b in where and a not in prot:
                prot[a] = f"alone di {where[b]}"
    idx = np.array(sorted(pos[n] for n in prot if n in pos))
    train = set(open(f"{S}/{TRAIN}").read().split())
    tidx = np.array(sorted(pos[n] for n in train if n in pos))
    F = np.load(fp_npz)
    res = {"protetti_estesi": len(idx), "per_origine": dict(collections.Counter(v.split(" di ")[0] if " di " in v else "lista" for v in prot.values()))}
    for label, I in (("protetti", idx), ("train", tidx)):
        fph, fth = H["full_phash"][I], z(H["full_thumb"][I])
        dph, dth = H["doc_phash"][I], z(H["doc_thumb"][I])
        hasdoc = dph != 0
        ft, dt = z(F["full_thumb"]), z(F["doc_thumb"])
        rows, cnt = [], collections.Counter()
        for j, n in enumerate(F["names"]):
            hf, cf = ham(F["full_phash"][j], fph), fth @ ft[j]
            hd, cd = ham(F["doc_phash"][j], dph), dth @ dt[j]
            hd = np.where(hasdoc, hd, 99)
            kinds = {"stretta_fotogramma": (hf <= 4) & (cf >= 0.90), "stretta_documento": (hd <= 4) & (cd >= 0.95),
                     "alone": ((hf <= 12) & (cf >= 0.80)) | ((hd <= 6) & (cd >= 0.80))}
            hit = False
            for kind, msk in kinds.items():
                for i in np.nonzero(msk)[0][:3]:
                    nm = names[I[i]]
                    rows.append((str(n), kind, nm, prot.get(nm, "train"), int(hf[i]), round(float(cf[i]), 3), int(hd[i]), round(float(cd[i]), 3)))
                if msk.any():
                    cnt[kind] += 1
                    hit = True
            cnt["con_relazione"] += hit
        res[label] = {"fotogrammi": int(len(F["names"])), **cnt}
        res[f"{label}_sorgenti_colpite"] = dict(collections.Counter(r[2].rsplit("_", 1)[0] for r in rows).most_common(20))
        with open(f"{out_prefix}_{'drop' if label == 'protetti' else 'train_rel'}.tsv", "w") as fo:
            fo.write("name\tkind\timage\tlist\tframe_phash\tframe_corr\tdoc_phash\tdoc_corr\n")
            for r in rows:
                fo.write("\t".join(map(str, r)) + "\n")
    json.dump(res, open(f"{out_prefix}_rel.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
