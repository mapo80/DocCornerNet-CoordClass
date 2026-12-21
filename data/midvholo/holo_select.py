"""MIDV-Holo: choose the frames of the training batch and the identities kept apart as an external control.
Identity = (ID|passport, type, index): the 7 clips of one physical document data (origins x3 and the 4 fraud kinds).
ANN_DIR: markup/ and metadata/ of MIDV-Holo (markup.tar and metadata.tar of ftp://smartengines.com/midv-holo/, unpacked).
TAR_INDEX_TSV: the index of images.tar (tarindex.py; data/midvholo/images_tar_index.tsv.gz).
usage: python3 -I holo_select.py ANN_DIR TAR_INDEX_TSV OUT_DIR [N_CONTROL=15]
writes OUT_DIR/holo_selection.json (chosen frames), OUT_DIR/ext_midvholo_ctrl.txt (control identities and their clips),
OUT_DIR/holo_select_stats.json"""
import collections
import glob
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import metrics, open_text, thin, to_label  # noqa: E402

SEED = 20261221
PER_CLIP_MAX = 8            # no clip dominates
FILL_PER_COND = 60          # "a sample per light condition": thinned poses of 10-20% area added per light condition


def load(A):
    meta = {}
    for f in glob.glob(f"{A}/metadata/*.json"):
        for cond, d in json.load(open(f)).items():
            for dev, paths in d.items():
                for p in paths:
                    meta[p.replace("images/", "", 1)] = (cond, dev)
    by = collections.defaultdict(list)
    for f in glob.glob(f"{A}/markup/**/*.json", recursive=True):
        rel = os.path.relpath(os.path.dirname(f), f"{A}/markup")
        d = json.load(open(f))["document"]
        q = list(d["templates"].values())[0]["template_quad"]
        by[rel].append((os.path.basename(f)[:-5], q, d["document_type"]))
    return meta, by


def main(ann_dir, index_tsv, out_dir, n_control=15):
    n_control = int(n_control)
    meta, by = load(ann_dir)
    sizes = {}
    for line in open_text(index_tsv):
        name, off, size, w, h, o = line.rstrip("\n").split("\t")
        if name.endswith(".jpg") and w:
            sizes[name] = (int(w), int(h), o)
    ident = lambda rel: (rel.split("/")[-2], *rel.split("/")[-1].split("_")[:2])
    ids = sorted({ident(r) for r in by})
    # control: n_control identities, one per template type at most, alternating ID / passport, seeded
    rng = random.Random(SEED)
    types = collections.defaultdict(list)
    for i in ids:
        types[(i[0], i[1])].append(i)
    tkeys = sorted(types)
    rng.shuffle(tkeys)
    idk = [t for t in tkeys if t[0] == "ID"]
    psk = [t for t in tkeys if t[0] == "passport"]
    pick = []
    while len(pick) < n_control:
        src = idk if len(pick) % 2 == 0 else psk
        t = src.pop()
        pick.append(rng.choice(sorted(types[t])))
    control = set(pick)

    stats = collections.Counter()
    refused = collections.Counter()
    chosen, fill = [], collections.defaultdict(list)
    missing_member = []
    for rel in sorted(by):
        fr = sorted(by[rel])
        cond, dev = meta.get(rel, ("?", "?"))
        iid = ident(rel)
        member = lambda fn: f"images/{rel}/{fn}"
        wh = [sizes.get(member(fn)) for fn, _, _ in fr]
        if any(x is None for x in wh):
            missing_member.append(rel)
            continue
        if len({x[:2] for x in wh}) != 1 or any(x[2] not in ("", "1") for x in wh):
            raise SystemExit(f"{rel}: frames of several sizes or with EXIF orientation {set(wh)}")
        W, H = wh[0][:2]
        stats[f"clip {W}x{H} {dev}"] += 1
        if iid in control:
            stats["fotogrammi_controllo"] += len(fr)
            continue
        rows = []
        for fn, q, dt in fr:
            m = metrics(q, W, H)
            lab, kind = to_label(q, W, H)
            stats["fotogrammi_train_possibili"] += 1
            if lab is None:
                refused[kind] += 1
                continue
            tags = []
            if m["out"] > 0:
                tags.append("fuori")
            if m["mind"] < 0.02:
                tags.append("bordo")
            if 0.05 <= m["area"] < 0.10 or m["area"] < 0.05:
                tags.append("piccolo")
            if m["fold"] >= 20:
                tags.append("rot20_45")
            if m["pers"] >= 15:
                tags.append("prospettiva")
            rows.append(dict(clip=rel, frame=fn, member=member(fn), W=W, H=H, quad=q, label=lab.round(6).tolist(),
                             label_kind=kind, document_type=dt, identity="_".join(iid), condition=cond, device=dev,
                             category="/".join(rel.split("/")[:-2]), tags=tags, **m))
        core = [r for r in rows if {"fuori", "bordo", "piccolo"} & set(r["tags"])]
        kept = set(thin([(r["frame"], W, H, r["quad"]) for r in core]))
        core = [r for r in core if r["frame"] in kept]
        if len(core) > PER_CLIP_MAX:
            idx = np.linspace(0, len(core) - 1, PER_CLIP_MAX).round().astype(int)
            core = [core[i] for i in sorted(set(idx))]
        for r in core:
            r["motivo"] = "fuori_bordo_piccolo"
        chosen += core
        taken = {r["frame"] for r in core}
        rest = [r for r in rows if r["frame"] not in taken and 0.10 <= r["area"] < 0.20]
        kept = set(thin([(r["frame"], W, H, r["quad"]) for r in rest]))
        fill[cond] += [r for r in rest if r["frame"] in kept]
    for cond in sorted(fill):
        pool = fill[cond]
        rng.shuffle(pool)
        per_clip = collections.Counter(r["clip"] for r in chosen)
        added = 0
        for r in pool:
            if added >= FILL_PER_COND or per_clip[r["clip"]] >= PER_CLIP_MAX + 2:
                continue
            r["motivo"] = "campione_luce"
            chosen.append(r)
            per_clip[r["clip"]] += 1
            added += 1
    chosen.sort(key=lambda r: (r["clip"], r["frame"]))
    os.makedirs(out_dir, exist_ok=True)
    json.dump(chosen, open(f"{out_dir}/holo_selection.json", "w"))
    ctrl_clips = sorted(r for r in by if ident(r) in control)
    with open(f"{out_dir}/ext_midvholo_ctrl.txt", "w") as fo:
        fo.write("# MIDV-Holo: identities kept apart as an external control (never in training): identity, then its clips (images/<clip>/img_*.jpg, markup/<clip>/*.json)\n")
        for i in sorted(control):
            fo.write(f"identity\t{'_'.join(i)}\n")
        for c in ctrl_clips:
            fo.write(f"clip\t{c}\t{'_'.join(ident(c))}\t{meta.get(c, ('?', '?'))[0]}\t{meta.get(c, ('?', '?'))[1]}\t{len(by[c])}\n")
    s = {"clip": dict(stats), "rifiutati_per_etichetta": dict(refused), "clip_senza_fotogrammi_nel_tar": missing_member,
         "identita": len(ids), "identita_controllo": sorted("_".join(i) for i in control), "clip_controllo": len(ctrl_clips),
         "scelti": len(chosen), "per_motivo": dict(collections.Counter(r["motivo"] for r in chosen)),
         "per_luce": dict(sorted(collections.Counter(r["condition"] for r in chosen).items())),
         "per_tag": dict(collections.Counter(t for r in chosen for t in r["tags"])),
         "per_etichetta": dict(collections.Counter(r["label_kind"] for r in chosen)),
         "per_categoria": dict(collections.Counter(r["category"] for r in chosen)),
         "per_dispositivo": dict(collections.Counter(r["device"] for r in chosen)),
         "identita_nel_lotto": len({r["identity"] for r in chosen})}
    json.dump(s, open(f"{out_dir}/holo_select_stats.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(s, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
