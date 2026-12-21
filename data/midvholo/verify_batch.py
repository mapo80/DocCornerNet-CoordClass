"""Checks of a packed external batch (train_midvholo): rows, provenance.jsonl and names.txt name the same images; every
label in [0, 1], convex, in the order convention (check_v2_1.py order_ok), equal to the label recomputed from the source quad
and the real source frame size (tar index: JPEG header of every frame); area in provenance equal to the label's; every image
decodes at the size in provenance; no image of an excluded identity; the source size against the coordinate rule of the
inventory (1080x1920 when the quad fits it within 1.3).
usage: python3 -I verify_batch.py SPLIT_DIR TAR_INDEX_TSV OUT_JSON   (TAR_INDEX_TSV: data/midvholo/images_tar_index.tsv.gz)"""
import collections
import glob
import io
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import convex, open_text, order_ok, parea, to_label  # noqa: E402

COLS = ["corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y", "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y"]


def main(split_dir, index_tsv, out_json):
    real = {}
    for line in open_text(index_tsv):
        f = line.rstrip("\n").split("\t")
        if f[3]:
            real[f[0]] = (int(f[3]), int(f[4]))
    prov = {p["filename"]: p for p in map(json.loads, open(os.path.join(split_dir, "provenance.jsonl")))}
    names = open(os.path.join(split_dir, "names.txt")).read().split()
    excl = {l.split("\t")[0] for l in open(os.path.join(split_dir, "excluded_documents.txt")).read().splitlines()[1:] if l.strip()}
    pb = collections.defaultdict(list)
    rows = {}
    for f in sorted(glob.glob(os.path.join(split_dir, "data-*.parquet"))):
        t = pq.read_table(f)
        for i, n in enumerate(t["filename"].to_pylist()):
            if n in rows:
                pb["nome_doppio"].append(n)
            im = Image.open(io.BytesIO(t["image"][i].as_py()["bytes"]))
            rows[n] = (np.array([t[c][i].as_py() for c in COLS], float).reshape(4, 2), t["is_negative"][i].as_py(), im.size, im.format,
                       t["image"][i].as_py()["path"], bool(im.getexif()))
    if set(rows) != set(prov) or sorted(names) != sorted(rows) or len(names) != len(set(names)):
        pb["righe_provenance_names_diversi"].append(len(set(rows) ^ set(prov)) + len(set(rows) ^ set(names)))
    clip_size = collections.defaultdict(set)
    for n, (lab, neg, size, fmt, path, exif) in rows.items():
        p = prov[n]
        if neg or path != n or fmt != "JPEG" or exif:
            pb["riga_anomala"].append(n)
        if not ((lab >= 0) & (lab <= 1)).all():
            pb["fuori_0_1"].append(n)
        if not order_ok(lab):
            pb["ordine"].append(n)
        if not convex(lab):
            pb["non_convesso"].append(n)
        if abs(parea(lab) - p["label_area"]) > 1e-4:
            pb["area_diversa"].append(n)
        if list(size) != [p["width"], p["height"]]:
            pb["dimensione_immagine"].append(n)
        W, H = real[p["source_member"]]
        clip_size[p["video"]].add((W, H))
        if [W, H] != p["source_size"]:
            pb["dimensione_sorgente"].append(n)
        again, kind = to_label(p["source_quad"], W, H)
        if again is None or np.abs(again - lab).max() > 2e-6 or kind != p["label_conversion"]:
            pb["etichetta_non_ricalcolabile"].append(n)
        if kind == "dentro":
            # the label is the source quad scaled: in exported pixels, same points (any order)
            q = np.asarray(p["source_quad"], float) / [W, H]
            d = max(np.min(np.abs(q - x).sum(1)) for x in lab) * max(size)
            if d > 0.5:
                pb["etichetta_diversa_dal_quad"].append(n)
        if str(p["document_id"]) in excl:
            pb["identita_esclusa"].append(n)
    # the inventory's coordinate rule against the real size, per clip of the batch
    rule = collections.Counter()
    for clip, s in clip_size.items():
        W, H = next(iter(s))
        qs = [np.asarray(p["source_quad"], float) for p in prov.values() if p["video"] == clip]
        mx = max(q[:, 0].max() for q in qs) / 1080
        my = max(q[:, 1].max() for q in qs) / 1920
        guess = (1080, 1920) if max(mx, my) <= 1.3 else (2160, 3840)
        rule["uguale" if guess == (W, H) else "diversa"] += 1
        if len(s) != 1:
            pb["clip_con_piu_dimensioni"].append(clip)
    res = {"immagini": len(rows), "problemi": {k: len(v) for k, v in pb.items()}, "esempi": {k: v[:5] for k, v in pb.items()},
           "regola_coordinate_vs_dimensione_reale_(clip_del_lotto)": dict(rule),
           "sorgente_per_dimensione": dict(collections.Counter(f"{p['source_size'][0]}x{p['source_size'][1]} {p['device']}" for p in prov.values())),
           "ordine_ok": int(sum(order_ok(r[0]) for r in rows.values())),
           "area_etichetta_min_max": [round(min(parea(r[0]) for r in rows.values()), 4), round(max(parea(r[0]) for r in rows.values()), 4)]}
    json.dump(res, open(out_json, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    sys.exit(1 if pb else 0)


if __name__ == "__main__":
    main(*sys.argv[1:4])
