"""Pack a rendered batch as a folder of DocCornerDataset_v2_1_extra: parquet shards with the dataset's schema (1000 rows
each), provenance.jsonl, names.txt and excluded_documents.txt (document_id, reason: the specimens the batch must not use).
Frames named in DROP_TSV (relations with the protected sets) are left out. The shards are written by write_shards, which
rebuild.py uses too: with pyarrow 23.0.1 the shards of the same rows are the same files byte for byte.
usage: python3 -I pack.py STAGING_DIR DROP_TSV EXCLUDED_TSV OUT_SPLIT_DIR EXTERNAL_SOURCE STATS_JSON
EXCLUDED_TSV: document_id <tab> reason, one per line (written as is under a header)."""
import collections
import json
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

COLS = ["corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y", "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y"]
SHARD = 1000
# the schema of every shard of the dataset (DocCornerDataset and its extra folder)
SCHEMA = pa.schema([("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("filename", pa.string()),
                    ("is_negative", pa.bool_())] + [(c, pa.float32()) for c in COLS])
LICENSE = "CC BY-SA 2.5 (Smart Engines; faces: Generated Photos)"
SKIN_HAND = 0.15


def band(v, B):
    for lo, hi, n in B:
        if lo <= v < hi:
            return n
    return B[-1][2]


AREA_B = [(0, .05, "<5%"), (.05, .10, "5-10%"), (.10, .20, "10-20%"), (.20, .40, "20-40%"), (.40, 9, ">=40%")]
BORD_B = [(-9, 0, "fuori"), (0, .02, "0-2%"), (.02, .05, "2-5%"), (.05, .10, "5-10%"), (.10, 9, ">=10%")]
ROT_B = [(0, 10, "0-10"), (10, 20, "10-20"), (20, 45.01, "20-45")]
PERS_B = [(0, 5, "<5"), (5, 15, "5-15"), (15, 30, "15-30"), (30, 999, ">=30")]


def dataset_row(name, data, label):
    """A row of a shard: the JPEG bytes, the file name, a document (not negative) with its 8 corners (normalised, our order)."""
    row = {"image": {"bytes": data, "path": name}, "filename": name, "is_negative": False}
    row.update({c: float(v) for c, v in zip(COLS, np.asarray(label, float).ravel())})
    return row


def write_shards(out_dir, rows):
    """data-NNNNN.parquet of SHARD rows each, snappy, one row group per shard (as the batches of the extra folder were written)."""
    os.makedirs(out_dir, exist_ok=True)
    for k in range(0, len(rows), SHARD):
        pq.write_table(pa.Table.from_pylist(rows[k:k + SHARD], schema=SCHEMA), os.path.join(out_dir, f"data-{k // SHARD:05d}.parquet"),
                       compression="snappy", row_group_size=SHARD)


def parea(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def main(stage, drop_tsv, excluded_tsv, out_dir, source, stats_json):
    rows = json.load(open(os.path.join(stage, "render.json")))
    drop = {}
    if drop_tsv != "-":
        for line in open(drop_tsv).read().splitlines()[1:]:
            f = line.split("\t")
            drop.setdefault(f[0], f"{f[1]}: {f[2]} ({f[3]})")
    excluded = [l.split("\t", 1) for l in open(excluded_tsv).read().splitlines() if l.strip() and not l.startswith("#")]
    exdoc = {e[0] for e in excluded}
    if os.path.exists(out_dir) and os.listdir(out_dir):
        sys.exit(f"{out_dir} is not empty")
    split = os.path.basename(os.path.normpath(out_dir))
    keep = [r for r in rows if r["filename"] not in drop]
    bad = [r["filename"] for r in keep if str(r.get("document_id", r.get("identity"))) in exdoc]
    if bad:
        sys.exit(f"{len(bad)} frames of an excluded document, e.g. {bad[:3]}")
    out, prov = [], []
    for r in keep:
        with open(os.path.join(stage, "images", r["filename"]), "rb") as fh:
            data = fh.read()
        lab = np.asarray(r["label"], float).ravel()
        out.append(dataset_row(r["filename"], data, lab))
        doc = r.get("document_id") or r["identity"]
        p = {"split": split, "filename": r["filename"], "label": "external_annotation", "external_source": source,
             "video": r["clip"], "document_id": doc, "frame": r["frame"], "source_member": r["member"],
             "source_size": [r["W"], r["H"]], "source_quad": r["quad"], "label_conversion": r["label_kind"],
             "condition": r["condition"], "device": r["device"], "width": r["width"], "height": r["height"],
             "jpeg_quality": r["jpeg_quality"], "area": round(r["area"], 5), "label_area": round(float(parea(lab.reshape(4, 2))), 5),
             "border": round(r["mind"], 5), "corners_out": r["out"], "rotation": round(r["fold"], 2), "perspective": round(r["pers"], 2),
             "tags": r["tags"], "reason": r["motivo"], "skin": r["skin"], "hand_estimate": r["skin"] >= SKIN_HAND, "license": LICENSE}
        for k in ("category", "document_type", "type", "in_train"):
            if k in r:
                p[k] = r[k]
        prov.append(p)
    names = [r["filename"] for r in out]
    assert len(set(names)) == len(names)
    write_shards(out_dir, out)
    with open(os.path.join(out_dir, "provenance.jsonl"), "w", encoding="utf-8") as fh:
        for p in prov:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "names.txt"), "w") as fh:
        fh.write("".join(n + "\n" for n in names))
    with open(os.path.join(out_dir, "excluded_documents.txt"), "w") as fh:
        fh.write("document_id\treason\n" + "".join(f"{e[0]}\t{e[1] if len(e) > 1 else ''}\n" for e in excluded))
    C = collections.Counter
    s = {"cartella": out_dir, "renderizzati": len(rows), "scartati_relazioni": len(rows) - len(keep), "immagini": len(out),
         "documenti": len({p["document_id"] for p in prov}), "clip": len({p["video"] for p in prov}),
         "area": dict(C(band(p["area"], AREA_B) for p in prov)), "area_etichetta": dict(C(band(p["label_area"], AREA_B) for p in prov)),
         "bordo": dict(C(band(p["border"], BORD_B) for p in prov)), "angoli_fuori": dict(C(p["corners_out"] for p in prov)),
         "conversione_etichetta": dict(C(p["label_conversion"] for p in prov)),
         "rotazione": dict(C(band(p["rotation"], ROT_B) for p in prov)), "prospettiva": dict(C(band(p["perspective"], PERS_B) for p in prov)),
         "in_mano_stima": dict(C(p["hand_estimate"] for p in prov)), "condizione": dict(C(p["condition"] for p in prov)),
         "dispositivo": dict(C(p["device"] for p in prov)), "motivo": dict(C(p["reason"] for p in prov)),
         "risoluzione": dict(C(f"{p['width']}x{p['height']}" for p in prov)),
         "megabyte": round(sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir)) / 1e6, 1)}
    if any("in_train" in p for p in prov):
        s["da_documenti_gia_nel_train"] = sum(bool(p.get("in_train")) for p in prov)
        s["documenti_gia_nel_train"] = len({p["document_id"] for p in prov if p.get("in_train")})
        s["tipo"] = dict(sorted(C(p["type"] for p in prov).items()))
    if any("category" in p for p in prov):
        s["categoria"] = dict(C(p["category"] for p in prov))
    json.dump(s, open(stats_json, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(s, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:7])
