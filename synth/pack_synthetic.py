"""Packs the output of make_synthetic.py as one split of parquet shards, with the schema of the dataset
it comes from, and a provenance.jsonl beside the shards (one line per image: sources, pose, edge measures).

  usage: python pack_synthetic.py <synthetic_dir>[,<synthetic_dir>...] <split_dir> <prefix> <a parquet shard of the dataset>
  e.g.   python pack_synthetic.py work/control_synth DocCornerDataset_v2_1_extra/control_synth ctrlsynth \
                DocCornerDataset_v2_compact/train/data-00000.parquet
  several synthetic dirs: the parts of one run (make_synthetic.py --part k/n), packed in the order given.
  writes <split_dir>/data-NNNNN.parquet (1000 rows each), <split_dir>/provenance.jsonl and <split_dir>/names.txt
  (the file names, one per line, for the split lists); file names are
  <prefix>doc_NNNNNN.jpg and <prefix>empty_NNNNNN.jpg (NNNNNN = number of the synthetic image).
  The JPEG bytes are those written by make_synthetic.py (no EXIF). An image with no document keeps, when its labels
  have them, paired_with (empty_pairs.py: the packed image with a document whose window it is) and window_document
  (make_synthetic.py --empty_like_documents: the document its window was drawn for, not pasted).
"""
import json, os, re, sys
import pyarrow as pa
import pyarrow.parquet as pq

COLS = ["corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y", "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y"]
SHARD = 1000
POSE_KEYS = ("area", "near_edge", "border", "tilt", "first_corner_margin", "xy_margin", "doc_area_mm2", "ref_area_mm2", "px_per_mm",
             "ref_px_per_mm", "plane_scale", "scale_ratio", "perspective", "busy_share", "predicted_inset_px224")
EMPTY_KEYS = ("paired_with", "window_document")    # of an image with no document, when its labels have them


def packed_name(file, prefix, negative):
    """<prefix>doc_NNNNNN.jpg (or empty_) for the synthetic image syn_NNNNNN.jpg."""
    return f"{prefix}{'empty' if negative else 'doc'}_{int(re.findall(r'[0-9]+', file)[0]):06d}.jpg"


def main(argv):
    syn_dirs, out_dir, prefix, schema_shard = argv[0].split(","), *argv[1:4]
    schema = pq.read_schema(schema_shard)
    if os.path.exists(out_dir) and os.listdir(out_dir):
        sys.exit(f"{out_dir} is not empty")
    split = os.path.basename(os.path.normpath(out_dir))
    rows, prov = [], []
    for syn_dir in syn_dirs:
        with open(os.path.join(syn_dir, "labels.json")) as fh:
            labels = json.load(fh)
        for l in labels:
            neg = l["corners"] is None
            name = packed_name(l["file"], prefix, neg)
            with open(os.path.join(syn_dir, "images", l["file"]), "rb") as fh:
                data = fh.read()
            row = {"image": {"bytes": data, "path": name}, "filename": name, "is_negative": neg}
            row.update({c: (None if neg else float(v)) for c, v in zip(COLS, l["corners"] or [None] * 8)})
            rows.append(row)
            p = {"split": split, "filename": name, "label": "synthetic_none" if neg else "synthetic_exact", "generated_as": l["file"],
                 "width": l["width"], "height": l["height"], "jpeg_quality": l["jpeg_quality"], "pose_mode": l["pose_mode"],
                 "scene_photo": l["scene"], "scene_source": l["scene_source"], "scene_window": l["window"], "scene_size": l["scene_size"],
                 "scene_reference": l["scene_ref"], "scene_scale": l["scene_scale"], "document_photo": l["document"],
                 "document_source": l["document_source"], "document_format": l["document_format"], "document_group": l["document_group"]}
            if not neg:
                p.update({k: l[k] for k in POSE_KEYS})
                p["document_edge"] = l["document_edge"]
            else:
                p.update({k: l[k] for k in EMPTY_KEYS if k in l})
            prov.append(p)
    names = [r["filename"] for r in rows]
    if len(set(names)) != len(names):
        sys.exit("two images with the same name: the synthetic dirs are not disjoint parts of one run")
    os.makedirs(out_dir, exist_ok=True)
    for k in range(0, len(rows), SHARD):
        pq.write_table(pa.Table.from_pylist(rows[k:k + SHARD], schema=schema), os.path.join(out_dir, f"data-{k // SHARD:05d}.parquet"),
                       compression="snappy", row_group_size=SHARD)
    with open(os.path.join(out_dir, "provenance.jsonl"), "w", encoding="utf-8") as fh:
        for p in prov:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "names.txt"), "w", encoding="utf-8") as fh:
        fh.write("".join(n + "\n" for n in names))
    print(f"{len(rows)} images ({sum(r['is_negative'] for r in rows)} with no document) -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
