"""Step 3: assemble DocCornerDataset v2 from the original dataset, the synthetic images and the
hand review of the test. Same parquet schema as the original, so the training scripts read it
unchanged (--hf_dataset <v2 dir>, --train_split train).

  train/            the original train shards (APFS clones, unchanged) + shards of synthetic images
  val/              the original validation shards, unchanged
  val_synth/        synthetic images made only from validation photos (small documents), to watch
                    small documents during training
  test/             the original test shards, unchanged
  test_reviewed/    the test images reviewed by hand, with the reviewed corners; discarded ones left out
  provenance.jsonl  one line per image of train, val_synth and test_reviewed: where its label comes from
  README.md

Nothing in the original dataset is modified. Labels of sources where the hand review found many
wrong labels are kept as they are and marked "suspect_source" in provenance.jsonl.

usage: python pack_dataset.py <DocCornerDataset_root> <v2_dir> <review_dir> --train_synth <dir> [--val_synth <dir>]
       (<dir> = output of make_synthetic.py: images/ and labels.json)
"""
import collections, glob, json, os, re, shutil, subprocess, sys
import pyarrow as pa
import pyarrow.parquet as pq

args = sys.argv[1:]
opt = {}
for k in ("--train_synth", "--val_synth"):
    if k in args:
        i = args.index(k); opt[k] = args[i + 1]; del args[i:i + 2]
src, dst, review_dir = args[:3]
COLS = ["corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y", "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y"]
SCHEMA = pa.schema([("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("filename", pa.string()), ("is_negative", pa.bool_())]
                   + [(c, pa.float32()) for c in COLS])
SHARD = 1000
source = lambda n: re.sub(r"_\d+$", "", n.rsplit(".", 1)[0])
prov = []


def write_shards(rows, out_dir, first_index=0, prefix="data"):
    os.makedirs(out_dir, exist_ok=True)
    for k in range(0, len(rows), SHARD):
        chunk = rows[k:k + SHARD]
        table = pa.Table.from_pylist(chunk, schema=SCHEMA)
        pq.write_table(table, os.path.join(out_dir, f"{prefix}-{first_index + k // SHARD:05d}.parquet"), compression="snappy", row_group_size=SHARD)
    return (len(rows) + SHARD - 1) // SHARD


def clone_split(split):
    files = sorted(glob.glob(os.path.join(src, split, "data-*.parquet")))
    os.makedirs(os.path.join(dst, split), exist_ok=True)
    for f in files:
        out = os.path.join(dst, split, os.path.basename(f))
        if not os.path.exists(out):
            if subprocess.run(["cp", "-c", f, out]).returncode != 0:      # APFS clone; plain copy elsewhere
                shutil.copy2(f, out)
    return files


def synthetic_rows(syn_dir, tag):
    rows = []
    for l in json.load(open(os.path.join(syn_dir, "labels.json"))):
        neg = l["corners"] is None
        idx = int(re.findall(r"\d+", l["file"])[0])
        name = f"{'synthempty' if neg else 'synthdoc'}{tag}_{idx:06d}.jpg"
        with open(os.path.join(syn_dir, "images", l["file"]), "rb") as fh:
            data = fh.read()
        row = {"image": {"bytes": data, "path": name}, "filename": name, "is_negative": neg}
        row.update({c: (None if neg else float(v)) for c, v in zip(COLS, l["corners"] or [None] * 8)})
        rows.append(row)
        prov.append({"split": None, "filename": name, "label": "synthetic_none" if neg else "synthetic_exact", "area": l["area"],
                     "scene_photo": l["scene"], "scene_source": l["scene_source"], "document_photo": l["document"], "document_source": l["document_source"]})
    return rows


# ---- which sources have suspect labels, from the hand review of the test
queue = {it["id"]: it for it in json.load(open(os.path.join(review_dir, "queues", "test500.json"), encoding="utf-8"))["items"]}
dec = json.load(open(os.path.join(review_dir, "decisions", "test500.json"), encoding="utf-8"))
seen, fixed = collections.Counter(), collections.Counter()
for k, v in dec.items():
    if queue[k]["label"]:
        seen[queue[k]["source"]] += 1; fixed[queue[k]["source"]] += v["decision"] == "manual"
suspect = {s for s in seen if seen[s] >= 6 and fixed[s] / seen[s] >= 0.30}
status = lambda s: "suspect_source" if s in suspect else ("reviewed_source_clean" if seen[s] >= 6 and fixed[s] == 0 else "original")

# ---- train: original shards + synthetic shards
files = clone_split("train")
counts = collections.Counter()
for f in files:
    for row in pq.read_table(f, columns=["filename", "is_negative"]).to_pylist():
        lab = "original_none" if row["is_negative"] else status(source(row["filename"]))
        counts[lab] += 1
        prov.append({"split": "train", "filename": row["filename"], "label": lab})
n0 = len(prov)
if "--train_synth" in opt:
    rows = synthetic_rows(opt["--train_synth"], "")
    write_shards(rows, os.path.join(dst, "train"), first_index=len(files))
    for p in prov[n0:]:
        p["split"] = "train"; counts[p["label"]] += 1
print("train:", dict(counts))

# ---- validation and test: unchanged; synthetic validation apart
clone_split("val"); clone_split("test")
n0 = len(prov)
if "--val_synth" in opt:
    rows = synthetic_rows(opt["--val_synth"], "val")
    write_shards(rows, os.path.join(dst, "val_synth"))
    for p in prov[n0:]:
        p["split"] = "val_synth"
    print("val_synth:", len(rows))

# ---- test_reviewed: the reviewed corners
rows, kinds = [], collections.Counter()
for it in queue.values():
    d = dec.get(it["id"])
    if d is None or d["decision"] in ("discard", "ambiguous"):
        kinds["left out"] += 1
        continue
    neg = d["corners"] is None
    with open(os.path.join(review_dir, "images", it["image"]), "rb") as fh:
        data = fh.read()
    row = {"image": {"bytes": data, "path": it["id"]}, "filename": it["id"], "is_negative": neg}
    row.update({c: (None if neg else float(v)) for c, v in zip(COLS, d["corners"] or [None] * 8)})
    rows.append(row); kinds[d["decision"]] += 1
    prov.append({"split": "test_reviewed", "filename": it["id"], "label": {"ok": "reviewed_confirmed", "manual": "reviewed_corrected", "consensus": "reviewed_corrected",
                                                                          "negative": "reviewed_no_document"}[d["decision"]] if not (neg and d["decision"] == "ok") else "reviewed_no_document"})
write_shards(rows, os.path.join(dst, "test_reviewed"))
print("test_reviewed:", len(rows), dict(kinds))

with open(os.path.join(dst, "provenance.jsonl"), "w", encoding="utf-8") as fh:
    for p in prov:
        fh.write(json.dumps(p, ensure_ascii=False) + "\n")
by = collections.Counter((p["split"], p["label"]) for p in prov)
with open(os.path.join(dst, "README.md"), "w", encoding="utf-8") as fh:
    fh.write("# DocCornerDataset v2\n\nBuilt by `synth/pack_dataset.py` (DocCornerNet, branch `vnext2`) from the original DocCornerDataset, "
             "which is not modified. Same parquet schema.\n\n| split | label origin | images |\n|---|---|---:|\n"
             + "".join(f"| {s} | {l} | {n} |\n" for (s, l), n in sorted(by.items()))
             + "\n`val/` and `test/` are the original shards, unchanged. `provenance.jsonl` has one line per image of the splits above.\n\n"
               "Label origins:\n- `original`: label of the original dataset, source not covered by the hand review;\n"
               "- `reviewed_source_clean`: original label, from a source where the hand review of the test (at least 6 images) corrected nothing;\n"
               f"- `suspect_source`: original label, from a source where the review corrected at least 30% of the labels ({', '.join(sorted(suspect))}); not corrected here;\n"
               "- `original_none`: original image without a document;\n"
               "- `synthetic_exact`: a real document pasted small on an unretouched crop of a real photo; the label is exact by construction;\n"
               "- `synthetic_none`: such a crop with no document;\n"
               "- `reviewed_*`: test images checked by hand (confirmed, corrected, or without a document).\n")
print("->", dst)
