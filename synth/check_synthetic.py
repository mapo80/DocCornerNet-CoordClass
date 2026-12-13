"""Checks a split packed by pack_synthetic.py before it is used, and draws a contact sheet to look at.

  usage: python check_synthetic.py <split_dir> <a parquet shard of the dataset> <sources.txt> <sheet.jpg>
                                   [--near_share S] [--far_margin M] [--scene_source_cap C]
  <sources.txt>: the photos the split may be made from (one file name per line).
  --near_share S, --far_margin M: a lot made with make_synthetic.py --near_edge_share S --far_margin M; instead of
  "at least a third of the documents within 5% of the border": that share is S (within the larger of 0.03 and two
  standard errors of a share of n documents, 2 sqrt(S (1 - S) / n): a run that ends short), and every document
  not near the border (provenance near_edge) is at least M from it. --scene_source_cap C: instead of 30%, no scene
  source above C of the images (a lot on the scenes of a few sources, make_synthetic.py --scene_share).
A split with no document (only *empty_ images) is checked for what applies to it (schema, names, sources, EXIF,
scene sources) and its sheet shows the first 60 images.
Checks (exit 1 if one fails): same schema as the dataset; every scene and document photo listed in
<sources.txt>; corners in [0, 1], clockwise, first corner = argmin(x + y) in normalised coordinates;
no EXIF in the JPEGs; provenance.jsonl has one line per image, with the same names.
no scene source above 30% of the images; every document at the physical scale of its scene photo (pose "physical"
of make_synthetic.py). Pose "anywhere" (provenance "pose_mode"): instead, every document covers 2-10% of the frame,
and on a scene with a scale measures 0.4..1.3 times its physical size (length; recomputed from its pixels per mm,
the local scale of the plane and that of the reference, and equal to the recorded scale_ratio); without a scale
no ratio is recorded.
A split of substitute_documents.py (provenance "kind": "substitution": a real photo with its document replaced) is
checked against the rules of that tool instead of the pose: the label is the original label of the photo with its
corners reordered (label_permutation), at least 10 degrees from changing its first corner, below 20% of the frame;
the new document has the format of the original, is no black-and-white document on a colour photo, is pasted with
an edge blur of at most 1.0 px; the original was used only with its mask on the label (coverage >= 98%, never
inside it by more than 2%), a halo of at most 3 px and, for receipts and sheets, smooth light on the paper; a
photo gives at most 3 images of a card, 2 of a receipt, 1 of other formats, each with another physical document.
The share of a scene source is only printed there: the scenes are the training photos themselves.
Prints the composition (area bands, distance from the border, orientation, sources, scale) and writes a
contact sheet of 60 images with a document (20 per area band, label drawn in green).
"""
import collections, glob, io, json, os, sys
import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

args = sys.argv[1:]
opt = {}
for k in ("--near_share", "--far_margin", "--scene_source_cap"):
    if k in args:
        i = args.index(k); opt[k] = float(args[i + 1]); del args[i:i + 2]
if len(args) != 4:
    sys.exit(__doc__)
split_dir, schema_shard, sources_txt, sheet_path = args
SOURCE_CAP = opt.get("--scene_source_cap", 0.30)
COLS = ["corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y", "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y"]
allowed = {l.strip() for l in open(sources_txt) if l.strip()}
failures = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


ref = pq.read_schema(schema_shard)
shards = sorted(glob.glob(os.path.join(split_dir, "data-*.parquet")))
check(bool(shards) and all(pq.read_schema(f).equals(ref, check_metadata=True) for f in shards), f"schema identical to {schema_shard} ({len(shards)} shards)")
with open(os.path.join(split_dir, "provenance.jsonl")) as fh:
    prov = {p["filename"]: p for p in map(json.loads, fh)}

rows, bad_order, bad_range, bad_neg, exif = [], [], [], [], []
for f in shards:
    for r in pq.read_table(f).to_pylist():
        data = r["image"]["bytes"]
        img = Image.open(io.BytesIO(data))
        if len(img.getexif()) or b"Exif\x00\x00" in data[:65536] or "exif" in img.info:
            exif.append(r["filename"])
        c = [r[k] for k in COLS]
        if r["is_negative"]:
            if any(v is not None for v in c):
                bad_neg.append(r["filename"])
            rows.append((r["filename"], None, img.size, data)); continue
        q = np.array(c, float).reshape(4, 2)
        if not ((q >= 0) & (q <= 1)).all():
            bad_range.append(r["filename"])
        area2 = sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4))
        if int(np.argmin(q.sum(1))) != 0 or area2 <= 0:
            bad_order.append(r["filename"])
        rows.append((r["filename"], q, img.size, data))
names = [r[0] for r in rows]
docs = [r for r in rows if r[1] is not None]
print(f"{len(rows)} images: {len(docs)} with a document, {len(rows) - len(docs)} without")
check(len(set(names)) == len(names) and set(names) == set(prov), "provenance.jsonl: one line per image, same names, no duplicate name")
check(all(n.split("_")[0].endswith("doc") == (r[1] is not None) for n, r in zip(names, rows)), "names: *doc_ with a document, *empty_ without")
src = [(n, p[k]) for n, p in prov.items() for k in ("scene_photo", "document_photo") if p.get(k)]
outside = [s for s in src if s[1] not in allowed]
check(not outside, f"every source photo is in {os.path.basename(sources_txt)} ({len(src)} references, {len({s[1] for s in src})} photos; outside: {outside[:3]})")
check(not bad_order, f"corner order: clockwise, first = argmin(x+y) normalised, {len(docs) - len(bad_order)}/{len(docs)} (bad: {bad_order[:3]})")
check(not bad_range, f"corners in [0, 1] (bad: {bad_range[:3]})")
check(not bad_neg, f"no corners on images without a document (bad: {bad_neg[:3]})")
check(not exif, f"no EXIF in the JPEGs (with EXIF: {exif[:3]})")
same = [n for n, p in prov.items() if p.get("document_photo") and p["document_photo"] == p["scene_photo"]]
check(not same, "no document pasted on a crop of its own photo")

pd = [prov[r[0]] for r in docs]
if pd and all(p.get("kind") == "substitution" for p in prov.values()):
    def margin(q):                                       # make_synthetic.first_corner_margin
        k = int(np.argmin(q.sum(1))); d = np.array([1.0, 1.0]) / np.sqrt(2.0)
        return min(90.0 - np.degrees(np.arccos(np.clip((q[j] - q[k]) @ d / np.linalg.norm(q[j] - q[k]), -1, 1))) for j in ((k + 1) % 4, (k + 3) % 4))
    perm_bad = [n for n, q, _, _ in docs if not np.allclose(q, np.array(prov[n]["original_label"]).reshape(4, 2)[prov[n]["label_permutation"]], atol=2e-6)]
    check(not perm_bad, f"label = original label of the photo, corners reordered by label_permutation (bad: {perm_bad[:3]})")
    marg = np.array([margin(q) for _, q, _, _ in docs])
    check(marg.min() >= 10.0, f"first corner at least 10 degrees from changing (min {marg.min():.2f})")
    area = np.array([p["area"] for p in pd])
    check(area.max() < 0.20, f"documents below 20% of the frame (max {area.max():.4f})")
    check(all(p["document_format"] == p["scene_format"] for p in pd), "new document of the physical format of the original")
    check(not [p for p in pd if p["colour_photo"] and p["document_grey"]], "no black-and-white document on a colour photo")
    check(max(p["paste_sigma"] for p in pd) <= 1.0, f"pasted edge blur at most 1.0 px (max {max(p['paste_sigma'] for p in pd)})")
    check(all(p["scene_edge"]["coverage"] >= 0.98 and max(p["scene_edge"]["inset"]) <= 0.02 for p in pd), "original mask on its label (coverage >= 98%, inset <= 2%)")
    check(max(max(p["halo_px"]) for p in pd) <= 3.0, f"halo of the original at most 3 px (max {max(max(p['halo_px']) for p in pd):.2f})")
    lr = [p["light_residual"] for p in pd if p["scene_format"] in ("receipt", "a4")]
    check(all(r is not None and r <= 0.03 for r in lr), f"receipts and sheets: smooth light on the paper ({len(lr)} images, max {max(lr) if lr else 0:.4f})")
    per = collections.defaultdict(list)
    for p in pd:
        per[p["scene_photo"]].append(p)
    cap = {"card": 3, "receipt": 2}
    over = [s for s, ps in per.items() if len(ps) > cap.get(ps[0]["scene_format"], 1) or len({p["document_group"] for p in ps}) < len(ps)]
    check(not over, f"per photo at most 3 cards, 2 receipts, 1 of other formats, each another physical document (bad: {over[:3]})")
    print("area of the document (share of the frame): <5%", int((area < 0.05).sum()), " 5-10%", int(((area >= 0.05) & (area < 0.10)).sum()),
          " 10-20%", int(((area >= 0.10) & (area < 0.20)).sum()), f"; min {area.min():.4f} median {np.median(area):.4f} max {area.max():.4f}")
    print("first-corner margin (deg): min %.2f p1 %.2f p5 %.2f median %.2f" % tuple(np.percentile(marg, [0, 1, 5, 50])))
    print("photos: %d for %d images; images per photo %s" % (len(per), len(pd), dict(sorted(collections.Counter(len(v) for v in per.values()).items()))))
    print("documents: %d photos (max uses of one: %d), %d physical documents (max uses of one: %d, median %d), %d sources" % (
          len({p['document_photo'] for p in pd}), max(collections.Counter(p["document_photo"] for p in pd).values()),
          len({p['document_group'] for p in pd}), max(collections.Counter(p["document_group"] for p in pd).values()),
          int(np.median(list(collections.Counter(p["document_group"] for p in pd).values()))), len({p['document_source'] for p in pd})))
    print("formats:", dict(collections.Counter(p["scene_format"] for p in pd).most_common()))
    print("scene sources (images):", dict(collections.Counter(p["scene_source"] for p in pd).most_common()))
    print("document sources:", dict(collections.Counter(p["document_source"] for p in pd).most_common()))
    print("halo filled: %d images; pasted edge blur p50 %.2f; light residual of receipts and sheets p50 %.4f" % (
          sum(p["inpainted_px"] > 0 for p in pd), np.median([p["paste_sigma"] for p in pd]), np.median(lr) if lr else 0))
elif pd:
    area = np.array([p["area"] for p in pd]); border = np.array([p["border"] for p in pd]); tilt = np.abs([p["tilt"] for p in pd])
    marg = np.array([p["first_corner_margin"] for p in pd]); xy = np.array([p["xy_margin"] for p in pd])
    ins = np.array([max(p["predicted_inset_px224"]) for p in pd])
    print("area of the document (share of the frame): <5%", int((area < 0.05).sum()), " 5-10%", int(((area >= 0.05) & (area < 0.10)).sum()),
          " 10-20%", int(((area >= 0.10) & (area < 0.20)).sum()), " other", int(((area < 0.02) | (area >= 0.20)).sum()),
          f"; min {area.min():.4f} median {np.median(area):.4f} max {area.max():.4f}")
    print(f"nearest corner to the border (normalised): < 5% {int((border < 0.05).sum())} ({(border < 0.05).mean():.1%}), < 2% {int((border < 0.02).sum())}, < 1% {int((border < 0.01).sum())}, min {border.min():.4f}")
    print("tilt from upright |deg|: p50 %.1f p75 %.1f p90 %.1f p95 %.1f p99 %.1f max %.1f" % tuple(np.percentile(tilt, [50, 75, 90, 95, 99, 100])),
          "; share <= 10, 20, 30, 40:", [round(float((tilt <= t).mean()), 3) for t in (10, 20, 30, 40)])
    lab_border = np.array([min(r[1].min(), 1 - r[1].max()) for r in docs])                # from the labels themselves
    if "--near_share" not in opt:
        check((lab_border < 0.05).mean() >= 1 / 3 and lab_border.min() > 0, f"at least a third of the documents with a corner within 5% of the border, all inside ({(lab_border < 0.05).mean():.1%}, min {lab_border.min():.4f})")
    else:
        s_ = opt["--near_share"]
        tol = max(0.03, 2 * np.sqrt(s_ * (1 - s_) / len(docs)))
        check(abs((lab_border < 0.05).mean() - s_) <= tol and lab_border.min() > 0,
              f"{s_:.0%} (+-{tol:.0%}) of the documents with a corner within 5% of the border, all inside ({(lab_border < 0.05).mean():.1%}, min {lab_border.min():.4f})")
    if "--far_margin" in opt:
        near_flag = np.array([prov[r[0]]["near_edge"] for r in docs])
        far_bad = [r[0] for r, b, f in zip(docs, lab_border, near_flag) if not (0.005 - 1e-4 <= b <= 0.05 + 1e-4 if f else b >= opt["--far_margin"] - 1e-4)]
        check(not far_bad, f"documents near the border within 0.5-5% of it, the others at least {opt['--far_margin']} from it (bad: {far_bad[:3]})")
    check(tilt.max() <= 45 and (tilt <= 30).mean() > 0.5, f"tilt within +-45 degrees, mostly within +-30 ({(tilt <= 30).mean():.1%}, max {tilt.max():.1f})")
    print("first-corner margin (deg): min %.2f p1 %.2f p5 %.2f median %.2f" % tuple(np.percentile(marg, [0, 1, 5, 50])),
          "| x+y margin: min %.4f p1 %.4f p5 %.4f median %.4f" % tuple(np.percentile(xy, [0, 1, 5, 50])))
    print("predicted mask inset once pasted, worst side, px at 224: median %.3f p90 %.3f p99 %.3f max %.3f" % tuple(np.percentile(ins, [50, 90, 99, 100])))
    print("documents: %d photos for %d images (max uses of one: %d), %d physical documents (max uses of one: %d), %d sources" % (
          len({p['document_photo'] for p in pd}), len(pd), max(collections.Counter(p["document_photo"] for p in pd).values()),
          len({p['document_group'] for p in pd}), max(collections.Counter(p["document_group"] for p in pd).values()), len({p['document_source'] for p in pd})))
    sc = collections.Counter(p["scene_photo"] for p in prov.values())
    print("scenes: %d photos for %d images (max uses of one: %d), %d sources" % (len(sc), len(prov), max(sc.values()), len({p['scene_source'] for p in prov.values()})))
    print("document sources:", dict(collections.Counter(p["document_source"] for p in pd).most_common()))
    print("document formats:", dict(collections.Counter(p["document_format"] for p in pd).most_common()))
    src_share = collections.Counter(p["scene_source"] for p in prov.values())
    print("scene sources:", dict(src_share.most_common()))
    check(max(src_share.values()) <= SOURCE_CAP * len(prov) + 1, f"no scene source above {SOURCE_CAP:.0%} of the images (largest {max(src_share.values()) / len(prov):.1%})")
    phys = [p for p in pd if p["pose_mode"] == "physical"]
    anyw = [p for p in pd if p["pose_mode"] == "anywhere"]
    check(len(phys) + len(anyw) == len(pd), f"pose of every document physical or anywhere ({len(phys)} + {len(anyw)} of {len(pd)})")
    if phys:
        scale = np.array([p["px_per_mm"] / p["ref_px_per_mm"] for p in phys]) ** 2
        plane = np.array([p["plane_scale"] for p in phys])
        print("scale: (pixels per mm^2 of the pasted document) / (that of the reference document): p5 %.2f p50 %.2f p95 %.2f; "
              "local scale of the plane where it lies / at the reference: p5 %.2f p50 %.2f p95 %.2f" % (*np.percentile(scale, [5, 50, 95]), *np.percentile(plane, [5, 50, 95])))
        check(np.allclose(scale, plane, rtol=0.05), "every document at the physical scale of its scene (pixels per mm^2 = local scale of the plane, within 5%)")
    if anyw:
        a = np.array([p["area"] for p in anyw])
        check(a.min() >= 0.02 and a.max() <= 0.10, f"pose anywhere: documents between 2% and 10% of the frame (min {a.min():.4f}, max {a.max():.4f})")
        sc = [p for p in anyw if p["scene_scale"]]
        ratio = np.array([np.sqrt(p["px_per_mm"] ** 2 / (p["plane_scale"] * p["ref_px_per_mm"] ** 2)) for p in sc])
        rec = np.array([p["scale_ratio"] for p in sc])
        if sc:
            print("pose anywhere, scenes with a scale: %d images; pasted / physical size (length): min %.3f p5 %.3f p50 %.3f p95 %.3f max %.3f"
                  % (len(sc), ratio.min(), *np.percentile(ratio, [5, 50, 95]), ratio.max()))
        check(not sc or (ratio.min() >= 0.4 * 0.995 and ratio.max() <= 1.3 * 1.005 and np.allclose(ratio, rec, rtol=0.01)),
              "pose anywhere: with a scale, pasted size 0.4..1.3 x the physical size, as recorded")
        check(all(p["scale_ratio"] is None for p in anyw if not p["scene_scale"]), "pose anywhere: no scale ratio without a scale")
        print("pose anywhere: %d images on a scene with a scale, %d without" % (len(sc), len(anyw) - len(sc)))
    busy = np.array([p["busy_share"] for p in pd])
    print("busy cells under the document and its margin: max %.3f, share of documents with none %.2f, p50 %.3f p90 %.3f"
          % (busy.max(), (busy == 0).mean(), *np.percentile(busy, [50, 90])))

else:                                                    # no document: the scenes only
    sc = collections.Counter(p["scene_photo"] for p in prov.values())
    src_share = collections.Counter(p["scene_source"] for p in prov.values())
    print("scenes: %d photos for %d images (max uses of one: %d), %d sources" % (len(sc), len(prov), max(sc.values()), len(src_share)))
    print("scene sources:", dict(src_share.most_common()))
    check(max(src_share.values()) <= SOURCE_CAP * len(prov) + 1, f"no scene source above {SOURCE_CAP:.0%} of the images (largest {max(src_share.values()) / len(prov):.1%})")
    check(not [n for n, p in prov.items() if p.get("document_photo")], "no document_photo on an image with no document")
    print("paired with an image with a document (paired_with): %d; window drawn for a document (window_document): %d"
          % (sum(bool(p.get("paired_with")) for p in prov.values()), sum(bool(p.get("window_document")) for p in prov.values())))

# contact sheet: 20 images per area band, in name order (no document: the first 60)
pick = []
for lo, hi in ((0.0, 0.05), (0.05, 0.10), (0.10, 1.0)):
    pick += [r for r in docs if lo <= prov[r[0]]["area"] < hi][:20]
if not docs:
    pick = rows[:60]
CELL, COLS_SHEET = 330, 6
sheet = np.full(((len(pick) + COLS_SHEET - 1) // COLS_SHEET * CELL, COLS_SHEET * CELL, 3), 25, np.uint8)
for i, (n, q, (w, h), data) in enumerate(pick):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    k = (CELL - 8) / max(w, h)
    t = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    if q is not None:
        cv2.polylines(t, [np.round(q * [w * k, h * k] - 0.5).astype(np.int32)], True, (60, 220, 60), 1, cv2.LINE_AA)
    y, x = (i // COLS_SHEET) * CELL + 4, (i % COLS_SHEET) * CELL + 4
    sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
    tag = f"{n.split('_')[-1][:-4]} " + (f"{prov[n]['area'] * 100:.1f}%" if q is not None else "vuota")
    cv2.putText(sheet, tag, (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
    cv2.putText(sheet, tag, (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
cv2.imwrite(sheet_path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("contact sheet ->", sheet_path)
sys.exit(1 if failures else 0)
