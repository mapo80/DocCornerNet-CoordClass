"""
What check_v2_1.py must catch about the synthetic images and the excluded images, written before the checks (red,
then green). It runs check_v2_1.py on the dataset and the folder of the synthetic images made for the split: once
on the lists as they are, with every training list of <lists_dir>/variants as --variant (they pass), once on a
copy of the lists and of the extra folder (shards linked, provenance rewritten, the first train_synth shard
rewritten) with one defect of each kind (each must be named), once on the lists as they are with a copy of the
variant list train_subst_oldsynth.txt and of its folder train_oldsynth (provenance rewritten, the first shard
rewritten) with one defect of each kind of the variants (each must be named), among them names cited by the old
generator (*_photo_original) that are not a copy, bytes and label, of their source, or that touch val.txt; then
twice with a small variant folder of synthetic images with no document (empty_scenes): an empty image needs its
scene and no donor document, a document needs both; then twice with a small variant folder of new real photos from
an external source (external_source): no scene, but a video and a document_id, the specimen (document_id) not in
the folder's excluded_documents.txt, and no bytes of an image of the other lists.
Seven runs of check_v2_1.py, one at a time: about 1 min, 1.5 GB each.

    python splits/test_check_v2_1.py <dataset_dir> <extra_dir> --scratch <dir> [--splits <lists_dir>]
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
LISTS = ("train", "val", "control", "control_synth", "test_clean", "test_seen")
EXTRA = ("train_synth", "val_synth", "control_synth")
CORNERS = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]


VARIANT, VARIANT_FOLDER = "train_subst_oldsynth.txt", "train_oldsynth"


def check(dataset, extra, splits, variants=()):
    """Exit code and output of check_v2_1.py."""
    run = subprocess.run([sys.executable, str(HERE / "check_v2_1.py"), str(dataset), str(extra), "--splits", str(splits)]
                         + [a for v in variants for a in ("--variant", str(v))], capture_output=True, text=True)
    return run.returncode, run.stdout + run.stderr


def read(path):
    return path.read_text().split()


def write(path, names):
    path.write_text("\n".join(sorted(names)) + "\n")


def photo_fields(record):
    return [k for k, v in sorted(record.items()) if k.endswith("_photo") and v]


def shift_corners(src, dst, name, rename=None):
    """Copy of a shard, batch by batch, where the corners of `name` start one corner later (tr, br, bl, tl) and
    the rows named in `rename` ({old: new}) have another file name."""
    pf = pq.ParquetFile(src)
    writer = pq.ParquetWriter(dst, pf.schema_arrow)
    for batch in pf.iter_batches(batch_size=250):
        rows = batch.to_pylist()
        for r in rows:
            if r["filename"] == name:
                xy = [r[c] for c in CORNERS]
                r.update(zip(CORNERS, xy[2:] + xy[:2]))
            r["filename"] = (rename or {}).get(r["filename"], r["filename"])
        writer.write_table(pa.Table.from_pylist(rows, schema=pf.schema_arrow))
    writer.close()


def same_bytes_other_label(dataset, train_real, listed):
    """(n, t): a real image n of the dataset's train/val folders, in no list, with the bytes of the image t of
    train_real and another label (is_negative or a corner, exactly). One pass over the images of the two folders."""
    info = {}
    for folder in ("train", "val"):
        for shard in sorted((dataset / folder).glob("*.parquet")):
            for b in pq.ParquetFile(shard).iter_batches(batch_size=250, columns=["filename", "is_negative", "image"] + CORNERS):
                d = b.to_pydict()
                for i, n in enumerate(d["filename"]):
                    info[n] = (hashlib.sha1(d["image"][i]["bytes"]).hexdigest(), d["is_negative"][i], [d[c][i] for c in CORNERS])
    by_sha = {info[t][0]: t for t in train_real}
    return next((n, by_sha[info[n][0]]) for n in sorted(info)
                if n not in listed and info[n][0] in by_sha and info[n][1:] != info[by_sha[info[n][0]]][1:])


EMPTY_FOLDER, EMPTY_SOURCE = "train_emptycheck", "train_smallsynth"


def empty_scenes(dataset, extra, splits, tmp, lists, real):
    """Synthetic images with no document in a variant folder: they have a scene and no donor document. A folder
    EMPTY_FOLDER (4 rows copied from the first shard of EMPTY_SOURCE, renamed) beside the folders of the split:
    three empty rows (scene in train.txt; no scene; scene in val.txt) and one with a document but no document_photo.
    Two runs of check_v2_1.py: the empty row with its scene in train.txt alone (it must pass), the three others
    (each must be named, for its own reason and no other). Returns the number of red tests."""
    rows = pq.ParquetFile(sorted((extra / EMPTY_SOURCE).glob("*.parquet"))[0]).read_row_group(0).to_pylist()[:4]
    kinds = ("variant_empty_train_scene_only", "variant_empty_missing_scene", "variant_empty_scene_outside_train",
             "variant_positive_missing_document")
    scenes = (real["train"][0], None, real["val"][0], real["train"][1])
    folder = tmp / "extra_empty"
    folder.mkdir()
    for f in EXTRA:
        (folder / f).symlink_to((extra / f).resolve())
    (folder / EMPTY_FOLDER).mkdir()
    prov = []
    for i, (r, kind, scene) in enumerate(zip(rows, kinds, scenes)):
        empty = kind.startswith("variant_empty")
        name = f"trainemptycheck{'empty' if empty else 'doc'}_{i:06d}.jpg"
        r["filename"] = r["image"]["path"] = name
        r["is_negative"] = empty
        if empty:
            r.update({c: None for c in CORNERS})
        prov.append({"split": EMPTY_FOLDER, "filename": name, "label": "synthetic_none" if empty else "synthetic_exact",
                     "scene_photo": scene, "document_photo": None, "test": kind})
    schema = pq.read_schema(sorted((extra / EMPTY_SOURCE).glob("*.parquet"))[0])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), folder / EMPTY_FOLDER / "data-00000.parquet")
    (folder / EMPTY_FOLDER / "provenance.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prov))
    (folder / EMPTY_FOLDER / "names.txt").write_text("".join(p["filename"] + "\n" for p in prov))
    (tmp / "empty").mkdir()
    accepted, rejected = tmp / "empty" / "train_empty_accepted.txt", tmp / "empty" / "train_empty_rejected.txt"
    accepted.write_text("\n".join(lists["train"] + [prov[0]["filename"]]) + "\n")
    rejected.write_text("\n".join(lists["train"] + [p["filename"] for p in prov[1:]]) + "\n")
    failed = 0
    code, out = check(dataset, folder, splits, [accepted])
    ok = code == 0 and "all checks passed" in out and prov[0]["filename"] not in out
    failed += not ok
    print(f"{'GREEN' if ok else 'RED  '}  {kinds[0]}: an empty image with only its scene, in train.txt, is accepted")
    if not ok:
        print("\n--- output of check_v2_1.py on the accepted empty image\n" + out)
    code, out = check(dataset, folder, splits, [rejected])
    lines = out.splitlines()
    v = rejected.name
    reasons = {
        kinds[1]: f"{v}: added images without a scene_photo in provenance.jsonl",
        kinds[2]: f"{v}: added images with a source outside the real images of train.txt",
        kinds[3]: f"{v}: added documents without a document_photo in provenance.jsonl",
    }
    for p in prov[1:]:
        reason = reasons[p["test"]]
        named = [line for line in lines if p["filename"] in line]
        ok = code == 1 and bool(named) and all(reason in line for line in named)
        failed += not ok
        print(f"{'GREEN' if ok else 'RED  '}  {p['test']}: rejected, named only as \"{reason.split(': ', 1)[1]}\" "
              f"({len(named)} lines name it)")
        if not ok:
            print("      " + "\n      ".join(named or ["(not named)"]))
    return failed


EXTERNAL_FOLDER = "train_externalcheck"


def external_source(dataset, extra, splits, tmp, lists, real):
    """New real photos from an external source (external_source in the provenance, with video and document_id), not
    derived from train.txt: they have no scene_photo. A folder EXTERNAL_FOLDER (rows copied from the first shard of
    EMPTY_SOURCE, renamed) with its excluded_documents.txt (document_id, reason): one external image of an allowed
    specimen, one of an excluded specimen in a video not seen before (the rule is the specimen, every video of it),
    one with the bytes of an image of val.txt, one without video and document_id, one without
    external_source with its document_photo but no scene_photo. Two runs of check_v2_1.py: the first alone (it must
    pass), the others (each must be named, for its own reason and no other). Returns the number of red tests."""
    rows = pq.ParquetFile(sorted((extra / EMPTY_SOURCE).glob("*.parquet"))[0]).read_row_group(0).to_pylist()[:7]
    kinds = ("external_allowed_document", "external_excluded_document", "external_bytes_of_val", "external_without_video",
             "not_external_without_scene", "external_empty_scene", "external_empty_scene_without_source_id")
    accepted_kinds = ("external_allowed_document", "external_empty_scene")
    val_name = real["val"][0]
    val_bytes = None                       # a real image of val.txt: a row of the dataset's val or train folder
    for shard in sorted((dataset / "val").glob("*.parquet")) + sorted((dataset / "train").glob("*.parquet")):
        for b in pq.ParquetFile(shard).iter_batches(batch_size=250, columns=["filename", "image"]):
            d = b.to_pydict()
            if val_name in d["filename"]:
                val_bytes = d["image"][d["filename"].index(val_name)]["bytes"]
                break
        if val_bytes is not None:
            break
    assert val_bytes is not None, f"{val_name} of val.txt in neither the val nor the train folder of the dataset"
    folder = tmp / "extra_external"
    folder.mkdir()
    for f in EXTRA:
        (folder / f).symlink_to((extra / f).resolve())
    (folder / EXTERNAL_FOLDER).mkdir()
    prov = []
    for i, (r, kind) in enumerate(zip(rows, kinds)):
        name = f"trainexternalcheckdoc_{i:06d}.jpg"
        r["filename"] = r["image"]["path"] = name
        if kind == "external_bytes_of_val":
            r["image"]["bytes"] = val_bytes
        p = {"split": EXTERNAL_FOLDER, "filename": name, "label": "auto_checked", "test": kind}
        if kind != "not_external_without_scene":
            p["external_source"] = "midv2019_videos"
        else:                                  # a derived image with its donor but no scene: refused for the scene only
            p["document_photo"] = real["train"][0]
        if kind.startswith("external_empty_scene"):  # the row made an empty scene (the rows copied are documents)
            r["is_negative"] = True
            r.update({c: None for c in CORNERS})
        if kind == "external_empty_scene":     # an empty scene of a public collection: its photo id, no video, no specimen
            p["source_id"] = "openimages:0001eeaf4aed83f9"
        elif kind not in ("external_without_video", "not_external_without_scene", "external_empty_scene_without_source_id"):
            excluded = kind == "external_excluded_document"
            p.update({"video": "YY02", "document_id": 2} if excluded else {"video": "XX01", "document_id": 1})
        prov.append(p)
    schema = pq.read_schema(sorted((extra / EMPTY_SOURCE).glob("*.parquet"))[0])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), folder / EXTERNAL_FOLDER / "data-00000.parquet")
    (folder / EXTERNAL_FOLDER / "provenance.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prov))
    (folder / EXTERNAL_FOLDER / "names.txt").write_text("".join(p["filename"] + "\n" for p in prov))
    (folder / EXTERNAL_FOLDER / "excluded_documents.txt").write_text("document_id\treason\n2\tXX02 of it has frames in val.txt\n")
    (tmp / "external").mkdir()
    accepted, rejected = tmp / "external" / "train_external_accepted.txt", tmp / "external" / "train_external_rejected.txt"
    accepted.write_text("\n".join(lists["train"] + [p["filename"] for p in prov if p["test"] in accepted_kinds]) + "\n")
    rejected.write_text("\n".join(lists["train"] + [p["filename"] for p in prov if p["test"] not in accepted_kinds]) + "\n")
    failed = 0
    code, out = check(dataset, folder, splits, [accepted])
    ok = code == 0 and "all checks passed" in out and not any(p["filename"] in out for p in prov if p["test"] in accepted_kinds)
    failed += not ok
    print(f"{'GREEN' if ok else 'RED  '}  {kinds[0]}, {kinds[5]}: an external photo of an allowed specimen, and an external empty "
          "scene with its source_id, with no scene_photo, are accepted")
    if not ok:
        print("\n--- output of check_v2_1.py on the accepted external image\n" + out)
    code, out = check(dataset, folder, splits, [rejected])
    lines = out.splitlines()
    v = rejected.name
    reasons = {
        kinds[1]: f"{v}: added external-source images of a specimen of excluded_documents.txt",
        kinds[2]: f"{v}: images with the bytes of an image of another list",
        kinds[3]: f"{v}: added external-source images without video or document_id",
        kinds[4]: f"{v}: added images without a scene_photo in provenance.jsonl",
        kinds[6]: f"{v}: added external-source images without video or document_id",
    }
    for p in (p for p in prov if p["test"] not in accepted_kinds):
        reason = reasons[p["test"]]
        named = [line for line in lines if p["filename"] in line]
        ok = code == 1 and bool(named) and all(reason in line for line in named)
        failed += not ok
        print(f"{'GREEN' if ok else 'RED  '}  {p['test']}: rejected, named only as \"{reason.split(': ', 1)[1]}\" "
              f"({len(named)} lines name it)")
        if not ok:
            print("      " + "\n      ".join(named or ["(not named)"]))
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("extra", type=Path)
    ap.add_argument("--splits", type=Path, default=HERE / "v2_1", help="the lists to test (default: splits/v2_1)")
    ap.add_argument("--scratch", type=Path, required=True, help="folder for the defective copy (removed at the end)")
    args = ap.parse_args()
    dataset, extra = args.dataset, args.extra
    args.scratch.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="test_check_v2_1_", dir=args.scratch))
    failed = 0
    try:
        variants = sorted((args.splits / "variants").glob("*.txt"))
        code, out = check(dataset, extra, args.splits, variants)
        ok = code == 0 and "all checks passed" in out and all(f"{v.name} " in out.strip().splitlines()[-1] for v in variants)
        failed += not ok
        print(f"{'GREEN' if ok else 'RED  '}  the lists as they are pass, with the variants {[v.name for v in variants]}: "
              f"{out.strip().splitlines()[-1] if out.strip() else code}")
        if not ok:
            print(out)

        # a copy of the lists and of the extra folder, one defect of each kind
        splits, bad_extra = tmp / "v2_1", tmp / "extra"
        shutil.copytree(args.splits, splits)
        lists = {k: read(splits / f"{k}.txt") for k in LISTS}
        prov = {k: [json.loads(line) for line in open(extra / k / "provenance.jsonl")] for k in EXTRA}
        old_prov = [json.loads(line) for line in open(dataset / "provenance.jsonl")]
        synthetic = {r["filename"] for rs in prov.values() for r in rs} | {r["filename"] for r in old_prov if "scene_photo" in r}
        real = {k: [n for n in lists[k] if n not in synthetic] for k in ("train", "val")}
        excluded = [line.split("\t")[0] for line in (splits / "excluded.tsv").read_text().splitlines()[1:] if line.strip()]

        # train_synth: a source in val, and a document whose corners start at the wrong corner
        wrong_train = next(r for r in prov["train_synth"] if r.get("document_photo"))
        wrong_train_field = photo_fields(wrong_train)[0]
        wrong_train[wrong_train_field] = real["val"][0]
        shards = sorted((extra / "train_synth").glob("*.parquet"))
        in_first = set(pq.ParquetFile(shards[0]).read(columns=["filename"]).column("filename").to_pylist())
        turned = next(r["filename"] for r in prov["train_synth"] if r.get("document_photo") and r["filename"] in in_first
                      and r is not wrong_train)
        # val_synth: one moved to train, one with a source in train
        moved = next(r["filename"] for r in prov["val_synth"] if r.get("document_photo"))
        wrong_val = next(r for r in prov["val_synth"] if r.get("document_photo") and r["filename"] != moved)
        wrong_val[photo_fields(wrong_val)[0]] = real["train"][0]
        # old generator: one of the dataset's train in train.txt, one of its val_synth in val.txt
        old_train = next(r["filename"] for r in old_prov if "scene_photo" in r and r["split"] == "train")
        old_val = next(r["filename"] for r in old_prov if "scene_photo" in r and r["split"] == "val_synth")
        write(splits / "val.txt", [n for n in lists["val"] if n != moved] + [old_val])
        write(splits / "train.txt", lists["train"] + [moved, old_train] + excluded)
        expected = {
            "old generator in train.txt": ("old generator", "train.txt", old_train),
            "old generator in val.txt": ("old generator", "val.txt", old_val),
            "excluded image put back in train.txt": ("images of excluded.tsv in a list", excluded[0]),
            "new validation synthetic in train.txt": ("new val_synth images in train.txt", moved),
            "new validation synthetic missing from val.txt": ("new val_synth images missing from val.txt", moved),
            "source of a validation synthetic outside val.txt": ("new val_synth images with a source outside the real images of val.txt",
                                                                   f"{wrong_val['filename']} <- {real['train'][0]}"),
            "source of a train synthetic outside train.txt": ("new train_synth images with a source outside the real images of train.txt",
                                                                f"{wrong_train['filename']} <- {real['val'][0]}"),
            "corner order of a train synthetic": ("train.txt: documents whose corners are not clockwise", turned),
            "corner order of the excluded image put back": ("train.txt: documents whose corners are not clockwise", excluded[0]),
        }
        # control_synth: a source in val, one image dropped from control_synth.txt (only if there is one)
        if prov["control_synth"]:
            wrong_ctrl = prov["control_synth"][0]
            wrong_ctrl[photo_fields(wrong_ctrl)[0]] = real["val"][0]
            dropped = lists["control_synth"][-1]
            write(splits / "control_synth.txt", lists["control_synth"][:-1])
            n = len(lists["control_synth"])
            expected.update({
                "source of a control synthetic outside control.txt": ("new control_synth images with a source outside the real images of control.txt",
                                                                        wrong_ctrl["filename"]),
                "control synthetic missing from control_synth.txt": ("new control_synth images missing from control_synth.txt", dropped),
                "counts against summary.json": (f"control_synth.txt: {n - 1} names, summary.json says {n}",),
            })
        else:
            print("SKIP   control_synth is empty: no defect of the control synthetics can be made")

        for folder in EXTRA:
            (bad_extra / folder).mkdir(parents=True)
            for f in (extra / folder).iterdir():
                if f.name != "provenance.jsonl" and not (folder == "train_synth" and f == shards[0]):
                    (bad_extra / folder / f.name).symlink_to(f.resolve())
            with open(bad_extra / folder / "provenance.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in prov[folder])
        shift_corners(shards[0], bad_extra / "train_synth" / shards[0].name, turned)

        code, out = check(dataset, bad_extra, splits)
        lines = out.splitlines()
        for what, parts in expected.items():
            ok = code == 1 and any(all(p in line for p in parts) for line in lines)
            failed += not ok
            print(f"{'GREEN' if ok else 'RED  '}  named: {what}")
        if failed:
            print("\n--- output of check_v2_1.py on the defective copy\n" + out)

        # a variant list and its folder of extra data, one defect of each kind; the lists of v2.1 as they are
        failed_before = failed
        names = read(args.splits / "variants" / VARIANT)
        vprov = [json.loads(line) for line in open(extra / VARIANT_FOLDER / "provenance.jsonl")]
        kept = [r for r in vprov if r["verdetto"] == "tieni" and r["filename"] in names]
        vshards = sorted((extra / VARIANT_FOLDER).glob("*.parquet"))
        in_first = set(pq.ParquetFile(vshards[0]).read(columns=["filename"]).column("filename").to_pylist())
        turned_v, renamed = [r for r in kept if r["filename"] in in_first][:2]
        wrong_src, no_src = kept[-1], kept[-2]
        wrong_src["document_photo"] = real["val"][0]
        no_src["scene_photo"] = None
        # the names the old generator cited (*_photo_original): one with other bytes than its source, one with the
        # same bytes and another label, one in a group of val.txt
        not_copy, other_label, near_val = kept[-3], kept[-4], kept[-5]
        not_copy["scene_photo_original"] = next(n for n in real["train"] if n != not_copy["scene_photo"])
        relabelled, canonical = same_bytes_other_label(dataset, real["train"], {n for k in LISTS for n in lists[k]} | synthetic)
        other_label["scene_photo"], other_label["scene_photo_original"] = canonical, relabelled
        near_val["document_photo_original"] = real["val"][2]
        dropped = lists["train"][0]
        # real images of the train/val folders in no list: one whose group touches test_clean, one whose copies
        # have different labels (label_conflicts.tsv)
        listed = {n for k in LISTS for n in lists[k]} | set(excluded)
        groups = [line.rstrip("\n").split("\t") for line in (HERE / "relations" / "groups.tsv").read_text().splitlines()[1:]]
        group = {n: g for _, n, g, _ in groups}
        clean_groups = {group[n] for n in lists["test_clean"]}
        clean_relative = next(n for split, n, g, _ in groups if split in ("train", "val") and n not in listed and g in clean_groups)
        conflict_copy = next(c.split("/", 1)[1] for line in (splits / "label_conflicts.tsv").read_text().splitlines()[1:]
                             for c in line.split("\t")[2].split(","))
        added = [real["val"][1], lists["control"][0], lists["test_clean"][0], old_train, excluded[0], names[-1],
                 clean_relative, conflict_copy]
        variant = tmp / "variant" / VARIANT
        variant.parent.mkdir()
        variant.write_text("\n".join([n for n in names if n != dropped] + added) + "\n")
        v_extra = tmp / "extra_variant"
        v_extra.mkdir()
        for folder in (p for p in extra.iterdir() if p.is_dir() and p.name != VARIANT_FOLDER):
            (v_extra / folder.name).symlink_to(folder.resolve())
        (v_extra / VARIANT_FOLDER).mkdir()
        for f in (extra / VARIANT_FOLDER).iterdir():
            if f.name != "provenance.jsonl" and f != vshards[0]:
                (v_extra / VARIANT_FOLDER / f.name).symlink_to(f.resolve())
        with open(v_extra / VARIANT_FOLDER / "provenance.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in vprov)
        # a row of the folder named as its row of the dataset: one name, two folders
        shift_corners(vshards[0], v_extra / VARIANT_FOLDER / vshards[0].name, turned_v["filename"],
                      {renamed["filename"]: renamed["dataset_filename"]})
        v = VARIANT
        expected = {
            "variant: name twice": (f"{v}: names twice in the list", names[-1]),
            "variant: name of val.txt": (f"{v}: names of val.txt", real["val"][1]),
            "variant: name of control.txt": (f"{v}: names of control.txt", lists["control"][0]),
            "variant: name of test_clean.txt": (f"{v}: names of test_clean.txt", lists["test_clean"][0]),
            "variant: old generator": ("old generator", v, old_train),
            "variant: excluded image": (f"{v}: images of excluded.tsv", excluded[0]),
            "variant: a name of train.txt missing": (f"{v}: names of train.txt missing", dropped),
            "variant: a name in no folder": (f"{v}: names in no folder", renamed["filename"]),
            "variant: a name in two folders": (f"{renamed['dataset_filename']} is a row of train and of extra/{VARIANT_FOLDER}",),
            "variant: rows, provenance and names.txt of its folder": (f"{VARIANT_FOLDER}: the rows, provenance.jsonl and names.txt",),
            "variant: corner order": (f"{v}: documents whose corners are not clockwise", turned_v["filename"]),
            "variant: a source outside train.txt": (f"{v}: added images with a source outside the real images of train.txt",
                                                    f"{wrong_src['filename']} <- {real['val'][0]}"),
            "variant: an added image without its scene": (f"{v}: added images without a scene_photo", no_src["filename"]),
            "variant: an added real image whose group touches test_clean": (
                f"{v}: added real images whose group touches val.txt, control.txt or test_clean.txt", clean_relative),
            "variant: an added copy with different labels": (f"{v}: copies with different labels", conflict_copy),
            "variant: a *_photo_original with other bytes than its source": (
                f"{v}: added images whose *_photo_original is not a real photo with the bytes and the label of its *_photo",
                f"{not_copy['filename']} <- {not_copy['scene_photo_original']}"),
            "variant: a *_photo_original with the bytes of its source and another label": (
                f"{v}: added images whose *_photo_original is not a real photo with the bytes and the label of its *_photo",
                f"{other_label['filename']} <- {relabelled}"),
            "variant: a *_photo_original whose group touches val.txt": (
                f"{v}: added images whose *_photo_original is in the halo of the control, in excluded.tsv or in a group "
                f"that touches val.txt, control.txt or test_clean.txt", f"{near_val['filename']} <- {real['val'][2]}"),
        }
        code, out = check(dataset, v_extra, args.splits, [variant])
        lines = out.splitlines()
        for what, parts in expected.items():
            ok = code == 1 and any(all(p in line for p in parts) for line in lines)
            failed += not ok
            print(f"{'GREEN' if ok else 'RED  '}  named: {what}")
        if failed > failed_before:
            print("\n--- output of check_v2_1.py on the defective variant\n" + out)

        failed += empty_scenes(dataset, extra, args.splits, tmp, lists, real)
        failed += external_source(dataset, extra, args.splits, tmp, lists, real)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{failed} red" if failed else "\nall green")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
