"""
What check_v2_1.py must catch about the synthetic images and the excluded images, written before the checks (red,
then green). It runs check_v2_1.py on the dataset and the folder of the synthetic images made for the split: once
on the lists as they are (they pass), once on a copy of the lists and of the extra folder (shards linked,
provenance rewritten, the first train_synth shard rewritten) with one defect of each kind (each must be named).
Two runs of check_v2_1.py, one at a time: about 30 s, 1.4 GB.

    python splits/test_check_v2_1.py <dataset_dir> <extra_dir> --scratch <dir> [--splits <lists_dir>]
"""
import argparse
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


def check(dataset, extra, splits):
    """Exit code and output of check_v2_1.py."""
    run = subprocess.run([sys.executable, str(HERE / "check_v2_1.py"), str(dataset), str(extra), "--splits", str(splits)],
                         capture_output=True, text=True)
    return run.returncode, run.stdout + run.stderr


def read(path):
    return path.read_text().split()


def write(path, names):
    path.write_text("\n".join(sorted(names)) + "\n")


def photo_fields(record):
    return [k for k, v in sorted(record.items()) if k.endswith("_photo") and v]


def shift_corners(src, dst, name):
    """Copy of a shard, batch by batch, where the corners of `name` start one corner later (tr, br, bl, tl)."""
    pf = pq.ParquetFile(src)
    writer = pq.ParquetWriter(dst, pf.schema_arrow)
    for batch in pf.iter_batches(batch_size=250):
        rows = batch.to_pylist()
        for r in rows:
            if r["filename"] == name:
                xy = [r[c] for c in CORNERS]
                r.update(zip(CORNERS, xy[2:] + xy[:2]))
        writer.write_table(pa.Table.from_pylist(rows, schema=pf.schema_arrow))
    writer.close()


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
        code, out = check(dataset, extra, args.splits)
        ok = code == 0 and "all checks passed" in out
        failed += not ok
        print(f"{'GREEN' if ok else 'RED  '}  the lists as they are pass: {out.strip().splitlines()[-1] if out.strip() else code}")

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
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{failed} red" if failed else "\nall green")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
