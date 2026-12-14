"""
The int8 calibration set of v2_1 (v2_1/calibration/): 500 real photos of train.txt with no relative in val, control or
test_clean, chosen by area band, rebuilt from the dataset: `<out_dir>/val/data-00000.parquet`, the rows of names.txt in
name order with the schema of the dataset (and a copy of names.txt), to give to export_recipe.sh as its dataset folder (it calibrates on the first
500 rows of the folder `val`).

  - the rows are checked against `rows_sha256` of manifest.json: the SHA-256 of every row (folder `val`, name, SHA-1 of the
    image bytes, negative flag, label to 6 decimals), in name order, as the dataset fingerprint of make_v2_1.py is made,
    so it does not depend on how the parquet is encoded. A different fingerprint is a failure and nothing is written;
  - the parquet is written with pyarrow's defaults, as the first one was (23.0.1: the file is the same byte for byte,
    `parquet_sha256`); the report says whether it is. With another pyarrow the bytes may differ and the rows do not.

    python splits/make_calibration.py <dataset_dir> <out_dir> [--calibration <dir with names.txt and manifest.json>]
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
CORNERS = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
FOLDER = "val"                      # the folder of the set, which is what export_recipe.sh reads


def rows_fingerprint(table, folder=FOLDER):
    """SHA-256 of every row (folder, name, SHA-1 of the image bytes, negative flag, the 8 corners to 6 decimals), in name order."""
    names = table.column("filename").to_pylist()
    neg = table.column("is_negative").to_pylist()
    images = table.column("image").combine_chunks().field("bytes").to_pylist()
    corners = [table.column(c).combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64) for c in CORNERS]  # no document: NaN
    h = hashlib.sha256()
    for i in sorted(range(len(names)), key=names.__getitem__):
        label = " ".join(f"{c[i]:.6f}" for c in corners)
        h.update(f"{folder}\t{names[i]}\t{hashlib.sha1(images[i]).hexdigest()}\t{int(neg[i])}\t{label}\n".encode())
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rows_of(dataset, folder, wanted):
    """{name: (shard, row index)} of the `wanted` names in the shards of dataset/folder."""
    found = {}
    for shard in sorted((dataset / folder).glob("*.parquet")):
        for i, n in enumerate(pq.read_table(shard, columns=["filename"]).column("filename").to_pylist()):
            if n in wanted:
                found.setdefault(n, (shard, i))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path, help="DocCornerDataset (folders train and val)")
    ap.add_argument("out", type=Path, help="the folder to write (its val/data-00000.parquet); it must not have that file")
    ap.add_argument("--calibration", type=Path, default=HERE / "v2_1" / "calibration")
    args = ap.parse_args()
    names = (args.calibration / "names.txt").read_text().split()
    manifest = json.loads((args.calibration / "manifest.json").read_text())
    if names != sorted(names) or len(set(names)) != len(names) or list(manifest["source_folder"]) != names:
        sys.exit(f"{args.calibration}: names.txt must be the sorted names of manifest.json source_folder, once each")
    target = args.out / FOLDER / "data-00000.parquet"
    if target.exists():
        sys.exit(f"{target} exists: not replaced")

    pieces = {}
    for folder in sorted(set(manifest["source_folder"].values())):
        wanted = {n for n in names if manifest["source_folder"][n] == folder}
        found = rows_of(args.dataset, folder, wanted)
        if wanted - set(found):
            sys.exit(f"{len(wanted - set(found))} names are not rows of {args.dataset / folder}: {', '.join(sorted(wanted - set(found))[:4])}")
        by_shard = collections.defaultdict(list)
        for n in sorted(wanted):
            by_shard[found[n][0]].append(n)
        for shard, shard_names in by_shard.items():
            table = pq.read_table(shard)
            taken = table.take(pa.array([found[n][1] for n in shard_names]))
            for j, n in enumerate(shard_names):
                pieces[n] = taken.slice(j, 1)
    table = pa.concat_tables([pieces[n] for n in names])
    assert table.column("filename").to_pylist() == names

    got = rows_fingerprint(table)
    if got != manifest["rows_sha256"]:
        sys.exit(f"rows_sha256 {got} is not the one of the manifest ({manifest['rows_sha256']}): "
                 f"these are not the rows of the calibration set (is {args.dataset} the dataset the lists were made from?); nothing written")
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)
    (args.out / "names.txt").write_text("".join(f"{n}\n" for n in names))     # evaluate_run.py records its sha256
    back = pq.read_table(target)
    assert back.num_rows == len(names) and back.column("filename").to_pylist() == names and back.schema.equals(table.schema)
    print(f"{target}: {back.num_rows} rows, rows_sha256 as recorded ({got[:16]}...)")
    digest = sha256(target)
    if digest == manifest["parquet_sha256"]:
        print(f"parquet sha256: identical to the recorded one ({digest[:16]}..., pyarrow {pa.__version__})")
    else:
        print(f"parquet sha256: {digest[:16]}... differs from the recorded {manifest['parquet_sha256'][:16]}... "
              f"(pyarrow {pa.__version__}; the recorded file was written by 23.0.1): the rows are the same, the encoding is not")


if __name__ == "__main__":
    main()
