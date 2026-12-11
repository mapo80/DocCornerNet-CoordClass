"""
Checks of the lists of split v2.1 against the dataset, written apart from make_v2_1.py (nothing imported from
it): exits with 1 and names the offending files if any check fails.

  - every name is a row of the dataset: train, val and control in the folders train, val or val_synth;
    test_clean and test_seen in test, together all of it, once;
  - no name in two lists, no name twice in a list;
  - control.txt is the approved control set;
  - no group of related images (relations/groups.tsv) has members in two of train, val, control; the groups
    of test_seen touch train, those of test_clean do not;
  - no image bytes (SHA-1) in two lists, nor twice in train or in val;
  - in train and val no copy of an image whose copies have labels more than one pixel at 224 apart;
  - nothing of the control's groups but the control, nothing of its halo, in train or val;
  - every synthetic image is in the list of all its sources' groups (train for train, val for val_synth),
    none of its sources is in the halo of the control;
  - the dataset is the one the lists were made from (summary.json: fingerprint of every row);
  - with --twice DIR: make_v2_1.py run twice (different PYTHONHASHSEED) writes the same lists, byte for byte.

    python splits/check_v2_1.py <dataset_dir> [--twice <scratch_dir>]
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
LISTS = ("train", "val", "control", "test_clean", "test_seen")
CONTROL_MD5 = "7c9622339bea0ad1c423cb662b74a27e"      # control_set.txt as approved on 2026-12-11
CORNERS = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
TOLERANCE = 1 / 224


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--splits", type=Path, default=HERE / "v2_1")
    ap.add_argument("--twice", type=Path, default=None, help="scratch folder: regenerate twice and compare")
    args = ap.parse_args()
    problems = []

    def problem(text, names=()):
        names = sorted(names)
        problems.append(f"{text}: {len(names)}" + (f", e.g. {', '.join(map(str, names[:4]))}" if names else "") if names else text)

    raw = {k: (args.splits / f"{k}.txt").read_text() for k in LISTS}
    lists = {k: v.split() for k, v in raw.items()}
    where = collections.defaultdict(list)
    for k, names in lists.items():
        for n in names:
            where[n].append(k)
    twice = {n: ks for n, ks in where.items() if len(ks) > 1}
    if twice:
        problem("names in two lists or twice in a list", [f"{n} {ks}" for n, ks in twice.items()])
    if hashlib.md5(raw["control"].encode()).hexdigest() != CONTROL_MD5:
        problem("control.txt is not the approved control set")

    # ---------------------------------------------------------------- the dataset, one batch at a time
    folder_of, sha, neg, xy = {}, {}, {}, {}
    fp = []
    for folder in ("train", "val", "val_synth", "test"):
        for shard in sorted((args.dataset / folder).glob("*.parquet")):
            for b in pq.ParquetFile(shard).iter_batches(batch_size=250, columns=["filename", "is_negative", "image"] + CORNERS):
                c = np.stack([b.column(k).to_numpy(zero_copy_only=False) for k in CORNERS], axis=1).astype(np.float64)
                for i, (n, g, data) in enumerate(zip(b.column("filename").to_pylist(), b.column("is_negative").to_pylist(),
                                                     b.column("image").field("bytes").to_pylist())):
                    folder_of[n], sha[n], neg[n], xy[n] = folder, hashlib.sha1(data).hexdigest(), bool(g), c[i]
                    fp.append(f"{folder}\t{n}\t{sha[n]}\t{int(g)}\t{' '.join(f'{v:.6f}' for v in c[i])}\n")
    fingerprint = hashlib.sha256("".join(sorted(fp, key=lambda line: line.split("\t")[1])).encode()).hexdigest()
    summary = json.loads((args.splits / "summary.json").read_text())
    if fingerprint != summary["dataset_fingerprint_sha256"]:
        problem(f"dataset fingerprint {fingerprint[:12]} is not that of the lists ({summary['dataset_fingerprint_sha256'][:12]})")

    unknown = [n for n in where if n not in folder_of]
    if unknown:
        problem("names in no folder of the dataset", unknown)
    for k in ("train", "val", "control"):
        bad = [n for n in lists[k] if folder_of.get(n) not in ("train", "val", "val_synth")]
        if bad:
            problem(f"{k}: names outside train/val/val_synth", bad)
    test = {n for n, f in folder_of.items() if f == "test"}
    if set(lists["test_clean"]) | set(lists["test_seen"]) != test:
        problem("test_clean + test_seen is not the test", test ^ (set(lists["test_clean"]) | set(lists["test_seen"])))

    # ---------------------------------------------------------------- groups
    group = {}
    with open(HERE / "relations" / "groups.tsv") as f:
        next(f)
        for line in f:
            _, n, g, _ = line.rstrip("\n").split("\t")
            group[n] = int(g)
    listed_in = collections.defaultdict(set)              # group -> lists among train, val, control
    for k in ("train", "val", "control"):
        for n in lists[k]:
            if n in group:
                listed_in[group[n]].add(k)
    split_groups = [f"group {g} {sorted(ks)}" for g, ks in listed_in.items() if len(ks) > 1]
    if split_groups:
        problem("groups split between lists", split_groups)
    train_groups = {g for g, ks in listed_in.items() if "train" in ks}
    if any(group[n] in train_groups for n in lists["test_clean"]):
        problem("test_clean images with a relative in train", [n for n in lists["test_clean"] if group[n] in train_groups])
    if any(group[n] not in train_groups for n in lists["test_seen"]):
        problem("test_seen images with no relative in train", [n for n in lists["test_seen"] if group[n] not in train_groups])

    # ---------------------------------------------------------------- bytes and labels
    sha_lists = collections.defaultdict(list)
    for k, names in lists.items():
        for n in names:
            if n in sha:
                sha_lists[sha[n]].append(k)
    cross = [f"{s[:10]} {ks}" for s, ks in sha_lists.items() if len(set(ks)) > 1]
    if cross:
        problem("same bytes in two lists", cross)
    repeated = [f"{s[:10]} {ks}" for s, ks in sha_lists.items() if ks.count("train") > 1 or ks.count("val") > 1]
    if repeated:
        problem("same bytes twice in train or val", repeated)
    copies = collections.defaultdict(list)
    for n, f in folder_of.items():
        if f in ("train", "val"):
            copies[sha[n]].append(n)
    conflict = set()
    for ks in copies.values():
        if len(ks) > 1 and (len({neg[n] for n in ks}) > 1 or np.abs(np.stack([xy[n] for n in ks]) - xy[ks[0]]).max() > TOLERANCE):
            conflict.update(ks)
    bad = [n for k in ("train", "val") for n in lists[k] if n in conflict]
    if bad:
        problem("copies with different labels in train or val", bad)

    # ---------------------------------------------------------------- control: groups and halo
    halo = collections.defaultdict(set)
    with gzip.open(HERE / "relations" / "halo.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            a, b = line.rstrip("\n").split("\t")
            halo[a].add(b)
            halo[b].add(a)
    control_groups = {group[n] for n in lists["control"]}
    members = collections.defaultdict(list)
    for n, g in group.items():
        members[g].append(n)
    control_halo = {h for g in control_groups for n in members[g] for h in halo[n] if group[h] not in control_groups}
    bad = [n for k in ("train", "val") for n in lists[k] if n in control_halo]
    if bad:
        problem("halo of the control in train or val", bad)

    # ---------------------------------------------------------------- synthetics
    prov = [json.loads(line) for line in open(args.dataset / "provenance.jsonl")]
    for r in prov:
        if "scene_photo" not in r or r["filename"] not in where:
            continue
        n, k = r["filename"], where[r["filename"]][0]
        home = "train" if folder_of[n] == "train" else "val"
        sources = [s for s in (r["scene_photo"], r.get("document_photo")) if s]
        if k != home:
            problem(f"synthetic of {folder_of[n]} in {k}", [n])
        for s in sources:
            elsewhere = listed_in[group[s]] - {k}
            if elsewhere or not listed_in[group[s]]:
                problem(f"synthetic in {k}, its source {s} in a group listed in {sorted(listed_in[group[s]]) or 'no list'}", [n])
            if s in control_halo:
                problem(f"synthetic in {k} made from {s}, in the halo of the control", [n])

    # ---------------------------------------------------------------- the same lists from a second and third run
    if args.twice:
        for run, seed in (("a", "1"), ("b", "2")):
            out = args.twice / f"run_{run}"
            subprocess.run([sys.executable, str(HERE / "make_v2_1.py"), str(args.dataset), "--out", str(out)],
                           check=True, stdout=subprocess.DEVNULL, env={**os.environ, "PYTHONHASHSEED": seed})
            for k in LISTS:
                if k != "control" and (out / f"{k}.txt").read_bytes() != raw[k].encode():
                    problem(f"run {run} of make_v2_1.py wrote another {k}.txt")

    sizes = ", ".join(f"{k} {len(v)}" for k, v in lists.items())
    if problems:
        print("\n".join(problems))
        print(f"\nFAILED ({len(problems)} problems) - {sizes}")
        sys.exit(1)
    print(f"all checks passed - {sizes}; dataset {fingerprint[:16]}")


if __name__ == "__main__":
    main()
