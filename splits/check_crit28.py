"""
Checks of the lists of the candidate model (v2_1/crit28/), against the dataset, the split lists of v2_1 and the folder
of the substituted photos train_handsubst of <extra_dir>: exits with 1 and names the offending files if any check fails.

  - train.txt is variants/train_subst_oldsynth_smallsynth.txt, plus moved.txt, plus the images of
    <extra_dir>/train_handsubst that the review by eye kept (all of them but the three discarded ones);
  - val.txt is ../val.txt without the names of moved.txt;
  - every name of moved.txt is a row of the dataset, was in ../val.txt or ../control.txt, and is in no other list;
  - no group of related images (relations/groups.tsv) of a moved image, nor of the scene_photo or document_photo
    of a handsubst image (provenance.jsonl), has a member in ../test_clean.txt; nor a member in ../control.txt or
    val.txt that is not a moved image itself; every such photo is in train.txt;
  - every name of train.txt and val.txt is a row of the folders of the dataset or of <extra_dir>, once, in one of the
    two lists only (train_fast.read_name_lists, the function the training reads them with).

    python splits/check_crit28.py <dataset_dir> <extra_dir> [--splits <v2_1 dir>] [--relations <dir with groups.tsv>]
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # train_fast imports TensorFlow
sys.path.insert(0, str(HERE.parent))
import train_fast  # noqa: E402  the function the training resolves its lists with

HANDSUBST = "train_handsubst"
BASE = "variants/train_subst_oldsynth_smallsynth.txt"
DISCARDED = ("trainhandsubstdoc_000317.jpg", "trainhandsubstdoc_000490.jpg", "trainhandsubstdoc_000777.jpg")  # review by eye


def names_of(path):
    return Path(path).read_text().split()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("extra", type=Path, help="the folder of the synthetic images (it must hold train_handsubst)")
    ap.add_argument("--splits", type=Path, default=HERE / "v2_1")
    ap.add_argument("--relations", type=Path, default=HERE / "relations")
    args = ap.parse_args()
    crit = args.splits / "crit28"
    problems = []

    def problem(text, names=None):
        """A failed check; with `names` (possibly empty) only if there are some, and they are named."""
        if names is None:
            problems.append(text)
        elif names:
            names = sorted(names)
            problems.append(f"{text}: {', '.join(names[:4])}" + (f" (and {len(names) - 4} more)" if len(names) > 4 else ""))

    lists = {"train": names_of(crit / "train.txt"), "val": names_of(crit / "val.txt"), "moved": names_of(crit / "moved.txt")}
    for k, v in lists.items():
        problem(f"crit28/{k}.txt: names listed twice", [n for n, c in collections.Counter(v).items() if c > 1])
    base, split_val, control, test_clean, test_seen, old_train = (
        names_of(p) for p in (args.splits / BASE, args.splits / "val.txt", args.splits / "control.txt",
                              args.splits / "test_clean.txt", args.splits / "test_seen.txt", args.splits / "train.txt"))
    moved, train, val = set(lists["moved"]), set(lists["train"]), set(lists["val"])

    # ------------------------------------------------------------------------------------ the composition
    prov_path = args.extra / HANDSUBST / "provenance.jsonl"
    if not prov_path.is_file():
        print(f"{prov_path}: no such file (the folder {HANDSUBST} of the extra images)\n\nFAILED")
        sys.exit(1)
    prov = [json.loads(line) for line in prov_path.read_text().splitlines() if line.strip()]
    folder_names = [p["filename"] for p in prov]
    problem(f"{HANDSUBST}/provenance.jsonl: names listed twice", [n for n, c in collections.Counter(folder_names).items() if c > 1])
    problem(f"discarded images that are not in {HANDSUBST}", set(DISCARDED) - set(folder_names))
    kept = [n for n in folder_names if n not in DISCARDED]
    want = collections.Counter(base + lists["moved"] + kept)
    got = collections.Counter(lists["train"])
    if want != got:
        problem(f"train.txt is not {BASE} + moved.txt + the kept images of {HANDSUBST} ({len(want)} names expected, "
                f"{len(got)} found); missing", set(want) - set(got))
        problem("train.txt is not the expected list; not expected", set(got) - set(want))
    want_val = [n for n in split_val if n not in moved]
    if collections.Counter(want_val) != collections.Counter(lists["val"]):
        problem(f"val.txt is not ../val.txt without moved.txt ({len(want_val)} names expected, {len(lists['val'])} found); "
                "missing", set(want_val) - val)
        problem("val.txt is not the expected list; not expected", val - set(want_val))

    # ------------------------------------------------------------------------------------ the moved images
    dataset_rows = set()
    for folder in train_fast.list_folders(args.dataset):
        for shard in sorted(Path(folder).glob("*.parquet")):
            dataset_rows.update(pq.read_table(shard, columns=["filename"])["filename"].to_pylist())
    problem("moved.txt: names that are not a row of the dataset", moved - dataset_rows)
    problem("moved.txt: names neither in ../val.txt nor in ../control.txt", moved - set(split_val) - set(control))
    problem("moved.txt: names already in ../train.txt", moved & set(old_train))
    problem("moved.txt: names also in ../test_clean.txt or ../test_seen.txt", moved & (set(test_clean) | set(test_seen)))

    # ------------------------------------------------------------------------------------ the groups
    group, members = {}, collections.defaultdict(set)
    with open(args.relations / "groups.tsv") as f:
        next(f)
        for line in f:
            _, name, g, _ = line.rstrip("\n").split("\t")
            group[name] = g
            members[g].add(name)
    scenes, docs = {p["scene_photo"] for p in prov}, {p["document_photo"] for p in prov}
    problem("scene_photo / document_photo of a handsubst image outside the training lists (train.txt)", (scenes | docs) - train)
    tc, held_out = set(test_clean), set(control) | set(split_val)     # ../val.txt holds the new val.txt
    for role, names in (("moved image", moved), ("handsubst scene photo", scenes), ("handsubst document photo", docs)):
        problem(f"{role}: not in groups.tsv", {n for n in names if n not in group})
        related = {n: members[group[n]] for n in names if n in group}
        problem(f"{role} whose group has a member in test_clean", {n for n, m in related.items() if m & tc})
        # a moved image is itself in control or val: it is the other members of its group that matter
        problem(f"{role} whose group has a member in control or val that is not a moved image",
                {n for n, m in related.items() if (m - moved) & held_out})

    # ------------------------------------------------------------------------------------ rows, as the training reads them
    try:
        train_rows, val_rows = train_fast.read_name_lists(crit / "train.txt", crit / "val.txt", args.dataset, args.extra)
    except ValueError as e:
        problem(f"train_fast.read_name_lists refuses the lists: {e}")
        train_rows = val_rows = {}

    touched = {group[n] for n in moved if n in group}
    seen = lambda names: sum(1 for n in names if n in group and members[group[n]] & set(test_seen))
    print(f"train.txt {len(lists['train'])} names = {len(base)} ({BASE.split('/')[-1]}) + {len(moved)} moved + {len(kept)} of the "
          f"{len(folder_names)} images of {HANDSUBST} ({len(DISCARDED)} discarded)")
    print(f"val.txt {len(lists['val'])} names = {len(split_val)} of ../val.txt - {len(moved & set(split_val))} moved")
    print(f"moved.txt {len(moved)} names: {len(moved & set(split_val))} from ../val.txt, {len(moved & set(control))} from ../control.txt; "
          f"{len(touched)} groups")
    print(f"handsubst sources: {len(scenes)} scene photos, {len(docs)} document photos "
          f"({len(scenes & moved)} scenes are moved images); with a relative in ../test_seen: "
          f"{seen(scenes)} scenes, {seen(docs)} documents (by definition: relatives of the training list)")
    print(f"rows resolved by train_fast.read_name_lists: train {len(train_rows)}, val {len(val_rows)}")
    if problems:
        print("\n" + "\n".join(problems) + "\n\nFAILED")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
