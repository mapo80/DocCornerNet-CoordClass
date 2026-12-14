"""
Checks of the lists v2_1/crit28_valdocs/ (the lists of crit28 whose training list also holds the documents of validation), against the dataset, the
lists of v2_1 and crit28 and the groups of related images: exits with 1 and names the offending files if any check fails. With --write it writes
train.txt and val.txt from their definition (the same function the check compares with) and then checks them.

  - val.txt is ../crit28/val.txt, name for name and in its order;
  - train.txt is ../crit28/train.txt (its order) followed by the DOCUMENTS (rows that are not empty scenes) of val.txt, in the order of val.txt, whose
    group of related images (relations/groups.tsv) has no member in ../test_clean.txt, ../control.txt or among the empty scenes of val.txt;
    a document whose group does touch one of those is left out of training (by construction of the split none does: the count is printed). A
    synthetic document of <extra_dir>/val_synth has the groups of the photos it was made from (the fields *_photo of provenance.jsonl): all of them
    must be free;
  - no empty scene of val.txt is in train.txt, and no member of the group of one;
  - no group of a document added to train.txt has a member in test_clean or control;
  - no name twice in a list, none in train.txt and val.txt that is not a row of the dataset or of <extra_dir> (train_fast.read_name_lists, the function
    the training reads them with, with --val_in_train: the two lists overlap on purpose).
Prints the documents added: how many, real photos and synthetic images, with a corner within 1% of the frame border, under 10% of the frame.

    python splits/check_crit28_valdocs.py <dataset_dir> <extra_dir> [--write] [--splits <v2_1 dir>] [--relations <dir with groups.tsv>]
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # train_fast imports TensorFlow
sys.path.insert(0, str(HERE.parent))
import train_fast  # noqa: E402  the function the training resolves its lists with

BORDER = 0.01           # a corner within 1% of the frame border (make_v2_1.py)
CORNERS = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]


def names_of(path):
    return Path(path).read_text().split()


def read_rows(folders, wanted):
    """{name: (folder, is_negative, corners [8])} for the names in `wanted`, the first folder that has the row (as read_name_lists)."""
    rows = {}
    for folder in folders:
        for shard in sorted(Path(folder).glob("*.parquet")):
            table = pq.read_table(shard, columns=["filename", "is_negative", *CORNERS]).to_pydict()
            for i, name in enumerate(table["filename"]):
                if name in wanted and name not in rows:
                    rows[name] = (folder, bool(table["is_negative"][i]), [table[c][i] for c in CORNERS])
    return rows


def read_groups(relations):
    group, members = {}, collections.defaultdict(set)
    with open(Path(relations) / "groups.tsv") as f:
        next(f)
        for line in f:
            _, name, g, _ = line.rstrip("\n").split("\t")
            group[name] = g
            members[g].add(name)
    return group, members


def read_sources(extra, wanted):
    """{name: [the photos it was made from]} for the synthetic images of the subfolders of `extra` named in `wanted` (the fields *_photo of provenance.jsonl)."""
    sources = {}
    for provenance in sorted(Path(extra).glob("*/provenance.jsonl")):
        for line in provenance.read_text().splitlines():
            record = json.loads(line) if line.strip() else {}
            if record.get("filename") in wanted:
                sources[record["filename"]] = [v for k, v in record.items() if k.endswith("_photo") and v]
    return sources


def derive(splits, relations, dataset, extra):
    """What train.txt and val.txt of crit28_valdocs must be: (train names, val names, details of the choice)."""
    base_train, val = names_of(splits / "crit28" / "train.txt"), names_of(splits / "crit28" / "val.txt")
    test_clean, control = set(names_of(splits / "test_clean.txt")), set(names_of(splits / "control.txt"))
    rows = read_rows(train_fast.list_folders(dataset, extra), set(val))
    group, members = read_groups(relations)
    sources = read_sources(extra, set(val))
    empty = [n for n in val if n in rows and rows[n][1]]
    docs = [n for n in val if n in rows and not rows[n][1]]

    def groups_of(n):
        """The groups of a name: its own, or those of the photos a synthetic image was made from; None if one of them is not in groups.tsv."""
        photos = sources.get(n, [n])
        return {group[p] for p in photos} if photos and all(p in group for p in photos) else None

    touched = {g for n in (test_clean | control | set(empty)) for g in (groups_of(n) or ())}
    ungrouped = [n for n in docs if groups_of(n) is None]
    touching = lambda names: [n for n in docs if groups_of(n) and any(members[g] & names for g in groups_of(n))]
    empty_groups = {g for n in empty for g in (groups_of(n) or ())}
    touching_test, touching_control = touching(test_clean), touching(control)
    touching_empty = [n for n in docs if groups_of(n) and groups_of(n) & empty_groups]
    added = [n for n in docs if groups_of(n) and not groups_of(n) & touched]
    details = dict(rows=rows, group=group, members=members, empty=empty, docs=docs, added=added, ungrouped=ungrouped, groups_of=groups_of, test_clean=test_clean, control=control,
                   touching_test=touching_test, touching_control=touching_control, touching_empty=touching_empty, missing=[n for n in val if n not in rows])
    return base_train + added, val, details


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("extra", type=Path, help="the folder of the synthetic images")
    ap.add_argument("--splits", type=Path, default=HERE / "v2_1")
    ap.add_argument("--relations", type=Path, default=HERE / "relations")
    ap.add_argument("--write", action="store_true", help="write train.txt and val.txt of crit28_valdocs from their definition, then check them")
    args = ap.parse_args()
    out = args.splits / "crit28_valdocs"
    problems = []

    def problem(text, names=None):
        """A failed check; with `names` (possibly empty) only if there are some, and they are named."""
        if names is None:
            problems.append(text)
        elif names:
            names = sorted(names)
            problems.append(f"{text}: {', '.join(names[:4])}" + (f" (and {len(names) - 4} more)" if len(names) > 4 else ""))

    want_train, want_val, d = derive(args.splits, args.relations, args.dataset, args.extra)
    if args.write:
        out.mkdir(exist_ok=True)
        (out / "train.txt").write_text("\n".join(want_train) + "\n")
        (out / "val.txt").write_text("\n".join(want_val) + "\n")
    train, val = names_of(out / "train.txt"), names_of(out / "val.txt")
    rows, members, groups_of = d["rows"], d["members"], d["groups_of"]
    problem("crit28/val.txt: names that are not a row of the dataset or of the extra folder", d["missing"])
    problem("val documents that are not in groups.tsv (nor are the photos they were made from)", d["ungrouped"])

    # ------------------------------------------------------------------------------------ the composition
    for label, names in (("train.txt", train), ("val.txt", val)):
        problem(f"{label}: names listed twice", [n for n, c in collections.Counter(names).items() if c > 1])
    if val != want_val:
        problem(f"val.txt is not ../crit28/val.txt ({len(want_val)} names expected, {len(val)} found); missing", set(want_val) - set(val))
        problem("val.txt is not ../crit28/val.txt; not expected", set(val) - set(want_val))
        if set(val) == set(want_val):
            problem("val.txt has the names of ../crit28/val.txt in another order")
    if collections.Counter(train) != collections.Counter(want_train):
        problem(f"train.txt is not ../crit28/train.txt + the documents of val.txt with no group touching test_clean, control or the empty scenes of "
                f"val.txt ({len(want_train)} names expected, {len(train)} found); missing", set(want_train) - set(train))
        problem("train.txt is not the expected list; not expected", set(train) - set(want_train))
    elif train != want_train:
        problem("train.txt has the expected names in another order than ../crit28/train.txt followed by the added documents")

    # ------------------------------------------------------------------------------------ the empty scenes stay out
    trained, empty = set(train), set(d["empty"])
    problem("empty scenes of val.txt that are in train.txt", empty & trained)
    problem("members of the group of an empty scene of val.txt that are in train.txt",
            {m for n in empty for g in (groups_of(n) or ()) for m in members[g] if m in trained})
    # ------------------------------------------------------------------------------------ the added documents are independent of the test and control
    added = set(d["added"]) & trained
    from_val = trained & set(want_val)
    in_test = {n for n in from_val if groups_of(n) and any(members[g] & d["test_clean"] for g in groups_of(n))}
    in_control = {n for n in from_val if groups_of(n) and any(members[g] & d["control"] for g in groups_of(n))}
    problem("train.txt: validation names whose group has a member in test_clean", in_test)
    problem("train.txt: validation names whose group has a member in control", in_control)
    problem("train.txt: validation names that are not documents of val.txt", (trained & set(want_val)) - added - set(names_of(args.splits / "crit28" / "train.txt")))

    # ------------------------------------------------------------------------------------ rows, as the training reads them (the lists overlap on purpose)
    try:
        train_rows, val_rows = train_fast.read_name_lists(out / "train.txt", out / "val.txt", args.dataset, args.extra, val_in_train=True)
    except ValueError as e:
        problem(f"train_fast.read_name_lists refuses the lists: {e}")
        train_rows = val_rows = {}

    # ------------------------------------------------------------------------------------ report
    real = train_fast.real_photos(d["added"], {n: rows[n][0] for n in d["added"]}, args.dataset)
    coords = np.array([rows[n][2] for n in d["added"]], np.float64).reshape(-1, 8)
    near = ((coords < BORDER) | (coords > 1 - BORDER)).any(1)
    small = train_fast.label_areas(coords, np.ones(len(coords))) < train_fast.SMALL_DOC_AREA
    print(f"val.txt {len(val)} names = ../crit28/val.txt ({len(want_val)}): {len(d['docs'])} documents + {len(d['empty'])} empty scenes")
    print(f"validation documents whose group has a member in test_clean: {len(d['touching_test'])}, in control: {len(d['touching_control'])}, "
          f"among the empty scenes of val.txt: {len(d['touching_empty'])}")
    left_out = [n for n in d["docs"] if n not in set(d["added"])]
    print(f"documents of val.txt left out of training: {len(left_out)}" + (f" ({', '.join(left_out[:12])}{', ...' if len(left_out) > 12 else ''})" if left_out else ""))
    print(f"train.txt {len(train)} names = {len(want_train) - len(d['added'])} (../crit28/train.txt) + {len(d['added'])} documents of val.txt")
    print(f"documents added: {len(d['added'])}: {int(real.sum())} real photos, {int((~real).sum())} synthetic images; "
          f"{int(near.sum())} with a corner within {BORDER:.0%} of the frame border (real {int((near & real).sum())}); "
          f"{int(small.sum())} under {train_fast.SMALL_DOC_AREA:.0%} of the frame (real {int((small & real).sum())})")
    print(f"rows resolved by train_fast.read_name_lists (--val_in_train): train {len(train_rows)}, val {len(val_rows)}")
    if problems:
        print("\n" + "\n".join(problems) + "\n\nFAILED")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
