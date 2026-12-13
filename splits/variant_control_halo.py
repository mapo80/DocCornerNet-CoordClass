"""
Training variant of split v2.1 that takes back part of the halo of the control: the real images of the train and
val folders that make_v2_1.py leaves out of every list only because they look like an image of a control group
(control_halo of make_v2_1.build, one hop in relations/halo.tsv.gz), for the sources given with --sources (the
small cards held in the hand, which train.txt lost to the halo).

A candidate is admitted only if none of these holds (the first that holds is its reason, counted):
  excluded.tsv, synthetic, already listed, group of a control image (control_rest stays out), group touches
  test_clean (test_clean would no longer be clean), group touches val.txt, same bytes as a test image, same bytes
  as an image of train/val/control.txt, copies (same bytes, train/val folders) with labels more than
  --label_tolerance of make_v2_1 apart (every copy out), corners of a document not clockwise from argmin(x + y),
  copy of another candidate (only the first name of each set of bytes is admitted).
The cost: for those sources the control is no longer independent of training.

    python splits/variant_control_halo.py <dataset_dir> <extra_dir> [--sources card_corner ...]

writes variants/train_subst_oldsynth_mano.txt = variants/train_subst_oldsynth.txt + the admitted images (name
order, at the end) and prints a summary.
"""
import argparse
import collections
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synth"))
import make_v2_1  # noqa: E402
from make_v2_1 import read_groups, source  # noqa: E402
from old_synthetic import in_convention  # noqa: E402

SOURCES = ("card_corner", "card_4_class", "idcard_final_polygon")
VARIANTS = HERE / "v2_1" / "variants"
REASONS = ("excluded.tsv", "synthetic", "already listed", "group of a control image", "group touches test_clean",
           "group touches val.txt", "same bytes as a test image", "same bytes as an image of train/val/control.txt",
           "copies with different labels", "corner order", "copy of another candidate")
BANDS = ((0, .05, "<5%"), (.05, .10, "5-10%"), (.10, .20, "10-20%"), (.20, 9, "20+%"))


def band(area):
    return next(name for lo, hi, name in BANDS if lo <= area < hi)


def select(rows, group, candidates, sources, lists, excluded, synthetic, tolerance):
    """
    The candidates (names of the halo of the control) of the given sources that may go into train.
    rows: {name: make_v2_1.Row} of the dataset (split, neg, coords, sha1); group: {real name: group id};
    lists: {"train", "val", "control", "test_clean", "test_seen": names}; excluded, synthetic: names.
    Returns (admitted names in name order, {reason: set of names} for every reason of REASONS, the admitted
    names whose group touches test_seen).
    """
    groups_of = lambda k: {group[n] for n in lists[k] if n in group}
    control_g, clean_g, val_g, seen_g = groups_of("control"), groups_of("test_clean"), groups_of("val"), groups_of("test_seen")
    listed = {n for k in ("train", "val", "control", "test_clean", "test_seen") for n in lists[k]}
    test_sha = {r.sha1 for r in rows.values() if r.split == "test"}
    listed_sha = {rows[n].sha1 for k in ("train", "val", "control") for n in lists[k] if n in rows}
    copies = collections.defaultdict(list)
    for n, r in rows.items():
        if r.split in ("train", "val"):
            copies[r.sha1].append(n)

    def label_conflict(n):
        ks = sorted(copies[rows[n].sha1])
        if len(ks) < 2:
            return False
        if len({rows[k].neg for k in ks}) > 1:
            return True
        return float(np.abs(np.stack([rows[k].coords for k in ks]) - rows[ks[0]].coords).max()) > tolerance

    tests = (("excluded.tsv", lambda n: n in excluded),
             ("synthetic", lambda n: n in synthetic),
             ("already listed", lambda n: n in listed),
             ("group of a control image", lambda n: group[n] in control_g),
             ("group touches test_clean", lambda n: group[n] in clean_g),
             ("group touches val.txt", lambda n: group[n] in val_g),
             ("same bytes as a test image", lambda n: rows[n].sha1 in test_sha),
             ("same bytes as an image of train/val/control.txt", lambda n: rows[n].sha1 in listed_sha),
             ("copies with different labels", label_conflict),
             ("corner order", lambda n: not rows[n].neg and not in_convention(rows[n].coords)))
    out = {k: set() for k in REASONS}
    passed = []
    for n in sorted(n for n in candidates if source(n) in sources):
        reason = next((k for k, bad in tests if bad(n)), None)
        if reason:
            out[reason].add(n)
        else:
            passed.append(n)
    admitted, seen_sha = [], set()
    for n in passed:                                       # name order: the first copy is kept
        if rows[n].sha1 in seen_sha:
            out["copy of another candidate"].add(n)
        else:
            seen_sha.add(rows[n].sha1)
            admitted.append(n)
    return admitted, out, {n for n in admitted if group[n] in seen_g}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("extra", type=Path, help="the folder of the synthetic images made for the split")
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    ap.add_argument("--base", type=Path, default=VARIANTS / "train_subst_oldsynth.txt")
    ap.add_argument("--out", type=Path, default=VARIANTS / "train_subst_oldsynth_mano.txt")
    a = ap.parse_args()

    args = make_v2_1.parser().parse_args([str(a.dataset), str(a.extra)])
    res = make_v2_1.build(args)
    lists = {k: (args.out / f"{k}.txt").read_text().split() for k in ("train", "val", "control", "test_clean", "test_seen")}
    differ = [k for k in lists if sorted(lists[k]) != sorted(res["lists"][k])]
    if differ:
        raise SystemExit(f"make_v2_1.build no longer writes the lists of {args.out}: {differ}")
    rows, group = res["rows"], read_groups(args.relations / "groups.tsv")
    halo = res["out"]["halo of the control"]
    admitted, out, seen = select(rows, group, halo, set(a.sources), lists, set(res["excluded"]), res["synthetic"],
                                 args.label_tolerance)

    base = a.base.read_text().split()
    a.out.write_text("\n".join(base + admitted) + "\n")

    cand = collections.Counter(source(n) for n in halo if source(n) in a.sources)
    print(f"halo of the control: {len(halo)} images; candidates of {', '.join(a.sources)}: {sum(cand.values())}")
    for s in a.sources:
        print(f"  {s}: {cand[s]}")
    print("left out, by reason:")
    for k in REASONS:
        if out[k]:
            print(f"  {k}: {len(out[k])} " + str(dict(sorted(collections.Counter(source(n) for n in out[k]).items()))))
    docs = [n for n in admitted if not rows[n].neg]
    print(f"admitted: {len(admitted)} ({len(docs)} documents, {len(admitted) - len(docs)} empty scenes); "
          f"group touches test_seen: {len(seen)}")
    print("  source | " + " | ".join(b for _, _, b in BANDS) + " | empty | total")
    for s in a.sources:
        ns = [n for n in admitted if source(n) == s]
        bands = collections.Counter(band(rows[n].area) for n in ns if not rows[n].neg)
        print(f"  {s} | " + " | ".join(str(bands[b]) for _, _, b in BANDS)
              + f" | {sum(rows[n].neg for n in ns)} | {len(ns)}")
    print(f"wrote {a.out}: {len(base)} + {len(admitted)} = {len(base) + len(admitted)} names")


if __name__ == "__main__":
    main()
