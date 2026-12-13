"""
A training list of splits/v2_1/variants: a base list plus the images of folders of DocCornerDataset_v2_1_extra that a
review by eye kept.

For every --keep FOLDER VERDICTS: FOLDER has names.txt and provenance.jsonl; VERDICTS is a JSON dictionary
{name: {"verdetto": "tieni" | "scarta", ...}} with a verdict for every image of the folder, by its name or by the
`dataset_filename` of its provenance line (the old synthetic images were reviewed under their dataset name). The
images kept are appended in the order of names.txt, folder after folder. Nothing is written if a verdict is missing
or unknown, or if a name is already in the list.

    python synth/reviewed_list.py <base_list> <out_list> --keep <folder> <verdicts.json> [--keep ...]
"""
import argparse
import json
import os

VERDICTS = ("tieni", "scarta")


def kept_names(folder, verdicts):
    """The names of names.txt of `folder` whose verdict is `tieni`, in that order."""
    with open(os.path.join(folder, "names.txt")) as f:
        names = [line.strip() for line in f if line.strip()]
    with open(os.path.join(folder, "provenance.jsonl")) as f:
        reviewed_as = {p["filename"]: p.get("dataset_filename", p["filename"]) for p in map(json.loads, f)}
    if set(reviewed_as) != set(names):
        raise SystemExit(f"{folder}: names.txt and provenance.jsonl name different images")
    kept = []
    for name in names:
        verdict = verdicts.get(name) or verdicts.get(reviewed_as[name])
        if verdict is None or verdict.get("verdetto") not in VERDICTS:
            raise SystemExit(f"{folder}: no verdict {' or '.join(VERDICTS)} for {name}")
        if verdict["verdetto"] == "tieni":
            kept.append(name)
    return kept


def build(base, keeps):
    """The text of the list: `base` (text of the base list) plus the kept names of every (folder, verdicts)."""
    if base and not base.endswith("\n"):
        base += "\n"
    listed = set(base.split())
    added = []
    for folder, verdicts in keeps:
        kept = kept_names(folder, verdicts)
        again = sorted(listed & set(kept))
        if again:
            raise SystemExit(f"{len(again)} images of {folder} already in the list: {again[:3]}")
        listed |= set(kept)
        added.append((folder, kept))
    return base + "".join(n + "\n" for _, kept in added for n in kept), added


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base_list")
    ap.add_argument("out_list")
    ap.add_argument("--keep", nargs=2, action="append", required=True, metavar=("FOLDER", "VERDICTS"))
    args = ap.parse_args()
    with open(args.base_list) as f:
        base = f.read()
    keeps = []
    for folder, path in args.keep:
        with open(path) as f:
            keeps.append((folder, json.load(f)))
    text, added = build(base, keeps)
    with open(args.out_list, "w") as f:
        f.write(text)
    parts = " + ".join(f"{len(kept)} of {os.path.basename(os.path.normpath(folder))}" for folder, kept in added)
    print(f"{os.path.basename(args.out_list)}: {len(base.split())} + {parts} = {len(text.split())} names")


if __name__ == "__main__":
    main()
