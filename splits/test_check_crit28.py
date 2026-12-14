"""
What check_crit28.py must catch about the lists of the candidate model (splits/v2_1/crit28), written before the check
(red, then green). It runs check_crit28.py on the dataset and the folder of the synthetic images: once on the lists as
they are (it must pass), then on a copy of the lists (and, for the last defects, of the extra folder with shards
linked and train_handsubst/provenance.jsonl rewritten) with one defect of each kind: each must be refused and
named for its own reason.
Nine runs of check_crit28.py, one at a time: about 20 s and 1.5 GB each.

    python splits/test_check_crit28.py <dataset_dir> <extra_dir> --scratch <dir>
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LISTS = HERE / "v2_1"
CHECK = HERE / "check_crit28.py"
DISCARDED = "trainhandsubstdoc_000317.jpg"          # one of the three of the review by eye
HANDSUBST = "train_handsubst"


def check(dataset, extra, splits):
    run = subprocess.run([sys.executable, str(CHECK), str(dataset), str(extra), "--splits", str(splits)],
                         capture_output=True, text=True)
    return run.returncode, run.stdout + run.stderr


def read(path):
    return path.read_text().split()


def write(path, names):
    path.write_text("\n".join(names) + "\n")


def link_extra(extra, dst, provenance):
    """A copy of the extra folder: every subfolder linked, train_handsubst with its shards linked and `provenance`
    (the list of its records) written as its provenance.jsonl."""
    dst.mkdir()
    for folder in extra.iterdir():
        if folder.is_dir() and folder.name != HANDSUBST:
            (dst / folder.name).symlink_to(folder)
    (dst / HANDSUBST).mkdir()
    for f in (extra / HANDSUBST).iterdir():
        if f.name != "provenance.jsonl":
            (dst / HANDSUBST / f.name).symlink_to(f)
    (dst / HANDSUBST / "provenance.jsonl").write_text("".join(json.dumps(r) + "\n" for r in provenance))
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("extra", type=Path)
    ap.add_argument("--scratch", type=Path, required=True, help="folder for the defective copies (removed at the end)")
    args = ap.parse_args()
    dataset, extra = args.dataset, args.extra
    args.scratch.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="test_check_crit28_", dir=args.scratch))
    failed = 0
    try:
        code, out = check(dataset, extra, LISTS)
        ok = code == 0 and "all checks passed" in out
        failed += not ok
        print(f"{'GREEN' if ok else 'RED  '}  the lists as they are pass: {out.strip().splitlines()[-1] if out.strip() else code}")
        if not ok:
            print(out)

        train, val = read(LISTS / "crit28" / "train.txt"), read(LISTS / "crit28" / "val.txt")
        moved = read(LISTS / "crit28" / "moved.txt")
        test_clean = read(LISTS / "test_clean.txt")
        old_train = read(LISTS / "train.txt")
        records = [json.loads(line) for line in open(extra / HANDSUBST / "provenance.jsonl")]
        kept = [n for n in train if n.startswith("trainhandsubstdoc_")]

        def copy_lists(label):
            """A copy of the lists of v2_1, where the defect is written."""
            dst = tmp / label
            shutil.copytree(LISTS, dst)
            return dst

        bogus = "card_corner_999999.jpg"
        wrong_scene = dict(records[0], scene_photo=test_clean[0])
        defects = {}                       # label -> (what the defect is, what the check must say, a function writing it)

        def d_train_missing(s):
            write(s / "crit28" / "train.txt", [n for n in train if n != kept[0]])
        defects["train_missing_a_kept_handsubst"] = ("a kept handsubst image missing from train.txt", f"train.txt is not", d_train_missing)

        def d_train_discarded(s):
            write(s / "crit28" / "train.txt", train + [DISCARDED])
        defects["train_has_a_discarded_handsubst"] = ("a discarded handsubst image in train.txt", DISCARDED, d_train_discarded)

        def d_val_moved(s):
            write(s / "crit28" / "val.txt", val + [moved[0]])
        defects["val_still_has_a_moved_image"] = ("a moved image still in val.txt", "val.txt is not", d_val_moved)

        def d_val_lost(s):
            write(s / "crit28" / "val.txt", val[1:])
        defects["val_lost_an_image"] = ("an image of val.txt lost", "val.txt is not", d_val_lost)

        def d_moved_in_test_clean(s):
            write(s / "test_clean.txt", test_clean + [moved[0]])
        defects["moved_group_in_test_clean"] = ("a moved image's group with a member in test_clean.txt", f"test_clean: {moved[0]}", d_moved_in_test_clean)

        def d_moved_not_a_row(s):
            write(s / "crit28" / "moved.txt", moved + [bogus])
            write(s / "crit28" / "train.txt", train + [bogus])
        defects["moved_not_a_row"] = ("a moved name that is no row of the dataset", f"not a row of the dataset: {bogus}", d_moved_not_a_row)

        def d_moved_not_from_val_or_control(s):
            write(s / "crit28" / "moved.txt", moved + [old_train[0]])
            write(s / "crit28" / "train.txt", [n for n in train if n != old_train[0]] + [old_train[0]])
        defects["moved_not_in_val_or_control"] = ("a moved name that is in neither val.txt nor control.txt", f"neither in ../val.txt nor in ../control.txt: {old_train[0]}", d_moved_not_from_val_or_control)

        def d_train_unknown(s):
            write(s / "crit28" / "train.txt", train + ["no_such_image_000001.jpg"])
        defects["train_name_not_a_row"] = ("a name of train.txt that is no row", "no_such_image_000001.jpg", d_train_unknown)

        for label, (what, reason, write_defect) in defects.items():
            s = copy_lists(label)
            write_defect(s)
            code, out = check(dataset, extra, s)
            named = [line for line in out.splitlines() if reason in line]
            ok = code == 1 and bool(named)
            failed += not ok
            print(f"{'GREEN' if ok else 'RED  '}  {what}: rejected, named as \"{reason}\" ({len(named)} lines)")
            if not ok:
                print("      " + "\n      ".join(out.strip().splitlines()[-6:]))

        # a source of a handsubst image (scene_photo) that is a test image: outside the training lists and with its
        # group in test_clean
        s = copy_lists("scene_in_test_clean")
        bad = [wrong_scene] + records[1:]
        code, out = check(dataset, link_extra(extra, tmp / "extra_bad_scene", bad), s)
        for reason in ("outside the training lists", "whose group has a member in test_clean"):
            ok = code == 1 and any(reason in line for line in out.splitlines()) and wrong_scene["scene_photo"] in out
            failed += not ok
            print(f"{'GREEN' if ok else 'RED  '}  a handsubst scene photo that is a test image: rejected, named as \"{reason}\"")
            if not ok:
                print("      " + "\n      ".join(out.strip().splitlines()[-6:]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL GREEN' if not failed else f'{failed} RED'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
