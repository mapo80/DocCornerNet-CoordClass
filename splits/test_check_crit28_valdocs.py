"""
What check_crit28_valdocs.py must catch about the lists splits/v2_1/crit28_valdocs, written before the lists (red, then green). It runs the check on the
dataset and the folder of the synthetic images: once on the lists as they are (it must pass), then on a copy of the lists of v2_1 with one defect of each
kind (each must be refused and named for its own reason), and with --write on a copy without the lists (it must write the two files as they are here).
Ten runs of check_crit28_valdocs.py, one at a time: about 25 s and 1.5 GB each.

    python splits/test_check_crit28_valdocs.py <dataset_dir> <extra_dir> --scratch <dir>
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LISTS = HERE / "v2_1"
CHECK = HERE / "check_crit28_valdocs.py"
sys.path.insert(0, str(HERE))
import check_crit28_valdocs as C  # noqa: E402


def check(dataset, extra, splits, *more):
    run = subprocess.run([sys.executable, str(CHECK), str(dataset), str(extra), "--splits", str(splits), *more], capture_output=True, text=True)
    return run.returncode, run.stdout + run.stderr


def read(path):
    return path.read_text().split()


def write(path, names):
    path.write_text("\n".join(names) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("extra", type=Path)
    ap.add_argument("--scratch", type=Path, required=True, help="folder for the defective copies (removed at the end)")
    args = ap.parse_args()
    dataset, extra = args.dataset, args.extra
    args.scratch.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="test_check_crit28_valdocs_", dir=args.scratch))
    failed = 0
    try:
        code, out = check(dataset, extra, LISTS)
        ok = code == 0 and "all checks passed" in out
        failed += not ok
        print(f"{'GREEN' if ok else 'RED  '}  the lists as they are pass: {out.strip().splitlines()[-1] if out.strip() else code}")
        if not ok:
            print("      " + "\n      ".join(out.strip().splitlines()[-6:]))

        valdocs = LISTS / "crit28_valdocs"
        if not (valdocs / "train.txt").is_file():
            print("RED    no lists crit28_valdocs: the defects are not tried")
            sys.exit(1)
        train, val = read(valdocs / "train.txt"), read(valdocs / "val.txt")
        base = read(LISTS / "crit28" / "train.txt")
        added = train[len(base):]
        _, _, d = C.derive(LISTS, HERE / "relations", dataset, extra)
        empty = d["empty"]
        members = d["members"]
        kept_empty_member = next((m for n in empty for g in (d["groups_of"](n) or ()) for m in sorted(members[g]) if m != n and m not in train), None)

        def copy_lists(label):
            dst = tmp / label
            shutil.copytree(LISTS, dst)
            return dst

        defects = {}                       # label -> (what the defect is, what the check must say, a function writing it)

        def d_missing_doc(s):
            write(s / "crit28_valdocs" / "train.txt", [n for n in train if n != added[0]])
        defects["train_missing_a_validation_document"] = ("a validation document missing from train.txt", "train.txt is not", d_missing_doc)

        def d_lost_base(s):
            write(s / "crit28_valdocs" / "train.txt", train[1:])
        defects["train_lost_a_crit28_name"] = ("a name of ../crit28/train.txt missing from train.txt", f"missing: {train[0]}", d_lost_base)

        def d_empty_scene(s):
            write(s / "crit28_valdocs" / "train.txt", train + [empty[0]])
        defects["train_has_an_empty_scene"] = ("an empty scene of val.txt in train.txt", f"empty scenes of val.txt that are in train.txt: {empty[0]}", d_empty_scene)

        def d_doc_in_test_clean(s):
            write(s / "test_clean.txt", read(s / "test_clean.txt") + [added[0]])
        defects["added_document_in_test_clean"] = ("an added document whose group has a member in test_clean", f"has a member in test_clean: {added[0]}", d_doc_in_test_clean)

        def d_doc_in_control(s):
            write(s / "control.txt", read(s / "control.txt") + [added[0]])
        defects["added_document_in_control"] = ("an added document whose group has a member in control", f"has a member in control: {added[0]}", d_doc_in_control)

        def d_val_lost(s):
            write(s / "crit28_valdocs" / "val.txt", val[1:])
        defects["val_lost_an_image"] = ("an image of val.txt lost", "val.txt is not", d_val_lost)

        def d_val_order(s):
            write(s / "crit28_valdocs" / "val.txt", val[::-1])
        defects["val_in_another_order"] = ("val.txt in another order", "another order", d_val_order)

        def d_train_unknown(s):
            write(s / "crit28_valdocs" / "train.txt", train + ["no_such_image_000001.jpg"])
        defects["train_name_not_a_row"] = ("a name of train.txt that is no row", "no_such_image_000001.jpg", d_train_unknown)

        def d_train_twice(s):
            write(s / "crit28_valdocs" / "train.txt", train + [added[1]])
        defects["train_name_twice"] = ("a name listed twice in train.txt", f"names listed twice: {added[1]}", d_train_twice)

        if kept_empty_member:
            def d_group_of_empty(s):
                write(s / "crit28_valdocs" / "train.txt", train + [kept_empty_member])
            defects["train_has_a_relative_of_an_empty_scene"] = ("a member of the group of an empty scene in train.txt", f"group of an empty scene of val.txt that are in train.txt: {kept_empty_member}", d_group_of_empty)
        else:
            print("NOTE   no empty scene of val.txt has another member in its group: that defect is not tried")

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

        s = copy_lists("write")
        shutil.rmtree(s / "crit28_valdocs")
        code, out = check(dataset, extra, s, "--write")
        same = all((s / "crit28_valdocs" / f).read_bytes() == (valdocs / f).read_bytes() for f in ("train.txt", "val.txt")) if code == 0 else False
        failed += not (code == 0 and same)
        print(f"{'GREEN' if code == 0 and same else 'RED  '}  --write on a copy without the lists writes train.txt and val.txt byte for byte as they are, and they pass")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL GREEN' if not failed else f'{failed} RED'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
