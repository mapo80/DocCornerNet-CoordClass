"""
--val_in_train (train_recipe.sh: VAL_IN_TRAIN=1), for the lists of splits/v2_1/crit28_valdocs/, whose training list holds the documents of the
validation list (the official weights are those of the last epoch under a fixed learning-rate schedule: validation chooses nothing, and the
presence threshold is read on the empty scenes, which stay out of training). train_fast.py refuses a name in --train_list and --val_list, a
guard against a validation that is a copy of the training: with the option the overlap is allowed and nothing else changes. Without it the
refusal is exactly as before. Written before the option (red on the code before, green after). CPU, a tiny generated dataset, three short runs.

    python test_val_in_train.py                # every test
    python test_val_in_train.py lists recipe   # only those
"""
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import test_aux_mask as A
import test_distill as D
import test_recipe_fixes as T
import train_fast as F


def lists(tmp):
    """train.txt = the train rows and the documents of val (the empty scene of val stays out), val.txt = val as it is."""
    D.dataset(tmp)
    train = [f"trainsrc_{i:06d}.jpg" for i in range(8)] + [f"valsrc_{i:06d}.jpg" for i in range(3)]
    val = [f"valsrc_{i:06d}.jpg" for i in range(4)]
    (tmp / "train.txt").write_text("\n".join(train) + "\n")
    (tmp / "val.txt").write_text("\n".join(val) + "\n")
    return train, val


def test_lists():
    """read_name_lists: a name in both lists is refused and named (as before); with val_in_train=True both lists keep it, each with the folder it is read from."""
    tmp = D.tmp_root()
    try:
        train, val = lists(tmp)
        try:
            F.read_name_lists(tmp / "train.txt", tmp / "val.txt", tmp / "ds")
            raise AssertionError("an overlapping name was accepted")
        except ValueError as exc:
            assert "valsrc_000000.jpg" in str(exc) and "--val_list" in str(exc), exc
        got_train, got_val = F.read_name_lists(tmp / "train.txt", tmp / "val.txt", tmp / "ds", val_in_train=True)
        assert sorted(got_train) == sorted(train) and sorted(got_val) == sorted(val), "rows of the lists"
        assert got_train["valsrc_000001.jpg"] == got_val["valsrc_000001.jpg"], "the folder of a shared row"
        (tmp / "val.txt").write_text("\n".join(val + ["no_such_000001.jpg"]) + "\n")
        try:
            F.read_name_lists(tmp / "train.txt", tmp / "val.txt", tmp / "ds", val_in_train=True)
            raise AssertionError("an unknown name was accepted with the option")
        except ValueError as exc:
            assert "no_such_000001.jpg" in str(exc), exc
        (tmp / "val.txt").write_text("\n".join(val + val[:1]) + "\n")
        try:
            F.read_name_lists(tmp / "train.txt", tmp / "val.txt", tmp / "ds", val_in_train=True)
            raise AssertionError("a name twice in a list was accepted with the option")
        except ValueError as exc:
            assert val[0] in str(exc), exc
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "overlap refused and named without the option; with it both lists keep the shared rows; unknown names and repeats still refused"


def test_run():
    """
    train_fast.py with the overlapping lists: refused without --val_in_train (exit 1 after the lists are read, message names the option), runs with it
    (finite loss, config.json val_in_train true, the log says validation is no check); --val_in_train without --train_list is refused by the parser (exit 2).
    """
    tmp = D.tmp_root()
    try:
        lists(tmp)
        base = D.run_args(tmp, "overlap", "--train_list", str(tmp / "train.txt"), "--val_list", str(tmp / "val.txt"))
        code, log, err = A.train(base)
        assert code != 0 and "--val_in_train" in (log + err), f"without the option: exit {code}, {(log + err)[-300:]!r}"
        code, log, err = A.train(D.run_args(tmp, "ok", "--train_list", str(tmp / "train.txt"), "--val_list", str(tmp / "val.txt"), "--val_in_train"))
        assert code == 0, f"exit {code}: {err}"
        history = D.history_of(tmp, "ok")
        config = json.loads((tmp / "runs" / "ok" / "config.json").read_text())
        assert all(np.isfinite(v) for v in history.values()) and config["val_in_train"] is True, (history, config.get("val_in_train"))
        assert "--val_in_train" in log, "the log does not say it"
        code, err = D.refused(D.run_args(tmp, "lone", "--val_in_train"))
        assert code == 2 and "--val_in_train" in err and "unrecognized" not in err, f"alone: exit {code}, {err[-200:]!r}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"refused without the option, runs with it (loss {history['loss']:.3f}), config.json val_in_train true, refused without lists"


def test_recipe():
    """
    train_recipe.sh: VAL_IN_TRAIN=1 adds --val_in_train after the data arguments (SPLITS with lists), 0 or unset add nothing (the command of before);
    train_fast.py accepts the command with lists; refused: other values, and with SPLITS=original (no lists).
    """
    base = T.recipe_command({"SPLITS": "v2_1", "EXTRA_DATA": str(Path(__file__).resolve().parent)})
    on = T.recipe_command({"SPLITS": "v2_1", "EXTRA_DATA": str(Path(__file__).resolve().parent), "VAL_IN_TRAIN": "1"})
    assert "--val_in_train" not in base and sorted(set(on) - set(base)) == ["--val_in_train"] and len(on) == len(base) + 1, "the option is not the only addition"
    off = T.recipe_command({"SPLITS": "v2_1", "EXTRA_DATA": str(Path(__file__).resolve().parent), "VAL_IN_TRAIN": "0"})
    assert off == base, "0 is off"
    parsed = F.build_fast_parser().parse_args(on)
    assert parsed.val_in_train is True and F.build_fast_parser().parse_args(base).val_in_train is False
    accepted = []
    for env in ({"VAL_IN_TRAIN": "2"}, {"VAL_IN_TRAIN": "x"}, {"VAL_IN_TRAIN": "1", "SPLITS": "original"}):
        try:
            T.recipe_command({"SPLITS": "v2_1", "EXTRA_DATA": str(Path(__file__).resolve().parent), **env})
            accepted.append(env)
        except Exception:
            pass
    assert not accepted, f"accepted {accepted}"
    return "VAL_IN_TRAIN=1 -> --val_in_train; 0 or unset = the command of before; 2, x and SPLITS=original refused"


TESTS = {"lists": test_lists, "run": test_run, "recipe": test_recipe}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(TESTS)
    failed = 0
    for key in wanted:
        test = TESTS[key]
        try:
            print(f"GREEN  {test.__name__}: {test()}", flush=True)
        except (Exception, SystemExit) as exc:
            failed += 1
            detail = str(exc).splitlines()[0][:400] if str(exc) else traceback.format_exc().splitlines()[-1]
            print(f"RED    {test.__name__}: {type(exc).__name__}: {detail}", flush=True)
    shutil.rmtree(os.path.join(tempfile.gettempdir(), "test_recipe_fixes"), ignore_errors=True)
    print(f"\n{failed} red" if failed else "\nall green")
    sys.exit(1 if failed else 0)
