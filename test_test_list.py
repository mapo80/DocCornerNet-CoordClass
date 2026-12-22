"""
--test_list (train_recipe.sh: TEST_LIST): every TEST_EVERY epochs and at the last one the averaged weights are also measured on the listed rows of the
dataset folder `test`, to watch the numbers that matter while training. It only watches: no training, no choice of epoch, learning rate or
patience depends on it, and the weights are bit for bit those of the run without it. Written before the option (red before, green after).
CPU, a tiny generated dataset.

    python test_test_list.py                  # every test
    python test_test_list.py metrics recipe   # only those
"""
import hashlib
import json
import os
import shutil
import sys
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

SQUARE = np.array([0.2, 0.2, 0.6, 0.2, 0.6, 0.6, 0.2, 0.6], np.float32)


def test_metrics():
    """
    Numbers made by hand: ten documents, all perfect but one shifted by half its side (IoU 1/3) and one whose corners cross (0, not the IoU of
    its shape), twelve empty scenes. G: the mean without a presence threshold. Q: the mean over the thresholds that let at most 5, 8 and 10
    empty scenes through (strictly above the 6th, 9th and 11th highest score), where a document at or below the threshold counts 0.
    """
    pred, gt = np.tile(SQUARE, (22, 1)), np.tile(SQUARE, (22, 1))
    pred[1, 0::2] += 0.2
    pred[2] = SQUARE[[0, 1, 4, 5, 2, 3, 6, 7]]
    has = np.array([1.0] * 10 + [0.0] * 12)
    scores = np.concatenate([np.full(7, 0.99), [0.865, 0.835, 0.80], np.round(0.90 - 0.01 * np.arange(12), 2)])        # empty scenes 0.90 ... 0.79
    got = F.watch_metrics(pred, gt, scores, has)
    g = (8 + 1 / 3) / 10
    # thresholds 0.85, 0.82, 0.80: documents 0-7, 0-8, 0-8 (0.80 is not above 0.80)
    q = np.mean([(6 + 1 / 3) / 10, (7 + 1 / 3) / 10, (7 + 1 / 3) / 10])
    assert abs(got["G"] - g) < 1e-6 and abs(got["Q"] - q) < 1e-6, (got, g, q)
    assert abs(got["R95"] - 0.8) < 1e-9 and got["missed_at_5_false"] == 2 and got["false_at_0.5"] == 12, got
    few = F.watch_metrics(pred[:12], gt[:12], scores[:12], has[:12])                                        # 2 empty scenes: every threshold lets all through
    assert abs(few["Q"] - few["G"]) < 1e-9, few
    return f"G {got['G']:.4f}, Q {got['Q']:.4f}, R@95 {got['R95']:.2f}: as computed by hand"


def folders(tmp):
    D.dataset(tmp)
    T.write_images(tmp / "ds" / "test", "testsrc", [(64, 48)] * 6, 2, [T.centred_square(0.3)] * 4 + [[0.0] * 8] * 2, empty=(4, 5))
    (tmp / "train.txt").write_text("".join(f"trainsrc_{i:06d}.jpg\n" for i in range(8)))
    (tmp / "val.txt").write_text("".join(f"valsrc_{i:06d}.jpg\n" for i in range(4)))
    (tmp / "test.txt").write_text("".join(f"testsrc_{i:06d}.jpg\n" for i in range(5)))                     # five of the six rows


def test_run():
    """
    Two short runs with the averaged weights, hard mining and --augment_size, with and without --test_list (TEST_EVERY 2, 3 epochs): final weights, best
    weights and the history of training and validation bit for bit the same; the log has the numbers at epochs 2 and 3, history.json too,
    config.json the list, its rows and hash; without the option no trace of it.
    """
    tmp = D.tmp_root()
    every = F.TEST_EVERY
    try:
        folders(tmp)
        F.TEST_EVERY = 2
        lists = ["--train_list", str(tmp / "train.txt"), "--val_list", str(tmp / "val.txt"), "--epochs", "3", "--augment_size", str(D.SIZE), "--hard_mining"]
        out = {}
        for name, extra in (("off", []), ("on", ["--test_list", str(tmp / "test.txt")])):
            code, log, err = A.train(D.run_args(tmp, name, *lists, *extra))
            assert code == 0, f"{name}: exit {code}: {err[-600:]}"
            folder = tmp / "runs" / name
            history = json.loads((folder / "history.json").read_text())
            for row in history["val"]:
                row.pop("epoch_time_s"), row.pop("train_img_per_s")
            import h5py
            weights = {}
            for f in ("final_model.weights.h5", "best_model.weights.h5"):
                digest = hashlib.sha1()
                with h5py.File(folder / f) as h:
                    h.visititems(lambda n, o: digest.update(n.encode() + o[()].tobytes()) if isinstance(o, h5py.Dataset) else None)
                weights[f] = digest.hexdigest()
            out[name] = (weights, history, json.loads((folder / "config.json").read_text()), log)
        assert out["on"][0] == out["off"][0], "the weights change with --test_list"
        assert all(out["on"][1][k] == out["off"][1][k] for k in ("train", "val")), "the history changes with --test_list"
        rows = out["on"][1]["test"]
        assert [r["epoch"] for r in rows] == [2, 3] and all(0 <= r[k] <= 1 for r in rows for k in ("G", "Q", "R95")), rows
        assert "test" not in out["off"][1] and out["off"][2]["test_list"] is None and "Test:" not in out["off"][3], "a trace without the option"
        split = out["on"][2]["run"]["data"]["splits"]["test"]
        assert (split["rows"], split["documents"]) == (5, 4) and out["on"][2]["run"]["data"]["lists"]["test"]["names"] == 5, split
        assert out["on"][3].count("    Test:") == 2, "lines of the log"
    finally:
        F.TEST_EVERY = every
        shutil.rmtree(tmp, ignore_errors=True)
    return "same weights and history bit for bit; numbers at epochs 2 and 3"


def test_refusals():
    """
    Refused with exit 2 and a message that names --test_list: without lists, a name that is not a row of the test folder (a validation image, a typo), a name
    twice, a missing file, a test image that the training list also names (the same file name in the folder train).
    """
    tmp = D.tmp_root()
    try:
        folders(tmp)
        lists = ["--train_list", str(tmp / "train.txt"), "--val_list", str(tmp / "val.txt")]
        T.write_images(tmp / "ds2" / "test", "trainsrc", [(64, 48)] * 2, 3, [T.centred_square(0.3)] * 2)
        shutil.copytree(tmp / "ds" / "train", tmp / "ds2" / "train")
        shutil.copytree(tmp / "ds" / "val", tmp / "ds2" / "val")
        cases = {"lone": ([], "testsrc_000000.jpg\n"), "val": (lists, "valsrc_000000.jpg\n"), "typo": (lists, "nothing_000000.jpg\n"),
                 "twice": (lists, "testsrc_000000.jpg\n" * 2), "missing": (lists, None),
                 "trained": (lists + ["--hf_dataset", str(tmp / "ds2")], "trainsrc_000000.jpg\n")}
        for name, (extra, text) in cases.items():
            path = tmp / f"{name}.txt"
            if text is not None:
                path.write_text(text)
            code, err = D.refused(D.run_args(tmp, name, *extra, "--test_list", str(path)))
            assert code == 2 and "--test_list" in err and "unrecognized" not in err, f"{name}: exit {code}, {err[-200:]!r}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"{len(cases)} cases refused"


def test_recipe():
    """train_recipe.sh: TEST_LIST=<file, relative to the repository or absolute> adds --test_list and its path, nothing else; unset: the command of before; a missing file and SPLITS=original are refused."""
    here = Path(__file__).resolve().parent
    env = {"SPLITS": "v2_1", "EXTRA_DATA": str(here)}
    base = T.recipe_command(env)
    on = T.recipe_command({**env, "TEST_LIST": "splits/v2_1/test_clean.txt"})
    at = on.index("--test_list")
    assert on[at + 1] == str(here / "splits/v2_1/test_clean.txt") and on[:at] + on[at + 2:] == base, on
    assert F.build_fast_parser().parse_args(on).test_list == on[at + 1] and F.build_fast_parser().parse_args(base).test_list is None
    for bad in ({**env, "TEST_LIST": "splits/no_such.txt"}, {"SPLITS": "original", "TEST_LIST": "splits/v2_1/test_clean.txt"}):
        try:
            T.recipe_command(bad)
        except Exception:
            continue
        raise AssertionError(f"accepted {bad}")
    return "TEST_LIST -> --test_list; unset = the command of before; 2 refused"


TESTS = {"metrics": test_metrics, "run": test_run, "refusals": test_refusals, "recipe": test_recipe}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(TESTS)
    red = 0
    for key in wanted:
        test = TESTS[key]
        try:
            print(f"GREEN  {test.__name__}: {test()}", flush=True)
        except Exception as exc:
            red += 1
            print(f"RED    {test.__name__}: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
            if os.environ.get("TRACE"):
                traceback.print_exc()
    print(f"\n{red} red" if red else "\nall green")
    sys.exit(1 if red else 0)
