"""
What a run of train_fast.py must leave behind to be traced and repeated, written before the code that does it
(red, then green): the seed decides the weights, config.json records the run, lists of file names decide the
training and validation rows (picked from the folders train, val or validation, and val_synth, and from the
subfolders of --extra_data).

Each test runs train_fast.py, in this process and on CPU, on a dataset of a few dozen generated images built in
a temporary folder. About three minutes.

    python test_train_record.py            # every test
    python test_train_record.py 1 3        # only tests 1 and 3
"""
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tensorflow as tf
from PIL import Image, ImageDraw

tf.config.set_visible_devices([], "GPU")
from tensorflow import keras

import train_fast as F

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp(prefix="test_train_record_"))
DATASET = TMP / "dataset"
SPLITS = {"train": 48, "val": 16, "val_synth": 8, "test": 8}
RECIPE = ["--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none", "--img_size", "64",
          "--num_bins", "64", "--fpn_ch", "16", "--simcc_ch", "32", "--batch_size", "8", "--accumulation_steps", "2",
          "--warmup_epochs", "1", "--augment", "--rotation_range", "10", "--perspective_intensity", "0.03",
          "--mixup_alpha", "0.2", "--ema_decay", "0.99", "--hard_mining", "--hard_mining_start", "0",
          "--num_workers", "1", "--log_every", "1", "--val_split", "val"]


def write_split(folder, prefix, n, seed):
    """One parquet shard as the real dataset has them: noise images with a light quadrilateral, some without one."""
    rng = np.random.default_rng(seed)
    corners = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
    rows = {"image": [], "filename": [], "is_negative": [], **{c: [] for c in corners}}
    for i in range(n):
        image = Image.fromarray(rng.integers(0, 120, (48, 64, 3), dtype=np.uint8))
        negative = i % 6 == 5
        quad = (rng.uniform(0.1, 0.4, 8) + np.array([0, 0, .5, 0, .5, .5, 0, .5])).astype(np.float32)
        if not negative:
            ImageDraw.Draw(image).polygon([(quad[k] * 64, quad[k + 1] * 48) for k in range(0, 8, 2)], fill=(230, 230, 220))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=90)
        rows["image"].append({"bytes": buffer.getvalue(), "path": None})
        rows["filename"].append(f"{prefix}_{i:06d}.jpg")
        rows["is_negative"].append(negative)
        for c, v in zip(corners, quad):
            rows[c].append(0.0 if negative else float(v))
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows), folder / "data-00000.parquet")


def build_dataset():
    """The parquet splits of the dataset."""
    for k, (split, n) in enumerate(SPLITS.items()):
        write_split(DATASET / split, f"{split}src", n, seed=k)


def train(name, *extra, epochs=1, dataset=DATASET):
    """train_fast.py with the recipe above; returns the run folder. Raises SystemExit if the command line is refused."""
    argv = ["train_fast.py", "--hf_dataset", str(dataset), "--output_dir", str(TMP / "runs"), "--experiment_name", name,
            "--epochs", str(epochs), *RECIPE, *extra]
    keras.backend.clear_session()                       # the same layer names in every run of this process
    saved = sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            F.main()
    finally:
        sys.argv = saved
    return TMP / "runs" / name


def weights(path):
    """Every array of a .weights.h5 file, by its path in the file."""
    out = {}
    with h5py.File(path, "r") as f:
        f.visititems(lambda key, item: out.__setitem__(key, item[()]) if isinstance(item, h5py.Dataset) else None)
    return out


def names(split, without=(), dataset=DATASET):
    table = pq.read_table(dataset / split / "data-00000.parquet", columns=["filename"])
    return [n for n in table["filename"].to_pylist() if n not in without]


def digest(names_):
    return hashlib.sha256("\n".join(names_).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------
def test_1_same_seed_same_weights():
    """Two runs with the same --seed end with the same weights, to the bit; another seed gives other weights."""
    a = weights(train("seed7_a", "--seed", "7", epochs=2) / "final_model.weights.h5")
    b = weights(train("seed7_b", "--seed", "7", epochs=2) / "final_model.weights.h5")
    c = weights(train("seed8", "--seed", "8", epochs=2) / "final_model.weights.h5")
    assert a.keys() == b.keys() == c.keys() and a, "the weight files hold different tensors"
    differing = [k for k in a if not np.array_equal(a[k], b[k])]
    assert not differing, f"same seed, {len(differing)} of {len(a)} tensors differ, e.g. {differing[0]}"
    changed = sum(not np.array_equal(a[k], c[k]) for k in a)
    assert changed > len(a) // 2, f"another seed changed only {changed} of {len(a)} tensors"
    return f"seed 7 twice: {len(a)} tensors identical; seed 8: {changed} of them differ"


def test_2_config_records_the_run():
    """config.json: command, every option, seed, code version, libraries, machine, data fingerprint."""
    run_dir = TMP / "runs" / "seed7_a"
    if not run_dir.exists():
        run_dir = train("seed7_a", "--seed", "7")
    config = json.loads((run_dir / "config.json").read_text())
    missing = [a.dest for a in F.build_parser()._actions if a.dest != "help" and a.dest not in config]
    missing += [k for k in ("seed", "train_list", "val_list", "jit", "val_resize", "cache_dir") if k not in config]
    assert not missing, f"options missing from config.json: {missing}"
    assert config["seed"] == 7, f"seed recorded as {config['seed']}"
    run = config.get("run")
    assert isinstance(run, dict), "no 'run' record in config.json"
    assert "train_fast.py" in run["command"] and "--seed 7" in run["command"] and sys.executable in run["command"], run["command"]

    code = run["code"]
    head = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(HERE), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    assert code["git_commit"] == head and code["git_dirty"] == dirty, f"code {code['git_commit']} dirty={code.get('git_dirty')}, repository {head} dirty={dirty}"
    if code["diff_sha256"]:
        assert hashlib.sha256((run_dir / code["diff_file"]).read_bytes()).hexdigest() == code["diff_sha256"], "code.diff does not match its hash"
    assert re.fullmatch(r"[0-9a-f]{64}", code["sources_sha256"]), code["sources_sha256"]

    env = run["environment"]
    expected = {"python": sys.version.split()[0], "tensorflow": tf.__version__, "keras": keras.__version__, "numpy": np.__version__}
    assert all(env.get(k) == v for k, v in expected.items()), f"{env} against {expected}"
    assert env["host"] and isinstance(env["gpus"], list), env

    splits = run["data"]["splits"]
    for split in ("train", "val"):
        assert splits[split]["rows"] == SPLITS[split] and splits[split]["names_sha256"] == digest(names(split)), (split, splits[split])
    assert run["data"]["lists"] is None, run["data"]["lists"]
    return (f"commit {code['git_commit'][:8]} dirty={code['git_dirty']}, TF {env['tensorflow']} on {env['host']}, "
            f"train {splits['train']['rows']} rows {splits['train']['names_sha256'][:12]}")


def negative(name):
    return int(re.search(r"_(\d+)\.jpg$", name).group(1)) % 6 == 5        # as build_dataset makes them


def dataset_order(listed):
    """The listed names in the order of the dataset: folders train, val, val_synth, then the rows of each."""
    listed = set(listed)
    return [n for split in ("train", "val", "val_synth") for n in names(split) if n in listed]


def refused(name, *extra):
    """The message with which train_fast.py refuses the command line (the run must not start)."""
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            train(name, *extra)
    except SystemExit as exc:
        assert exc.code != 0, "exit code 0"
    else:
        raise AssertionError("the run went ahead")
    assert not (TMP / "runs" / name).exists(), "the run folder was created"
    return err.getvalue().strip().splitlines()[-1]


def test_3_lists_pick_rows_from_train_val_val_synth():
    """
    --train_list/--val_list: exactly the listed rows, taken from the folders train, val and val_synth, in the
    order of the dataset whatever the order of the file; no other image is decoded; the record names the lists;
    the cache has another key, and is reused by the same lists.
    """
    import cv2
    train_names = names("train")[5:40] + names("val")[:6] + names("val_synth")[:3]
    val_names = names("train")[2:5] + names("val")[6:] + names("val_synth")[3:7]          # 13 rows in no list
    train_list, val_list = TMP / "train_list.txt", TMP / "val_list.txt"
    train_list.write_text("\n".join(reversed(train_names)) + "\n")
    val_list.write_text("\n".join(val_names) + "\n\n")
    cache = TMP / "cache"
    plain = json.loads((train("cache_plain", "--cache_dir", str(cache)) / "config.json").read_text())
    folders_plain = sorted(p.name for p in cache.iterdir())

    decoded, imdecode = [], cv2.imdecode
    cv2.imdecode = lambda *a, **k: (decoded.append(1), imdecode(*a, **k))[1]
    try:
        listed = json.loads((train("cache_listed", "--cache_dir", str(cache), "--train_list", str(train_list),
                                   "--val_list", str(val_list)) / "config.json").read_text())
    finally:
        cv2.imdecode = imdecode
    folders = sorted(p.name for p in cache.iterdir())
    again = json.loads((train("cache_listed_again", "--cache_dir", str(cache), "--train_list", str(train_list),
                              "--val_list", str(val_list)) / "config.json").read_text())

    data = listed["run"]["data"]
    for role, chosen, path in (("train", train_names, train_list), ("val", val_names, val_list)):
        expected = {"rows": len(chosen), "documents": sum(not negative(n) for n in chosen),
                    "names_sha256": digest(dataset_order(chosen))}
        got = {k: data["splits"][role][k] for k in expected}
        assert got == expected, f"{role}: {got} against {expected}"
        assert data["lists"][role] == {"path": str(path.resolve()), "names": len(chosen),
                                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, data["lists"][role]
    assert len(decoded) == len(train_names) + len(val_names), f"{len(decoded)} images decoded for {len(train_names) + len(val_names)} listed rows"
    assert plain["run"]["data"]["splits"]["train"]["rows"] == SPLITS["train"]
    assert len(folders_plain) == 2 and len(folders) == 4, f"cache folders: without lists {folders_plain}, with them {folders}"
    assert sorted(p.name for p in cache.iterdir()) == folders, "the run with the same lists built a new cache"
    assert again["run"]["data"]["splits"] == data["splits"], "the cached rows differ from the decoded ones"
    return (f"train {len(train_names)} rows from 3 folders, val {len(val_names)}, {len(decoded)} images decoded; "
            f"cache folders {folders}")


def test_4_names_outside_train_val_val_synth_refused():
    """A name of the test, or of no folder, stops the run before anything is loaded, and is named."""
    train_list, val_list = TMP / "train_bad.txt", TMP / "val_ok.txt"
    train_list.write_text("\n".join(names("train")[:10] + names("test")[:1] + ["not_in_the_dataset_000001.jpg"]) + "\n")
    val_list.write_text("\n".join(names("val")) + "\n")
    message = refused("unknown", "--train_list", str(train_list), "--val_list", str(val_list))
    assert "--train_list" in message and "not_in_the_dataset_000001.jpg" in message and names("test")[0] in message, message
    return message


def test_5_overlapping_or_lone_list_refused():
    """A name in both lists is refused, and named; so is a name twice in a list; one list without the other is refused."""
    train_list, val_list = TMP / "train_overlap.txt", TMP / "val_overlap.txt"
    train_list.write_text("\n".join(names("train")) + "\n")
    val_list.write_text("\n".join(names("val") + names("train")[7:8]) + "\n")
    both = refused("overlap", "--train_list", str(train_list), "--val_list", str(val_list))
    assert names("train")[7] in both and "--val_list" in both, both
    repeated_list, val_only = TMP / "train_repeated.txt", TMP / "val_only.txt"
    repeated_list.write_text("\n".join(names("train") + names("train")[3:4]) + "\n")
    val_only.write_text("\n".join(names("val")) + "\n")
    repeated = refused("repeated", "--train_list", str(repeated_list), "--val_list", str(val_only))
    assert "--train_list" in repeated and names("train")[3] in repeated, repeated
    lone = refused("lone", "--train_list", str(train_list))
    assert "--train_list" in lone and "--val_list" in lone, lone
    return f"{both} / {repeated} / {lone}"


def test_6_lists_read_a_validation_folder():
    """The Hugging Face layout names the validation folder "validation": the lists take their rows from it too."""
    hf_layout = TMP / "dataset_hf"
    shutil.copytree(DATASET, hf_layout)
    (hf_layout / "val").rename(hf_layout / "validation")
    train_names = names("train")[:30] + names("val")[:4]
    val_names = names("val")[4:12] + names("val_synth")[:2]
    train_list, val_list = TMP / "train_hf.txt", TMP / "val_hf.txt"
    train_list.write_text("\n".join(train_names) + "\n")
    val_list.write_text("\n".join(val_names) + "\n")
    splits = json.loads((train("hf_layout", "--train_list", str(train_list), "--val_list", str(val_list),
                               dataset=hf_layout) / "config.json").read_text())["run"]["data"]["splits"]
    got = {role: splits[role]["rows"] for role in ("train", "val")}
    assert got == {"train": len(train_names), "val": len(val_names)}, got
    return f"train {got['train']} rows, val {got['val']} rows, the val rows from the folder validation"


def test_7_extra_data_adds_folders():
    """
    --extra_data DIR: the lists also take rows from every subfolder of DIR (a folder of synthetic splits kept
    apart from the dataset). Without it a name of those folders is refused as any unknown name; with it the rows
    come after those of the dataset, subfolders in name order; the record names the folder and the hash of its
    files; the cache key changes with its files. Without lists the option is refused.
    """
    extra = TMP / "extra"
    write_split(extra / "val_synth", "valsynthdoc", 6, seed=10)
    write_split(extra / "control_synth", "ctrlsynthdoc", 4, seed=11)
    train_names = names("train")[:40] + names("control_synth", dataset=extra)
    val_names = names("val")[:8] + names("val_synth", dataset=extra)
    train_list, val_list = TMP / "train_extra.txt", TMP / "val_extra.txt"
    train_list.write_text("\n".join(train_names) + "\n")
    val_list.write_text("\n".join(val_names) + "\n")

    unknown = refused("extra_missing", "--train_list", str(train_list), "--val_list", str(val_list))
    assert "--train_list" in unknown and "ctrlsynthdoc_000000.jpg" in unknown, unknown
    lone = refused("extra_lone", "--extra_data", str(extra))
    assert "--extra_data" in lone and "--train_list" in lone, lone

    cache = TMP / "cache_extra"
    run = json.loads((train("extra", "--cache_dir", str(cache), "--train_list", str(train_list), "--val_list", str(val_list),
                            "--extra_data", str(extra)) / "config.json").read_text())
    data = run["run"]["data"]
    order = {"train": names("train")[:40] + names("control_synth", dataset=extra),
             "val": names("val")[:8] + names("val_synth", dataset=extra)}
    for role in ("train", "val"):
        got = {k: data["splits"][role][k] for k in ("rows", "names_sha256")}
        assert got == {"rows": len(order[role]), "names_sha256": digest(order[role])}, f"{role}: {got}"
    assert run["extra_data"] == str(extra), run["extra_data"]
    record = data["extra_data"]
    assert record["path"] == str(extra.resolve()) and re.fullmatch(r"[0-9a-f]{40}", record["files_sha1"]), record
    assert record["folders"] == ["control_synth", "val_synth"], record
    first = sorted(p.name for p in cache.iterdir())
    assert len(first) == 2, first

    time.sleep(1.1)                                     # the file dates are in seconds
    write_split(extra / "val_synth", "valsynthdoc", 6, seed=12)      # same names, other images
    again = json.loads((train("extra_changed", "--cache_dir", str(cache), "--train_list", str(train_list),
                              "--val_list", str(val_list), "--extra_data", str(extra)) / "config.json").read_text())
    folders = sorted(p.name for p in cache.iterdir())
    assert len(folders) == 4 and set(first) < set(folders), f"cache folders before {first}, after the change {folders}"
    assert again["run"]["data"]["extra_data"]["files_sha1"] != record["files_sha1"], "the record did not change with the files"
    return f"{unknown} / {lone} / train {len(order['train'])} rows, val {len(order['val'])}; cache {first} -> {folders}"


def test_8_name_in_two_folders():
    """
    A name that is a row of two folders (dataset and --extra_data) is refused, and named with its folders, when
    the two rows differ; when they are the same row (bytes and labels) it is read once.
    """
    copy = TMP / "extra_copy"
    (copy / "copies").mkdir(parents=True)
    shard = pq.read_table(DATASET / "train" / "data-00000.parquet")
    pq.write_table(shard.slice(3, 2), copy / "copies" / "data-00000.parquet")
    other = TMP / "extra_other"
    write_split(other / "clash", "trainsrc", 4, seed=20)            # names of train rows, other images
    train_list, val_list = TMP / "train_two.txt", TMP / "val_two.txt"
    train_list.write_text("\n".join(names("train")) + "\n")
    val_list.write_text("\n".join(names("val")) + "\n")

    clash = refused("two_folders_differ", "--train_list", str(train_list), "--val_list", str(val_list), "--extra_data", str(other))
    assert "trainsrc_000000.jpg" in clash and "clash" in clash and "train" in clash, clash
    splits = json.loads((train("two_folders_same", "--train_list", str(train_list), "--val_list", str(val_list),
                               "--extra_data", str(copy)) / "config.json").read_text())["run"]["data"]["splits"]
    assert splits["train"]["rows"] == SPLITS["train"] and splits["train"]["names_sha256"] == digest(names("train")), splits["train"]
    return f"{clash} / the same rows in two folders: train {splits['train']['rows']} rows, each once"


if __name__ == "__main__":
    build_dataset()
    order = lambda k: (int(re.match(r"test_(\d+)", k).group(1)), k)
    tests = [globals()[k] for k in sorted((k for k in globals() if k.startswith("test_")), key=order)]
    wanted = set(sys.argv[1:])
    failed = 0
    for test in tests:
        if wanted and test.__name__.split("_")[1] not in wanted:
            continue
        try:
            print(f"GREEN  {test.__name__}: {test()}", flush=True)
        except (Exception, SystemExit) as exc:       # SystemExit too: argparse refusing an option is a red
            failed += 1
            detail = str(exc).splitlines()[0][:300] if str(exc) else traceback.format_exc().splitlines()[-1]
            print(f"RED    {test.__name__}: {type(exc).__name__}: {detail}", flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n{failed} red" if failed else "\nall green")
    sys.exit(1 if failed else 0)
