"""
What a run of train_fast.py must leave behind to be traced and repeated, written before the code that does it
(red, then green): the seed decides the weights, config.json records the run, an exclude list keeps files out.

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
SPLITS = {"train": 48, "val": 16, "test": 8}
RECIPE = ["--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none", "--img_size", "64",
          "--num_bins", "64", "--fpn_ch", "16", "--simcc_ch", "32", "--batch_size", "8", "--accumulation_steps", "2",
          "--warmup_epochs", "1", "--augment", "--rotation_range", "10", "--perspective_intensity", "0.03",
          "--mixup_alpha", "0.2", "--ema_decay", "0.99", "--hard_mining", "--hard_mining_start", "0",
          "--num_workers", "1", "--log_every", "1", "--val_split", "val"]


def build_dataset():
    """Parquet splits as the real dataset has them: noise images with a light quadrilateral, some without one."""
    rng = np.random.default_rng(0)
    corners = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
    for split, n in SPLITS.items():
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
            rows["filename"].append(f"{split}src_{i:06d}.jpg")
            rows["is_negative"].append(negative)
            for c, v in zip(corners, quad):
                rows[c].append(0.0 if negative else float(v))
        (DATASET / split).mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(rows), DATASET / split / "data-00000.parquet")


def train(name, *extra, epochs=1):
    """train_fast.py with the recipe above; returns the run folder. Raises SystemExit if the command line is refused."""
    argv = ["train_fast.py", "--hf_dataset", str(DATASET), "--output_dir", str(TMP / "runs"), "--experiment_name", name,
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


def names(split, without=()):
    table = pq.read_table(DATASET / split / "data-00000.parquet", columns=["filename"])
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
    missing += [k for k in ("seed", "exclude_list", "jit", "val_resize", "cache_dir") if k not in config]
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
    assert run["data"]["exclude_list"] is None
    return (f"commit {code['git_commit'][:8]} dirty={code['git_dirty']}, TF {env['tensorflow']} on {env['host']}, "
            f"train {splits['train']['rows']} rows {splits['train']['names_sha256'][:12]}")


def test_3_exclude_list_respected_and_in_the_cache_key():
    """The listed files are not trained or validated on, the record says so, and the cache has another key."""
    left_train, left_val = names("train")[3:8], names("val")[:2]
    listed = left_train + left_val + names("test")[:1]             # a test name: known, nothing to leave out
    exclude = TMP / "exclude.txt"
    exclude.write_text("\n".join(listed) + "\n")
    cache = TMP / "cache"
    plain = json.loads((train("cache_plain", "--cache_dir", str(cache)) / "config.json").read_text())
    folders_plain = sorted(p.name for p in cache.iterdir())
    listed_run = json.loads((train("cache_listed", "--cache_dir", str(cache), "--exclude_list", str(exclude)) / "config.json").read_text())
    folders = sorted(p.name for p in cache.iterdir())
    again = json.loads((train("cache_listed_again", "--cache_dir", str(cache), "--exclude_list", str(exclude)) / "config.json").read_text())

    data = listed_run["run"]["data"]
    assert data["splits"]["train"] == {"rows": SPLITS["train"] - 5, "documents": data["splits"]["train"]["documents"],
                                       "names_sha256": digest(names("train", left_train))}, data["splits"]["train"]
    assert data["splits"]["val"]["rows"] == SPLITS["val"] - 2 and data["splits"]["val"]["names_sha256"] == digest(names("val", left_val))
    assert data["exclude_list"]["names"] == len(listed) and data["exclude_list"]["sha256"] == hashlib.sha256(exclude.read_bytes()).hexdigest()
    assert plain["run"]["data"]["splits"]["train"]["rows"] == SPLITS["train"]
    assert len(folders_plain) == 2 and len(folders) == 4, f"cache folders: without the list {folders_plain}, with it {folders}"
    assert sorted(p.name for p in cache.iterdir()) == folders, "the run with the same list built a new cache"
    assert again["run"]["data"]["splits"] == data["splits"], "the cached split differs from the decoded one"
    return f"train {SPLITS['train']} -> {data['splits']['train']['rows']}, val {SPLITS['val']} -> {data['splits']['val']['rows']}; cache folders {folders}"


def test_4_unknown_name_refused():
    """A name that is in no split of the dataset stops the run before anything is loaded, and is named."""
    exclude = TMP / "exclude_unknown.txt"
    exclude.write_text(names("train")[0] + "\nnot_in_the_dataset_000001.jpg\n")
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            train("unknown", "--exclude_list", str(exclude))
    except SystemExit as exc:
        assert exc.code != 0, "exit code 0"
    else:
        raise AssertionError("the run went ahead with an unknown name in the exclude list")
    message = err.getvalue().strip().splitlines()[-1]
    assert "not_in_the_dataset_000001.jpg" in message and "exclude_list" in message, f"message: {message}"
    assert not (TMP / "runs" / "unknown").exists(), "the run folder was created"
    return message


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
