"""
--score_depth, the depth of the block of the document-presence output of the slim model (train_recipe.sh: SCORE_DEPTH).
With --score_from c4 --score_ch 96 the output reads C4 through score_sepconv + score_bn + score_relu (stride 2, 96
channels, 7x7 at 224 px) before the pooling. --score_depth 2 adds a second block of the same kinds of layers, stride 1:
score_sepconv2 (SeparableConv2D 96, 3x3, same, no bias) + score_bn2 + score_relu2, after score_relu and before score_gap:
+10,464 weights (864 depthwise + 9,216 pointwise + 384 of the batch normalization), 213,481 in all, the same int8
operators. 1 (default) is the model as it is: same layers, same weights, the int8 export of an existing run byte for
byte. Written before the option (red on the code before, green after). CPU, no training beyond two steps of a smoke
run, weights from random initialization; the exports take a few minutes each, one at a time.

    python test_score_depth.py                # every test
    python test_score_depth.py model recipe   # only those

SD_PRODUCTION_TFLITE: the production int8 file, whose input and outputs (shapes, types) the exports must have. Missing:
that part of the export test is not done and the test ends SKIP. The run and calibration of the byte-for-byte test
(BC_RUN, BC_CALIBRATION, BC_BEFORE_SHA256) and REF_DELEGATION are those of test_export_bias_correction.py.
"""
import collections
import hashlib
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
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import model as M
import test_aux_mask as A
import test_recipe_fixes as T
import train_fast as F
import train_ultra as U
from test_export_bias_correction import BEFORE_SHA256, CALIBRATION, RUN, Skip, delegation, run_copy, sha256, tflite_io

HERE = Path(__file__).resolve().parent
PRODUCTION_TFLITE = os.environ.get("SD_PRODUCTION_TFLITE", "/Volumes/T9/Projects/Personal/DocCornerNet/runs/gradino7_finale/"
                                   "mask_order_crit70_s2_t/mask_order_crit70_s2_int8_simcc_app.tflite")
# The models of the recipe before the option: weights, and a signature of the layers with the shapes of their weights.
SLIM = (203017, "5de180fab1f43ab0f595cd246fef6f9b2ca5268ee16e665616ce874664f25794")
PRODUCTION = (547003, "7842e292320cb747dad5093ea5b12aae2ddd1493ee34fd9d9d91530beba08185")
SLIM_DEPTH_2 = 213481
NEW_LAYERS = ("score_sepconv2", "score_bn2", "score_relu2")
RECIPE = ["--hf_dataset", "x", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none", "--img_size", "224",
          "--num_bins", "224", "--tau", "1.0", "--fpn_ch", "32", "--simcc_ch", "96"]
SLIM_ARGS = ["--score_from", "c4", "--score_ch", "96"]


def build(**kwargs):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(0)
    return M.create_model(backbone="mobilenetv2", alpha=0.35, backbone_weights=None, fpn_ch=32, simcc_ch=96, img_size=224,
                          num_bins=224, tau=1.0, **kwargs)


def signature(model):
    return hashlib.sha256("\n".join(f"{l.name}:{[tuple(w.shape) for w in l.weights]}" for l in model.layers).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------
def test_model():
    """
    The default is the model as it is: slim 203,017 weights and production 547,003, with the same layers and weight
    shapes (signature of the names) as before, and no layer of the second block. With score_depth 2: 213,481 weights (+10,464),
    score_sepconv2 / score_bn2 / score_relu2 between score_relu and score_gap, the kinds and arguments of the first
    block's layers (stride 1), every other layer as in the default, the inference model with the outputs of the default
    one (same shapes). Refused: score_depth 2 with score_from c5 or without score_ch, and any value but 1 or 2.
    """
    slim, production = build(score_from="c4", score_ch=96), build(use_gau=True, gau_hidden_dim=64, fc_expansion_dim=256)
    got = ((slim.count_params(), signature(slim)), (production.count_params(), signature(production)))
    assert got == (SLIM, PRODUCTION), f"default: slim {got[0]}, production {got[1]}; before {SLIM}, {PRODUCTION}"
    explicit = build(score_from="c4", score_ch=96, score_depth=1)
    assert (explicit.count_params(), signature(explicit)) == SLIM, "score_depth=1 is not the default model"
    deep = build(score_from="c4", score_ch=96, score_depth=2)
    assert deep.count_params() == SLIM_DEPTH_2 == SLIM[0] + 864 + 96 * 96 + 4 * 96, f"score_depth 2: {deep.count_params()} weights"
    names = [l.name for l in deep.layers]
    assert not any(n in [l.name for l in slim.layers] for n in NEW_LAYERS) and all(n in names for n in NEW_LAYERS), "new layers"
    assert sorted(n for n in names if n not in NEW_LAYERS) == sorted(l.name for l in slim.layers), "another layer changed"   # the order of model.layers is Keras's, by depth
    sep, bn, relu = (deep.get_layer(n) for n in NEW_LAYERS)
    first = deep.get_layer("score_sepconv")
    assert type(sep) is type(first) and (sep.filters, sep.kernel_size, sep.strides, sep.padding, sep.use_bias) == (96, (3, 3), (1, 1), "same", False), sep.get_config()
    assert type(bn) is type(deep.get_layer("score_bn")) and type(relu) is type(deep.get_layer("score_relu")) and relu.max_value == 6.0
    source = lambda layer: layer.input._keras_history.operation.name
    assert (source(sep), source(bn), source(relu), source(deep.get_layer("score_gap"))) == ("score_relu", "score_sepconv2", "score_bn2", "score_relu2"), "wiring"
    assert [w.shape for w in sep.weights] == [(3, 3, 96, 1), (1, 1, 96, 96)], [w.shape for w in sep.weights]
    shapes = lambda m: [tuple(o.shape) for o in M.create_inference_model(m).outputs]
    assert shapes(deep) == shapes(slim), f"outputs {shapes(deep)} vs {shapes(slim)}"
    x = np.random.default_rng(0).normal(0, 1, (1, 224, 224, 3)).astype(np.float32)
    out = {k: v.shape for k, v in deep(x, training=False).items()}
    assert out == {k: v.shape for k, v in slim(x, training=False).items()}, out
    refused = {}
    for name, kwargs in (("c5", dict(score_depth=2)), ("c4 without score_ch", dict(score_from="c4", score_depth=2)),
                         ("0", dict(score_from="c4", score_ch=96, score_depth=0)), ("3", dict(score_from="c4", score_ch=96, score_depth=3)),
                         ("-1", dict(score_from="c4", score_ch=96, score_depth=-1)), ("production 2", dict(use_gau=True, fc_expansion_dim=256, score_depth=2))):
        try:
            build(**kwargs)
            refused[name] = None
        except ValueError as exc:
            refused[name] = str(exc)
    assert all(m and "score_depth" in m for m in refused.values()), f"refusals {refused}"
    return (f"default slim {SLIM[0]:,} / production {PRODUCTION[0]:,} weights, layers as before (signature {SLIM[1][:12]}); "
            f"depth 2: {deep.count_params():,} (+{deep.count_params() - slim.count_params():,}), {len(names)} layers, inference outputs {shapes(deep)}; "
            f"refused: " + "; ".join(f"{k}: {v}" for k, v in refused.items()))


def test_parser():
    """
    train_ultra.py / train_fast.py: --score_depth 1 (default) or 2, in the model that is trained (F.build_model); refused by
    the parser with any other value and, with a message that names the option, with 2 unless --score_from c4 and --score_ch > 0.
    """
    sizes = {}
    for name, extra, want in (("slim", SLIM_ARGS, SLIM[0]), ("slim depth 1", SLIM_ARGS + ["--score_depth", "1"], SLIM[0]),
                              ("slim depth 2", SLIM_ARGS + ["--score_depth", "2"], SLIM_DEPTH_2)):
        parsed = F.build_fast_parser().parse_args(RECIPE + extra)
        tf.keras.backend.clear_session()
        sizes[name] = (F.build_model(parsed).count_params(), want, parsed.score_depth)
    assert all(n == want for n, want, _ in sizes.values()) and sizes["slim"][2] == 1 and sizes["slim depth 2"][2] == 2, f"sizes {sizes}"
    refused = {}
    for name, extra in (("3", SLIM_ARGS + ["--score_depth", "3"]), ("0", SLIM_ARGS + ["--score_depth", "0"]), ("x", SLIM_ARGS + ["--score_depth", "x"]),
                        ("c5", ["--score_depth", "2"]), ("c4 without score_ch", ["--score_from", "c4", "--score_depth", "2"])):
        code, _, err = A.train(RECIPE[2:] + ["--hf_dataset", "x", "--output_dir", str(Path(tempfile.gettempdir()) / "sd_parser"), *extra])
        refused[name] = (code, err)
    assert all(code == 2 and "score_depth" in err for code, err in refused.values()), f"refused {refused}"
    return f"parsed and built {({k: v[0] for k, v in sizes.items()})}; refused {({k: v[1][-90:] for k, v in refused.items()})}"


def test_recipe():
    """
    train_recipe.sh: SCORE_DEPTH=2 MODEL=slim puts --score_depth 2 in the model options (after --score_ch 96) and
    train_fast.py accepts the command; SCORE_DEPTH=1 MODEL=slim adds --score_depth 1; unset: the command of before, without
    the option, for both models; refused: SCORE_DEPTH with MODEL=production (any value), and other values (0, 3, x, empty).
    """
    base, production = T.recipe_command({"MODEL": "slim"}), T.recipe_command({})
    assert "--score_depth" not in base and "--score_depth" not in production, "SCORE_DEPTH unset adds the option"
    at = base.index("--score_ch") + 2
    got = T.recipe_command({"MODEL": "slim", "SCORE_DEPTH": "2"})
    assert got == base[:at] + ["--score_depth", "2"] + base[at:], f"SCORE_DEPTH=2 MODEL=slim: added {[a for a in got if a not in base]}"
    assert F.build_fast_parser().parse_args(got).score_depth == 2, "train_fast.py does not take the command"
    assert T.recipe_command({"MODEL": "slim", "SCORE_DEPTH": "1"}) == base[:at] + ["--score_depth", "1"] + base[at:], "SCORE_DEPTH=1"
    refused = []
    for env in ({"SCORE_DEPTH": "2"}, {"MODEL": "production", "SCORE_DEPTH": "2"}, {"SCORE_DEPTH": "1"},
                {"MODEL": "slim", "SCORE_DEPTH": "0"}, {"MODEL": "slim", "SCORE_DEPTH": "3"}, {"MODEL": "slim", "SCORE_DEPTH": "x"}, {"MODEL": "slim", "SCORE_DEPTH": ""}):
        try:
            T.recipe_command(env)
        except Exception:
            refused.append(env)
    assert len(refused) == 7, f"refused only {refused}"
    return f"MODEL=slim SCORE_DEPTH=2 adds {['--score_depth', '2']} after --score_ch 96; unset: no option; 7 refusals"


# ---------------------------------------------------------------------------------------------------
def tmp_root():
    return Path(tempfile.mkdtemp(prefix="score_depth_"))


def write_run(root, name, depth):
    """A run folder as train_fast.py leaves it for the slim recipe: config.json (the options of the parser, as the run
    writes them) and best_model.weights.h5, from the random initialization of the model that config describes."""
    extra = SLIM_ARGS + (["--score_depth", str(depth)] if depth != 1 else [])
    args = F.build_fast_parser().parse_args(RECIPE + extra + ["--output_dir", str(root), "--experiment_name", name])
    args.hf_dataset = str(CALIBRATION)
    folder = Path(root) / name
    folder.mkdir(parents=True)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(0)
    model = F.build_model(args)
    model.save_weights(str(folder / "best_model.weights.h5"))
    (folder / "config.json").write_text(json.dumps({**vars(args), "script": "train_fast.py"}, indent=2))
    return folder, model.count_params()


def export_recipe(folder):
    """export_recipe.sh on a run folder with the calibration folder: (exit code, log, .tflite)."""
    name = json.loads((folder / "config.json").read_text())["experiment_name"]
    p = subprocess.run(["bash", str(HERE / "export_recipe.sh"), str(folder), str(CALIBRATION)], env=dict(os.environ, PYTHON=sys.executable),
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr, folder / f"{name}_int8_simcc_app.tflite"


def operators(path):
    it = tf.lite.Interpreter(model_path=str(path), experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    return [d["op_name"] for d in it._get_ops_details()]


def describe(path, log, params):
    ops = operators(path)
    line = delegation(path)
    return {"params": params, "logged": re.search(r"Loaded weights\. Params: ([\d,]+)", log).group(1), "bytes": os.path.getsize(path),
            "operators": len(ops), "kinds": dict(collections.Counter(ops)), "delegation": line, "io": tflite_io(path)}


def test_export():
    """
    export_recipe.sh on a run folder (config.json as the run writes it, random weights, calibration folder
    calibrazione_v2_1) of the slim model with depth 1 and with depth 2: it exports, the export log shows the weights of
    the model (203,017 and 213,481), the file has the int8 input and outputs of the production file (shapes and types),
    ONE XNNPACK partition with every node delegated, and depth 2 has two operators more than depth 1 (the depthwise
    and the pointwise convolution of the second block).
    """
    if not CALIBRATION.joinpath("val").exists():
        raise Skip(f"no calibration folder {CALIBRATION}")
    root = tmp_root()
    rows = {}
    try:
        for depth in (1, 2):
            folder, params = write_run(root, f"slim_depth{depth}", depth)
            code, log, path = export_recipe(folder)
            assert code == 0 and path.exists(), f"export depth {depth} failed (exit {code}): {log[-800:]}"
            rows[depth] = describe(path, log, params)
            print(f"  depth {depth}: {rows[depth]}", flush=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    one, two = rows[1], rows[2]
    assert (one["params"], two["params"]) == (SLIM[0], SLIM_DEPTH_2) and (one["logged"], two["logged"]) == ("203,017", "213,481"), (one, two)
    assert two["io"] == one["io"], f"input/outputs depth 2 {two['io']} != depth 1 {one['io']}"
    assert all(t == "int8" for _, t in one["io"][0] + one["io"][1]), f"types {one['io']}"
    assert two["operators"] == one["operators"] + 2, (one["operators"], two["operators"])
    diff = collections.Counter(two["kinds"]) - collections.Counter(one["kinds"])
    assert dict(diff) == {"DEPTHWISE_CONV_2D": 1, "CONV_2D": 1}, f"operators added {dict(diff)}"
    nodes = {}
    for depth, r in rows.items():
        assert r["delegation"] is not None, f"delegation of depth {depth} not checked (no ref_delegation)"
        found = re.fullmatch(r"partitions=1 plan=1 nodes=(\d+) left:", r["delegation"])
        assert found, f"depth {depth}: {r['delegation']}"
        nodes[depth] = int(found.group(1))
    assert nodes[2] == nodes[1] + 2, f"nodes {nodes}"
    if Path(PRODUCTION_TFLITE).exists():
        assert two["io"] == tflite_io(PRODUCTION_TFLITE), f"io {two['io']} != production {tflite_io(PRODUCTION_TFLITE)}"
        same = f"same input and outputs as the production file {tflite_io(PRODUCTION_TFLITE)}"
    else:
        same = f"production file NOT compared (no {PRODUCTION_TFLITE})"
    return "; ".join(f"depth {d}: {r['params']:,} weights, {r['bytes']} bytes, {r['operators']} operators, {r['delegation']}" for d, r in rows.items()) + f"; {same}"


def test_unchanged_export():
    """
    export_recipe.sh on a copy of RUN (a run of before, whose config.json has no score_depth) gives the file of the code
    before the option, byte for byte (BC_BEFORE_SHA256).
    """
    if not (RUN / "best_model.weights.h5").exists() or not (CALIBRATION / "val").exists():
        raise Skip(f"no run {RUN} or calibration {CALIBRATION}")
    root = tmp_root()
    try:
        folder = run_copy(root, "same")
        assert "score_depth" not in json.loads((folder / "config.json").read_text())
        code, log, path = export_recipe(folder)
        assert code == 0 and path.exists(), f"export failed (exit {code}): {log[-800:]}"
        got = sha256(path)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    assert got == BEFORE_SHA256, f"sha256 {got[:16]}, before {BEFORE_SHA256[:16]}"
    return f"sha256 {got[:16]} as before"


def test_run():
    """
    train_fast.py --score_depth 2 (slim recipe, random initialization) starts: two optimizer steps on generated photos at
    224 px, 213,481 weights logged, config.json records score_depth 2, the weights written load into the model the options
    describe (strict), the loss is finite.
    """
    rng = np.random.default_rng(4)
    quads = [T.rect(*rng.uniform(0.35, 0.65, 2), *rng.uniform(0.15, 0.6, 2), rng.uniform(-20, 20)).reshape(-1) for _ in range(8)]
    tmp = tmp_root()
    try:
        A.document_images(tmp / "ds" / "train", "trainsrc", quads[:8], empty=(6, 7), seed=5)
        A.document_images(tmp / "ds" / "val", "valsrc", quads[:4], empty=(3,), seed=6)
        base = ["--hf_dataset", str(tmp / "ds"), "--output_dir", str(tmp / "runs"), "--val_split", "val", "--epochs", "1",
                *RECIPE[2:], *SLIM_ARGS, "--score_depth", "2", "--batch_size", "4", "--accumulation_steps", "1", "--lr", "0.002",
                "--warmup_epochs", "1", "--num_workers", "1", "--augment", "--ema_decay", "0.9", "--experiment_name", "depth2"]
        code, log, err = A.train(base)
        assert code == 0, f"exit {code}, {err}"
        run = tmp / "runs" / "depth2"
        config = json.loads((run / "config.json").read_text())
        history = json.loads((run / "history.json").read_text())["train"]
        loss = history[0]["loss"]
        model = F.build_model(F.build_fast_parser().parse_args(base))
        model.load_weights(str(run / "best_model.weights.h5"))
        assert "Parameters: 213,481" in log and config["score_depth"] == 2 and np.isfinite(loss) and model.get_layer("score_sepconv2"), \
            f"log {[l for l in log.splitlines() if 'Parameters' in l]}, config {config.get('score_depth')}, loss {loss}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"1 epoch of 2 steps, 213,481 weights, config.json score_depth 2, loss {loss:.3f}, weights load back"


TESTS = {"model": test_model, "parser": test_parser, "recipe": test_recipe, "run": test_run, "export": test_export,
         "unchanged": test_unchanged_export}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(TESTS)
    failed = skipped = 0
    for key in wanted:
        test = TESTS[key]
        try:
            print(f"GREEN  {test.__name__}: {test()}", flush=True)
        except Skip as exc:
            skipped += 1
            print(f"SKIP   {test.__name__}: {exc}", flush=True)
        except (Exception, SystemExit) as exc:
            failed += 1
            detail = str(exc).splitlines()[0][:400] if str(exc) else traceback.format_exc().splitlines()[-1]
            print(f"RED    {test.__name__}: {type(exc).__name__}: {detail}", flush=True)
    shutil.rmtree(os.path.join(tempfile.gettempdir(), "test_recipe_fixes"), ignore_errors=True)
    print(f"\n{failed} red" if failed else f"\nall green, {skipped} SKIPPED" if skipped else "\nall green")
    sys.exit(1 if failed else 0)
