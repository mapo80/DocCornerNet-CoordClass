"""Gradino 12, MobileNetV4-Conv-S 0,5: verifiche dell'export con la catena attuale (worktree vnext2_mnv4) su una cartella di run.

1. Parità float Keras <-> TFLite float: il modello d'export (come export_tflite_int8.py lo costruisce: conv1d come conv2d, medie
   come depthwise, logit bins_first) con uscite C2, C3, C4, simcc_x, simcc_y, score_logit, convertito in TFLite float32 senza
   quantizzazione; stessi ingressi; max|diff| relativo alla scala di ciascun tensore.
2. SQNR int8: il .tflite int8 dell'app (export_recipe.sh) letto nei tensori intermedi delle tre prese (export_tflite_int8._tflite_tensor)
   e nelle uscite, contro il modello float Keras; 10*log10(sum f^2 / sum (f - q)^2) su tutte le immagini.

Ingressi: le immagini 200-299 della calibrazione (come Astra), più 10 con contenuto al bordo: 4 foto ingrandite 1,6x (il documento
esce dal fotogramma), 2 di rumore, 2 con una cornice satura di 3 px, 2 foto spostate di 40 px (metà dell'immagine sul bordo).

uso: verifica_export.py <worktree> <run_dir> <file int8 .tflite> <calibrazione> [--bias_label TESTO]"""
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
wt, run, int8_path, cal = sys.argv[1:5]
label = sys.argv[sys.argv.index("--bias_label") + 1] if "--bias_label" in sys.argv else os.path.basename(int8_path)
sys.path.insert(0, wt)
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")
from tensorflow import keras

import export_tflite_int8 as X
from model import MNV4S_FEATURE_LAYERS, create_model

cfg = json.load(open(os.path.join(run, "config.json")))
kw = dict(backbone=cfg["backbone"], alpha=cfg["alpha"], backbone_weights=None, fpn_ch=cfg["fpn_ch"], simcc_ch=cfg["simcc_ch"],
          img_size=224, num_bins=224, tau=1.0, score_from=cfg["score_from"], score_ch=cfg["score_ch"], score_depth=cfg.get("score_depth", 1))
base = create_model(**kw, aux_mask=bool(cfg.get("aux_mask")))
base.load_weights(os.path.join(run, "best_model.weights.h5"))
exp = create_model(**kw, conv1d_as_conv2d=True, axis_mean_impl="dwconv_full", global_pool_impl="dwconv_strided",
                   simcc_output_layout="bins_first")
X._copy_weights_by_path(base, exp)
taps = list(MNV4S_FEATURE_LAYERS[:3])
names = ["C2", "C3", "C4", "simcc_x", "simcc_y", "score_logit"]
inp = keras.Input((224, 224, 3), batch_size=1, name="image")
probe = keras.Model(exp.input, [exp.get_layer(t).output for t in taps] + [exp.output["simcc_x"], exp.output["simcc_y"], exp.output["score_logit"]])
fixed = keras.Model(inp, probe(inp))

# --- immagini
cal_imgs = [b[0] for b in X.create_hf_calibration_dataset(cal, "val", 224, 300, "imagenet")][200:300]
rng = np.random.default_rng(0)
mean, std = X.IMAGENET_MEAN, X.IMAGENET_STD
border = []
for k in range(4):
    x = cal_imgs[k][0]
    big = tf.image.resize(x[None], (358, 358), method="bilinear").numpy()[0]
    border.append(big[67:291, 67:291][None])
for k in range(2):
    border.append(rng.normal(0, 1.2, (1, 224, 224, 3)).astype(np.float32))
for k in range(2):
    x = np.full((224, 224, 3), -1.5, np.float32)
    x[:3], x[-3:], x[:, :3], x[:, -3:] = 2.5, 2.5, 2.5, 2.5
    border.append(x[None])
for k, (dy, dx) in enumerate(((40, 0), (0, -40))):
    border.append(np.roll(cal_imgs[10 + k], (dy, dx), axis=(1, 2)))
images = cal_imgs + border
print(f"{label}: {len(cal_imgs)} immagini della calibrazione (200-299) + {len(border)} con contenuto al bordo")

ref = [[np.asarray(t) for t in fixed(x, training=False)] for x in images]

# --- 1. parità float
conv = tf.lite.TFLiteConverter.from_keras_model(fixed)
it = tf.lite.Interpreter(model_content=conv.convert(), num_threads=1)
it.allocate_tensors()
din = it.get_input_details()[0]
douts = it.get_output_details()
# uscite della stessa forma (simcc_x, simcc_y): l'associazione è quella più vicina sulla prima immagine
it.set_tensor(din["index"], images[0])
it.invoke()
order = []
for r in ref[0]:
    cand = [d for d in douts if tuple(d["shape"]) == r.shape and d["index"] not in [o["index"] for o in order]]
    order.append(min(cand, key=lambda d: float(np.abs(it.get_tensor(d["index"]) - r).max())))
worst = np.zeros(6)
worst_border = np.zeros(6)
for n, (x, r) in enumerate(zip(images, ref)):
    it.set_tensor(din["index"], x)
    it.invoke()
    for k, d in enumerate(order):
        g = it.get_tensor(d["index"])
        rel = float(np.abs(g - r[k]).max() / max(np.abs(r[k]).max(), 1e-6))
        worst[k] = max(worst[k], rel)
        if n >= len(cal_imgs):
            worst_border[k] = max(worst_border[k], rel)
print("1. parità float Keras <-> TFLite float, max|diff| / max|Keras| (tutte; solo bordo):")
for k, nm in enumerate(names):
    print(f"   {nm:12s} {worst[k]:.2e}   {worst_border[k]:.2e}")

# --- 2. SQNR int8
q8 = tf.lite.Interpreter(model_path=int8_path, num_threads=1, experimental_preserve_all_tensors=True,
                         experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
q8.allocate_tensors()
qin = q8.get_input_details()[0]
s_in, z_in = qin["quantization"]
tens = {t: X._tflite_tensor(q8, t) for t in taps}
for t in taps:
    assert tuple(tens[t]["shape"][1:]) == tuple(exp.get_layer(t).output.shape[1:]), (t, tens[t]["shape"])
outs = q8.get_output_details()
o_score = next(o for o in outs if list(o["shape"]) == [1, 1])
o_simcc = next(o for o in outs if list(o["shape"]) != [1, 1])


def deq(d, v):
    s, z = d["quantization"]
    return (v.astype(np.float32) - z) * s


num = {k: 0.0 for k in ("C2", "C3", "C4", "simcc", "score")}
den = dict(num)
num_b, den_b = dict(num), dict(num)
dscore = []
for n, (x, r) in enumerate(zip(images, ref)):
    q8.set_tensor(qin["index"], np.clip(np.round(x / s_in) + z_in, -128, 127).astype(np.int8))
    q8.invoke()
    got = [deq(tens[t], q8.get_tensor(tens[t]["index"])) for t in taps]
    simcc = deq(o_simcc, q8.get_tensor(o_simcc["index"]))[0]                    # [224, 8]: x0..x3, y0..y3
    fsim = np.concatenate([r[3][0], r[4][0]], 1)
    score = deq(o_score, q8.get_tensor(o_score["index"]))
    pairs = list(zip(("C2", "C3", "C4"), got, r[:3])) + [("simcc", simcc, fsim), ("score", score, r[5])]
    for k, g, f in pairs:
        target_n, target_d = (num_b, den_b) if n >= len(cal_imgs) else (num, den)
        target_n[k] += float(np.sum(f.astype(np.float64) ** 2))
        target_d[k] += float(np.sum((f.astype(np.float64) - g.reshape(f.shape)) ** 2))
    if n < len(cal_imgs):
        dscore.append(abs(float(score.ravel()[0]) - float(r[5].ravel()[0])))
db = lambda a, b: 10 * np.log10(a / max(b, 1e-30))
print("2. SQNR int8 (dB) contro il float Keras: immagini della calibrazione 200-299; immagini col bordo")
for k in ("C2", "C3", "C4", "simcc", "score"):
    print(f"   {k:6s} {db(num[k], den[k]):6.2f}   {db(num_b[k], den_b[k]):6.2f}")
print(f"   |logit presenza int8 - float| medio {np.mean(dscore):.3f} (max {np.max(dscore):.3f})")
print("   scale int8 delle prese:", {t: float(tens[t]['quantization'][0]) for t in taps})
