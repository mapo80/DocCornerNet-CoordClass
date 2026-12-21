"""Lato Keras della parità: il backbone di model.py (worktree vnext2_mnv4) con i tensori di timm così come sono contro timm sugli
stessi ingressi (C2..C5), e con la normalizzazione riportata nello stem (il file dei pesi che model.py carica) su foto
normalizzate ImageNet contro timm sulle stesse foto normalizzate (x - 0,5) / 0,5: uguale all'interno, diverso al bordo.
uso: keras_parita.py <worktree> <safetensors> <ingressi.npy> <timm_raw.npz> <timm_norm.npz>"""
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
wt, st_path, inp, raw_npz, norm_npz = sys.argv[1:6]
sys.path.insert(0, wt)
import numpy as np, tensorflow as tf
tf.config.set_visible_devices([], "GPU")
import keras
import model as M
import convert_mnv4_weights as C

t = C.read_safetensors(st_path)
x = np.load(inp)                                   # [0:4] rumore, [4:] foto normalizzate ImageNet
def feats(b, xx):
    f = keras.Model(b.input, [b.get_layer(n).output for n in M.MNV4S_FEATURE_LAYERS])
    return dict(zip(("c2", "c3", "c4", "c5"), [np.asarray(v) for v in f.predict(xx, verbose=0, batch_size=4)]))
raw = C.build(t, fold=False)
r, ref = feats(raw, x), np.load(raw_npz)
print("tensori di timm così come sono, stessi ingressi (12):")
for k in ("c2", "c3", "c4", "c5"):
    d = np.abs(r[k] - ref[k]); print(f"  {k} {r[k].shape[1:]} max|diff| {d.max():.2e}  scala max|timm| {np.abs(ref[k]).max():.2f}  rel {d.max() / np.abs(ref[k]).max():.2e}")
# il file dei pesi di model.py: deve essere la conversione con la normalizzazione nello stem
b = M._build_mobilenetv4_conv_small(keras.Input((224, 224, 3)), 0.5, "imagenet")
fold = C.build(t, fold=True)
same = all(np.array_equal(u, v) for u, v in zip(b.get_weights(), fold.get_weights()))
print("file dei pesi di model.py == conversione con normalizzazione nello stem:", same)
xi = x[4:]
f2, refn = feats(b, xi), np.load(norm_npz)
print("pesi di model.py su foto ImageNet contro timm sulle stesse foto (x-0,5)/0,5 (8 foto):")
for k, s in (("c2", 4), ("c3", 8), ("c4", 16), ("c5", 32)):
    d = np.abs(f2[k] - refn[k]); m = max(1, 64 // s)          # bordo escluso: le celle che vedono lo zero dello stem
    print(f"  {k} interno max|diff| {d[:, m:-m, m:-m].max():.2e}  intero {d.max():.2e}  scala {np.abs(refn[k]).max():.2f}")
