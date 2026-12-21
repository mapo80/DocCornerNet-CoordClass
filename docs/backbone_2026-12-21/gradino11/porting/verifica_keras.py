"""Lato Keras della verifica numerica del porting: modello con testa ImageNet, pesi dal safetensors, uscite su
ingressi fissi (rumore + 8 immagini del set di calibrazione normalizzate come timm). Scrive <out>/<nome>_keras.npz.
uso: verifica_keras.py <costruttore> <safetensors> <out_dir> <tag>"""
import io, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
import keras
import st, backbones_timm as BT

nome, path, out, tag = sys.argv[1:5]
t = st.leggi(path)
inp = keras.Input((224, 224, 3))
m = BT.build(nome, inp, t, testa=True)
BT.carica(m)
x = np.load(os.path.join(out, "ingressi.npy"))       # NHWC, già normalizzati
y = m.predict(x, verbose=0, batch_size=4)
np.savez(os.path.join(out, f"{tag}_keras.npz"), logits=y)
print(tag, "keras", y.shape, "parametri", m.count_params())
