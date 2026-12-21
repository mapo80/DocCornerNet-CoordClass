"""Difetto (vnext2/model.py, MobileNetV3 con backbone_nonfused_hardswish, attivato da export_tflite_int8.py per ogni
export int8 di MobileNetV3): le feature C2..C4 che _get_feature_layers sceglie nel modello d'export devono essere le
stesse del modello di training (stessi pesi, stessi valori). Con l'hard-swish scritto come operazioni l'ultimo *strato*
a 28x28 e 14x14 è la ReLU6 interna di relu6(x + 3): la FPN legge relu6(x + 3) invece di hard_swish(x).
uso: test_mnv3_taps.py <cartella con model.py>"""
import sys
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
import keras
sys.path.insert(0, sys.argv[1])
import model as VM


def taps(nf, alpha, minimal=False):
    inp = keras.Input((224, 224, 3))
    b = VM._build_backbone(inp, "mobilenetv3_small", alpha, None, minimal, False, backbone_nonfused_hardswish=nf)
    return b, keras.Model(inp, list(VM._get_feature_layers(b, 224)[:3]))


ok = True
for alpha in (0.75, 1.0):
    bf, mf = taps(False, alpha)
    bn, mn = taps(True, alpha)
    bn.set_weights(bf.get_weights())
    x = np.random.default_rng(0).normal(size=(2, 224, 224, 3)).astype(np.float32)
    for i, (a, b) in enumerate(zip(mf(x), mn(x))):
        d = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        good = d < 1e-3
        ok &= good
        print(f"alpha {alpha} C{i + 2}: max |training - export| = {d:.3g} {'OK' if good else 'DIVERSO'}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
