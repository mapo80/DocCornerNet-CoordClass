"""Controllo di sqnr_backbone.py: la stessa misura sulle prese C2-C4 del backbone *allenato* di slim_completo_s0 (pesi
del run, non ImageNet), per vedere quanto il fine-tuning sposta l'SQNR int8 di MobileNetV2 0,35."""
import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import tensorflow as tf
import keras
import sqnr_backbone as S
from prova import kwargs
RUN = "/Volumes/T9/Projects/Personal/DocCornerNet/runs/gradino8/slim_completo_s0"
cfg = json.load(open(os.path.join(RUN, "config.json"))); cfg["backbone_weights"] = None
m = S.VM.create_model(**kwargs(cfg)); m.load_weights(os.path.join(RUN, "best_model.weights.h5"))
taps = [m.get_layer(n).output for n in ("block_3_expand_relu", "block_6_expand_relu", "block_13_expand_relu")]
inp = keras.Input((224, 224, 3), batch_size=1)
sub = keras.Model(m.input, taps)
b = keras.Model(inp, sub(inp))
cal, mis = S.immagini(0, 200), S.immagini(200, 300)
conv = tf.lite.TFLiteConverter.from_keras_model(b)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([x[None]] for x in cal)
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
it = tf.lite.Interpreter(model_content=conv.convert(), num_threads=1); it.allocate_tensors()
din = it.get_input_details()[0]; douts = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
num, den = np.zeros(3), np.zeros(3)
for x in mis:
    ref = sorted(b(x[None], training=False), key=lambda t: -int(t.shape[1]))
    s, z = din["quantization"]
    it.set_tensor(din["index"], np.clip(np.round(x[None] / s + z), -128, 127).astype(np.int8) if din["dtype"] == np.int8 else x[None])
    it.invoke()
    for k, d in enumerate(douts):
        q = it.get_tensor(d["index"]).astype(np.float32)
        if d["dtype"] == np.int8:
            s, z = d["quantization"]; q = (q - z) * s
        f = np.asarray(ref[k]); num[k] += np.sum(f * f); den[k] += np.sum((f - q) ** 2)
print(json.dumps({"candidato": "slim_completo_s0 (allenato)", "sqnr_db_C2_C3_C4": [round(float(10 * np.log10(n / d)), 2) for n, d in zip(num, den)]}))
