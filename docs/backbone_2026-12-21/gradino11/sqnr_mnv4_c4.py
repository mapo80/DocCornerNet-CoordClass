"""MobileNetV4-Conv-S 0,5: SQNR int8 di C4 presa all'uscita dello stadio a stride 16 (blocks.2.5, 48 canali, dopo la
somma residua) invece che all'espansione del blocco 3.0 (288 canali, ReLU): stessa misura di sqnr_backbone.py."""
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, tensorflow as tf, keras
import sqnr_backbone as S
inp = keras.Input((224, 224, 3), batch_size=1)
b = S.VM._build_backbone(inp, "mobilenetv4_conv_small", 0.5, "imagenet", False, False)
c2, c3, c4, _ = S.VM._get_feature_layers(b, 224)
alt = b.get_layer("mnv4s_blocks_2_5_add").output
m = keras.Model(inp, [c2, c3, alt])
cal, mis = S.immagini(0, 200), S.immagini(200, 300)
conv = tf.lite.TFLiteConverter.from_keras_model(m)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([x[None]] for x in cal)
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
it = tf.lite.Interpreter(model_content=conv.convert(), num_threads=1); it.allocate_tensors()
din = it.get_input_details()[0]; douts = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
num, den = np.zeros(3), np.zeros(3)
for x in mis:
    ref = sorted(m(x[None], training=False), key=lambda t: -int(t.shape[1]))
    s, z = din["quantization"]
    it.set_tensor(din["index"], np.clip(np.round(x[None] / s + z), -128, 127).astype(np.int8) if din["dtype"] == np.int8 else x[None])
    it.invoke()
    for k, d in enumerate(douts):
        q = it.get_tensor(d["index"]).astype(np.float32)
        if d["dtype"] == np.int8:
            s, z = d["quantization"]; q = (q - z) * s
        f = np.asarray(ref[k]); num[k] += np.sum(f * f); den[k] += np.sum((f - q) ** 2)
print("mnv4s_050 C4=blocks.2.5", [round(float(10 * np.log10(n / d)), 2) for n, d in zip(num, den)])
