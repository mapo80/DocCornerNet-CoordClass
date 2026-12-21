"""Rischio int8 del solo backbone, prima di ogni training: SQNR delle feature C2, C3, C4 (quelle che la FPN legge)
tra il backbone float con i pesi ImageNet e lo stesso quantizzato int8 dopo il training (TFLiteConverter, pesi per
canale, attivazioni per tensore, come la catena dell'app; ingresso e uscite float per confrontarle).
Calibrazione: le prime 200 immagini di calibrazione_v2_1; misura: le 100 successive (stesse foto reali).
Indicativo: dopo il fine-tuning pesi e intervalli cambiano; misura quanto la struttura (SE, hard-swish, kernel 5x5,
BN fuse) si presta alla PTQ, non la qualità.

uso: sqnr_backbone.py [--float] <candidato> [<candidato> ...]   (nomi di prova.py)  -> righe JSON
"""
import io
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "codice"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import tensorflow as tf  # noqa: E402
from PIL import Image  # noqa: E402

tf.config.set_visible_devices([], "GPU")
import keras  # noqa: E402

import model as VM  # noqa: E402
from prova import CANDIDATI  # noqa: E402

CAL = "/Volumes/T9/Projects/Personal/DocCornerNet/dataset/calibrazione_v2_1/val/data-00000.parquet"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def immagini(a, b):
    t = pq.read_table(CAL, columns=["image"])
    out = []
    for i in range(a, b):
        v = t.column("image")[i].as_py()
        im = Image.open(io.BytesIO(v["bytes"] if isinstance(v, dict) else v)).convert("RGB")
        im = im.resize((224, 224), Image.BILINEAR)
        out.append((np.asarray(im, np.float32) / 255.0 - MEAN) / STD)
    return np.stack(out).astype(np.float32)


def backbone(cfg):
    inp = keras.Input((224, 224, 3), batch_size=1)
    key = cfg["backbone"]
    nf = key.startswith("mobilenetv3")                     # come export_tflite_int8.py per l'int8
    b = VM._build_backbone(inp, key, cfg["alpha"], "imagenet", cfg.get("backbone_minimalistic", False), False,
                           backbone_nonfused_hardswish=nf)
    c2, c3, c4, _ = VM._get_feature_layers(b, 224)
    return keras.Model(inp, [c2, c3, c4])


def main():
    cal = immagini(0, 200)
    mis = immagini(200, 300)
    flt = "--float" in sys.argv     # controllo della misura: conversione senza quantizzazione (atteso > 60 dB)
    for nome in [a for a in sys.argv[1:] if not a.startswith("--")]:
        m = backbone(CANDIDATI[nome])
        conv = tf.lite.TFLiteConverter.from_keras_model(m)
        if not flt:
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.representative_dataset = lambda: ([x[None]] for x in cal)
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        buf = conv.convert()
        it = tf.lite.Interpreter(model_content=buf, num_threads=1)
        it.allocate_tensors()
        din = it.get_input_details()[0]
        douts = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))   # 56, 28, 14
        num = np.zeros(3)
        den = np.zeros(3)
        for x in mis:
            ref = sorted(m(x[None], training=False), key=lambda t: -int(t.shape[1]))
            s, z = din["quantization"]
            it.set_tensor(din["index"], np.clip(np.round(x[None] / s + z), -128, 127).astype(np.int8)
                          if din["dtype"] == np.int8 else x[None])
            it.invoke()
            for k, d in enumerate(douts):
                q = it.get_tensor(d["index"]).astype(np.float32)
                if d["dtype"] == np.int8:
                    s, z = d["quantization"]
                    q = (q - z) * s
                f = np.asarray(ref[k])
                num[k] += float(np.sum(f * f))
                den[k] += float(np.sum((f - q) ** 2))
        sq = [round(float(10 * np.log10(n / d)), 2) for n, d in zip(num, den)]
        print(json.dumps({"candidato": nome, "float": flt, "sqnr_db_C2_C3_C4": sq}), flush=True)


if __name__ == "__main__":
    main()
