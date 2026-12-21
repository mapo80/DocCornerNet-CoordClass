"""Quanto cambiano le feature C2..C4 con i pesi ImageNet se la ReLU diventa ReLU6 (stessi pesi, nessun training):
SQNR float(ReLU6) contro float(ReLU) su 100 foto di calibrazione_v2_1 (200-299). Alto = la limitazione tocca poco.
uso: distorsione_relu6.py <candidato ReLU> <candidato ReLU6>"""
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import sqnr_backbone as S
a, b = S.backbone(S.CANDIDATI[sys.argv[1]]), S.backbone(S.CANDIDATI[sys.argv[2]])
x = S.immagini(200, 300)
num, den, sat = np.zeros(3), np.zeros(3), np.zeros(3)
for i in range(0, len(x), 10):
    fa = sorted(a(x[i:i + 10], training=False), key=lambda t: -int(t.shape[1]))
    fb = sorted(b(x[i:i + 10], training=False), key=lambda t: -int(t.shape[1]))
    for k in range(3):
        u, v = np.asarray(fa[k]), np.asarray(fb[k])
        num[k] += np.sum(u * u); den[k] += np.sum((u - v) ** 2); sat[k] += np.mean(u > 6) / 10
print(sys.argv[1], "->", sys.argv[2], "SQNR float dB", [round(float(10 * np.log10(n / d)), 1) for n, d in zip(num, den)],
      "quota > 6 sulle prese", [round(float(s), 4) for s in sat])
