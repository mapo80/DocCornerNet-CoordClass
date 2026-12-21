| modello | 1 thread (`simd`) | 2 thread | 3 thread (predefinito) | 4 thread | `simd-threads` 1 thread | `nosimd` |
|---|---|---|---|---|---|---|
| `produzione_slim_224` | 21.6 (21.6–34.8) | 11.8 (11.8–30.2) | 11.4 (8.3–26.7) | 13.9 (6.6–20.2) | 21.9 (21.9–35.1) | 77.4 (52.6–77.4) |
| `mnv4s_050` | 21.6 (21.6–21.6) | 11.3 (11.2–36.5) | 9.5 (7.7–15.2) | 17.6 (5.9–18.0) | 53.2 (21.7–72.0) | 70.9 (70.8–70.9) |
| `g12_mnv4s050_imagenet` | 20.6 (12.0–20.6) | 10.8 (10.7–34.9) | 10.6 (7.3–16.0) | 16.6 (5.6–17.2) | 50.8 (32.5–68.1) | 66.8 (66.7–66.9) |
| `g12_mnv4s050_imagenet_bc2` | 20.6 (20.5–20.6) | 10.8 (7.6–34.8) | 11.8 (6.1–23.8) | 12.1 (5.6–17.1) | 55.1 (33.3–68.2) | 66.8 (66.7–66.8) |

Rapporto col modello di produzione nello stesso giro (mediana dei rapporti per giro; <1 = più veloce):

| modello | 1 thread (`simd`) | 2 thread | 3 thread (predefinito) | 4 thread | `simd-threads` 1 thread | `nosimd` |
|---|---|---|---|---|---|---|
| `mnv4s_050` | 1.00 | 0.96 | 0.82 | 0.89 | 1.82 | 0.92 |
| `g12_mnv4s050_imagenet` | 0.95 | 0.91 | 0.93 | 0.85 | 1.94 | 0.86 |
| `g12_mnv4s050_imagenet_bc2` | 0.95 | 0.88 | 1.09 | 0.83 | 2.34 | 0.86 |

giri per cella: [6]
errori: []
2026-12-21T13:22:05.959Z -> 2026-12-21T13:30:30.581Z ELP-NX9 {'brand': 'Chromium', 'version': '159.0.8154.107'}
2026-12-21T13:33:43.950Z -> 2026-12-21T13:42:03.488Z ELP-NX9 {'brand': 'Chromium', 'version': '159.0.8154.107'}
