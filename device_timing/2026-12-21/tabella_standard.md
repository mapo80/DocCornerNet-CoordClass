| modello | 1 thread (`simd`) | 2 thread | 3 thread (predefinito) | 4 thread | `simd-threads` 1 thread | `nosimd` |
|---|---|---|---|---|---|---|
| `produzione_slim_224` | 21.6 (21.6–21.9) | 14.5 (11.6–37.5) | 15.6 (8.2–26.3) | 20.2 (19.3–21.9) | 30.7 (21.9–72.3) | 77.4 (52.5–77.9) |
| `mnv3s_min_100` | 18.9 (18.9–19.0) | 20.2 (10.0–32.3) | 9.0 (6.8–11.3) | 18.0 (5.4–18.1) | 24.9 (19.1–63.2) | 65.7 (65.6–65.8) |
| `mnv3s_075` | non caricato | non caricato | non caricato | non caricato | non caricato | non caricato |
| `mnv3s_075_noclamp` | 20.3 (20.2–20.4) | 29.0 (8.4–34.7) | 9.7 (7.4–19.3) | 20.1 (15.7–21.4) | 30.6 (20.6–54.4) | 69.8 (69.7–70.0) |
| `mnv3s_100` | non caricato | non caricato | non caricato | non caricato | non caricato | non caricato |
| `mnv3s_100_noclamp` | 21.5 (21.4–21.6) | 24.4 (11.5–36.5) | 10.2 (7.8–25.4) | 21.9 (6.1–22.6) | 28.1 (21.5–71.5) | 74.2 (74.1–74.3) |
| `mnv4s_050` | 21.6 (21.6–21.6) | 17.9 (11.2–24.4) | 14.6 (7.8–25.0) | 17.5 (6.0–17.8) | 46.4 (21.7–71.2) | 70.9 (70.8–70.9) |
| `lcnet_050` | non caricato | non caricato | non caricato | non caricato | non caricato | non caricato |
| `lcnet_050_noclamp` | 21.1 (21.1–21.3) | 35.8 (11.0–35.9) | 9.4 (7.7–24.7) | 26.2 (5.9–28.3) | 34.2 (21.2–70.5) | 73.4 (73.4–73.5) |
| `repghost_058` | 21.5 (21.5–21.6) | 36.6 (12.2–36.7) | 14.8 (8.4–25.2) | 21.5 (8.8–32.7) | 28.9 (21.8–71.2) | 77.0 (76.9–77.4) |
| `rif_mnv2_035` | 21.6 (21.6–21.7) | 17.2 (11.7–37.6) | 9.8 (8.2–26.8) | 20.1 (19.4–20.5) | 64.7 (22.0–72.1) | 77.3 (77.2–100.4) |

Rapporto col modello di produzione nello stesso giro (mediana dei rapporti per giro; <1 = più veloce):

| modello | 1 thread (`simd`) | 2 thread | 3 thread (predefinito) | 4 thread | `simd-threads` 1 thread | `nosimd` |
|---|---|---|---|---|---|---|
| `mnv3s_min_100` | 0.88 | 0.96 | 0.67 | 0.87 | 0.87 | 0.85 |
| `mnv3s_075` | - | - | - | - | - | - |
| `mnv3s_075_noclamp` | 0.94 | 1.47 | 0.73 | 0.97 | 0.92 | 0.90 |
| `mnv3s_100` | - | - | - | - | - | - |
| `mnv3s_100_noclamp` | 0.99 | 0.98 | 0.93 | 1.05 | 1.29 | 0.96 |
| `mnv4s_050` | 1.00 | 1.00 | 1.21 | 0.85 | 1.60 | 0.92 |
| `lcnet_050` | - | - | - | - | - | - |
| `lcnet_050_noclamp` | 0.98 | 2.00 | 0.94 | 1.26 | 0.97 | 0.95 |
| `repghost_058` | 0.99 | 1.67 | 0.99 | 1.00 | 0.79 | 1.00 |
| `rif_mnv2_035` | 1.00 | 0.99 | 0.80 | 0.98 | 1.01 | 1.15 |

giri per cella: [6]
errori: [('lcnet_050', 'http://localhost:8443/builds/kit/wasm/tflite/models/lcnet_050.tflite: load returned -3'), ('mnv3s_075', 'http://localhost:8443/builds/kit/wasm/tflite/models/mnv3s_075.tflite: load returned -3'), ('mnv3s_100', 'http://localhost:8443/builds/kit/wasm/tflite/models/mnv3s_100.tflite: load returned -3')]
2026-12-21T12:20:30.997Z -> 2026-12-21T12:37:36.336Z ELP-NX9 {'brand': 'Chromium', 'version': '159.0.8154.107'}
2026-12-21T13:01:10.789Z -> 2026-12-21T13:18:47.011Z ELP-NX9 {'brand': 'Chromium', 'version': '159.0.8154.107'}
