# Tempi sul telefono del 21 dicembre 2026: backbone candidati e MobileNetV4

Tempo del rilevamento degli angoli sul telefono di prova per:

- i cinque backbone provati dalla ricerca del 21 dicembre, con il modello dell'app come riferimento (kit «gradino 11»);
- il modello col backbone MobileNetV4-Conv-S 0,5 nella configurazione scelta da Astra, prese alle uscite degli stadi,
  92,95 MMAC, esportato senza e con la correzione del bias (kit «gradino 12»).

Il rapporto completo sulla ricerca è [`../../docs/backbone_2026-12-21.it.md`](../../docs/backbone_2026-12-21.it.md).
Questa cartella contiene i dati grezzi, come quella del 14 dicembre (`../2026-12-14/`).

I candidati del gradino 11 hanno il backbone con i pesi ImageNet e la testa con pesi casuali; il modello del gradino 12
ha il backbone ImageNet convertito da timm e la testa casuale. Conta solo il tempo, che non dipende dai pesi.

## Telefono e condizioni

| | |
|---|---|
| Telefono | HONOR ELP-NX9, Android 17 (`platformVersion` 17.0.0), 8 core, 8 GB (`deviceMemoryGB`), schermo 377×831 a 3,25 |
| Browser | Chrome 159.0.8154.107; `crossOriginIsolated` vero, WASM SIMD e thread presenti; `autoThreads` 3 |
| Alimentazione | in carica via USB per tutta la misura (`AC powered: true`, `USB powered: true`, `status: 2`): serviva `adb` |
| Batteria | dal 74% (12:15 UTC) al 62% (13:42 UTC) |
| Temperatura della batteria | 31–35 °C (`dumpsys battery`) |
| `thermalservice` | `Thermal Status: 0` in tutti i file; le temperature di CPU, GPU e pelle sono identiche in tutti i file (CPU massima 57,8 °C, pelle 33,643 °C): il servizio sembra restituire valori in cache, quindi non sono un dato affidabile |

Per sessione (orari UTC; il Mac era a UTC+1):

| Sessione | Kit | Durata | Inizio e fine | Batteria | Temperatura batteria |
|---|---|---|---|---|---|
| `carico_1` | gradino 11, senza le varianti `_noclamp` | Quick (1 giro da 3 fotogrammi) | 12:15:38 → 12:16:26 | 74% → 74% | 31 → 31 °C |
| `carico_2` | gradino 11 | Quick | 12:19:00 → 12:20:17 | 74% → 74% | 32 → 32 °C |
| `standard_1` | gradino 11 | Standard | 12:20:30 → 12:37:36 | 74% → 70% | 32 → 35 °C |
| prima `standard_2`, **scartata** | gradino 11 | Standard, interrotta | 12:44:30 → 12:48:38 | 70% → 69% | 34 → 35 °C |
| `standard_2` | gradino 11 | Standard | 13:01:10 → 13:18:47 | 67% → 65% | 35 → 35 °C |
| `g12_standard_1` | gradino 12 | Standard | 13:22:05 → 13:30:30 | 65% → 63% | 34 → 35 °C |
| `g12_standard_2` | gradino 12 | Standard | 13:33:43 → 13:42:03 | 63% → 62% | 34 → 34 °C |

## Strumento

- **Pagina**: `src/packages/web/examples/device-benchmark.html` di `document-scanner` (ultima modifica nel commit
  `c27ae39`, identica il 21 dicembre; `worker.js` identico), con l'elenco dei modelli sostituito e il fotogramma dal vivo
  riportato a 338×600 come il 14 dicembre: `benchmark_page.diff` (gradino 11) e `benchmark_page_g12.diff` (gradino 12).
  Le diff cambiano anche la base predefinita degli asset (`'../'`) e scrivono nel JSON `config.cornerModels` e
  `config.kit`.
- **Binari WASM**: quelli versionati nel pacchetto (`src/packages/wasm/package/wasm/tflite/<variante>/detector.wasm`),
  rigenerati l'ultima volta nel commit `3bec6c6` del 14 dicembre: la build **ridotta** di XNNPACK
  (`docker/patch_xnnpack_trim.py`). I tre file del kit hanno lo stesso sha256 di quelli del pacchetto (`nosimd`
  `3de8aa46cbcd1217`, `simd` `faeb3ddf8d3dd8a8`, `simd-threads` `bbf8ba008bbccb03`, primi 16 caratteri).
- **Servizio**: il kit (pagina, binari, modelli) è servito come una build del server della pagina,
  `node serve.mjs --http --build kit=<cartella del kit>` (`log/server.txt`), e aperto dal telefono su
  `http://localhost:8443/builds/kit/wasm/tflite/pagina/device-benchmark.html` attraverso `adb reverse tcp:8443 tcp:8443`
  (`localhost` è un contesto sicuro: i thread si misurano senza HTTPS).
- **Guida via adb** (`strumenti/`):
  - `esegui.sh <nome> <query> [minuti]` (e `esegui_g12.sh` per la pagina del gradino 12): stato della batteria e delle
    temperature prima, chiusura delle schede vecchie della pagina, apertura della pagina in Chrome con `adb shell am
    start`, attesa del JSON, stato dopo. Un ciclo in sottofondo rimette ogni 10 s `adb reverse` e
    `adb forward tcp:9222 localabstract:chrome_devtools_remote` se il telefono si ricollega. Nella copia qui il seriale
    del telefono è stato tolto: `ANDROID_SERIAL` va esportata prima (`adb devices -l`). I percorsi di uscita sono quelli
    della cartella di lavoro su T9 (`work/gradino11/backbone/telefono/`).
  - `leggi_telefono.mjs <uscita.json> [minuti]`: legge dal Chrome del telefono, attraverso la porta DevTools inoltrata,
    lo stato della pagina ogni 10 s e alla fine `window.__deviceBenchmark`.
  - `tabella.py <json>...`: le tabelle qui sotto (`tabella_standard.md`, `tabella_g12.md`).
- **Query**: `autostart&length=standard` (le sessioni `carico_*`: `length=quick`).

## Che cosa si misura

«Corners 338»: il rilevamento degli angoli intero su un fotogramma 338×600, la dimensione che lo scanner manda al suo
worker durante l'anteprima (preparazione, modello, decodifica). Nel JSON è `results[].cornerLiveMs` (il 14 dicembre
`cornerSmallMs`). Durata Standard: 3 giri da 30 fotogrammi, 5 di riscaldamento, per ogni combinazione di variante WASM,
modello e thread; due sessioni per kit. Valore di ogni cella: mediana dei sei giri (tre per sessione), tra parentesi il
giro più veloce e il più lento. Rapporto: per ogni giro, tempo del modello diviso per quello del modello dell'app nello
stesso giro, poi la mediana dei rapporti.

## Modelli

| Nome nel JSON | sha256 (primi 16) | byte | Che cos'è |
|---|---|---:|---|
| `produzione_slim_224` | `783c8935815c922e` | 385.888 | `slim_224_int8_simcc.tflite` del pacchetto (`slim_completo_s0` con correzione del bias) |
| `rif_mnv2_035` | `6737af6db1aa0d4f` | 385.888 | `slim_completo_s0` riesportato con la catena dei candidati, senza correzione del bias |
| `mnv3s_min_100` | `220b0d1dce4cb9d4` | 379.448 | MobileNetV3-Small minimalistic 1,0 |
| `mnv3s_075` | `d21c37ac393253ef` | 445.256 | MobileNetV3-Small 0,75 (non si carica) |
| `mnv3s_075_noclamp` | `310e84397dbff2e9` | 445.208 | lo stesso con la ReLU6 dei 12 ADD a costante messa a NONE (diagnostico, uscite sbagliate) |
| `mnv3s_100` | `85a773dfc89607c9` | 530.856 | MobileNetV3-Small 1,0 (non si carica) |
| `mnv3s_100_noclamp` | `027204ab79baf8c4` | 530.808 | come sopra |
| `mnv4s_050` | `49cfc2d2935c91bd` | 361.296 | MobileNetV4-Conv-S 0,5 con le prese del gradino 11 (C3 e C4 alle espansioni), 100,1 MMAC |
| `lcnet_050` | `2cd4c2d8bc4d69a5` | 359.704 | PP-LCNet 0,5 (non si carica) |
| `lcnet_050_noclamp` | `93388efda08978ed` | 359.608 | lo stesso con la ReLU6 dei 23 ADD a costante messa a NONE |
| `repghost_058` | `930582eaef54a183` | 452.536 | RepGhostNet 0,58 |
| `g12_mnv4s050_imagenet` | `d606072054aa8733` | 294.144 | MobileNetV4-Conv-S 0,5 con le prese alle uscite degli stadi (configurazione di Astra), 92,95 MMAC, 98 nodi, senza correzione del bias |
| `g12_mnv4s050_imagenet_bc2` | `54dfa2908d48373e` | 294.144 | lo stesso grafo con `BIAS_CORRECTION=2` |

I file `.tflite` non sono qui: stanno su T9 in `work/gradino11/backbone/telefono/kit/servito/models/` (gli stessi di
`work/gradino11/backbone/prove/*/` e di `work/gradino12/mnv4/export/*/`).

## Risultati

### Gradino 11: i candidati (`standard_1.json`, `standard_2.json`)

Millisecondi per rilevamento, mediana dei sei giri (giro più veloce – più lento):

| Modello | 1 thread (`simd`) | 2 thread | 3 thread (predefinito) | 4 thread | `simd-threads` a 1 thread | `nosimd` |
|---|---|---|---|---|---|---|
| `produzione_slim_224` | 21,6 (21,6–21,9) | 14,5 (11,6–37,5) | 15,6 (8,2–26,3) | 20,2 (19,3–21,9) | 30,7 (21,9–72,3) | 77,4 (52,5–77,9) |
| `mnv3s_min_100` | 18,9 (18,9–19,0) | 20,2 (10,0–32,3) | 9,0 (6,8–11,3) | 18,0 (5,4–18,1) | 24,9 (19,1–63,2) | 65,7 (65,6–65,8) |
| `mnv3s_075` | non caricato | non caricato | non caricato | non caricato | non caricato | non caricato |
| `mnv3s_075_noclamp` | 20,3 (20,2–20,4) | 29,0 (8,4–34,7) | 9,7 (7,4–19,3) | 20,1 (15,7–21,4) | 30,6 (20,6–54,4) | 69,8 (69,7–70,0) |
| `mnv3s_100` | non caricato | non caricato | non caricato | non caricato | non caricato | non caricato |
| `mnv3s_100_noclamp` | 21,5 (21,4–21,6) | 24,4 (11,5–36,5) | 10,2 (7,8–25,4) | 21,9 (6,1–22,6) | 28,1 (21,5–71,5) | 74,2 (74,1–74,3) |
| `mnv4s_050` | 21,6 (21,6–21,6) | 17,9 (11,2–24,4) | 14,6 (7,8–25,0) | 17,5 (6,0–17,8) | 46,4 (21,7–71,2) | 70,9 (70,8–70,9) |
| `lcnet_050` | non caricato | non caricato | non caricato | non caricato | non caricato | non caricato |
| `lcnet_050_noclamp` | 21,1 (21,1–21,3) | 35,8 (11,0–35,9) | 9,4 (7,7–24,7) | 26,2 (5,9–28,3) | 34,2 (21,2–70,5) | 73,4 (73,4–73,5) |
| `repghost_058` | 21,5 (21,5–21,6) | 36,6 (12,2–36,7) | 14,8 (8,4–25,2) | 21,5 (8,8–32,7) | 28,9 (21,8–71,2) | 77,0 (76,9–77,4) |
| `rif_mnv2_035` | 21,6 (21,6–21,7) | 17,2 (11,7–37,6) | 9,8 (8,2–26,8) | 20,1 (19,4–20,5) | 64,7 (22,0–72,1) | 77,3 (77,2–100,4) |

Rapporto con il modello dell'app nello stesso giro (mediana dei rapporti; sotto 1 = più veloce):

| Modello | 1 thread (`simd`) | 2 thread | 3 thread | 4 thread | `simd-threads` a 1 thread | `nosimd` |
|---|---|---|---|---|---|---|
| `mnv3s_min_100` | 0,88 | 0,96 | 0,67 | 0,87 | 0,87 | 0,85 |
| `mnv3s_075_noclamp` | 0,94 | 1,47 | 0,73 | 0,97 | 0,92 | 0,90 |
| `mnv3s_100_noclamp` | 0,99 | 0,98 | 0,93 | 1,05 | 1,29 | 0,96 |
| `mnv4s_050` | 1,00 | 1,00 | 1,21 | 0,85 | 1,60 | 0,92 |
| `lcnet_050_noclamp` | 0,98 | 2,00 | 0,94 | 1,26 | 0,97 | 0,95 |
| `repghost_058` | 0,99 | 1,67 | 0,99 | 1,00 | 0,79 | 1,00 |
| `rif_mnv2_035` | 1,00 | 0,99 | 0,80 | 0,98 | 1,01 | 1,15 |

### Gradino 12: MobileNetV4 nella configurazione di Astra (`g12_standard_1.json`, `g12_standard_2.json`)

| Modello | 1 thread (`simd`) | 2 thread | 3 thread (predefinito) | 4 thread | `simd-threads` a 1 thread | `nosimd` |
|---|---|---|---|---|---|---|
| `produzione_slim_224` | 21,6 (21,6–34,8) | 11,8 (11,8–30,2) | 11,4 (8,3–26,7) | 13,9 (6,6–20,2) | 21,9 (21,9–35,1) | 77,4 (52,6–77,4) |
| `mnv4s_050` | 21,6 (21,6–21,6) | 11,3 (11,2–36,5) | 9,5 (7,7–15,2) | 17,6 (5,9–18,0) | 53,2 (21,7–72,0) | 70,9 (70,8–70,9) |
| `g12_mnv4s050_imagenet` | 20,6 (12,0–20,6) | 10,8 (10,7–34,9) | 10,6 (7,3–16,0) | 16,6 (5,6–17,2) | 50,8 (32,5–68,1) | 66,8 (66,7–66,9) |
| `g12_mnv4s050_imagenet_bc2` | 20,6 (20,5–20,6) | 10,8 (7,6–34,8) | 11,8 (6,1–23,8) | 12,1 (5,6–17,1) | 55,1 (33,3–68,2) | 66,8 (66,7–66,8) |

| Modello | 1 thread (`simd`) | 2 thread | 3 thread | 4 thread | `simd-threads` a 1 thread | `nosimd` |
|---|---|---|---|---|---|---|
| `mnv4s_050` | 1,00 | 0,96 | 0,82 | 0,89 | 1,82 | 0,92 |
| `g12_mnv4s050_imagenet` | 0,95 | 0,91 | 0,93 | 0,85 | 1,94 | 0,86 |
| `g12_mnv4s050_imagenet_bc2` | 0,95 | 0,88 | 1,09 | 0,83 | 2,34 | 0,86 |

### Come si leggono

- **La colonna affidabile è `simd` a 1 thread**: i sei giri di ogni modello stanno entro 0,1–0,3 ms (salvo un giro a
  12,0 e uno a 34,8 nelle sessioni del gradino 12). Lì il modello del gradino 12 è il 5% più veloce del modello dell'app
  (20,6 contro 21,6 ms), il candidato `mnv4s_050` del gradino 11 è pari (21,6) e MobileNetV3-Small minimalistic è il
  12% più veloce (18,9). Anche `nosimd`, stabile, va nella stessa direzione: 66,8 contro 77,4 ms (0,86).
- **Con più thread le misure sono bimodali.** I tempi dei giri si raccolgono su pochi livelli, per esempio a 1 thread
  della variante `simd-threads` circa 21,7, 35 e 70 ms, a 3 thread circa 7,4–8,3 e 11–26 ms, con ogni modello compreso
  quello dell'app; in `nosimd` il modello dell'app passa tra 52,5 e 77,4 ms. La causa probabile è il core su cui il
  sistema mette i worker (stima, non misurata). Una mediana di sei giri non separa i modelli: per i thread contano i
  rapporti per giro e i giri più veloci. A 3 thread, nelle sessioni del gradino 12, i giri migliori del modello del
  gradino 12 sono 7,3 (senza correzione) e 6,1 ms (con correzione) contro 8,3 del modello dell'app (8,2 nelle sessioni
  del gradino 11); a 2 thread i rapporti sono 0,88–0,91, a 4 thread 0,83–0,85.
- **Il Mac aveva promesso di più.** Sul Mac (xnnrt nativo ARM, 1 thread) `mnv4s_050` era il 17% più veloce del modello
  di oggi; sul telefono in WASM è pari a 1 thread. MobileNetV3-Small minimalistic: −20% sul Mac, −12% sul telefono.
  La velocità int8 si giudica sul telefono.
- **Le varianti `_noclamp` sono ottimiste**: mancano i 12 o 23 nodi di clamp separati che il modello vero eseguirebbe
  (sezione seguente), e calcolano un'altra funzione.
- Rispetto al 14 dicembre: allora il modello leggero a 224 (stessa architettura, altri pesi) faceva 24,1 ms a 1 thread
  con Chrome 158, oggi il modello dell'app 21,6 ms con Chrome 159. Il confronto tra giorni diversi non è una misura.

## Scoperta: tre candidati non si caricano nella build WASM dell'app

`mnv3s_075`, `mnv3s_100` e `lcnet_050` falliscono in tutte le varianti e tutti i thread con
`load returned -3` («preparing the model failed»; l'errore è in `results[].error` dei JSON). Causa:

1. I tre modelli hanno nodi ADD int8 con un operando costante e la **ReLU6 fusa**: è il `relu6(x + 3)` dell'hard-swish,
   scritto come ADD più MUL perché XNNPACK non delega HARD_SWISH in int8. Sono 12 in MobileNetV3-Small 0,75 e 1,0, 23 in
   PP-LCNet 0,5 (contati sui `.tflite`; nessun altro dei modelli misurati ha ADD con attivazione fusa).
2. XNNPACK 585e73e6, la versione dell'app, non fonde un clamp nei nodi binari: `has_clamp()` di `src/subgraph.c` accetta
   solo convoluzioni, deconvoluzioni, depthwise, fully connected e pooling. `xnn_define_binary()` di `src/subgraph/binary.c`
   aggiunge quindi un nodo di clamp separato (`xnn_insert_clamp_node`).
3. In int8 quel nodo chiede la tabella di kernel `xnn_init_s8_clamp_config` (`src/operators/unary-elementwise-nc.c`).
4. La build WASM tiene solo le tabelle usate dai modelli spediti (`patch_xnnpack_trim.py`, `KEEP_CONFIGS`): c'è
   `xnn_init_f32_clamp_config`, non `xnn_init_s8_clamp_config`. La tabella esclusa restituisce NULL, il runtime XNNPACK
   non si crea e il caricamento restituisce -3.

`ref_delegation` e `compare_models` di xnnrt, usati nelle prove sul Mac, non se ne accorgono: sono compilati con
XNNPACK completo. Le varianti `_noclamp` (ReLU6 di quei nodi messa a NONE) si caricano e servono solo a stimare il
tempo. Che cosa serve per eseguire questi modelli nell'app: [`../../docs/backbone_2026-12-21.it.md`](../../docs/backbone_2026-12-21.it.md), §8.

## Imprevisti e misure scartate

Dal rapporto del sotto-agente che ha fatto le misure, salvo dove c'è un file:

- **Chiamata WhatsApp durante la prima `standard_2`** (12:44–12:48 UTC): la pagina è passata in secondo piano
  (`"visible":"hidden"` dalle 12:46:56 in `scartate/standard_2_interrotta_chiamata.txt`) e la misura è stata interrotta
  e scartata; il JSON non esiste, restano il log e le due istantanee della batteria. La `standard_2` valida è stata
  rifatta dalle 13:01.
- **Riconnessione di adb**: il telefono si è ricollegato durante il lavoro; da allora `esegui.sh` rimette da solo porta
  inversa e inoltro ogni 10 s.
- **Un emulatore Android estraneo** era collegato ad adb: per questo gli script fissano `ANDROID_SERIAL`.
- Il telefono era in carica (serviva il cavo): i valori assoluti possono essere un po' pessimisti, come il 14 dicembre.

## File

| File | Contenuto |
|---|---|
| `standard_1.json`, `standard_2.json` | le due sessioni Standard del gradino 11 |
| `g12_standard_1.json`, `g12_standard_2.json` | le due sessioni Standard del gradino 12 |
| `carico_1.json`, `carico_2.json` | prove brevi di caricamento (Quick: 1 giro da 3 fotogrammi, 1 di riscaldamento) prima delle sessioni; mostrano già i tre `load returned -3` |
| `tabella_standard.md`, `tabella_g12.md` | le tabelle come le scrive `strumenti/tabella.py` (punto decimale) |
| `batteria/<sessione>_batteria_{prima,dopo}.txt` | `dumpsys battery` e `dumpsys thermalservice` prima e dopo ogni sessione |
| `scartate/` | la sessione interrotta dalla chiamata: log e batteria |
| `log/` | i log di `leggi_telefono.mjs` per sessione e quello del server (`.txt`: i `.log` sono ignorati da Git) |
| `strumenti/` | `esegui.sh`, `esegui_g12.sh`, `leggi_telefono.mjs`, `tabella.py` |
| `benchmark_page.diff`, `benchmark_page_g12.diff` | le modifiche alla pagina di `document-scanner` per i due kit |
