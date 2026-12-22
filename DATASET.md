# Il dataset di ogni training: come ricostruirlo esattamente

Ogni training legge una lista di nomi (`splits/v2_1/...`); da dicembre 2026 ogni lista in uso ha un **manifesto** che dice, per
ogni nome, da quale cartella si legge la riga, l'SHA-256 dei byte dell'immagine e l'etichetta (presenza e otto coordinate). Uno
script, `data/prepara_dataset.py`, prende le cartelle dalla loro fonte a una revisione fissata, le confronta riga per riga con i
manifesti e si ferma alla prima differenza. Così il dataset di qualunque run del registro si rifà da zero, e si sa che è lo stesso.

| file | cosa |
|---|---|
| `data/manifests/<id>.tsv` | il manifesto di un insieme (una lista o una cartella intera), una riga per nome, nell'ordine della lista |
| `data/manifests/index.json` | gli insiemi: file da cui vengono i nomi e suo SHA-256, righe per cartella, **impronta** (SHA-256 del manifesto); e per ogni run di `runs/` le liste che ha letto |
| `data/sources.json` | da dove viene ogni cartella: Hugging Face a un commit, MIDV-Holo dalla fonte, oppure solo copia locale |
| `data/manifest.py` | scrive i manifesti da una copia (`write`) e controlla una copia contro i manifesti (`check`) |
| `data/prepara_dataset.py` | prende ciò che manca dalla fonte, controlla tutto, scrive il rapporto `prepara_dataset.json` |
| `data/midvholo/` | il lotto MIDV-Holo: script di selezione e costruzione, registro del lotto (`batch/`), indice del file sorgente |
| `data/test_prepara_dataset.py` | le prove |

## 1. Il manifesto

Testo separato da tabulazioni, con intestazione:

```
name  folder  sha256  is_negative  tl_x  tl_y  tr_x  tr_y  br_x  br_y  bl_x  bl_y
```

- `folder`: la cartella da cui il training (o il banco) legge la riga: `train`, `val`, `val_synth`, `test`, `test_reviewed` del
  dataset, oppure `extra/<sottocartella>` di `DocCornerDataset_v2_1_extra`. Per una lista di training è la regola di
  `train_fast.read_name_lists`: la prima, nell'ordine `train`, `val`, `validation`, `val_synth` e poi le sottocartelle di
  `--extra_data` in ordine di nome, che ha quel nome (`TRAINING_FOLDERS` in `data/manifest.py`, uguale a `LIST_FOLDERS` di
  `train_fast.py`: lo controlla una prova). Per i set del banco è la cartella che legge `tools/model-eval/evaluate_run.py`
  (`test_clean` e `test_seen` in `test`, `control` in `train`).
- `sha256`: dei byte dell'immagine così come sono nel parquet (colonna `image`, campo `bytes`), non del file parquet: la verifica
  non dipende da come sono scritti i parquet.
- le coordinate: il float32 del parquet scritto come il decimale più corto che si rilegge nello stesso float32 (uguaglianza al
  bit, non a 6 decimali); `nan` dove non c'è documento.
- **impronta** di un insieme: lo SHA-256 del file del manifesto (`manifest_sha256` in `index.json`). Le righe si scrivono in un
  modo solo, quindi dati uguali danno lo stesso file. Un manifesto ritoccato a mano viene rifiutato.

I manifesti sono testo semplice e non compresso apposta: in git si comprimono e condividono le righe uguali (i 22 manifesti, 68 MB su
disco, occupano 4,6 MB nel pacchetto git) e un'etichetta cambiata si vede come una riga di diff.

Insiemi (22) e impronte, al 21 dicembre 2026:

| insieme | righe | impronta | runs del registro che lo leggono |
|---|---:|---|---|
| `v2_1/train` + `v2_1/val` | 27.162 + 2.767 | `34f40e04…`, `e0fc53c0…` | `base_v21`, `gradino1`, `pod_a40_20261212` |
| `v2_1/variants/train_subst_oldsynth_smallsynth` + `v2_1/val` | 38.308 | `d9bfd388…` | `gradino2` (6 run e finali), `gradino6` (quasi tutti) |
| `v2_1/variants/train_subst_oldsynth`, `_tutti`, `_smallsynth_oldsynth2` | 33.240, 34.259, 39.473 | `e5c243f3…`, `4e6d503e…`, `a2293a3a…` | un run ciascuno del gradino 2 |
| `v2_1/variants/train_extra_empty` | 38.707 | `461eb868…` | `gradino6/extra_empty_s0` |
| `v2_1/variants/train_mask_midvhand` | 38.308 | `2b019e16…` | `gradino6/mask_order_midv70_s0` |
| `v2_1/crit28/train` + `v2_1/crit28/val` | 39.137 + 2.759 | `14ee072c…`, `473ad6f1…` | `gradino7` (`mask_order_crit70`), `gradino8` |
| `v2_1/crit28_valdocs/train` + `.../val` | 41.536 + 2.759 | `05526c2b…`, `473ad6f1…` | `gradino8/slim_completo_s0` (il modello dell'app), `gradino9` e seguenti |
| `v2_1/variants/train_midvholo` (+ `crit28_valdocs/val`) | 42.787 | `48f78209…` | il gradino 10 (MIDV-Holo) |
| `v2_1/variants/train_holo_hardneg` (+ `crit28_valdocs/val`) | 43.602 | (`data/manifests/index.json`) | il gradino 13 (negativi reali difficili) |
| `v2_1/variants/train_superfici` (+ `crit28_valdocs/val`) | 44.787 | (`data/manifests/index.json`) | il gradino 18 (superfici vuote, con `BLUR`) |
| `v2_1/test_clean`, `test_seen`, `control`, `control_synth` | 4.686, 1.966, 2.300, 7 | `58cca4f3…`, `240d2e6a…`, `3c63a377…`, `a50bb215…` | i set del banco |
| `folders/train`, `folders/val` | 40.968, 8.645 | `326683c2…`, `704cab24…` | i run `v2_*_a40` del 10 dicembre (cartelle intere, senza liste) |
| `folders/test`, `folders/test_reviewed`, `folders/val_synth` | 6.652, 535, 1.000 | `d98f618a…`, `6d612d19…`, `c4f1098e…` | i set `test` e `test_reviewed` del banco; `val_synth` per `check_v2_1.py` |

L'elenco completo run → insiemi è in `data/manifests/index.json`, voce `runs` (157 run di `runs/`): viene da `run.data.lists` del
`config.json` di ogni run, dove `train_fast.py` registra lo SHA-256 dei file delle liste. `crit28/val.txt` e `crit28_valdocs/val.txt`
hanno gli stessi nomi (stessa impronta). La lista `variants/train_mask_midvhand.txt` era rimasta solo in
`work/gradino6/midv_mano/liste/`: è stata aggiunta in `splits/v2_1/variants/` con lo SHA-256 registrato dal run (`008792dc…`).

## 2. Fonti, licenze, cosa è pubblicato

| cartella | fonte | pubblicata | licenza |
|---|---|---|---|
| `train`, `val`, `val_synth`, `test`, `test_reviewed` | [mapo80/DocCornerDataset](https://huggingface.co/datasets/mapo80/DocCornerDataset) al commit `65fc3ea47a0c933727bee74b42d91b2785ebc1b0` | sì | «other»: raccolta di dataset aperti, ciascuno con la sua licenza (README del dataset, «Data Sources and Licenses») |
| `extra/control_synth`, `train_synth`, `val_synth` | idem, cartella `v2_1_extra/` | sì (anche nel tag `v2.1`) | quelle delle foto da cui sono fatti (`provenance.jsonl`) |
| `extra/train_subst`, `train_oldsynth`, `train_smallsynth`, `train_oldsynth2`, `train_emptysynth`, `train_handsubst` | idem, cartella `v2_1_extra/` (12–14 dicembre) | sì (solo al commit, non nel tag `v2.1`) | idem |
| `extra/train_midvholo` | `ftp://smartengines.com/midv-holo/images.tar`, ricostruita da `data/midvholo/rebuild.py` | **no** (si ricostruisce dalla fonte) | CC BY-SA 2.5 (Smart Engines; volti: Generated Photos) |
| `extra/train_midvhand` | fotogrammi di video MIDV-2019, etichette SAM + LSD (gradino 6) | **no**: solo nella copia locale | da verificare quella di MIDV-2019 prima di pubblicare |
| `extra/train_midvhand_empty`, `extra/train_targetsynth` | gradino 6 | **no**: solo nella copia locale | nessuna lista del registro le legge |
| `extra/train_hardneg` | Open Images V7 (validation e test di Open Images), foto Flickr scaricate da S3 o miniature Flickr (gradino 13, `work/gradino13/hardneg`) | **no**: solo nella copia locale | CC BY 2.0 (autore e URL di ogni foto in `provenance.jsonl`: l'attribuzione va citata se si pubblica) |
| `extra/train_superfici` | 2.000 superfici vuote ritagliate dagli sfondi delle foto di `train_midvholo.txt`, tutte in cartelle pubblicate (gradino 18) | **no**: si rifà con `data/superfici/build.py` | quelle delle foto di origine (`provenance.jsonl`: foto e finestra) |

Il commit fissato è `main` del 14 dicembre 2026: dal tag `v2` (10 dicembre) a quel commit i file di dati del repository Hugging Face
sono stati solo aggiunti, mai cambiati né tolti (controllato commit per commit), quindi ogni run del registro ha scaricato le
stesse cartelle che si scaricano oggi a quel commit. Il 21 dicembre i 77 file parquet del commit sono risultati identici byte per
byte (SHA-256 LFS) a quelli della copia locale `dataset/DocCornerDataset_v2_compact` e `dataset/DocCornerDataset_v2_1_extra` da
cui i manifesti sono stati scritti. Si usa il commit e non un ramo o un'etichetta: un commit non può cambiare.

**MIDV-Holo.** Il lotto (1.251 fotogrammi) non è su Hugging Face: si ricostruisce dal file originale leggendo solo i byte dei
fotogrammi necessari (circa 570 MB invece dei 14 GB di `images.tar`, a intervalli di byte con `curl`; il server FTP li supporta).
`data/midvholo/images_tar_index.tsv.gz` dà posizione e lunghezza di ogni fotogramma nel file; `data/midvholo/batch/` è il registro
del lotto (`provenance.jsonl`: fotogramma sorgente, quadrilatero annotato, dimensioni, conversione dell'etichetta, qualità JPEG;
`names.txt`, `excluded_documents.txt`, `thumbs.tsv.gz`). Ogni immagine si rifà come quando il lotto fu costruito (lato lungo 1280,
Lanczos, JPEG alla qualità derivata dal nome, `optimize`) e l'etichetta si ricalcola dal quadrilatero. Con Pillow 12.1.1 (quella
con cui il lotto fu fatto, ora fissata in `setup_remote.sh`) le immagini escono **identiche byte per byte**, e scritte da
`pack.write_shards` anche i parquet (provato su tutto il lotto per i parquet, su 8 fotogrammi scaricati per le immagini). Con
un'altra Pillow o libjpeg-turbo i byte possono cambiare: allora la verifica è **robusta** e lo dichiara nel rapporto: etichetta
identica (non dipende dall'immagine), stesse dimensioni, e miniatura 32×32 in grigi entro 3 livelli in ogni cella ed entro 0,5 in
media da quella del lotto originale. Misurato: la stessa immagine ridimensionata bicubica e codificata da OpenCV 10 punti di qualità
più in basso sta entro 1 livello (media 0,09); la stessa spostata di 2 pixel dista 12–19 (media 0,9–1,5); il fotogramma successivo
della stessa clip circa 100 (media 7). Le immagini accettate così sono contate in `prepara_dataset.json`
(`folders.extra/train_midvholo.rebuilt.equivalent`).

Da sorgente a lotto la catena completa è in `data/midvholo/` (spostata da `work/gradino10/dati_esterni/src/`, con i percorsi come
argomenti): `tarindex.py` (indice del tar) → `holo_select.py` (scelta dei 1.386 fotogrammi e delle 15 identità di controllo,
seme fisso) → `render.py` → `relcheck.py` (scarta i 135 in relazione con val, control, test_clean, test_seen: `dropped.tsv`) →
`pack.py` → `verify_batch.py`. Rieseguita il 21 dicembre, `holo_select.py` sceglie gli stessi fotogrammi nello stesso ordine e le
stesse identità di controllo; tolti i 135 scartati restano i 1.251 del lotto, nome per nome. `relcheck.py` vuole le impronte
percettive del dataset (`splits/hash_images.py <dataset> hashes.npz`). Per la ricostruzione normale non serve rifare la scelta:
basta `rebuild.py`.

**Cosa servirebbe pubblicare per rendere tutto scaricabile da Hugging Face** (decisione dell'utente):

1. `extra/train_midvholo` in `v2_1_extra/train_midvholo` (149 MB). La licenza CC BY-SA 2.5 chiede attribuzione a Smart Engines (e
   a Generated Photos per i volti) e la stessa licenza per l'opera derivata: va scritto nella scheda del dataset, accanto alla
   licenza «other». Fatto questo, in `data/sources.json` la cartella passa a `{"from": "huggingface", "path": ...}` con il nuovo
   commit, e la ricostruzione dall'FTP resta come seconda via.
2. `extra/train_midvhand` (21 MB) se si vuole rifare `gradino6/mask_order_midv70_s0`, dopo aver controllato la licenza di MIDV-2019.
   Senza, quel solo run (e le sue epoche) non è ricostruibile da fuori.
3. `train_midvhand_empty` e `train_targetsynth` non servono a nessuna lista del registro.
4. Facoltativo: un tag (per esempio `v2.2`) sul commit `65fc3ea4`, solo per leggibilità; i manifesti usano già il commit.

## 3. Comandi

Dal repository (`DocCornerNet`, ramo `vnext2`). Gli insiemi si danno con il loro id (`v2_1/crit28_valdocs/train`) o con il file
della lista (`splits/v2_1/crit28_valdocs/train.txt`).

**Su una macchina GPU** (RunPod e simili): `setup_remote.sh` chiama lo script al posto del vecchio download di tutto `main`.

```bash
bash setup_remote.sh /workspace                       # tutto il dataset pubblicato (ogni insieme con cartelle solo su Hugging Face), verificato
DATASET_SETS="v2_1/variants/train_midvholo v2_1/crit28_valdocs/val" bash setup_remote.sh /workspace   # più MIDV-Holo ricostruito dall'FTP
```

Con `go_setup.sh` (che scarica `setup_remote.sh` da GitHub) basta esportare `DATASET_SETS` prima di lanciarlo. Una differenza
ferma la preparazione e `go_setup.sh` scrive `SETUP FAILED`.

**Il dataset di un run del registro**, dal suo `config.json`:

```bash
python data/prepara_dataset.py --run <runs>/gradino8/slim_completo_s0 --out /workspace
```

**Insiemi scelti**, e la verifica di una copia senza scaricare niente:

```bash
python data/prepara_dataset.py v2_1/crit28_valdocs/train v2_1/crit28_valdocs/val v2_1/test_clean v2_1/control --out /workspace
python data/prepara_dataset.py v2_1/variants/train_midvholo --dataset <...>/DocCornerDataset_v2_compact \
    --extra <...>/DocCornerDataset_v2_1_extra --check-only
python data/manifest.py check <dataset> <extra>                 # tutti i 22 insiemi contro una copia completa
```

Poi il training, come sempre: `TRAIN_LIST=... VAL_LIST=... bash train_recipe.sh /workspace/DocCornerDataset /workspace/runs <nome>`
(`EXTRA_DATA` è `DocCornerDataset_v2_1_extra` accanto al dataset). Lo script lascia `<out>/DocCornerDataset` (con `README.md`,
`dataset_info.json`, `provenance.jsonl` della radice) e `<out>/DocCornerDataset_v2_1_extra`, e il rapporto
`<out>/prepara_dataset.json`: insiemi con righe e impronta, cartelle con fonte e azione (scaricata, ricostruita, già presente),
per MIDV-Holo quante immagini identiche e quante equivalenti, versioni di Python, Pillow e pyarrow.

Cosa controlla (`manifest.check`), fermandosi alla prima differenza con nome, cartella e campo:

- il file della lista è quello da cui il manifesto fu scritto (nomi, ordine, SHA-256) e il manifesto è quello di `index.json`;
- ogni nome è una riga della sua cartella con gli stessi byte d'immagine, la stessa presenza e le stesse coordinate al bit;
- un nome presente due volte nella sua cartella ha due righe uguali;
- per le liste di training, nessuna cartella letta prima della sua ha lo stesso nome con un contenuto diverso.

Tempi sul Mac (copia locale su T9): scrittura di tutti i manifesti o verifica di tutti gli insiemi circa 30 s, un processo,
fino a 1 GB di memoria (le righe di tutte le cartelle lette restano in memoria, senza le immagini).

**Una lista nuova**: aggiungerla a `SETS` in `data/manifest.py`, poi
`python data/manifest.py write <dataset> <extra> --only <id> --runs <runs>` e committare manifesto e `index.json` insieme alla
lista. **Un lotto nuovo** in `DocCornerDataset_v2_1_extra`: una voce in `data/sources.json` (pubblicato su Hugging Face con il
nuovo commit, oppure ricostruibile dalla fonte con il suo script, oppure `local` finché non lo è).

## 4. Prove

```bash
python data/test_prepara_dataset.py --dataset <dataset> --extra <extra> --midvholo-ann <markup e metadata di MIDV-Holo> --scratch <dir>
```

| prova | cosa |
|---|---|
| `rules` | le cartelle lette dalle liste sono quelle di `train_fast.LIST_FOLDERS`; ogni coordinata scritta si rilegge al bit |
| `tiny` | su un dataset minuscolo generato: la copia da cui il manifesto è scritto passa; sono rifiutati, ciascuno con il suo nome, byte d'immagine diversi, una coordinata spostata di un passo di float32, la presenza invertita, una riga mancante, lo stesso nome in una cartella letta prima con altro contenuto, una lista cambiata dopo il manifesto, un manifesto ritoccato |
| `local` | i manifesti contro la copia locale, sulle cartelle piccole (54.470 righe di 14 insiemi) |
| `midvholo` | 8 fotogrammi ricostruiti dall'FTP sono quelli del lotto; la tolleranza accetta un'altra codifica e rifiuta 2 pixel di spostamento e il fotogramma successivo; un'etichetta cambiata nel registro viene rifiutata |
| `select` | `holo_select.py` rifà la stessa scelta e le stesse identità di controllo |
| `prepare` | da zero in una cartella vuota: `control_synth` da Hugging Face al commit fissato e 8 fotogrammi di MIDV-Holo dall'FTP, controllati; una seconda esecuzione non scarica niente |

Esito del 21 dicembre 2026: tutte verdi (23 controlli, 22 s). Con il controllo dei byte d'immagine disattivato apposta la prova
`tiny` diventa rossa su «byte d'immagine diversi» (rosso → verde); su una copia reale di `control_synth` con una coordinata
cambiata di 0,001 lo script si ferma con `DIFFERENCE: v2_1/control_synth: ctrlsynthdoc_000002.jpg (extra/control_synth): tl_x
0.036259 instead of 0.035259`. Verifica completa dei 22 insiemi contro la copia locale: tutti uguali (circa 30 s). La prova da
Hugging Face e dall'FTP è fatta su un sottoinsieme piccolo (7 righe di `control_synth`, 5 MB di file della radice, 8 fotogrammi);
il download completo (7 GB da Hugging Face, 570 MB dall'FTP) non è stato rifatto: lo fa `setup_remote.sh` al prossimo training.

## 5. Cosa non è ricostruibile oggi

- `gradino6/mask_order_midv70_s0` (e le sue 2 epoche): legge `extra/train_midvhand`, che è solo nella copia locale. Lo script si
  ferma e dice quale cartella copiare.
- `v5_transfer256_sourcebalance_pretrain` e i training precedenti al dataset v2: leggevano il vecchio `DocCornerDataset` locale
  (versione 1), senza liste né registrazione dei dati nel `config.json`. Non hanno manifesto.
- Il set `foto_lontano` del banco e il set inclinato (`tilted.py`, generato da `test_reviewed`) non sono liste di questo
  repository: il primo sta in `dataset/foto_lontano/v1`, il secondo si rigenera.
- L'insieme di calibrazione int8 ha già la sua ricostruzione verificata: `splits/make_calibration.py` (`splits/v2_1/calibration/`).
