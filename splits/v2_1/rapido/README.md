# Banco rapido: sottoinsiemi fissi di test_clean e val (split v2.1)

**Scopo.** Smistare in pochi minuti i candidati del modello degli angoli (un solo export int8, banco su ~2.600
immagini) invece dei 35–40 minuti della valutazione completa. Il banco completo (`test_clean`, `val`, export con e
senza correzione del bias, float) resta per i finalisti. Uso: `work/rapido/valuta_rapida.sh <run> [epoca]`;
negli strumenti: gli insiemi `test_rapido` e `val_rapido` di `tools/model-eval/evaluate_run.py` (misurati solo se
nominati in `ONLY_SETS`) e di `work/gradino8/insegnante/eval_float.py --sets`.

Generati da `work/rapido/seleziona.py` (`test_rapido_vuote.txt` è il complemento delle scene vuote di test_rapido; con
la sua aggiunta le altre liste e `pesi.tsv` sono rimasti identici byte per byte) (seme fisso **20261221**; rigenerarli dà gli stessi file byte per byte, finché
non cambiano le predizioni salvate da cui si leggono disaccordo e scene vuote difficili, elencate in `conteggi.json`).
Le immagini delle tre liste sono copiate, identiche, in `dataset/DocCornerDataset_v2_1_rapido` (`work/rapido/compatta.py`, verificate byte per byte contro dataset e manifest): il banco legge da lì invece di scorrere le cartelle
intere (val_rapido pesca da `train`, 4,3 GB); con `test_rapido_vuote` la copia è di 394 MB. Rigenerare le liste richiede di rifare la copia (`compatta.py`; con la
copia vecchia il banco si ferma su un nome mancante) e rende inutilizzabile il riferimento salvato
(`work/rapido/riferimento`): va cancellato, si ricalcola al primo uso.

| file | contenuto |
|---|---|
| `test_rapido.txt` | 1.820 immagini di `test_clean.txt`: 1.520 documenti e 300 scene vuote (test_clean: 3.900 e 786) |
| `test_rapido_vuote.txt` | le altre 486 scene vuote di `test_clean.txt` (aggiunta del 21/12, su indicazione di Astra): con `test_rapido`, tutte le 786 |
| `val_rapido.txt` | 764 immagini di `val.txt`: le 352 scene vuote (tutte) e 412 documenti |
| `pesi.tsv` | per ogni documento di `test_rapido`: strato e peso N(strato in test_clean) / n(strato in test_rapido) |
| `conteggi.json` | conteggi per strato e cartelle di predizioni usate |

## Criteri

Sempre per **gruppi interi** (`../../relations/groups.tsv`; in test_clean al più 4 immagini per gruppo, in val fino a
10): un gruppo toccato entra con tutti i suoi membri dell'elenco, per cui i conteggi superano di poco i bersagli.

**test_rapido, documenti**

- **Tutti i piccoli** (area < 10%, fasce < 5% e 5–10%): i 336 piccoli critici H (sorgenti idcard_final_polygon,
  card_corner, card_4_class, come `protocollo.py`) e i 116 altri piccoli. H e «altri» sono quelli del banco completo.
- **1.000 documenti ≥ 10%** (1.068 con i gruppi completati) in 12 strati: fascia d'area (10–20%, 20–40%, ≥ 40%) ×
  classe di **disaccordo** tra modelli (scarto max − min della IoU e2e alla soglia da val: d0 < 0,02, d1 0,02–0,10,
  d2 0,10–0,50, d3 ≥ 0,50), misurato sulle predizioni int8 salvate di 25 modelli di gradino 8 (architetture diverse:
  a05, f48, bordo, crit70, 384…; **esclusi** slim_completo_s0 e i modelli di gradino 9 su cui il banco si valida).
  Allocazione di Neyman (n_h ∝ N_h × dev. std. dello scarto, almeno 0,05; al più N_h): si campiona di più dove i
  modelli si separano, e i pesi lo correggono. Dentro ogni strato: proporzionale per sorgente (resto più grande),
  sorteggio a seme fisso. Sorgenti presenti: 48 su 51.

| strato | rapido / test_clean | peso |
|---|---:|---:|
| H | 336 / 336 | 1 |
| altri piccoli | 116 / 116 | 1 |
| L 10–20% d0 · d1 · d2 · d3 | 30/134 · 56/243 · 101/222 · 74/119 | 4,47 · 4,34 · 2,20 · 1,61 |
| L 20–40% d0 · d1 · d2 · d3 | 88/411 · 91/412 · 152/363 · 76/114 | 4,67 · 4,53 · 2,39 · 1,50 |
| L ≥ 40% d0 · d1 · d2 · d3 | 117/555 · 99/473 · 143/339 · 41/63 | 4,74 · 4,78 · 2,37 · 1,54 |

Con 550 documenti ≥ 10% ad allocazione proporzionale (la prima versione) l'errore quadratico medio delle differenze
pesate E e L contro il banco completo era ~0,004; con 1.000 e Neyman ~0,002 (`work/rapido/simula.py`, 60 semi, 6
modelli), per ~470 immagini in più, cioè ~7 s di banco.

**test_rapido, scene vuote (300)**: le 30 con il logit di presenza più alto per ognuno dei 53 modelli int8 con
predizioni salvate (`work/gradino8/valutazioni/*/pred`, `work/gradino9/valutazioni/*/pred`): 117 scene, che
comprendono i 39 falsi alla soglia da val di qualcuno di quei modelli e i falsi dei livelli di Q (≤ 5, 8, 10 falsi su
test); poi 183 a sorte tra le altre 669.

**val_rapido**

- Tutte le 352 scene vuote di val: la soglia da val (al più 3 falsi) è identica a quella del banco completo.
- ~400 documenti: 263 gruppi sorteggiati per fascia d'area (piccoli < 10%, 10–20%, 20–40%, ≥ 40%) e sorgente del loro
  primo documento, completati: 412 documenti. Non entrano nella soglia: servono solo da controllo (IoU su val).

## Cosa misura e limiti

- **H, altri**: gli stessi documenti e la stessa soglia del banco completo (con la catena rapida: soglia applicata al
  logit, non incorporata nel modello).
- **E, Q, G, L** del sottoinsieme sono medie dove i piccoli e i documenti difficili pesano molto più che in
  test_clean: per il test_clean completo valgono le **stime pesate** (`pesi.tsv`) di `work/rapido/tabella_rapida.py`.
- **Falsi e Q**: con `test_rapido_vuote` il banco rapido vede tutte le 786 scene vuote di test_clean: i falsi (a ogni
  soglia) e le soglie di Q sono esattamente quelli del banco completo, anche per un modello che sbagli su scene vuote
  mai difficili per i precedenti. Le stime pesate dei documenti non cambiano (le scene vuote non entrano nelle IoU).
- Differenze di E e L sotto ~0,005 non sono affidabili (validazione in `work/rapido/VALIDAZIONE.md`).
