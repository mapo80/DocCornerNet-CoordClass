# data/: manifesti e preparazione del dataset

Il documento è [`../DATASET.md`](../DATASET.md): cosa sono i manifesti, da dove viene ogni cartella, come si ricostruisce il
dataset di un run, cosa è pubblicato e cosa no.

| file | cosa |
|---|---|
| `manifests/<id>.tsv` | un manifesto per insieme: `name folder sha256 is_negative tl_x tl_y tr_x tr_y br_x br_y bl_x bl_y`, nell'ordine della lista |
| `manifests/index.json` | gli insiemi (file dei nomi e suo SHA-256, righe per cartella, impronta = SHA-256 del manifesto) e le liste di ogni run di `runs/` |
| `sources.json` | la fonte di ogni cartella: Hugging Face al commit fissato, MIDV-Holo dalla fonte, o solo locale |
| `manifest.py` | `write` (manifesti da una copia) e `check` (una copia contro i manifesti) |
| `prepara_dataset.py` | prende ciò che manca dalla fonte, controlla, scrive `prepara_dataset.json` |
| `midvholo/` | il lotto `extra/train_midvholo`: selezione (`holo_select.py`), costruzione (`render.py`, `relcheck.py`, `pack.py`, `verify_batch.py`), ricostruzione dalla fonte (`rebuild.py`), registro del lotto (`batch/`), indice di `images.tar` |
| `superfici/` | il lotto `extra/train_superfici`: superfici vuote ritagliate dagli sfondi delle foto di train (`build.py`, ripetibile) e foto scartate a occhio (`scartate.txt`) |
| `test_prepara_dataset.py` | le prove |
