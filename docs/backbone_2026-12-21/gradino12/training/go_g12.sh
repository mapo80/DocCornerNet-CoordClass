#!/bin/bash
# Sul pod: gradino 12, backbone MobileNetV4-Conv-S 0,5 al posto di MobileNetV2 0,35 (revisione di Astra del 21 dicembre,
# work/gradino9/revisione_astra/turns/20261221-130938-24b2dc/answer.md, sezioni 1, 2 e 4). Un training per macchina.
#   mnv4 -> slim_mnv4s050_stage_s0: ricetta di slim_completo_s0 (BASE e TAIL di go_g9.sh: MODEL=slim, AUGMENT_SIZE=384, BORDER_CROPS=0.25,
#           GRAY=0.15, AUX_MASK, SMALL_DOC_REPEAT=4, FIX_GEOMETRY, rotazione 25, lista crit28_valdocs con VAL_IN_TRAIN, LR_DROPS
#           37,44,51,58,65, 70 epoche, seme 0, cache a 384 px) con BACKBONE=mnv4s (C2, C3, C4 alle uscite degli stadi: 56x56x16,
#           28x28x32, 14x14x48; ReLU di ImageNet; normalizzazione riportata nello stem; FPN 32, SimCC 96, presenza dalla nuova C4;
#           92,95 MMAC, 172.601 pesi) e STEM_NOISE tolto (il rumore è su uno strato di MobileNetV2: train_recipe.sh lo rifiuta con
#           BACKBONE=mnv4s). Niente MIDV-Holo, nessuna distillazione.
# Percorsi attesi sul pod, copiati dal Mac PRIMA del lancio:
#   /workspace/vnext2_mnv4/        il worktree del ramo locale mnv4 (/Volumes/T9/Projects/.tmp/vnext2_mnv4, base vnext2 f906c30, senza .git):
#                                  sostituisce il codice che go_setup.sh clona da GitHub (che non ha il backbone). Contiene i pesi
#                                  ImageNet convertiti da timm: /workspace/vnext2_mnv4/weights/mobilenetv4_conv_small_050_imagenet.weights.h5
#                                  (sha256 e400e8ac..., controllato qui e da model.py prima di caricarli)
#   /workspace/go_setup.sh         come per go_g9.sh e go_g10.sh (work/gradino9/training/go_setup.sh): setup_remote.sh di GitHub (f906c30),
#                                  che prepara il dataset con data/prepara_dataset.py --all-published (DATASET_SETS non impostata): la lista
#                                  crit28_valdocs legge solo cartelle su Hugging Face (train, val, extra/train_handsubst, train_oldsynth,
#                                  train_smallsynth, train_subst, train_synth, val_synth), quindi è fra gli insiemi pubblicati e viene
#                                  scaricata e controllata contro i manifest; il dataset è lo stesso dei training di prima (intero)
# Per esempio, dal Mac, nella cartella di DocCornerNet (porta e ip del pod):
#   rsync -a --exclude .git --exclude __pycache__ -e "ssh -p $PORT" /Volumes/T9/Projects/.tmp/vnext2_mnv4/ root@$IP:/workspace/vnext2_mnv4/
#   scp -P $PORT work/gradino9/training/go_setup.sh work/gradino12/training/go_g12.sh root@$IP:/workspace/
#   ssh -p $PORT root@$IP "cd /workspace && setsid nohup bash go_g12.sh mnv4 > go_g12.out 2>&1 < /dev/null &"
# Stato in /workspace/STATUS: SETUP..., TRAINING <braccio> <ora>, poi DONE <ora> oppure TRAIN FAILED <codice> / NO CODE / NO WEIGHTS /
# CHECK FAILED / CHECK VALDOCS FAILED / braccio sconosciuto (lo strumento di attesa cerca ^DONE). Log in /workspace/train_a.out, run in
# /workspace/runs/<nome>.
cd /workspace
case $1 in
  mnv4) ;;
  *) echo "braccio sconosciuto" > STATUS; exit 1 ;;
esac
bash /workspace/go_setup.sh
grep -q SETUP_DONE /workspace/STATUS || exit 1
source env.sh
CODE=/workspace/vnext2_mnv4
[ -f $CODE/train_fast.py ] && [ -f $CODE/train_recipe.sh ] || { echo "NO CODE" > STATUS; exit 1; }
grep -q "mobilenetv4_conv_small" $CODE/model.py && grep -q "BACKBONE=mnv4s" $CODE/train_recipe.sh || { echo "NO CODE" > STATUS; exit 1; }
WEIGHTS=$CODE/weights/mobilenetv4_conv_small_050_imagenet.weights.h5
[ "$(sha256sum $WEIGHTS 2>/dev/null | cut -d' ' -f1)" = e400e8ac247d78f0afb5558ebea510b9b7a0e5d7a33025b0773745405d12d85d ] \
  || { echo "NO WEIGHTS" > STATUS; exit 1; }
# il codice del worktree al posto di quello clonato (lo stesso ramo vnext2 più il backbone); senza .git: config.json registra lo sha256
# dei sorgenti (run.code.sources_sha256), e commit.txt li elenca
rm -rf DocCornerNet && cp -a $CODE DocCornerNet && rm -rf DocCornerNet/.git
(cd DocCornerNet && echo "worktree mnv4 (base vnext2 f906c30)" > /workspace/commit.txt \
  && sha256sum *.py *.sh weights/*.h5 >> /workspace/commit.txt)
python DocCornerNet/splits/check_crit28.py /workspace/DocCornerDataset /workspace/DocCornerDataset_v2_1_extra > check_crit28.out 2>&1 \
  || { echo "CHECK FAILED" > STATUS; exit 1; }
python DocCornerNet/splits/check_crit28_valdocs.py /workspace/DocCornerDataset /workspace/DocCornerDataset_v2_1_extra > check_valdocs.out 2>&1 \
  || { echo "CHECK VALDOCS FAILED" > STATUS; exit 1; }
BASE=(MODEL=slim AUGMENT_SIZE=384 BORDER_CROPS=0.25 GRAY=0.15 SEED=0 LR_DROPS=37,44,51,58,65 CACHE_DIR=/workspace/cache_384 AUX_MASK=1 SMALL_DOC_REPEAT=4
      TRAIN_LIST=splits/v2_1/crit28_valdocs/train.txt VAL_LIST=splits/v2_1/crit28_valdocs/val.txt VAL_IN_TRAIN=1 FIX_GEOMETRY=1)
TAIL=(--epochs 70 --patience 70 --hard_mining_start 0.22 --rotation_range 25)
NAME=slim_mnv4s050_stage_s0
ENVS=("${BASE[@]}" BACKBONE=mnv4s)
echo "TRAINING $1 $(date -u +%T)" > STATUS
env "${ENVS[@]}" bash DocCornerNet/train_recipe.sh /workspace/DocCornerDataset /workspace/runs $NAME "${TAIL[@]}" > train_a.out 2>&1
rc=$?; echo $rc > rc_a
if [ $rc = 0 ]; then echo "DONE $(date -u +%T)" > STATUS; else echo "TRAIN FAILED $rc" > STATUS; fi
