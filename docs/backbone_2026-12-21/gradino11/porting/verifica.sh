#!/bin/bash
# Verifica numerica dei porting: Keras (venv del training) contro timm (venv isolato) sugli stessi ingressi.
source /Volumes/T9/Projects/Personal/DocCornerNet/work/gradino11/backbone/env.sh
O=/Volumes/T9/Projects/.tmp/porting_check; PT=/Volumes/T9/Projects/.tmp/pesi_timm; TP=/Volumes/T9/Projects/.tmp/venv_timm/bin/python
while read -r cos arch file tag; do
  [ -z "$cos" ] && continue
  attendi_memoria; nice -n 10 $PY $W/porting/verifica_keras.py $cos $PT/$file/model.safetensors $O $tag 2>&1 | grep -E "keras|Error" | tail -3
  attendi_memoria; (cd $O && nice -n 10 $TP -I $W/porting/verifica_timm.py $arch $PT/$file/model.safetensors $O $tag 2>&1 | tail -2)
done <<'L'
mnv4s mobilenetv4_conv_small_050 mobilenetv4_conv_small_050.e3000_r224_in1k mnv4s_050
mnv4s mobilenetv4_conv_small mobilenetv4_conv_small.e2400_r224_in1k mnv4s_100
lcnet lcnet_050 lcnet_050.ra2_in1k lcnet_050
lcnet lcnet_075 lcnet_075.ra2_in1k lcnet_075
repghost repghostnet_058 repghostnet_058.in1k repghost_058
repghost repghostnet_080 repghostnet_080.in1k repghost_080
L
