"""Verifica della normalizzazione riportata nello stem (mobilenetv4_conv_small_050): logit Keras con ingresso ImageNet e
stem corretto contro logit Keras originali con ingresso (x - 0,5) / 0,5 dalle stesse foto; e feature C4 all'interno."""
import io, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, tensorflow as tf
tf.config.set_visible_devices([], "GPU")
import keras, st, backbones_timm as BT
t = st.leggi("/Volumes/T9/Projects/.tmp/pesi_timm/mobilenetv4_conv_small_050.e3000_r224_in1k/model.safetensors")
xi = np.load("/Volumes/T9/Projects/.tmp/porting_check/ingressi.npy")[4:]          # foto, normalizzate ImageNet
px = xi * BT.IMAGENET_STD + BT.IMAGENET_MEAN
xt = ((px - 0.5) / 0.5).astype(np.float32)
a = BT.build("mnv4s", keras.Input((224, 224, 3)), t, testa=True); BT.carica(a)
b = BT.build("mnv4s", keras.Input((224, 224, 3)), t, testa=True); BT.carica(b, norm_timm=((0.5,) * 3, (0.5,) * 3))
ya, yb = a.predict(xt, verbose=0), b.predict(xi, verbose=0)
print("logit max|diff|", float(np.abs(ya - yb).max()), "scala", float(np.abs(ya).max()), "top1 uguale", float((ya.argmax(1) == yb.argmax(1)).mean()))
sa = keras.Model(a.input, a.get_layer("mnv4s_bn1").output); sb = keras.Model(b.input, b.get_layer("mnv4s_bn1").output)
fa, fb = np.asarray(sa(xt)), np.asarray(sb(xi))
print("stem+BN interno max|diff|", float(np.abs(fa[:, 1:-1, 1:-1] - fb[:, 1:-1, 1:-1]).max()), "bordo", float(np.abs(fa - fb).max()))
