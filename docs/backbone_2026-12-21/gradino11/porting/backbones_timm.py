"""Backbone di timm riscritti in Keras 3 (TF 2.17) con i pesi ImageNet presi dai file safetensors di timm.

Solo strati che la catena attuale già esporta in int8 e che xnnrt delega: Conv2D, DepthwiseConv2D, BatchNormalization,
ReLU (fusa), Add, Multiply, ZeroPadding2D; l'hard-swish di LCNet e l'hard-sigmoid dell'SE di RepGhost sono scritti
come x * relu6(x + 3) * 0.1666667 e relu6(x + 3) * 0.1666667 (ADD con ReLU6 fusa + MUL: il trucco che model.py usa già
per MobileNetV3, perché l'HARD_SWISH int8 non è delegato).

L'architettura si ricava dai nomi e dalle forme dei tensori del file (nessun codice di timm viene eseguito); i passi
2 sono quelli di timm (primo blocco degli stadi che riducono). Il padding dei passi 2 è quello simmetrico di PyTorch
(timm pad_type ''), scritto come ZeroPadding2D + 'valid': con lo 'same' di TF il risultato si sposterebbe di mezzo
pixel e i pesi non sarebbero più quelli. BN con eps 1e-5 (PyTorch).

    build(nome, inp, pesi=None, testa=False) -> keras.Model
        nome: 'mnv4s' (mobilenetv4_conv_small*), 'lcnet', 'repghost'
        pesi: dizionario {nome timm: array} (st.leggi) o None (pesi casuali, architettura da `forme`)
        testa: con la testa di classificazione ImageNet (per la verifica numerica contro timm)
"""
import re

import keras
import numpy as np
from keras import layers

EPS = 1e-5


class _P:
    """Costruttore: crea gli strati e registra come riempirli dai tensori di timm."""

    def __init__(self, t, prefix):
        self.t = t          # dict nome -> array (o forme)
        self.prefix = prefix
        self.assegna = []   # (layer keras, funzione che restituisce la lista dei pesi)

    def shape(self, k):
        v = self.t[k]
        return tuple(v.shape) if hasattr(v, "shape") else tuple(v)

    def has(self, k):
        return k in self.t

    def pad(self, x, k, s, name):
        if s == 1:
            return x, "same"
        p = (k - 1) // 2
        return layers.ZeroPadding2D(((p, p), (p, p)), name=name + "_pad")(x), "valid"

    def conv(self, x, key, stride=1, name=None, bias_key=None):
        """Conv o depthwise di timm `key` (.weight [out, in/g, kh, kw])."""
        o, i, kh, kw = self.shape(key + ".weight")
        cin = x.shape[-1]
        name = name or self.prefix + key.replace(".", "_")
        x, padding = self.pad(x, kh, stride, name)
        use_bias = bias_key is not None and self.has(bias_key)
        if i == 1 and o == cin and cin > 1:
            lay = layers.DepthwiseConv2D(kh, strides=stride, padding=padding, use_bias=use_bias, name=name)
            self.assegna.append((lay, lambda key=key: [np.transpose(self.t[key + ".weight"], (2, 3, 0, 1))]
                                 + ([self.t[bias_key]] if use_bias else [])))
        else:
            lay = layers.Conv2D(o, kh, strides=stride, padding=padding, use_bias=use_bias, name=name)
            self.assegna.append((lay, lambda key=key: [np.transpose(self.t[key + ".weight"], (2, 3, 1, 0))]
                                 + ([self.t[bias_key]] if use_bias else [])))
        return lay(x)

    def bn(self, x, key, name=None):
        name = name or self.prefix + key.replace(".", "_")
        lay = layers.BatchNormalization(epsilon=EPS, momentum=0.99, name=name)
        self.assegna.append((lay, lambda key=key: [self.t[key + ".weight"], self.t[key + ".bias"],
                                                   self.t[key + ".running_mean"], self.t[key + ".running_var"]]))
        return lay(x)

    def carica(self):
        for lay, f in self.assegna:
            lay.set_weights([np.asarray(w, np.float32) for w in f()])


RELU_MAX = None   # 6.0: ReLU6 al posto della ReLU (attivazioni limitate, per l'int8); None: la ReLU di timm


def relu(x, name):
    return layers.ReLU(max_value=RELU_MAX, name=name)(x)


def relu6(x, name):
    return layers.ReLU(6.0, name=name)(x)


def hard_sigmoid(x, name):
    # relu6(x + 3) / 6 senza HARD_SWISH né divisioni: ADD (ReLU6 fusa) + MUL
    return layers.ReLU(6.0, name=name + "_relu6")(x + 3.0) * 0.1666667


def hard_swish(x, name):
    # un Multiply (strato): l'ultimo strato a ogni scala è l'uscita dell'hard-swish, quella che _get_feature_layers sceglie
    return layers.Multiply(name=name + "_mul")([x, hard_sigmoid(x, name)])


def _indici(t, pat):
    out = set()
    for k in t:
        m = re.match(pat, k)
        if m:
            out.add(tuple(int(g) for g in m.groups()))
    return sorted(out)


# ------------------------------------------------------------------------------------------------ MobileNetV4-Conv-S
def _mnv4(P, x, testa):
    x = P.conv(x, "conv_stem", 2)
    x = relu(P.bn(x, "bn1"), "mnv4_stem_relu")
    stages = sorted({i for (i, _) in _indici(P.t, r"blocks\.(\d+)\.(\d+)\.")})
    for i in stages:
        for (si, j) in [b for b in _indici(P.t, r"blocks\.(\d+)\.(\d+)\.") if b[0] == i]:
            b = f"blocks.{i}.{j}"
            s = 2 if (j == 0 and i < 4) else 1      # timm: s2 nel primo blocco degli stadi 0-3
            if P.has(b + ".conv.weight"):           # ConvBnAct ('cn')
                x = P.conv(x, b + ".conv", s)
                x = relu(P.bn(x, b + ".bn1"), P.prefix + b.replace(".", "_") + "_relu")
                continue
            sc = x
            mid = P.has(b + ".dw_mid.conv.weight")
            if P.has(b + ".dw_start.conv.weight"):  # dw iniziale senza attivazione; il passo va qui solo senza dw_mid
                x = P.conv(x, b + ".dw_start.conv", 1 if mid else s)
                x = P.bn(x, b + ".dw_start.bn")
            x = P.conv(x, b + ".pw_exp.conv")
            x = relu(P.bn(x, b + ".pw_exp.bn"), P.prefix + b.replace(".", "_") + "_exp_relu")
            if mid:
                x = P.conv(x, b + ".dw_mid.conv", s)
                x = relu(P.bn(x, b + ".dw_mid.bn"), P.prefix + b.replace(".", "_") + "_mid_relu")
            x = P.conv(x, b + ".pw_proj.conv")
            x = P.bn(x, b + ".pw_proj.bn")
            if s == 1 and sc.shape[-1] == x.shape[-1]:
                x = layers.Add(name=P.prefix + b.replace(".", "_") + "_add")([sc, x])
    if testa:
        x = layers.GlobalAveragePooling2D(keepdims=True, name="mnv4_gap")(x)
        x = P.conv(x, "conv_head")
        x = relu(P.bn(x, "norm_head"), "mnv4_head_relu")
    return x


# ---------------------------------------------------------------------------------------------------------- LCNet
def _lcnet(P, x, testa):
    x = P.conv(x, "conv_stem", 2)
    x = hard_swish(P.bn(x, "bn1"), "lcnet_stem_hs")
    strides = {1: 2, 2: 2, 3: 2, 5: 2}             # primo blocco degli stadi 1, 2, 3, 5
    for (i, j) in _indici(P.t, r"blocks\.(\d+)\.(\d+)\."):
        b = f"blocks.{i}.{j}"
        s = strides.get(i, 1) if j == 0 else 1
        n = P.prefix + b.replace(".", "_")
        x = P.conv(x, b + ".conv_dw", s)
        x = hard_swish(P.bn(x, b + ".bn1"), n + "_dw_hs")
        if P.has(b + ".se.conv_reduce.weight"):
            g = layers.GlobalAveragePooling2D(keepdims=True, name=n + "_se_gap")(x)
            g = P.conv(g, b + ".se.conv_reduce", bias_key=b + ".se.conv_reduce.bias")
            g = relu(g, n + "_se_relu")
            g = P.conv(g, b + ".se.conv_expand", bias_key=b + ".se.conv_expand.bias")
            x = layers.Multiply(name=n + "_se_mul")([x, hard_sigmoid(g, n + "_se_hsig")])
        x = P.conv(x, b + ".conv_pw")
        x = hard_swish(P.bn(x, b + ".bn2"), n + "_pw_hs")
    if testa:
        x = layers.GlobalAveragePooling2D(keepdims=True, name="lcnet_gap")(x)
        x = P.conv(x, "conv_head", bias_key="conv_head.bias")
        x = hard_swish(x, "lcnet_head_hs")
    return x


# ------------------------------------------------------------------------------------------------------- RepGhost
def _fuse_rep(P, base):
    """cheap_operation (dw + BN) + fusion_bn (BN sull'identità) -> una dw con bias, come RepGhostModule.reparameterize."""
    w = P.t[base + ".cheap_operation.0.weight"]           # [C, 1, k, k]
    def bnab(k):
        g, b, m, v = (P.t[k + s] for s in (".weight", ".bias", ".running_mean", ".running_var"))
        a = g / np.sqrt(v + EPS)
        return a, b - m * a
    a, c = bnab(base + ".cheap_operation.1")
    wk = w * a[:, None, None, None]
    bias = c.copy()
    k = w.shape[-1]
    for f in range(4):
        kf = base + f".fusion_bn.{f}"
        if kf + ".weight" not in P.t:
            continue
        a2, c2 = bnab(kf)
        wk[:, 0, k // 2, k // 2] += a2
        bias += c2
    return np.transpose(wk, (2, 3, 0, 1)), bias


def _rg_module(P, x, base, act, name):
    x = P.conv(x, base + ".primary_conv.0")
    x = P.bn(x, base + ".primary_conv.1")
    if act:
        x = relu(x, name + "_prim_relu")
    k = P.shape(base + ".cheap_operation.0.weight")[-1]
    lay = layers.DepthwiseConv2D(k, padding="same", use_bias=True, name=name + "_cheap")
    P.assegna.append((lay, lambda base=base: list(_fuse_rep(P, base))))
    x = lay(x)
    if act:
        x = relu(x, name + "_relu")
    return x


def _repghost(P, x, testa):
    x = P.conv(x, "conv_stem", 2)
    x = relu(P.bn(x, "bn1"), "rg_stem_relu")
    for (i, j) in _indici(P.t, r"blocks\.(\d+)\.(\d+)\."):
        b = f"blocks.{i}.{j}"
        n = P.prefix + b.replace(".", "_")
        if P.has(b + ".conv.weight"):                    # ultimo blocco: ConvBnAct 1x1
            x = P.conv(x, b + ".conv")
            x = relu(P.bn(x, b + ".bn1"), n + "_relu")
            continue
        sc = x
        y = _rg_module(P, x, b + ".ghost1", True, n + "_g1")
        s = 1
        if P.has(b + ".conv_dw.weight"):
            s = 2
            y = P.conv(y, b + ".conv_dw", 2)
            y = P.bn(y, b + ".bn_dw")
        if P.has(b + ".se.conv_reduce.weight"):
            g = layers.GlobalAveragePooling2D(keepdims=True, name=n + "_se_gap")(y)
            g = P.conv(g, b + ".se.conv_reduce", bias_key=b + ".se.conv_reduce.bias")
            g = relu(g, n + "_se_relu")
            g = P.conv(g, b + ".se.conv_expand", bias_key=b + ".se.conv_expand.bias")
            y = layers.Multiply(name=n + "_se_mul")([y, hard_sigmoid(g, n + "_se_hsig")])
        y = _rg_module(P, y, b + ".ghost2", False, n + "_g2")
        if P.has(b + ".shortcut.0.weight"):
            sc = P.conv(sc, b + ".shortcut.0", s)
            sc = P.bn(sc, b + ".shortcut.1")
            sc = P.conv(sc, b + ".shortcut.2")
            sc = P.bn(sc, b + ".shortcut.3")
        x = layers.Add(name=n + "_add")([sc, y])
    if testa:
        x = layers.GlobalAveragePooling2D(keepdims=True, name="rg_gap")(x)
        x = P.conv(x, "conv_head", bias_key="conv_head.bias")
        x = relu(x, "rg_head_relu")
    return x


_COSTRUTTORI = {"mnv4s": _mnv4, "lcnet": _lcnet, "repghost": _repghost}


def build(nome, inp, pesi, testa=False):
    """pesi: dict dei tensori timm (anche solo per le forme, quando i valori non servono)."""
    P = _P(pesi, prefix=nome + "_")
    x = _COSTRUTTORI[nome](P, inp, testa)
    if testa:
        x = layers.Flatten(name=nome + "_flat")(x)
        lay = layers.Dense(1000, name=nome + "_classifier")
        P.assegna.append((lay, lambda: [P.t["classifier.weight"].T, P.t["classifier.bias"]]))
        x = lay(x)
    m = keras.Model(inp, x, name=nome)
    m._porting = P
    return m


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def carica(m, norm_timm=None):
    """norm_timm=(mean, std) della rete di timm quando non è quella ImageNet (mobilenetv4_conv_small_050: 0,5 e 0,5):
    la normalizzazione si riporta nella conv dello stem e nella sua BN, così la rete riceve l'ingresso ImageNet della
    nostra catena e calcola le stesse feature (esatto all'interno; ai bordi lo zero del padding non è lo stesso zero)."""
    m._porting.carica()
    if norm_timm is None:
        return
    mean_t, std_t = (np.asarray(v, np.float32) for v in norm_timm)
    a = IMAGENET_STD / std_t                    # x_timm = a * x_nostro + c
    c = (IMAGENET_MEAN - mean_t) / std_t
    stem = [l for l in m.layers if l.name.endswith("conv_stem")][0]
    bn = [l for l in m.layers if l.name.endswith("_bn1") and not "blocks" in l.name][0]
    (w,) = stem.get_weights()                   # [kh, kw, 3, out], senza bias
    k = np.einsum("hwio,i->o", w, c)            # costante aggiunta da c a ogni uscita
    stem.set_weights([w * a[None, None, :, None]])
    g, b, mu, var = bn.get_weights()
    bn.set_weights([g, b, mu - k, var])
