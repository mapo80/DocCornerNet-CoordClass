"""Prova di un backbone: costruisce il modello `slim` (stessa mini-FPN, testa SimCC, presenza) con il backbone
candidato, conta MAC e pesi per blocco e scrive una cartella di run (config.json + best_model.weights.h5) che
`codice/export_recipe.sh` esporta in int8 con la catena dell'app.

uso: prova.py <candidato> <cartella_run> [--pesi imagenet|none|<file .weights.h5 del solo backbone>]
     prova.py --elenco

Il config è quello di runs/gradino8/slim_completo_s0 con il backbone sostituito (stem_noise 0 fuori da MobileNetV2).
La testa ha pesi casuali: la prova misura grafo, MAC, delega e tempo, non la qualità.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "codice"))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

tf.config.set_visible_devices([], "GPU")
import model as VM  # noqa: E402

RIF = "/Volumes/T9/Projects/Personal/DocCornerNet/runs/gradino8/slim_completo_s0/config.json"

CANDIDATI = {
    "rif_mnv2_035": dict(backbone="mobilenetv2", alpha=0.35),
    "mnv2_050": dict(backbone="mobilenetv2", alpha=0.5, stem_noise=0.0),
    "mnv3s_min_100": dict(backbone="mobilenetv3_small", alpha=1.0, backbone_minimalistic=True, stem_noise=0.0),
    "mnv3s_075": dict(backbone="mobilenetv3_small", alpha=0.75, stem_noise=0.0),
    "mnv3s_100": dict(backbone="mobilenetv3_small", alpha=1.0, stem_noise=0.0),
    "mnv4s_050": dict(backbone="mobilenetv4_conv_small", alpha=0.5, stem_noise=0.0),
    "mnv4s_100": dict(backbone="mobilenetv4_conv_small", alpha=1.0, stem_noise=0.0),
    "lcnet_050": dict(backbone="lcnet", alpha=0.5, stem_noise=0.0),
    "lcnet_075": dict(backbone="lcnet", alpha=0.75, stem_noise=0.0),
    "repghost_058": dict(backbone="repghost", alpha=0.58, stem_noise=0.0),
    "repghost_080": dict(backbone="repghost", alpha=0.8, stem_noise=0.0),
    "mnv4s_050_relu6": dict(backbone="mobilenetv4_conv_small_relu6", alpha=0.5, stem_noise=0.0),
    "repghost_058_relu6": dict(backbone="repghost_relu6", alpha=0.58, stem_noise=0.0),
}


def macs(m):
    """Come work/gradino9/contesto_globale/mac.py: posizioni d'uscita x elementi del kernel, per blocco."""
    out, parts, pesi = 0, {}, {}
    for layer in m.layers:
        if isinstance(layer, tf.keras.Model):
            sub, sp, sw = macs(layer)
            out += sub
            for k, v in sp.items():
                parts[k] = parts.get(k, 0) + v
            for k, v in sw.items():
                pesi[k] = pesi.get(k, 0) + v
            continue
        name = layer.name
        blk = ("simcc" if name.startswith(("simcc", "global")) else "fpn" if name.startswith("fpn")
               else "presenza" if name.startswith("score") else "backbone")
        pesi[blk] = pesi.get(blk, 0) + int(sum(np.prod(w.shape) for w in layer.weights))
        ks = [w for w in layer.weights if "kernel" in w.name]
        if not ks:
            continue
        shp = layer.output.shape
        pos = int(np.prod([d for d in shp[1:-1]])) if len(shp) > 2 else 1
        n = sum(pos * int(np.prod(w.shape)) for w in ks)
        parts[blk] = parts.get(blk, 0) + n
        out += n
    return out, parts, pesi


def kwargs(cfg):
    import inspect
    keys = inspect.signature(VM.create_model).parameters
    kw = {k: cfg[k] for k in keys if k in cfg}
    kw["aux_mask"] = bool(cfg.get("aux_mask", False))
    return kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidato", nargs="?")
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--pesi", default="imagenet")
    ap.add_argument("--elenco", action="store_true")
    a = ap.parse_args()
    if a.elenco:
        print("\n".join(CANDIDATI))
        return
    cfg = json.load(open(RIF))
    cfg.pop("run", None)
    cfg.update(CANDIDATI[a.candidato])
    cfg["experiment_name"] = a.candidato
    cfg["init_weights"] = None
    pesi = a.pesi
    cfg["backbone_weights"] = None if pesi == "none" else pesi
    kw = kwargs(cfg)
    m = VM.create_model(**kw)
    # il modello d'inferenza (senza ramo maschera) per i MAC
    inf = VM.create_inference_model(m)
    tot, parts, pw = macs(inf)
    rec = {"candidato": a.candidato, "pesi_backbone": pesi, "macs": tot, "macs_parti": parts,
           "pesi_parti": pw, "pesi_totali": int(inf.count_params())}
    print(json.dumps(rec))
    if a.run_dir:
        os.makedirs(a.run_dir, exist_ok=True)
        cfg["backbone_weights"] = "imagenet" if pesi != "none" else None
        json.dump(cfg, open(os.path.join(a.run_dir, "config.json"), "w"), indent=2)
        m.save_weights(os.path.join(a.run_dir, "best_model.weights.h5"))
        json.dump(rec, open(os.path.join(a.run_dir, "mac.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
