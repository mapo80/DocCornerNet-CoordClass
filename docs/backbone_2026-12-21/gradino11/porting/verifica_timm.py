"""Lato timm (PyTorch) della verifica: stesso ingresso, stesso file di pesi (safetensors, caricato da safetensors).
uso: verifica_timm.py <architettura timm> <safetensors> <out_dir> <tag>"""
import os, sys
import numpy as np
import torch, timm
from safetensors.torch import load_file
arch, path, out, tag = sys.argv[1:5]
m = timm.create_model(arch, pretrained=False)
m.load_state_dict(load_file(path), strict=True)
m.eval()
x = np.load(os.path.join(out, "ingressi.npy"))
with torch.no_grad():
    y = m(torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))).numpy()
np.savez(os.path.join(out, f"{tag}_timm.npz"), logits=y)
print(tag, "timm", y.shape, "parametri", sum(p.numel() for p in m.parameters()))
