"""Lato timm (PyTorch, venv isolato) della parità del backbone MobileNetV4-Conv-S 0,5: uscite degli stadi 0, 1, 2, 4
(C2, C3, C4, C5) e logit, sugli ingressi di ingressi.npy (NHWC, normalizzati come li vuole chi li legge).
uso: timm_feature.py <safetensors> <ingressi.npy> <out.npz>"""
import sys
import numpy as np
import torch, timm
from safetensors.torch import load_file
path, inp, out = sys.argv[1:4]
m = timm.create_model("mobilenetv4_conv_small_050", pretrained=False)
m.load_state_dict(load_file(path), strict=True)
m.eval()
feats = {}
for k, i in (("c2", 0), ("c3", 1), ("c4", 2), ("c5", 4)):
    m.blocks[i].register_forward_hook(lambda mod, a, o, k=k: feats.__setitem__(k, o.detach().numpy().transpose(0, 2, 3, 1)))
x = np.load(inp)
with torch.no_grad():
    y = m(torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))).numpy()
np.savez(out, logits=y, **feats)
print("timm", {k: v.shape for k, v in feats.items()}, y.shape, "timm", timm.__version__, "torch", torch.__version__)
