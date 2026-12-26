#!/usr/bin/env python3
"""H23 G2, confronto. Uso: g2_cfr.py CARTELLA_HF rif.pt esito.json COMANDO_LOGIT...   (il comando scrive i logit F32 su stdout)"""
import json, os, subprocess, sys
import numpy as np, torch
from safetensors import safe_open
d, rif, out, cmd = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
for f in os.listdir(d):
    if f.endswith(".safetensors"):
        s = safe_open(os.path.join(d, f), "pt")
        if "lm_head.weight" in s.keys(): W = s.get_tensor("lm_head.weight").float()
R = torch.load(rif); p = subprocess.Popen(cmd, stdout=subprocess.PIPE); righe = []; K = []; T = []; D = []
for i, h in enumerate(R["h"]):
    n, v = h.shape[0], W.shape[0]; b = p.stdout.read(4 * n * v); assert len(b) == 4 * n * v, "uscita corta"
    l = torch.from_numpy(np.frombuffer(b, np.float32).reshape(n, v).copy()); x = h @ W.T
    P, Q = x.log_softmax(-1), l.log_softmax(-1); k = (P.exp() * (P - Q)).sum(-1); t = (x.argmax(-1) == l.argmax(-1)).float()
    K.append(k); T.append(t); D.append((x - l).abs().max().item())
    righe.append({"i": i, "token": n, "kld": k.mean().item(), "kld_max": k.max().item(), "top1": t.mean().item(), "max_diff": D[-1]}); print(righe[-1], flush=True)
assert p.stdout.read(1) == b"" and p.wait() == 0
K, T = torch.cat(K), torch.cat(T); e = {"posizioni": len(K), "kld_media": K.mean().item(), "kld_mediana": K.median().item(), "kld_max": K.max().item(), "top1": T.mean().item(), "max_diff": max(D)}
e["passa"] = e["top1"] >= 0.99 and e["kld_media"] <= 0.001
json.dump({"esito": e, "domande": righe, "comando": cmd}, open(out, "w"), indent=1); print(json.dumps(e))
