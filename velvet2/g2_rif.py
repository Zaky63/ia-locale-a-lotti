#!/usr/bin/env python3
"""H23 G2, riferimento: il codice di Almawave in F32, uno strato alla volta. Uso: g2_rif.py CARTELLA_HF ids.txt uscita.pt"""
import json, os, sys, time
if os.environ.get("PYLIB"): sys.path.insert(0, os.environ["PYLIB"])
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module
d, fi, fo = sys.argv[1:4]
ids = [list(map(int, l.split())) for l in open(fi) if l.strip()]
cfg = AutoConfig.from_pretrained(d, trust_remote_code=True); cfg._attn_implementation = "sdpa"
G = lambda n: get_class_from_dynamic_module("modeling_velvet_moe." + n, d)
Layer, Rot, Norm = G("VelvetMoeDecoderLayer"), G("VelvetMoeRotaryEmbedding"), G("VelvetMoeRMSNorm")
idx = os.path.join(d, "model.safetensors.index.json")
sf = [f for f in os.listdir(d) if f.endswith(".safetensors")]
H = {f: safe_open(os.path.join(d, f), "pt") for f in sf}
dove = {k: f for f in sf for k in H[f].keys()}
def leggi(pref):
    r = {k[len(pref):]: H[dove[k]].get_tensor(k).float() for k in dove if k.startswith(pref)}
    assert r, pref; return r
torch.set_grad_enabled(False); torch.set_default_dtype(torch.float32)
rot = Rot(config=cfg)
E = leggi("model.embed_tokens.")["weight"]; hs = [E[torch.tensor([i])] for i in ids]; del E
for il in range(cfg.num_hidden_layers):
    t = time.time(); L = Layer(cfg, il).eval(); L.load_state_dict(leggi(f"model.layers.{il}."), strict=True)
    for k, h in enumerate(hs):
        n = h.shape[1]; pos = torch.arange(n)[None]
        m = torch.full((n, n), torch.finfo(torch.float32).min).triu(1)[None, None]
        hs[k] = L(h, attention_mask=m, position_ids=pos, cache_position=pos[0], position_embeddings=rot(h, pos))[0]
    print("strato", il, "%.1fs" % (time.time() - t), flush=True); del L
N = Norm(cfg.hidden_size, eps=cfg.rms_norm_eps); N.load_state_dict(leggi("model.norm."))
torch.save({"h": [N(h)[0] for h in hs], "ids": ids}, fo); print("fatto")
