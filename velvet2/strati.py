#!/usr/bin/env python3
"""H23 diagnosi 3: errore LOCALE di ogni strato. Uso: strati.py CARTELLA_HF ids.txt PREFISSO"""
import os, sys, math, numpy as np, torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module
d, fi, P = sys.argv[1:4]; ids = list(map(int, open(fi).readline().split())); n = len(ids)
cfg = AutoConfig.from_pretrained(d, trust_remote_code=True); cfg._attn_implementation = "sdpa"
G = lambda x: get_class_from_dynamic_module("modeling_velvet_moe." + x, d)
Layer, rot = G("VelvetMoeDecoderLayer"), G("VelvetMoeRotaryEmbedding")(config=cfg)
H = [safe_open(os.path.join(d, f), "pt") for f in os.listdir(d) if f.endswith(".safetensors")]; dove = {k: h for h in H for k in h.keys()}
torch.set_grad_enabled(False); D = cfg.hidden_size
def bin(nome, tipo=np.float32, w=D): return torch.from_numpy(np.fromfile(f"{P}{nome}.bin", tipo).reshape(n, w).copy())
def rel(a, b): e = (a - b).norm(dim=-1) / a.norm(dim=-1); return e
x = dove["model.embed_tokens.weight"].get_tensor("model.embed_tokens.weight").float()[torch.tensor(ids)]
pos = torch.arange(n)[None]; m = torch.full((n, n), torch.finfo(torch.float32).min).triu(1)[None, None]
def freq_ggml():
    f = np.float32; lo, hi = [128 * math.log(4096 / (b * 2 * math.pi)) / (2 * math.log(1e4)) for b in (32, 1)]; th, ts, g = f(1), f(10000.) ** f(-2 / 128), []
    for i in range(64): r = f(1 - min(1, max(0, (i - lo) / (hi - lo)))); g.append(f(f(th * f(1 / 40)) * (f(1) - r) + th * r)); th = f(th * ts)
    return torch.tensor(np.array(g))
pe = rot(x[None], pos); f0 = rot.inv_freq.clone(); rot.inv_freq.copy_(freq_ggml()); pe2 = rot(x[None], pos); rot.inv_freq.copy_(f0)
print("strato | attenzione med/max | con freq ggml | esperti med/max | token con esperti diversi (e margine) | cancello max")
for il in range(cfg.num_hidden_layers):
    L = Layer(cfg, il).eval(); p = f"model.layers.{il}."; L.load_state_dict({k[len(p):]: h.get_tensor(k).float() for k, h in dove.items() if k.startswith(p)})
    att = lambda q: x + L.self_attn(hidden_states=L.input_layernorm(x)[None], attention_mask=m, position_ids=pos, cache_position=pos[0], position_embeddings=q)[0][0]
    ai, ao = bin(f"ffn_inp-{il}"), bin(f"l_out-{il}"); e, e2 = rel(att(pe), ai), rel(att(pe2), ai)
    y = L.post_attention_layernorm(ai); o, lg = L.block_sparse_moe(y[None]); r = ai + o[0]; dv = ""; gt = 0.
    if L.shared is not None:
        g = L.shared_gate_layer(x=y[None])[0]; r = r + g * L.shared(y); gt = (g - bin(f"ffn_shexp_gate-{il}", w=1)).abs().max().item(); R = L.block_sparse_moe.router
        sc = torch.sigmoid(y @ R.layer.weight.T) + R.e_score_correction_bias; tv, ti = sc.topk(cfg.num_experts_per_tok + 1); k = cfg.num_experts_per_tok
        c = bin(f"ffn_moe_topk-{il}", np.int32, k); q = (ti[:, :k].sort(-1).values != c.long().sort(-1).values).any(-1); dv = f"{int(q.sum())} ({(tv[q, k-1]-tv[q, k]).abs().max().item() if q.any() else 0:.0e})"
    s = rel(r, ao); print(f"{il:2d} | {e.median():.1e} {e.max():.1e} | {e2.median():.1e} {e2.max():.1e} | {s.median():.1e} {s.max():.1e} (pos {int(s.argmax())}) | {dv} | {gt:.0e}", flush=True)
    x = ao; del L
