#!/usr/bin/env python3
"""OS4IA-S02 H21, diagnosi della notte del 21/12 (sola lettura): i tensori con la quantizzazione di riserva, dal registro di llama-quantize."""
import collections, json, re, sys
log = open(sys.argv[1], encoding="utf-8").read().splitlines()
fb = {}
for l in log:
    m = re.match(r"warning: (\S+)\s+- ncols\s+(\d+) not divisible by (\d+) \(required for type\s+(\S+)\) -> falling back to\s+(\S+)", l)
    if m: fb[m.group(1)] = (int(m.group(2)), int(m.group(3)), m.group(4), m.group(5))
tipo = {}; tot = collections.Counter(); tot_b = collections.Counter(); tot_orig = 0; tot_new = 0
for l in log:
    m = re.match(r"\[\s*(\d+)/\s*(\d+)\] (\S+)\s+- \[([^\]]+)\], type =\s+(\S+), converting to\s+(\S+) size =\s+([\d.]+) MiB -> ([\d.]+) MiB", l)
    if m:
        n = m.group(3); dim = [int(x) for x in m.group(4).replace(" ", "").split(",")]
        classe = re.sub(r"blk\.\d+\.", "blk.N.", n); tipo[n] = (classe, m.group(6), float(m.group(8)), dim)
        tot[m.group(6)] += 1; tot_b[m.group(6)] += float(m.group(8)); tot_orig += float(m.group(7)); tot_new += float(m.group(8))
# senza ripiego sarebbe stato scelto il tipo "richiesto"
cl = collections.defaultdict(lambda: {"n": 0, "ncols": set(), "richiesto": set(), "ricevuto": set(), "MiB": 0.0})
for n, (nc, div, req, got) in fb.items():
    c = tipo.get(n, (re.sub(r"blk\.\d+\.", "blk.N.", n),))[0]
    d = cl[c]; d["n"] += 1; d["ncols"].add(nc); d["richiesto"].add(req); d["ricevuto"].add(got); d["MiB"] += tipo[n][2] if n in tipo else 0
out = {"tensori_totali": len(tipo), "tensori_con_riserva": len(fb), "divisore_richiesto": sorted({v[1] for v in fb.values()}),
       "classi": {c: {"n": d["n"], "ncols": sorted(d["ncols"]), "tipo_richiesto": sorted(d["richiesto"]), "tipo_ricevuto": sorted(d["ricevuto"]), "MiB_dopo": round(d["MiB"], 2)} for c, d in sorted(cl.items())},
       "tensori_per_tipo_finale": dict(tot), "MiB_per_tipo_finale": {k: round(v, 1) for k, v in tot_b.items()},
       "MiB_BF16": round(tot_orig, 1), "MiB_quant": round(tot_new, 1)}
m = re.search(r"model size\s+=\s+([\d.]+) MiB \(([\d.]+) BPW\)", "\n".join(log)); q = re.search(r"quant size\s+=\s+([\d.]+) MiB \(\s*([\d.]+) BPW\)", "\n".join(log))
out["dal_registro"] = {"BF16_MiB": float(m.group(1)), "BF16_BPW": float(m.group(2)), "quant_MiB": float(q.group(1)), "quant_BPW": float(q.group(2))}
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("tensori_totali", "tensori_con_riserva", "divisore_richiesto", "tensori_per_tipo_finale", "dal_registro")}, ensure_ascii=False))
for c, d in out["classi"].items(): print(c, d)
