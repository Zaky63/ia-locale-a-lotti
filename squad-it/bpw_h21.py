#!/usr/bin/env python3
"""OS4IA-S02 H21, diagnosi del 21/12 (sola lettura): bit per peso effettivi dalle intestazioni dei GGUF (solo l'elenco dei tensori, nessun peso letto)."""
import json, sys, collections
from gguf import GGUFReader
out = {}
for p in sys.argv[2:]:
    r = GGUFReader(p, "r")
    el = sum(int(t.n_elements) for t in r.tensors); by = sum(int(t.n_bytes) for t in r.tensors)
    tipi = collections.Counter(t.tensor_type.name for t in r.tensors)
    pesi = [t for t in r.tensors if len(t.shape) >= 2]
    out[p.split("/")[-1]] = {"tensori": len(r.tensors), "elementi": el, "byte_tensori": by, "BPW": round(by * 8 / el, 4), "tipi": dict(tipi),
                             "elementi_matrici": sum(int(t.n_elements) for t in pesi), "BPW_matrici": round(sum(int(t.n_bytes) for t in pesi) * 8 / sum(int(t.n_elements) for t in pesi), 4)}
json.dump(out, open(sys.argv[1], "w"), indent=1)
for k, v in out.items(): print(k, v["tensori"], "tensori", v["elementi"], "elementi", "BPW", v["BPW"], "BPW matrici", v["BPW_matrici"], v["tipi"])
