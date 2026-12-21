#!/usr/bin/env python3
"""OS4IA-S02 H21 passo 4: 1.000 domande di SQuAD-it (test), una per paragrafo, seme 42. Uso: python3 -I campione_h21.py <parquet> <uscita.jsonl>"""
import json, random, sys
import pandas as pd
d = pd.read_parquet(sys.argv[1])
par = []; dom = {}
for r in d.itertuples(index=False):
    if r.context not in dom: dom[r.context] = []; par.append(r.context)
    dom[r.context].append(r)
rng = random.Random(42)
scelti = rng.sample(par, 1000)
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for c in scelti:
        r = rng.choice(dom[c])
        ris = []
        for t in r.answers["text"]:
            if t not in ris: ris.append(str(t))
        f.write(json.dumps({"id": r.id, "contesto": c, "domanda": r.question, "risposte": ris}, ensure_ascii=False) + "\n")
print(len(par), "paragrafi;", len(scelti), "scelti")
