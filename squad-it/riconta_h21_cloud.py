"""H21 - ricontata indipendente nel cloud (Claude, chat di OS4IA), 21/12/2026.
Scritta da zero, senza guardare conta_h21.py / riconta_h21.js."""
import json, re, string, sys, unicodedata
from collections import Counter
from math import comb
from pathlib import Path

B = Path(sys.argv[1])
ART = {"il","lo","la","i","gli","le","l","un","uno","una"}

def norm(s, unicode_punct):
    s = s.lower().replace("'", " ").replace("\u2019", " ")
    if unicode_punct:
        s = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in s)
    else:
        s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(w for w in s.split() if w not in ART)

def f1(p, g):
    pt, gt = p.split(), g.split()
    com = sum((Counter(pt) & Counter(gt)).values())
    if com == 0: return 0.0
    pr, rc = com/len(pt), com/len(gt)
    return 2*pr*rc/(pr+rc)

def mcnemar(b, c):
    n, k = b+c, min(b, c)
    return min(1.0, 2*sum(comb(n, i) for i in range(k+1))/2**n)

voci = {d["id"]: d for d in map(json.loads, open(B/"voci/squad_it_1000.jsonl", encoding="utf-8"))}
out = {}
for up in (False, True):
    tag = "punteggiatura_unicode" if up else "punteggiatura_ascii_squad"
    em, res = {}, {}
    for m in ("MV", "Q36"):
        rs = {d["id"]: d for d in map(json.loads, open(B/f"esiti/corsa/{m}/squadit.jsonl", encoding="utf-8"))}
        assert set(rs) == set(voci)
        e = {}; f = 0.0; fuori = 0
        for i, v in voci.items():
            p = norm(rs[i]["content"].strip(), up)
            golds = [norm(g, up) for g in v["risposte"]]
            e[i] = max(int(p == g) for g in golds)
            f += max(f1(p, g) for g in golds)
            if p not in norm(v["contesto"], up): fuori += 1
        em[m] = e
        res[m] = {"EM": round(100*sum(e.values())/len(e), 2), "F1": round(100*f/len(e), 2), "fuori_dal_contesto": fuori,
                  "tagliate": sum(1 for r in rs.values() if r["finish_reason"] == "length")}
    b = sum(1 for i in voci if em["MV"][i] and not em["Q36"][i]); c = sum(1 for i in voci if em["Q36"][i] and not em["MV"][i])
    both = sum(1 for i in voci if em["MV"][i] and em["Q36"][i]); none = len(voci)-b-c-both
    d = res["MV"]["EM"]-res["Q36"]["EM"]; p = mcnemar(b, c)
    ver = "meglio" if d >= 3 and p < 0.05 else "peggio" if d <= -3 and p < 0.05 else "pari"
    res["appaiato"] = {"solo_MV": b, "solo_Q36": c, "entrambi": both, "nessuno": none, "p": p, "diff_EM": round(d, 2), "verdetto": ver}
    out[tag] = res
print(json.dumps(out, indent=1, ensure_ascii=False))
