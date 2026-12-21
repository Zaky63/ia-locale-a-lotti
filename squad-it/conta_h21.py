#!/usr/bin/env python3
"""OS4IA-S02 H21 passo 7 - conti (Python). EM, F1, appaiato (McNemar esatto bilaterale) e verdetto del BR §5, sulle risposte grezze dei due modelli.
Normalizzazione di SQuAD v1.1 con gli articoli italiani: minuscole; gli apostrofi (' e U+2019) diventano spazi; si toglie la punteggiatura
(i caratteri ASCII di string.punctuation e ogni carattere della categoria unicode P); si tolgono come parole intere il, lo, la, i, gli, le, l, un, uno, una; spazi normalizzati.
Con piu' risposte giuste vale la migliore. Uso: python3 -I conta_h21.py <voci.jsonl> <A.jsonl> <B.jsonl> <riepA.json> <riepB.json> <uscita.json> <etichettaA> <etichettaB>
(A = modello provato, B = riferimento: la differenza e' A meno B)."""
import json, string, sys, unicodedata
from math import comb
ART = {"il", "lo", "la", "i", "gli", "le", "l", "un", "uno", "una"}
PUNT = set(string.punctuation)
def norm(s):
    s = s.lower().replace("'", " ").replace("’", " ")
    s = "".join(c for c in s if c not in PUNT and not unicodedata.category(c).startswith("P"))
    return " ".join(w for w in s.split() if w not in ART)
def f1(p, g):
    pt, gt = p.split(), g.split()
    if not pt or not gt: return float(pt == gt)
    com = {}
    for w in pt:
        if w in gt: com[w] = min(pt.count(w), gt.count(w))
    n = sum(com.values())
    if n == 0: return 0.0
    pr, rc = n / len(pt), n / len(gt)
    return 2 * pr * rc / (pr + rc)
def sottosequenza(p, c):
    if not p: return True
    k = len(p)
    return any(c[i:i + k] == p for i in range(len(c) - k + 1))
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
voci = {}
for l in open(sys.argv[1], encoding="utf-8"):
    if l.strip(): v = json.loads(l); voci[v["id"]] = v
def carica(p):
    r = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            x = json.loads(l)
            if x["id"] not in r or not x.get("errore"): r[x["id"]] = x
    return r
def valuta(ris):
    out = {}
    for i, v in voci.items():
        x = ris.get(i); 
        if x is None or x.get("errore"): out[i] = None; continue
        p = norm(x.get("content") or ""); golds = [norm(g) for g in v["risposte"]]
        out[i] = {"em": int(any(p == g for g in golds)), "f1": max(f1(p, g) for g in golds), "vuota": int(p == ""),
                  "fuori": int(p != "" and not sottosequenza(p.split(), norm(v["contesto"]).split()))}
    return out
A, B = valuta(carica(sys.argv[2])), valuta(carica(sys.argv[3]))
rA, rB = json.load(open(sys.argv[4])), json.load(open(sys.argv[5])); eA, eB = sys.argv[7], sys.argv[8]
def riassunto(V, r):
    ok = [x for x in V.values() if x is not None]; n = len(ok)
    return {"voci_valutate": n, "senza_risposta": len(V) - n, "EM": round(100 * sum(x["em"] for x in ok) / n, 2), "F1": round(100 * sum(x["f1"] for x in ok) / n, 2),
            "risposte_vuote": sum(x["vuota"] for x in ok), "fuori_dal_contesto": sum(x["fuori"] for x in ok), "durata_s": r.get("durata_s"),
            "domande_all_ora": round(1000 / r["durata_s"] * 3600, 1) if r.get("durata_s") else None, "vram_picco_MiB": r.get("vram_picco"),
            "tagliate": r["squadit"]["tagliate"], "token_generati": r["squadit"]["token_generati"], "token_s_generazione_per_richiesta": r["squadit"]["token_s_generazione_per_richiesta"]}
sA, sB = riassunto(A, rA), riassunto(B, rB)
ids = [i for i in voci if A[i] is not None and B[i] is not None]
b = sum(1 for i in ids if A[i]["em"] == 1 and B[i]["em"] == 0); c = sum(1 for i in ids if A[i]["em"] == 0 and B[i]["em"] == 1)
both = sum(1 for i in ids if A[i]["em"] and B[i]["em"]); neither = sum(1 for i in ids if not A[i]["em"] and not B[i]["em"])
p = mcnemar(b, c); diff = round(sA["EM"] - sB["EM"], 2)
verdetto = "meglio" if (diff >= 3 and p < 0.05) else "peggio" if (diff <= -3 and p < 0.05) else "pari"
res = {eA: sA, eB: sB, "appaiato": {"voci_in_comune": len(ids), "giuste_solo_" + eA: b, "giuste_solo_" + eB: c, "giuste_entrambi": both, "sbagliate_entrambi": neither, "p_McNemar_esatto_bilaterale": p},
       "differenza_EM_punti": diff, "differenza_F1_punti": round(sA["F1"] - sB["F1"], 2), "verdetto_BR_5": verdetto}
json.dump(res, open(sys.argv[6], "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False))
