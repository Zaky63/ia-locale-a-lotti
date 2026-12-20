#!/usr/bin/env python3
"""OS4IA-S02 H16 — conti dei tre test e verdetto secondo la regola del BR H16 §7 (scritta prima di misurare).
Uso: python3 -I conta_h16.py <cartella esiti> <cartella voci> <cartella ifbench_code> <uscita.json>
- MMLU-Pro e SuperGPQA: lettera con h16_lettere.py (§6); senza risposta = nessuna lettera, lettera oltre le opzioni o richiesta fallita.
- IFBench: codice ufficiale di AllenAI (evaluation_lib); metro principale «loose» per richiesta, si riporta anche «strict».
- Confronto appaiato contro Q36 con McNemar esatto bilaterale. Decidono Q38 e M4."""
import json, os, re, sys
from math import comb

ESITI, VOCI, IFB, USCITA = sys.argv[1:5]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, IFB)
import h16_lettere as hl
import evaluation_lib as ev

TEST = ("mmlupro", "supergpqa", "ifbench")
SOGLIA = {"mmlupro": 3.0, "supergpqa": 3.0, "ifbench": 5.0}
MODELLI = ("Q36", "M4", "Q38", "G4", "Q4", "E3K")
DECIDONO = ("Q38", "M4")
PENSIERO = re.compile(r"<think>.*?(?:</think>|\Z)", re.S)

def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)

def risposte(m, t):
    p = os.path.join(ESITI, m, t + ".jsonl"); r = {}
    if not os.path.exists(p):
        return None
    for l in open(p, encoding="utf-8"):
        if l.strip():
            x = json.loads(l)
            if x["id"] not in r or not x.get("errore"):
                r[x["id"]] = x
    return r

voci = {t: [json.loads(l) for l in open(os.path.join(VOCI, t + ".jsonl"), encoding="utf-8")] for t in TEST}
ifb_tutte = ev.read_prompt_list(os.path.join(IFB, "ifbench", "data", "IFBench_test.jsonl"))

def per_voce(m, t):
    """-> dict id -> giusta (bool); più i conteggi. Per IFBench anche strict."""
    rs = risposte(m, t)
    if rs is None:
        return None
    esiti, conto = {}, {"voci": len(voci[t]), "senza_risposta": 0}
    if t != "ifbench":
        for k in ("giusta", "sbagliata", "senza", "fuori", "errore"):
            conto[k] = 0
        for v in voci[t]:
            e, _ = hl.giudica(rs.get(v["id"]), v) if v["id"] in rs else ("errore", None)
            conto[e] += 1
            esiti[v["id"]] = (e == "giusta")
        conto["senza_risposta"] = conto["senza"] + conto["fuori"] + conto["errore"]
        conto["accuratezza"] = round(100 * conto["giusta"] / len(voci[t]), 2)
    else:
        import copy
        ifb_in = {str(x.key): x for x in copy.deepcopy(ifb_tutte)}   # copia nuova per modello: strict modifica gli argomenti
        loose, strict, tagliate = {}, {}, 0
        for v in voci[t]:
            inp = ifb_in[v["id"][4:]]
            r = rs.get(v["id"])
            if r is None or r.get("errore") or not (r.get("content") or "").strip():
                conto["senza_risposta"] += 1; p2r = {}
            else:
                p2r = {inp.prompt: PENSIERO.sub("", r["content"])}
                tagliate += r.get("finish_reason") == "length"
            # come run_eval.py ufficiale: prima strict (che toglie i None dagli argomenti, sul posto), poi loose
            strict[v["id"]] = ev.test_instruction_following_strict(inp, p2r).follow_all_instructions
            loose[v["id"]] = ev.test_instruction_following_loose(inp, p2r).follow_all_instructions
        esiti = loose
        conto["giuste_loose"] = sum(loose.values()); conto["giuste_strict"] = sum(strict.values())
        conto["accuratezza"] = round(100 * conto["giuste_loose"] / len(voci[t]), 2)
        conto["accuratezza_strict"] = round(100 * conto["giuste_strict"] / len(voci[t]), 2)
        conto["tagliate"] = tagliate
    conto["vale"] = conto["senza_risposta"] <= 0.05 * len(voci[t])
    return esiti, conto

ris = {}
for m in MODELLI:
    ris[m] = {}
    for t in TEST:
        x = per_voce(m, t)
        ris[m][t] = None if x is None else {"esiti": x[0], "conto": x[1]}

uscita = {"modelli": {}, "confronti": {}, "verdetto": None}
for m in MODELLI:
    uscita["modelli"][m] = {t: (ris[m][t]["conto"] if ris[m][t] else None) for t in TEST}
rif = ris["Q36"]
vinti = {}
for m in MODELLI:
    if m == "Q36":
        continue
    uscita["confronti"][m] = {}
    vinti[m] = []
    for t in TEST:
        if not ris[m][t] or not rif[t]:
            uscita["confronti"][m][t] = None; continue
        a, q = ris[m][t]["esiti"], rif[t]["esiti"]
        ids = [v["id"] for v in voci[t]]
        b = sum(1 for i in ids if a[i] and not q[i]); c = sum(1 for i in ids if q[i] and not a[i])
        d = round(100 * (b - c) / len(ids), 2); p = mcnemar(b, c)
        vale = ris[m][t]["conto"]["vale"] and rif[t]["conto"]["vale"]
        vince = vale and d >= SOGLIA[t] and p < 0.05
        uscita["confronti"][m][t] = {"solo_lui_giuste": b, "solo_Q36_giuste": c, "differenza_punti": d,
                                     "p_mcnemar": float("%.3g" % p), "vale": vale, "vince": vince}
        if vince:
            vinti[m].append(t)
grandi = {m: vinti.get(m, []) for m in DECIDONO}
si = [m for m in DECIDONO if len(grandi[m]) >= 2]
uscita["verdetto"] = {"il_grande_e_piu_bravo": bool(si), "chi": si, "test_vinti": grandi,
                      "test_vinti_altri": {m: vinti[m] for m in vinti if m not in DECIDONO}}
json.dump(uscita, open(USCITA, "w"), ensure_ascii=False, indent=1)

def cella(c):
    if not c: return "—"
    s = "%.1f" % c["accuratezza"]
    if "accuratezza_strict" in c: s += " (strict %.1f)" % c["accuratezza_strict"]
    if not c["vale"]: s += " NON VALE"
    if c["senza_risposta"]: s += " · %d senza" % c["senza_risposta"]
    return s
print("| Modello | MMLU-Pro | SuperGPQA | IFBench loose |")
print("|---|---:|---:|---:|")
for m in MODELLI:
    print("| %s | %s |" % (m, " | ".join(cella(uscita["modelli"][m][t]) for t in TEST)))
print()
for m, cc in uscita["confronti"].items():
    print(m, " ; ".join("%s %+.1f p=%.3g %s" % (t, x["differenza_punti"], x["p_mcnemar"], "VINCE" if x["vince"] else "") if x else t + " —" for t, x in cc.items()))
print("VERDETTO", json.dumps(uscita["verdetto"], ensure_ascii=False))
