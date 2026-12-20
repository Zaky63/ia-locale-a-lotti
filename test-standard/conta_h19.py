#!/usr/bin/env python3
"""OS4IA-S02 L19 — H19a e H19b secondo il BR L19 §5 (scritte prima di misurare). Copia di conta_h16.py fino a per_voce, invariata.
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


# --- H19a, H19b (BR L19 §5); ESITI = cartella della seconda serie (L19) ---
import os
def confronta(a_mod, b_mod, soglie):
    out = {}
    for t in TEST:
        pa, pb = os.path.join(ESITI, a_mod, t + ".jsonl"), os.path.join(ESITI, b_mod, t + ".jsonl")
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        ea, ca = per_voce(a_mod, t); eb, cb = per_voce(b_mod, t); ids = [v["id"] for v in voci[t]]
        b = sum(1 for i in ids if ea[i] and not eb[i]); c = sum(1 for i in ids if eb[i] and not ea[i])
        d = round(100 * (b - c) / len(ids), 2); p = mcnemar(b, c); vale = ca["vale"] and cb["vale"]
        out[t] = {"acc_" + a_mod: ca["accuratezza"], "acc_" + b_mod: cb["accuratezza"], "solo_" + a_mod: b, "solo_" + b_mod: c,
                  "differenza_punti": d, "p_mcnemar": float("%.3g" % p), "vale": vale, "vince": vale and d >= soglie[t] and p < 0.05}
    return out
SOGLIA_BIT = {t: 1.5 for t in TEST}
res = {"H19a_Q8_vs_Q36": confronta("Q8", "Q36", SOGLIA_BIT),
       "H19b_Q38Q4_vs_Q38": confronta("Q38Q4", "Q38", SOGLIA_BIT),
       "H16_7_Q38Q4_vs_Q36": confronta("Q38Q4", "Q36", SOGLIA)}
for k, v in res.items():
    vinti = [t for t in v if v[t]["vince"]]
    res[k] = {"test": v, "test_vinti": vinti, "test_misurati": list(v), "esito": ("sì" if len(vinti) >= 2 else ("no" if len(vinti) + (3 - len(v)) < 2 else "aperto"))}
json.dump(res, open(USCITA, "w"), ensure_ascii=False, indent=1)
for k, v in res.items():
    print(k, v["esito"], v["test_vinti"])
    for t, x in v["test"].items(): print("   ", t, x)
