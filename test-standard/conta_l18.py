#!/usr/bin/env python3
"""OS4IA-S02 L19 — L18: regola di H16 §7 sulla seconda corsa (L19) e stabilità fra corsa 1 (H16) e corsa 2 (L19). Copia di conta_h16.py fino a per_voce, invariata.
Uso: python3 -I conta_h16.py <cartella esiti> <cartella voci> <cartella ifbench_code> <uscita.json>
- MMLU-Pro e SuperGPQA: lettera con h16_lettere.py (§6); senza risposta = nessuna lettera, lettera oltre le opzioni o richiesta fallita.
- IFBench: codice ufficiale di AllenAI (evaluation_lib); metro principale «loose» per richiesta, si riporta anche «strict».
- Confronto appaiato contro Q36 con McNemar esatto bilaterale. Decidono Q38 e M4."""
import json, os, re, sys
from math import comb

ESITI1, ESITI2, VOCI, IFB, USCITA = sys.argv[1:6]; ESITI = ESITI2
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


# --- L18 (BR L19 §5) ---
MOD = ("Q36", "Q38")
corse = {}
for nome, cart in (("corsa1_H16", ESITI1), ("corsa2_L19", ESITI2)):
    ESITI = cart
    corse[nome] = {m: {t: per_voce(m, t) for t in TEST} for m in MOD}
out = {"modelli": {}, "confronto_corsa2": {}, "stabilita": {}, "verdetto_L18": None}
for nome, r in corse.items():
    out["modelli"][nome] = {m: {t: r[m][t][1] for t in TEST} for m in MOD}
r2 = corse["corsa2_L19"]; vinti = []
for t in TEST:
    a, q = r2["Q38"][t][0], r2["Q36"][t][0]; ids = [v["id"] for v in voci[t]]
    b = sum(1 for i in ids if a[i] and not q[i]); c = sum(1 for i in ids if q[i] and not a[i])
    d = round(100 * (b - c) / len(ids), 2); p = mcnemar(b, c)
    vale = r2["Q38"][t][1]["vale"] and r2["Q36"][t][1]["vale"]
    vince = vale and d >= SOGLIA[t] and p < 0.05
    out["confronto_corsa2"][t] = {"solo_Q38": b, "solo_Q36": c, "differenza_punti": d, "p_mcnemar": float("%.3g" % p), "vale": vale, "vince": vince}
    if vince: vinti.append(t)
out["verdetto_L18"] = {"il_si_regge": len(vinti) >= 2, "test_vinti": vinti}
for m in MOD:
    out["stabilita"][m] = {}
    for t in TEST:
        e1, e2 = corse["corsa1_H16"][m][t][0], corse["corsa2_L19"][m][t][0]; ids = [v["id"] for v in voci[t]]
        cambia = sum(1 for i in ids if e1[i] != e2[i]); su = sum(1 for i in ids if e2[i] and not e1[i]); giu = sum(1 for i in ids if e1[i] and not e2[i])
        out["stabilita"][m][t] = {"voci_che_cambiano": cambia, "giuste_solo_in_corsa2": su, "giuste_solo_in_corsa1": giu,
                                  "differenza_punti": round(100 * (su - giu) / len(ids), 2), "p_mcnemar": float("%.3g" % mcnemar(su, giu))}
json.dump(out, open(USCITA, "w"), ensure_ascii=False, indent=1)
for nome in corse:
    print(nome, {m: {t: out["modelli"][nome][m][t]["accuratezza"] for t in TEST} for m in MOD})
print("corsa2 Q38-Q36", json.dumps(out["confronto_corsa2"], ensure_ascii=False))
print("VERDETTO L18", out["verdetto_L18"])
print("STABILITA", json.dumps(out["stabilita"], ensure_ascii=False))
