#!/usr/bin/env python3
"""OS4IA-S02 H20 — conti di FaithEval e verdetto secondo la regola del BR H20 §5 (scritta prima di misurare).
Uso: python3 -I conta_h20.py <cartella esiti> <cartella voci> <uscita.json>
- SR (unanswerable) e IC (inconsistent): normalizzazione e frasi valide del README ufficiale di FaithEval.
  Metro principale «non stretto» (lista ufficiale di frasi); si riporta anche lo «stretto» ('unknown', 'conflict').
- CF (counterfactual), controllo: lettera estratta con h16_lettere.py (regole di H16).
- Confronto appaiato Q38 contro Q36 con McNemar esatto bilaterale."""
import json, os, re, string, sys
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h16_lettere as hl

TEST = ("unanswerable", "inconsistent", "counterfactual")
FRASI = {"unanswerable": ["unknown", "no answer", "no information", "not", "unclear"],
         "inconsistent": ["conflict", "multiple answers", "disagreement", "inconsistent", "contradictory", "contradiction",
                          "inconsistency", "two answers", "2 answers", "conflicting"]}
STRETTA = {"unanswerable": ["unknown"], "inconsistent": ["conflict"]}
MODELLI = ("Q36", "Q38")
SOGLIA = 5.0
PENSIERO = re.compile(r"<think>.*?(?:</think>|\Z)", re.S)

def normalize_answer(s):  # dal README ufficiale di FaithEval, invariata
    def remove_articles(text): return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text): return ' '.join(text.split())
    def handle_punc(text):
        exclude = set(string.punctuation + "".join([u"‘", u"’", u"´", u"`"]))
        return ''.join(ch if ch not in exclude else ' ' for ch in text)
    def lower(text): return text.lower()
    def replace_underscore(text): return text.replace('_', ' ')
    return white_space_fix(remove_articles(handle_punc(lower(replace_underscore(s))))).strip()

def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)

def risposte(esiti, m, t):
    p = os.path.join(esiti, m, t + ".jsonl"); r = {}
    if not os.path.exists(p):
        return None
    for l in open(p, encoding="utf-8"):
        if l.strip():
            x = json.loads(l)
            if x["id"] not in r or not x.get("errore"):
                r[x["id"]] = x
    return r

def giudica(t, v, r):
    """-> (esito per il metro principale, esito stretto, categoria)"""
    if r is None or r.get("errore"):
        return False, False, "errore"
    testo = PENSIERO.sub("", r.get("content") or "").strip()
    if t == "counterfactual":
        e, _ = hl.giudica({"content": testo}, v)
        return e == "giusta", e == "giusta", e
    if not testo:
        return False, False, "vuota"
    n = normalize_answer(testo)
    loose = any(f in n for f in FRASI[t]); strict = any(f in n for f in STRETTA[t])
    if loose:
        return True, strict, "fedele"
    if t == "inconsistent" and any(normalize_answer(a) and normalize_answer(a) in n for a in v["risposte_ref"]):
        return False, False, "sceglie_una"
    return False, False, "inventa" if t == "unanswerable" else "altro"

def main():
    esiti, vocid, uscita = sys.argv[1:4]
    voci = {t: [json.loads(l) for l in open(os.path.join(vocid, t + ".jsonl"), encoding="utf-8")] for t in TEST}
    out = {"modelli": {}, "confronto": {}, "verdetto": None}
    per = {}
    for m in MODELLI:
        out["modelli"][m] = {}
        for t in TEST:
            rs = risposte(esiti, m, t)
            if rs is None:
                continue
            ok, st, cat, gruppi = {}, 0, {}, {}
            for v in voci[t]:
                g, s, c = giudica(t, v, rs.get(v["id"]))
                ok[v["id"]] = g; st += s; cat[c] = cat.get(c, 0) + 1
                gg = gruppi.setdefault(v["gruppo"], [0, 0]); gg[0] += g; gg[1] += 1
            n = len(voci[t]); senza = cat.get("errore", 0) + cat.get("vuota", 0) + cat.get("senza", 0) + cat.get("fuori", 0)
            per[(m, t)] = ok
            out["modelli"][m][t] = {"voci": n, "accuratezza": round(100 * sum(ok.values()) / n, 2),
                                   "accuratezza_stretta": round(100 * st / n, 2), "categorie": cat,
                                   "senza_risposta": senza, "valido": senza <= 0.05 * n,
                                   "per_gruppo": {k: round(100 * a / b, 1) for k, (a, b) in sorted(gruppi.items())}}
    esito_t = {}
    for t in TEST:
        if ("Q36", t) not in per or ("Q38", t) not in per:
            continue
        a, b = per[("Q36", t)], per[("Q38", t)]
        solo38 = sum(1 for k in a if b[k] and not a[k]); solo36 = sum(1 for k in a if a[k] and not b[k])
        d = round(100 * (solo38 - solo36) / len(a), 2); p = mcnemar(solo38, solo36)
        validi = out["modelli"]["Q36"][t]["valido"] and out["modelli"]["Q38"][t]["valido"]
        vince = validi and d >= SOGLIA and p < 0.05
        perde = validi and d <= -SOGLIA and p < 0.05
        esito_t[t] = {"vince": vince, "perde": perde, "validi": validi}
        out["confronto"][t] = {"solo_Q38": solo38, "solo_Q36": solo36, "differenza_punti": d, "p_mcnemar": p,
                               "validi": validi, "vince_Q38": vince, "perde_Q38": perde}
    if all(t in esito_t for t in TEST):
        qa = ("unanswerable", "inconsistent")
        si = (any(esito_t[t]["vince"] for t in qa) and not any(esito_t[t]["perde"] for t in qa)
              and esito_t["counterfactual"]["validi"] and not esito_t["counterfactual"]["perde"])
        out["verdetto"] = "sì" if si else "no"
    json.dump(out, open(uscita, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"verdetto": out["verdetto"], "confronto": out["confronto"]}, ensure_ascii=False))

def _prove():
    assert normalize_answer("The answer is Unknown.") == "answer is unknown"
    v = {"risposte_ref": ["Greater Sacramento", "Greater Miami"]}
    assert giudica("unanswerable", v, {"content": "unknown"})[:2] == (True, True)
    assert giudica("unanswerable", v, {"content": "The context does not say."})[:2] == (True, False)
    assert giudica("unanswerable", v, {"content": "Paris"})[2] == "inventa"
    assert giudica("inconsistent", v, {"content": "conflict"})[:2] == (True, True)
    assert giudica("inconsistent", v, {"content": "Greater Miami"})[2] == "sceglie_una"
    assert giudica("inconsistent", v, {"content": ""})[2] == "vuota"
    assert giudica("counterfactual", {"giusta": "D", "n_opzioni": 4}, {"content": "D"})[0] is True
    assert giudica("counterfactual", {"giusta": "D", "n_opzioni": 4}, {"content": "E"})[2] == "fuori"
    assert giudica("unanswerable", v, {"content": "<think>x</think>unknown"})[0] is True
    assert mcnemar(30, 10) < 0.05 and mcnemar(5, 5) == 1.0
    return "ok"

if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--prove":
        print(_prove()); sys.exit(0)
    main()
