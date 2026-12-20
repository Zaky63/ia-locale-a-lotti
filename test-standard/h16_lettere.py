#!/usr/bin/env python3
"""OS4IA-S02 H16 — estrazione della lettera dalle risposte a scelta multipla (BR H16 §6, fissata prima di misurare).
Uso come modulo: lettera(testo) -> 'A'..'J' oppure None.
Uso da riga di comando: python3 -I h16_lettere.py risposte.jsonl voci.jsonl [...]  -> riepilogo JSON (giuste, senza risposta, ...)."""
import json, re, sys

LETTERE = "ABCDEFGHIJ"
_PENSIERO = re.compile(r"<think>.*?(?:</think>|\Z)", re.S)
_R1 = re.compile(r"(?i:answer|risposta)\s*(?:(?i:is)|è)?\s*:?\s*\(?\s*\*{0,2}\s*([A-J])(?![A-Za-z0-9])")
_R3 = re.compile(r"^[\s\*]*\(?[\s\*]*([A-J])(?=$|[\)\.:,\*\n])")

def lettera(testo):
    if not testo:
        return None
    t = _PENSIERO.sub("", testo)
    m = _R1.search(t)                                   # regola 1
    if m:
        return m.group(1)
    s = re.sub(r"[\s\*\(\)\.:]", "", t)                 # regola 2
    if len(s) == 1 and s in LETTERE:
        return s
    m = _R3.match(t)                                    # regola 3
    if m:
        return m.group(1)
    return None

def giudica(risposta, voce):
    """-> (esito, lettera): esito in {'giusta', 'sbagliata', 'senza', 'fuori', 'errore'}"""
    if risposta is None or risposta.get("errore"):
        return "errore", None
    x = lettera(risposta.get("content") or "")
    if x is None:
        return "senza", None
    if LETTERE.index(x) >= voce["n_opzioni"]:
        return "fuori", x
    return ("giusta" if x == voce["giusta"] else "sbagliata"), x

def _prove():
    casi = {"B": "B", "**C**": "C", "The answer is (D).": "D", "Answer: E": "E", "B) Gather layers": "B",
            "I think it is F": None, "Answer: Explanation follows": None, "(A)": "A", "A.": "A", " J\n": "J",
            "<think>forse A</think>C": "C", "The correct answer is **B**": "B", "Risposta: G": "G", "": None,
            "C, because": "C", "Option D": None, "answer is H": "H"}
    for k, v in casi.items():
        assert lettera(k) == v, (k, lettera(k), v)
    return len(casi)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(json.dumps({"prove_superate": _prove()})); sys.exit(0)
    risposte = {}
    for l in open(sys.argv[1], encoding="utf-8"):
        if l.strip():
            r = json.loads(l); risposte[r["id"]] = r
    conto = {"giusta": 0, "sbagliata": 0, "senza": 0, "fuori": 0, "errore": 0, "mancanti": 0}
    for p in sys.argv[2:]:
        for l in open(p, encoding="utf-8"):
            v = json.loads(l)
            if v["test"] == "ifbench":
                continue
            if v["id"] not in risposte:
                conto["mancanti"] += 1; continue
            conto[giudica(risposte[v["id"]], v)[0]] += 1
    print(json.dumps(conto))
