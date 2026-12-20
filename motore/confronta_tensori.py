#!/usr/bin/env python3
"""OS4IA-S02 ipotesi 9 — confronto dei tensori di due GGUF a partire dai CSV di gguf_tensori.py.

Tensori NON esperti (tutti tranne ffn_{gate,up,down}_exps): quanti coincidono per tipo, forma e impronta SHA-256
(se entrambi i CSV hanno la colonna sha256, cioè sono stati fatti con --impronte), ed elenco dei diversi.
Esperti: per ciascun file solo i tipi e i byte.
Uso: python3 -I confronta_tensori.py A.csv B.csv
Codice d'uscita: 0 se tutti i non esperti coincidono, 1 altrimenti.
"""
import collections
import csv
import sys

ESPERTI = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def leggi(p):
    with open(p, newline="") as f:
        return {r["nome"]: r for r in csv.DictReader(f)}


def main():
    if len(sys.argv) != 3:
        sys.exit("uso: confronta_tensori.py A.csv B.csv")
    pa, pb = sys.argv[1:]
    A, B = leggi(pa), leggi(pb)
    impronte = all("sha256" in next(iter(X.values()), {}) for X in (A, B))
    na = {k for k, r in A.items() if r["gruppo"] not in ESPERTI}
    nb = {k for k, r in B.items() if r["gruppo"] not in ESPERTI}
    print("A: %s (%d tensori) | B: %s (%d tensori) | impronte: %s" % (pa, len(A), pb, len(B), "sì" if impronte else "no (solo tipo e forma)"))
    comuni = sorted(na & nb)
    uguali, diversi = 0, []
    for k in comuni:
        ra, rb = A[k], B[k]
        motivi = [c for c in ("tipo", "forma") if ra[c] != rb[c]]
        if impronte and ra["sha256"] != rb["sha256"]:
            motivi.append("sha256")
        if motivi:
            diversi.append((k, motivi, ra["tipo"], rb["tipo"]))
        else:
            uguali += 1
    print("non esperti: comuni %d | coincidono %d | diversi %d | solo in A %d | solo in B %d" % (
        len(comuni), uguali, len(diversi), len(na - nb), len(nb - na)))
    for k, motivi, ta, tb in diversi:
        print("  DIVERSO %s: %s (tipo A %s, B %s)" % (k, ",".join(motivi), ta, tb))
    for k in sorted(na - nb):
        print("  SOLO IN A %s" % k)
    for k in sorted(nb - na):
        print("  SOLO IN B %s" % k)
    for nome, X in (("A", A), ("B", B)):
        for g in ESPERTI:
            rg = [r for r in X.values() if r["gruppo"] == g]
            tipi = collections.Counter(r["tipo"] for r in rg)
            byte = sum(int(r["byte"]) for r in rg)
            print("esperti %s %s: %d tensori, %d byte (%.3f GiB), tipi %s" % (
                nome, g, len(rg), byte, byte / 2**30, ", ".join("%s: %d" % kv for kv in tipi.most_common())))
    sys.exit(0 if not diversi and na == nb else 1)


if __name__ == "__main__":
    main()
