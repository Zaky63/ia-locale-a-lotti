#!/usr/bin/env python3
"""OS4IA-S02 ipotesi 9 — elenco dei tensori di un GGUF (solo libreria standard).

Per ogni tensore: nome, tipo ggml, forma, parametri, byte (dalla differenza degli offset).
Riepilogo per gruppo: ffn_gate_exps, ffn_up_exps, ffn_down_exps, token_embd, output, resto.
Uso: python3 -I gguf_tensori.py FILE.gguf [--csv tensori.csv] [--impronte]
  --impronte  SHA-256 dei dati di ogni tensore (byte esatti del tipo, letti a blocchi): colonne byte_dati e sha256
"""
import argparse
import collections
import csv
import hashlib
import os
import struct

TIPI = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
        10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
        16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
        22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
        29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4"}
# (elementi per blocco, byte per blocco) dei tipi ggml, per calcolare i byte esatti di un tensore
BLOCCHI = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
           10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
           16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
           22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
           29: (256, 56), 30: (1, 2), 39: (32, 17)}
SCALARI = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
GRUPPI = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "token_embd", "output")


def rd(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def rstr(f):
    return f.read(rd(f, "<Q")).decode("utf-8", "replace")


def salta_valore(f, t):
    if t in SCALARI:
        f.read(struct.calcsize(SCALARI[t]))
    elif t == 8:
        rstr(f)
    elif t == 9:
        et, n = rd(f, "<I"), rd(f, "<Q")
        for _ in range(n):
            salta_valore(f, et)
    else:
        raise ValueError("tipo di metadato sconosciuto: %d" % t)


def leggi_valore(f, t):
    if t in SCALARI:
        return rd(f, SCALARI[t])
    if t == 8:
        return rstr(f)
    salta_valore(f, t)
    return None


def gruppo(nome):
    if nome == "output.weight":
        return "output"
    if nome.startswith("token_embd"):
        return "token_embd"
    for g in GRUPPI[:3]:
        if "." + g + "." in nome or nome.endswith("." + g):
            return g
    return "resto"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--csv")
    ap.add_argument("--impronte", action="store_true")
    a = ap.parse_args()
    with open(a.gguf, "rb") as f:
        assert f.read(4) == b"GGUF", "non è un file GGUF"
        ver, nt, nkv = rd(f, "<I"), rd(f, "<Q"), rd(f, "<Q")
        align = 32
        for _ in range(nkv):
            k = rstr(f); t = rd(f, "<I")
            v = leggi_valore(f, t)
            if k == "general.alignment" and isinstance(v, int):
                align = v
        tens = []
        for _ in range(nt):
            nome = rstr(f); nd = rd(f, "<I")
            forma = [rd(f, "<Q") for _ in range(nd)]
            tipo = rd(f, "<I"); off = rd(f, "<Q")
            tens.append([nome, tipo, forma, off])
        inizio = (f.tell() + align - 1) // align * align
    totale = os.path.getsize(a.gguf) - inizio
    ordinati = sorted(tens, key=lambda x: x[3])
    for i, t in enumerate(ordinati):
        fine = ordinati[i + 1][3] if i + 1 < len(ordinati) else totale
        t.append(fine - t[3])
    righe = []
    impronte = {}
    if a.impronte:
        with open(a.gguf, "rb") as f:
            for nome, tipo, forma, off, byte in tens:
                p = 1
                for d in forma:
                    p *= d
                bl = BLOCCHI.get(tipo)
                esatti = p // bl[0] * bl[1] if bl else byte
                f.seek(inizio + off)
                h, resto = hashlib.sha256(), esatti
                while resto > 0:
                    b = f.read(min(resto, 16 << 20))
                    if not b:
                        break
                    h.update(b); resto -= len(b)
                impronte[nome] = (esatti, h.hexdigest())
    for nome, tipo, forma, off, byte in tens:
        p = 1
        for d in forma:
            p *= d
        r = (nome, TIPI.get(tipo, "tipo%d" % tipo), "x".join(map(str, forma)), p, byte, gruppo(nome))
        if a.impronte:
            r = r + impronte[nome]
        righe.append(r)
    if a.csv:
        with open(a.csv, "w", newline="") as fc:
            w = csv.writer(fc)
            w.writerow(["nome", "tipo", "forma", "parametri", "byte", "gruppo"] + (["byte_dati", "sha256"] if a.impronte else []))
            w.writerows(righe)
    print("file: %s | GGUF v%d | tensori %d | dati %d byte (%.3f GiB)" % (os.path.basename(a.gguf), ver, nt, totale, totale / 2**30))
    print("gruppo | tensori | parametri | byte | GiB | bpw | tipi")
    tot_p = tot_b = 0
    for g in GRUPPI + ("resto",):
        rg = [r for r in righe if r[5] == g]
        if not rg:
            print("%s | 0" % g); continue
        p = sum(r[3] for r in rg); b = sum(r[4] for r in rg)
        tot_p += p; tot_b += b
        tipi = collections.Counter(r[1] for r in rg)
        print("%s | %d | %d | %d | %.3f | %.4f | %s" % (g, len(rg), p, b, b / 2**30, b * 8 / p,
              ", ".join("%s: %d" % kv for kv in tipi.most_common())))
    print("TOTALE | %d | %d | %d | %.3f | %.4f |" % (len(righe), tot_p, tot_b, tot_b / 2**30, tot_b * 8 / tot_p))
    ep = sum(r[3] for r in righe if r[5] in GRUPPI[:3]); eb = sum(r[4] for r in righe if r[5] in GRUPPI[:3])
    print("esperti (gate+up+down): %d parametri, attuale %.3f GiB (%.4f bpw)" % (ep, eb / 2**30, eb * 8 / ep))
    for nome_t, bpw in (("Q3_K", 3.4375), ("IQ3_XXS", 3.0625)):
        gib = ep * bpw / 8 / 2**30
        print("  se tutti %s (%.4f bpw): %.3f GiB (-%.3f GiB)" % (nome_t, bpw, gib, eb / 2**30 - gib))


if __name__ == "__main__":
    main()
