#!/usr/bin/env python3
"""OS4IA-S02 H21 passo 6: dalle 1.000 voci di squad_it_1000.jsonl scrive le voci per il lanciatore h16_corsa.py (id, test, prompt, max_tokens 64)
e l'elenco delle 10 voci della prova di carico (le prime 10, nello stesso ordine per i due modelli). Uso: python3 -I prepara_h21.py <squad_it_1000.jsonl> <cartella_uscita>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h21_prompt import costruisci
voci = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
os.makedirs(sys.argv[2], exist_ok=True)
with open(os.path.join(sys.argv[2], "voci_h21.jsonl"), "w", encoding="utf-8") as f:
    for v in voci: f.write(json.dumps({"id": v["id"], "test": "squadit", "prompt": costruisci(v), "max_tokens": 64}, ensure_ascii=False) + "\n")
with open(os.path.join(sys.argv[2], "ids_prova.txt"), "w") as f:
    for v in voci[:10]: f.write(v["id"] + "\n")
print(len(voci), "voci scritte")
