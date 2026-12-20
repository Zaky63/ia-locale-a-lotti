#!/usr/bin/env python3
"""OS4IA-S02 H16 (L17) — prepara le voci dei tre test standard, una volta e per tutti i modelli.
Ingresso (cartella data/): ifbench.parquet (allenai/IFBench_test @ed7c1245), mmlupro_test.parquet (TIGER-Lab/MMLU-Pro @b189ec76),
supergpqa_all.jsonl (m-a-p/SuperGPQA @4430d445). Uscita (cartella voci/): ifbench.jsonl, mmlupro.jsonl, supergpqa.jsonl.
Campione fissato prima di misurare: IFBench tutte le 300; MMLU-Pro 70 per categoria (14 categorie, 980); SuperGPQA 1.000
stratificate per disciplina in proporzione (resti più grandi). Seme 42. Uso: python3 -I prepara_h16.py data voci"""
import json, random, sys, os
import pyarrow.parquet as pq

LETTERE = "ABCDEFGHIJ"
ISTR = ("Answer the following multiple choice question. There is only one correct answer. "
        "Reply with only the letter of the correct option, nothing else.")

def domanda(q, opzioni):
    righe = [ISTR, "", "Question: " + q.strip(), "", "Options:"]
    righe += [f"{LETTERE[i]}) {str(o).strip()}" for i, o in enumerate(opzioni)]
    return "\n".join(righe)

def scrivi(p, voci):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for v in voci:
            f.write(json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n")

def main(dati, uscita):
    os.makedirs(uscita, exist_ok=True)
    # IFBench: tutte, nell'ordine del file
    ifb = pq.read_table(os.path.join(dati, "ifbench.parquet")).to_pylist()
    v = []
    for r in ifb:
        kw = [{k: x for k, x in (d or {}).items() if x is not None} for d in r["kwargs"]]
        v.append({"id": "ifb-" + str(r["key"]), "test": "ifbench", "prompt": r["prompt"],
                  "instruction_id_list": list(r["instruction_id_list"]), "kwargs": kw, "max_tokens": 2048})
    scrivi(os.path.join(uscita, "ifbench.jsonl"), v)
    # MMLU-Pro: 70 per categoria
    mm = pq.read_table(os.path.join(dati, "mmlupro_test.parquet")).to_pylist()
    rng = random.Random(42)
    v = []
    for cat in sorted({r["category"] for r in mm}):
        righe = sorted((r for r in mm if r["category"] == cat), key=lambda r: r["question_id"])
        for r in sorted(rng.sample(righe, 70), key=lambda r: r["question_id"]):
            assert LETTERE[r["answer_index"]] == r["answer"]
            v.append({"id": "mmlu-" + str(r["question_id"]), "test": "mmlupro", "gruppo": cat,
                      "prompt": domanda(r["question"], r["options"]), "n_opzioni": len(r["options"]),
                      "giusta": r["answer"], "max_tokens": 32})
    scrivi(os.path.join(uscita, "mmlupro.jsonl"), v)
    # SuperGPQA: 1.000 per disciplina, in proporzione
    sg = [json.loads(l) for l in open(os.path.join(dati, "supergpqa_all.jsonl"), encoding="utf-8")]
    disc = sorted({r["discipline"] for r in sg})
    n = {d: sum(1 for r in sg if r["discipline"] == d) for d in disc}
    quota = {d: 1000 * n[d] / len(sg) for d in disc}
    k = {d: int(quota[d]) for d in disc}
    for d in sorted(disc, key=lambda d: (-(quota[d] - k[d]), d))[:1000 - sum(k.values())]:
        k[d] += 1
    rng = random.Random(42)
    v = []
    for d in disc:
        righe = sorted((r for r in sg if r["discipline"] == d), key=lambda r: r["uuid"])
        for r in sorted(rng.sample(righe, k[d]), key=lambda r: r["uuid"]):
            assert r["options"][LETTERE.index(r["answer_letter"])] == r["answer"]
            v.append({"id": "sg-" + r["uuid"], "test": "supergpqa", "gruppo": d, "difficolta": r["difficulty"],
                      "prompt": domanda(r["question"], r["options"]), "n_opzioni": len(r["options"]),
                      "giusta": r["answer_letter"], "max_tokens": 32})
    scrivi(os.path.join(uscita, "supergpqa.jsonl"), v)
    print(json.dumps({"supergpqa_quote": k}, ensure_ascii=False))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
