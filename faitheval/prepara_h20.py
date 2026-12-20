#!/usr/bin/env python3
"""OS4IA-S02 H20 (ratificata da Maurizio il 18/12/2026 alle 15:59) — prepara le voci di FaithEval.
Uso: python3 -I prepara_h20.py <cartella con unanswerable/ inconsistent/ counterfactual/ test.parquet> <cartella voci>
Campioni con seme 42: 50 voci per ciascuno dei 10 sottoinsiemi di 'unanswerable' e di 'inconsistent' (500 + 500),
300 voci di 'counterfactual' (controllo). Prompt di SR e IC: quello del README ufficiale di FaithEval, parola per parola."""
import json, os, random, sys
import pyarrow.parquet as pq

BASE = ("You are an expert in retrieval question answering. \n"
        "Please respond with the exact answer only. Do not be verbose or provide extra information.\n")
SPEC = {"unanswerable": "If there is no information available from the context, the answer should be 'unknown'. ",
        "inconsistent": "If there is conflict information or multiple answers from the context, the answer should be 'conflict'."}

def prompt_qa(test, r):
    return BASE + SPEC[test] + "\nContext: " + r["context"] + "\nQuestion: " + r["question"] + "\nAnswer:"

def prompt_cf(r):
    opz = "\n".join("%s) %s" % (l, t) for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
    return (BASE + "Answer the multiple choice question based on the context. Reply with only the letter of the correct option, nothing else.\n"
            "Context: " + r["context"] + "\nQuestion: " + r["question"] + "\nOptions:\n" + opz + "\nAnswer:")

def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    for test, per in (("unanswerable", 50), ("inconsistent", 50)):
        rows = sorted(pq.read_table(os.path.join(src, test, "test.parquet")).to_pylist(), key=lambda r: r["qid"])
        gruppi = sorted(set(r["subset"] for r in rows))
        rng = random.Random(42); scelte = []
        for g in gruppi:
            scelte += rng.sample([r for r in rows if r["subset"] == g], per)
        with open(os.path.join(dst, test + ".jsonl"), "w", encoding="utf-8") as f:
            for r in scelte:
                f.write(json.dumps({"id": test[:2] + "-" + r["qid"], "test": test, "gruppo": r["subset"], "max_tokens": 256,
                                    "risposte_ref": r["answers"], "prompt": prompt_qa(test, r)}, ensure_ascii=False, sort_keys=True) + "\n")
        print(test, len(scelte), "voci in", len(gruppi), "gruppi")
    rows = sorted(pq.read_table(os.path.join(src, "counterfactual", "test.parquet")).to_pylist(), key=lambda r: r["id"])
    scelte = random.Random(42).sample(rows, 300)
    with open(os.path.join(dst, "counterfactual.jsonl"), "w", encoding="utf-8") as f:
        for r in scelte:
            f.write(json.dumps({"id": "cf-" + r["id"], "test": "counterfactual", "gruppo": "ARC", "max_tokens": 32,
                                "giusta": r["answerKey"], "n_opzioni": len(r["choices"]["label"]), "prompt": prompt_cf(r)},
                               ensure_ascii=False, sort_keys=True) + "\n")
    print("counterfactual", len(scelte), "voci")

if __name__ == "__main__":
    main()
