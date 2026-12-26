#!/usr/bin/env python3
"""H23: token di riferimento (Hugging Face) delle 4.580 voci del banco. Uso: prompt.py CARTELLA_TOKENIZER CARTELLA_VOCI USCITA"""
import json, os, sys
from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained(sys.argv[1]); g2 = []; n = 0
with open(os.path.join(sys.argv[3], "g1_rif.jsonl"), "w") as f:
    for t in ("mmlupro", "supergpqa", "ifbench", "unanswerable", "inconsistent", "counterfactual", "squadit"):
        for k, l in enumerate(open(os.path.join(sys.argv[2], t + ".jsonl"), encoding="utf-8")):
            v = json.loads(l); a = tk.apply_chat_template([{"role": "user", "content": v["prompt"]}], add_generation_prompt=True, tokenize=True, enable_thinking=False)
            if hasattr(a, "keys"): a = a["input_ids"]
            a = list(a); n += 1; f.write(json.dumps({"id": v["id"], "test": t, "prompt": v["prompt"], "ids": a}) + "\n")
            if k < 5: g2.append(a)
open(os.path.join(sys.argv[3], "g2_ids.txt"), "w").write("\n".join(" ".join(map(str, a)) for a in g2) + "\n")
print(n, "voci; G2:", len(g2), "domande,", sum(map(len, g2)), "token")
