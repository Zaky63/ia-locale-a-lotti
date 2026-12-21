#!/usr/bin/env python3
"""OS4IA-S02 H21 passo 5 - cancello dei token (BR §3). Per ognuna delle 1.000 voci confronta, con il server della copia gia' in ascolto:
 1. /apply-template del server  contro  transformers apply_chat_template(add_generation_prompt=True, tokenize=False);
 2. /tokenize (add_special false, parse_special true) contro tokenizers sulla stessa stringa (add_special_tokens=False).
Basta una differenza e H21 non si fa. Uso: python3 -I cancello_h21.py <hf_dir> <voci.jsonl> <porta> <uscita.json>"""
import hashlib, json, sys, urllib.request, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h21_prompt import costruisci
hf, voci_p, porta, out_p = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
from transformers import AutoTokenizer
from tokenizers import Tokenizer
import transformers, tokenizers
at = AutoTokenizer.from_pretrained(hf)
tk = Tokenizer.from_file(os.path.join(hf, "tokenizer.json"))
def post(ep, d):
    r = urllib.request.Request("http://127.0.0.1:%s%s" % (porta, ep), data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=120).read())
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
voci = [json.loads(l) for l in open(voci_p, encoding="utf-8") if l.strip()]
diff_prompt, diff_tok, n_tok = [], [], 0
for i, v in enumerate(voci):
    msg = [{"role": "user", "content": costruisci(v)}]
    hf_prompt = at.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
    sv_prompt = post("/apply-template", {"messages": msg})["prompt"]
    if sv_prompt != hf_prompt:
        k = next((j for j, (a, b) in enumerate(zip(sv_prompt, hf_prompt)) if a != b), min(len(sv_prompt), len(hf_prompt)))
        diff_prompt.append({"id": v["id"], "pos": k, "server": sv_prompt[max(0, k - 30):k + 30], "hf": hf_prompt[max(0, k - 30):k + 30]})
    ids_hf = tk.encode(hf_prompt, add_special_tokens=False).ids
    ids_sv = post("/tokenize", {"content": hf_prompt, "add_special": False, "parse_special": True})["tokens"]
    n_tok += len(ids_hf)
    if ids_sv != ids_hf:
        k = next((j for j, (a, b) in enumerate(zip(ids_sv, ids_hf)) if a != b), min(len(ids_sv), len(ids_hf)))
        diff_tok.append({"id": v["id"], "pos": k, "n_server": len(ids_sv), "n_hf": len(ids_hf), "server": ids_sv[max(0, k - 3):k + 4], "hf": ids_hf[max(0, k - 3):k + 4],
                         "testo_hf": tk.decode(ids_hf[max(0, k - 2):k + 3]), "testo_server": tk.decode(ids_sv[max(0, k - 2):k + 3])})
ok = not diff_prompt and not diff_tok
r = {"voci": len(voci), "token_totali_hf": n_tok, "prompt_diversi": len(diff_prompt), "token_diversi": len(diff_tok), "esito": "1.000 su 1.000 identici" if ok and len(voci) == 1000 else "DIFFERENZE",
     "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
     "impronte": {n: sha(os.path.join(hf, n)) for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")}, "voci_sha256": sha(voci_p),
     "differenze_prompt": diff_prompt[:20], "differenze_token": diff_tok[:20]}
json.dump(r, open(out_p, "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: r[k] for k in ("voci", "token_totali_hf", "prompt_diversi", "token_diversi", "esito")}, ensure_ascii=False))
sys.exit(0 if ok else 3)
