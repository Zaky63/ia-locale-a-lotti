#!/usr/bin/env python3
"""OS4IA-S02 H21, diagnosi del 21/12 (sola lettura; non sostituisce cancello_h21.json). Cancello come lo scrive il BR §3, con il server della copia gia' in ascolto:
 A = transformers apply_chat_template(add_generation_prompt=True, tokenize=True);  B = /apply-template del server + /tokenize(add_special=true, parse_special=true).
Conta A != B, i BOS in B, la relazione fra la stringa di transformers e quella del server; poi 20 voci reali a /v1/chat/completions (max_tokens 1, cache_prompt false)
confrontando usage.prompt_tokens con len(A) (le risposte non si guardano e non si salvano).
Uso: python3 -I cancello_h21_bis.py <hf_dir> <voci.jsonl> <porta> <uscita.json>"""
import json, os, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h21_prompt import costruisci
hf, voci_p, porta, out_p = sys.argv[1:5]
from transformers import AutoTokenizer
at = AutoTokenizer.from_pretrained(hf)
BOS = at.convert_tokens_to_ids("<|begin_of_text|>")
def post(ep, d, t=600):
    r = urllib.request.Request("http://127.0.0.1:%s%s" % (porta, ep), data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
voci = [json.loads(l) for l in open(voci_p, encoding="utf-8") if l.strip()]
diverse, bos_ok, bos_conteggi, str_ok, lenA = [], 0, {}, 0, []
for v in voci:
    msg = [{"role": "user", "content": costruisci(v)}]
    A = at.apply_chat_template(msg, add_generation_prompt=True, tokenize=True)
    if isinstance(A, dict) or hasattr(A, "keys"): A = A["input_ids"]
    Astr = at.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
    s = post("/apply-template", {"messages": msg})["prompt"]
    B = post("/tokenize", {"content": s, "add_special": True, "parse_special": True})["tokens"]
    lenA.append(len(A))
    if A != B:
        k = next((j for j, (a, b) in enumerate(zip(A, B)) if a != b), min(len(A), len(B)))
        diverse.append({"id": v["id"], "pos": k, "len_A": len(A), "len_B": len(B), "A": A[max(0, k - 3):k + 4], "B": B[max(0, k - 3):k + 4]})
    nb = B.count(BOS); bos_conteggi[nb] = bos_conteggi.get(nb, 0) + 1
    if nb == 1 and B[0] == BOS: bos_ok += 1
    if Astr == "<|begin_of_text|>" + s: str_ok += 1
r = {"voci": len(voci), "id_BOS": BOS, "A_diverso_da_B": len(diverse), "voci_con_BOS_una_volta_in_posizione_0_in_B": bos_ok, "conteggio_BOS_in_B": {str(k): n for k, n in sorted(bos_conteggi.items())},
     "stringa_transformers_uguale_a_BOS_piu_stringa_server": str_ok, "token_totali_A": sum(lenA), "esempi_differenze": diverse[:10]}
chat = []
for i in range(0, 1000, 50):
    v = voci[i]; msg = [{"role": "user", "content": costruisci(v)}]
    A = at.apply_chat_template(msg, add_generation_prompt=True, tokenize=True)
    if hasattr(A, "keys"): A = A["input_ids"]
    u = post("/v1/chat/completions", {"model": "m", "messages": msg, "max_tokens": 1, "cache_prompt": False, "temperature": 0})["usage"]["prompt_tokens"]
    chat.append({"indice": i, "id": v["id"], "len_A": len(A), "prompt_tokens_server": u, "uguali": u == len(A)})
r["chat_completions_20_voci"] = {"uguali": sum(1 for c in chat if c["uguali"]), "su": len(chat), "voci": chat}
json.dump(r, open(out_p, "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: r[k] for k in ("voci", "A_diverso_da_B", "voci_con_BOS_una_volta_in_posizione_0_in_B", "conteggio_BOS_in_B", "stringa_transformers_uguale_a_BOS_piu_stringa_server")}, ensure_ascii=False), "chat uguali", r["chat_completions_20_voci"]["uguali"], "su", len(chat))
