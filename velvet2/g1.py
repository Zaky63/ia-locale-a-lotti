#!/usr/bin/env python3
"""H23 G1: token del server contro Hugging Face su tutte le voci, piu' il conteggio di 20 richieste vere. Uso: g1.py g1_rif.jsonl PORTA esito.json"""
import json, sys, urllib.request
def post(ep, d):
    r = urllib.request.Request("http://127.0.0.1:%s%s" % (sys.argv[2], ep), data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())
V = [json.loads(l) for l in open(sys.argv[1])]; diff = []; bos = 0; tot = 0
for v in V:
    m = [{"role": "user", "content": v["prompt"]}]; s = post("/apply-template", {"messages": m})["prompt"]
    b = post("/tokenize", {"content": s, "add_special": True, "parse_special": True})["tokens"]; a = v["ids"]; tot += len(a)
    bos += b.count(1) == 1 and b[0] == 1
    if a != b:
        k = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        diff.append({"id": v["id"], "pos": k, "len": [len(a), len(b)], "hf": a[max(0, k-3):k+5], "server": b[max(0, k-3):k+5], "fine_server": s[-80:]})
c = []
for v in V[::229]:
    u = post("/v1/chat/completions", {"messages": [{"role": "user", "content": v["prompt"]}], "max_tokens": 1, "cache_prompt": False, "temperature": 0})["usage"]["prompt_tokens"]
    c.append(u == len(v["ids"]))
e = {"voci": len(V), "token": tot, "diverse": len(diff), "bos_una_volta": bos, "richieste_vere_uguali": [sum(c), len(c)]}
e["passa"] = not diff and bos == len(V) and all(c)
json.dump({"esito": e, "esempi": diff[:10]}, open(sys.argv[3], "w"), indent=1); print(json.dumps(e)); print(json.dumps(diff[:2]))
