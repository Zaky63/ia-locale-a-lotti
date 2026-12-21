#!/usr/bin/env python3
"""OS4IA-S02 H21, diagnosi del 21/12: prova di carico in VRAM. 4 richieste insieme sulle 4 voci piu' lunghe (max_tokens 64, risposte scartate),
con il picco di VRAM campionato ogni 0,5 s. Uso: python3 -I prova_vram_h21.py <voci.jsonl> <porta> <uscita.json>"""
import json, os, subprocess, sys, threading, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h21_prompt import costruisci
voci_p, porta, out_p = sys.argv[1:4]
def vram(): return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0])
def post(ep, d, t=900):
    r = urllib.request.Request("http://127.0.0.1:%s%s" % (porta, ep), data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
voci = [json.loads(l) for l in open(voci_p, encoding="utf-8") if l.strip()]
lunghe = sorted(voci, key=lambda v: -len(costruisci(v)))[:4]
v0 = vram(); picco = [v0]; fine = [False]
def campiona():
    while not fine[0]:
        picco.append(vram()); time.sleep(0.5)
th = threading.Thread(target=campiona); th.start()
ris = [None] * 4
def run(i):
    t0 = time.time()
    r = post("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": costruisci(lunghe[i])}], "max_tokens": 64, "temperature": 0, "cache_prompt": False})
    ris[i] = {"id": lunghe[i]["id"], "caratteri": len(costruisci(lunghe[i])), "prompt_tokens": r["usage"]["prompt_tokens"], "completion_tokens": r["usage"]["completion_tokens"], "secondi": round(time.time() - t0, 2),
              "token_s_generazione": round(r["timings"]["predicted_per_second"], 2) if "timings" in r else None, "token_s_lettura": round(r["timings"]["prompt_per_second"], 2) if "timings" in r else None}
t0 = time.time(); ts = [threading.Thread(target=run, args=(i,)) for i in range(4)]
[t.start() for t in ts]; [t.join() for t in ts]
fine[0] = True; th.join(); time.sleep(1)
out = {"vram_prima_MiB": v0, "vram_picco_con_4_richieste_MiB": max(picco), "vram_dopo_MiB": vram(), "secondi_totali": round(time.time() - t0, 2), "richieste": ris}
json.dump(out, open(out_p, "w"), indent=1)
print(json.dumps(out))
