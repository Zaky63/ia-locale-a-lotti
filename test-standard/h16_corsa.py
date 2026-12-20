#!/usr/bin/env python3
"""OS4IA-S02 H16 — manda le voci di un test a un llama-server già avviato e scrive le risposte grezze (solo libreria standard).
Uso: python3 -I h16_corsa.py --voci voci/mmlupro.jsonl --out esiti/Q36/mmlupro.jsonl --modello Q36 [--paralleli 4] [--ids ids.txt]
Riprendibile: salta le voci già scritte senza errore. Codici: 0 = tutte le voci hanno una risposta; 2 = alcune voci con errore;
3 = server irraggiungibile (corsa fermata); 4 = argomenti o file sbagliati.
Condizioni fisse (BR H16 §5): temperatura 0, seme 42, max_tokens dalla voce; il ragionamento si spegne sul server."""
import argparse, json, os, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

def chiedi(url, voce, timeout, kwargs):
    corpo = {"messages": [{"role": "user", "content": voce["prompt"]}], "temperature": 0, "seed": 42,
             "max_tokens": voce["max_tokens"], "stream": False}
    if kwargs:
        corpo["chat_template_kwargs"] = kwargs
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(corpo).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    c = d["choices"][0]; m = c.get("message") or {}
    u = d.get("usage") or {}; tm = d.get("timings") or {}
    return {"content": m.get("content") or "", "reasoning_chars": len(m.get("reasoning_content") or ""),
            "finish_reason": c.get("finish_reason"), "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"), "prompt_ms": tm.get("prompt_ms"),
            "predicted_ms": tm.get("predicted_ms"), "wall_s": round(time.time() - t0, 2)}

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--voci", required=True); a.add_argument("--out", required=True); a.add_argument("--modello", required=True)
    a.add_argument("--url", default="http://127.0.0.1:8080"); a.add_argument("--paralleli", type=int, default=4)
    a.add_argument("--timeout", type=int, default=3600); a.add_argument("--ids"); a.add_argument("--kwargs", default="")
    o = a.parse_args()
    kwargs = json.loads(o.kwargs) if o.kwargs else None
    try:
        voci = [json.loads(l) for l in open(o.voci, encoding="utf-8") if l.strip()]
    except OSError as e:
        print("ERRORE voci: %s" % e, file=sys.stderr); return 4
    if o.ids:
        scelti = [x.strip() for x in open(o.ids, encoding="utf-8") if x.strip()]
        per_id = {v["id"]: v for v in voci}
        voci = [per_id[i] for i in scelti if i in per_id]
    fatte = set()
    if os.path.exists(o.out):
        for l in open(o.out, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if not r.get("errore"):
                    fatte.add(r["id"])
    da_fare = [v for v in voci if v["id"] not in fatte]
    print("[%s] %s: %d voci, %d già fatte, %d da fare" % (time.strftime("%F %T"), os.path.basename(o.voci), len(voci), len(fatte), len(da_fare)), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(o.out)), exist_ok=True)
    lock = threading.Lock(); fermo = threading.Event()
    stato = {"consecutivi": 0, "errori": 0, "fatte": 0}
    f = open(o.out, "a", encoding="utf-8")

    def lavora(v):
        if fermo.is_set():
            return
        ris, err = None, None
        for tentativo in range(3):
            try:
                ris = chiedi(o.url, v, o.timeout, kwargs); err = None; break
            except urllib.error.HTTPError as e:
                err = "HTTP %d: %s" % (e.code, e.read()[:300].decode("utf-8", "replace"))
                if e.code < 500:
                    break
            except Exception as e:  # connessione rifiutata, timeout, risposta illeggibile
                err = "%s: %s" % (type(e).__name__, str(e)[:300])
            if fermo.is_set():
                break
            time.sleep(15)
        riga = {"id": v["id"], "test": v["test"], "modello": o.modello, "t": time.strftime("%F %T")}
        riga.update(ris if ris else {"errore": err})
        with lock:
            f.write(json.dumps(riga, ensure_ascii=False) + "\n"); f.flush()
            if ris:
                stato["consecutivi"] = 0; stato["fatte"] += 1
                if stato["fatte"] % 100 == 0:
                    print("[%s] %d fatte" % (time.strftime("%F %T"), stato["fatte"]), flush=True)
            else:
                stato["errori"] += 1; stato["consecutivi"] += 1
                print("[%s] errore su %s: %s" % (time.strftime("%F %T"), v["id"], err), flush=True)
                if stato["consecutivi"] >= 5 and "HTTP" not in (err or ""):
                    fermo.set()

    with ThreadPoolExecutor(max_workers=o.paralleli) as ex:
        list(ex.map(lavora, da_fare))
    f.close()
    print("[%s] fine: %d nuove risposte, %d errori%s" % (time.strftime("%F %T"), stato["fatte"], stato["errori"],
          ", server irraggiungibile: corsa fermata" if fermo.is_set() else ""), flush=True)
    if fermo.is_set():
        return 3
    return 2 if stato["errori"] else 0

if __name__ == "__main__":
    sys.exit(main())
