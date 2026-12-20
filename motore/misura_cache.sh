#!/usr/bin/env bash
# OS4IA-S01 — Fase 2b: llama-server, strati interi di esperti in VRAM contro cache degli esperti (--moe-cache-mib).
#
# Uso:   bash misura_cache.sh ETICHETTA_MACCHINA [--redo] [CONFIG[:MIB] ...]
#   CONFIG   A B C D E F (default: tutte); ":MIB" sovrascrive --moe-cache-mib (es. B:3584)
#   --redo   rimisura anche le configurazioni già presenti (stessa macchina, config e cache)
#
# Variabili d'ambiente (default: da env.sh accanto allo script, se esiste):
#   S01_LLAMA, S01_MODEL, LD_LIBRARY_PATH   come in misura.sh
#   S01_RESULTS   default <cartella script>/risultati    -> cache.jsonl
#   S01_LOGS      default $HOME/s01/runs/fase2b           -> log del server, campioni, metriche
#   S01_PROMPTS   default <cartella script>/prompt_cache.jsonl
#   S01_PORT      default 8080 (solo 127.0.0.1)
#   VRAM_LIMIT_MIB  default 15500: oltre questo picco la corsa è marcata "invalid_vram" (solo profilo pc)
#   S01_PROFILE   "pc" o "z440" (default: dall'etichetta; z440-* -> z440, tutto il resto -> pc)
#   S01_N_PROMPT  solo per prove brevi: numero di prompt per gruppo (default: tutti)
#   S01_GIRI      solo per prove brevi: numero di giri per gruppo (default: 2)
#   S01_GRUPPI    solo per prove brevi: gruppi da eseguire, separati da spazio (default: "omogeneo misto")
#
# Profilo pc: comportamento della Fase 2b (8 thread, A-F, risultati/cache.jsonl, log in ~/s01/runs/fase2b, soglia VRAM 15500).
# Profilo z440 (Fase 5): 4 thread, A-F più G (aggiunta: --n-cpu-moe 10), risultati/cache_<ETICHETTA>.jsonl, log in
#   ~/s01/runs/fase5b; nessuna soglia di VRAM (valida se il server carica e risponde); ogni riga porta anche profilo,
#   driver NVIDIA e thread; una configurazione non parte se il servizio llama-server è attivo.
# Requisiti: bash, python3, nvidia-smi, /proc/meminfo. Nessuna dipendenza da WSL, curl non necessario.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -z "${S01_LLAMA:-}" ] && [ -f "$HERE/env.sh" ] && source "$HERE/env.sh"
: "${S01_LLAMA:?S01_LLAMA non impostata}"; : "${S01_MODEL:?S01_MODEL non impostata}"
PROMPTS="${S01_PROMPTS:-$HERE/prompt_cache.jsonl}"; PORT="${S01_PORT:-8080}"
VRAM_LIMIT="${VRAM_LIMIT_MIB:-15500}"; SAMPLE_SEC="${SAMPLE_SEC:-0.5}"
SERVER="$S01_LLAMA/llama-server"

MACHINE="${1:-}"; [ -z "$MACHINE" ] && { echo "uso: $0 ETICHETTA_MACCHINA [--redo] [CONFIG[:MIB] ...]" >&2; exit 64; }
shift; REDO=0; [ "${1:-}" = "--redo" ] && { REDO=1; shift; }
case "${S01_PROFILE:-}" in
  pc|z440) PROFILE="$S01_PROFILE" ;;
  "") case "$MACHINE" in z440*) PROFILE=z440 ;; *) PROFILE=pc ;; esac ;;
  *) echo "ERRORE: S01_PROFILE deve essere pc o z440" >&2; exit 64 ;;
esac
if [ "$PROFILE" = z440 ]; then
  RESULTS="${S01_RESULTS:-$HERE/risultati}"; LOGS="${S01_LOGS:-$HOME/s01/runs/fase5b}"; JSONL_NAME="cache_${MACHINE}.jsonl"; THREADS=4
else
  RESULTS="${S01_RESULTS:-$HERE/risultati}"; LOGS="${S01_LOGS:-$HOME/s01/runs/fase2b}"; JSONL_NAME="cache.jsonl"; THREADS=8
fi
command -v nvidia-smi >/dev/null 2>&1 || { echo "ERRORE: nvidia-smi non trovato: impossibile misurare la VRAM. Stop." >&2; exit 69; }
command -v python3 >/dev/null 2>&1 || { echo "ERRORE: python3 non trovato. Stop." >&2; exit 69; }
[ -x "$SERVER" ] || { echo "ERRORE: llama-server non eseguibile: $SERVER" >&2; exit 69; }
[ -r "$S01_MODEL" ] && [ -r "$PROMPTS" ] || { echo "ERRORE: modello o prompt non leggibili" >&2; exit 69; }
mkdir -p "$RESULTS" "$LOGS"; JSONL="$RESULTS/$JSONL_NAME"; touch "$JSONL"
# versione di llama.cpp, es. "version: 1.1.0-dev (build 12864, commit 2924a0e26)"
SERVER_VERSION="$("$SERVER" --version 2>&1 | grep -m1 -E '^version:')"

# config | n-cpu-moe | moe-cache-mib | nota
declare -A NC=( [A]=24 [B]=24 [C]=32 [D]=32 [E]=12 [F]=14 )
declare -A MIB=( [A]=0 [B]=4096 [C]=0 [D]=7168 [E]=0 [F]=0 )
declare -A NOTE=( [A]="24 strati in RAM, senza cache" [B]="24 strati in RAM, con cache" [C]="32 strati in RAM, senza cache" [D]="32 strati in RAM, con cache" [E]="riferimento: 12 strati in RAM, senza cache" [F]="riferimento a pari VRAM della B" )
if [ "$PROFILE" = z440 ]; then
  NC[G]=10; MIB[G]=0; NOTE[G]="AGGIUNTA Fase 5: 10 strati in RAM, senza cache (il 10 regge con contesto 8192?)"
  SEL=("$@"); [ ${#SEL[@]} -eq 0 ] && SEL=(A B C D E F G)
else
  SEL=("$@"); [ ${#SEL[@]} -eq 0 ] && SEL=(A B C D E F)
fi
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"

# Nota: in llama.cpp b12864 "--no-mmap" non esiste più; l'equivalente è "-lm none" (usato qui, come in misura.sh).
COMMON=(-ngl 99 -fa on -lm none -t "$THREADS" -c 8192 --parallel 1 --host 127.0.0.1 --port "$PORT" --metrics)

vram_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
mem_sample() { awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} /^SwapTotal:/{st=$2} /^SwapFree:/{sf=$2} END{printf "%d %d", (t-a)/1024, (st-sf)/1024}' /proc/meminfo; }

ollama_check() {
  command -v ollama >/dev/null 2>&1 || return 0
  for k in $(seq 1 20); do
    [ -z "$(ollama ps 2>/dev/null | tail -n +2)" ] && return 0
    echo "  ollama ps non vuoto, attendo 30 s ($k/20)"; sleep 30
  done
  echo "ERRORE: ollama ha ancora un modello caricato dopo 10 minuti. Stop." >&2; exit 75
}

done_already() {
  python3 -I - "$JSONL" "$MACHINE" "$1" "$2" <<'PY'
import json, sys
f, m, c, mib = sys.argv[1:]
for l in open(f):
    try: r = json.loads(l)
    except Exception: continue
    if r.get("machine") == m and r.get("config") == c and str(r.get("moe_cache_mib")) == mib and r.get("status") == "ok":
        sys.exit(0)
sys.exit(1)
PY
}

for S in "${SEL[@]}"; do
  CFG="${S%%:*}"; CM="${MIB[$CFG]:-}"; [ -z "${NC[$CFG]:-}" ] && { echo "config sconosciuta: $CFG" >&2; continue; }
  [[ "$S" == *:* ]] && CM="${S#*:}"
  if [ $REDO -eq 0 ] && done_already "$CFG" "$CM"; then echo "[$CFG cache=$CM] già misurata, salto"; continue; fi
  ollama_check
  if [ "$PROFILE" = z440 ] && command -v systemctl >/dev/null 2>&1 && [ "$(systemctl is-active llama-server 2>/dev/null)" = active ]; then
    echo "[$CFG] SALTATA: il servizio llama-server è attivo" >&2; continue
  fi
  if python3 -I -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1',$PORT))==0 else 1)"; then
    echo "ERRORE: la porta $PORT è già occupata. Stop." >&2; exit 75
  fi

  STAMP="$(date +%Y%m%d-%H%M%S)"; BASE="$LOGS/${MACHINE}_${CFG}_c${CM}_${STAMP}"
  ARGS=("${COMMON[@]}" --n-cpu-moe "${NC[$CFG]}"); [ "$CM" != "0" ] && ARGS+=(--moe-cache-mib "$CM")
  VRAM0="$(vram_used)"; read -r RAM0 SWAP0 <<<"$(mem_sample)"
  echo "[$CFG] n-cpu-moe=${NC[$CFG]} moe-cache-mib=$CM (VRAM prima $VRAM0 MiB)"

  ( while :; do echo "$(date +%s.%N) $(vram_used) $(mem_sample)"; sleep "$SAMPLE_SEC"; done ) > "$BASE.samples" &
  MON=$!
  T0=$(date +%s.%N)
  "$SERVER" -m "$S01_MODEL" "${ARGS[@]}" > "$BASE.server.log" 2>&1 &
  SPID=$!
  echo "  llama-server PID $SPID"

  python3 -I - "$PORT" "$PROMPTS" "$BASE" "$SPID" "${S01_N_PROMPT:-0}" "${S01_GIRI:-2}" "${S01_GRUPPI:-omogeneo misto}" <<'PY'
import json, sys, time, urllib.request, os
port, prompts, base, spid = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
n_prompt, giri, gruppi = int(sys.argv[5]), int(sys.argv[6]), sys.argv[7].split()
url = f"http://127.0.0.1:{port}"
def get(path, timeout=10):
    with urllib.request.urlopen(url + path, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")
t0 = time.time(); ready = False
while time.time() - t0 < 600:
    try:
        os.kill(spid, 0)
    except OSError:
        print("  server terminato prima di essere pronto"); sys.exit(3)
    try:
        st, _ = get("/health", 5)
        if st == 200: ready = True; break
    except Exception:
        pass
    time.sleep(1)
if not ready:
    print("  server non pronto entro 600 s"); sys.exit(4)
load_s = round(time.time() - t0, 1)
P = [json.loads(l) for l in open(prompts) if l.strip()]
out = open(base + ".requests.jsonl", "w")
for group in gruppi:
    for rnd in range(1, giri + 1):
        scelti = [x for x in P if x["group"] == group]
        if n_prompt > 0:
            scelti = scelti[:n_prompt]
        for p in scelti:
            body = json.dumps({"prompt": p["prompt"], "n_predict": 256, "temperature": 0, "seed": 42,
                               "cache_prompt": False, "ignore_eos": True}).encode()
            req = urllib.request.Request(url + "/completion", data=body, headers={"Content-Type": "application/json"})
            t = time.time()
            with urllib.request.urlopen(req, timeout=900) as r:
                resp = json.loads(r.read())
            tm = resp.get("timings", {})
            rec = dict(group=group, round=rnd, prompt_id=p["id"], t_start=t, wall_s=round(time.time() - t, 2),
                       prompt_n=tm.get("prompt_n"), pp_ts=tm.get("prompt_per_second"), prompt_ms=tm.get("prompt_ms"),
                       predicted_n=tm.get("predicted_n"), tg_ts=tm.get("predicted_per_second"), predicted_ms=tm.get("predicted_ms"))
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(f"  {group} giro {rnd} {p['id']}: prompt {rec['prompt_n']} tok {rec['pp_ts']:.1f} t/s | gen {rec['predicted_n']} tok {rec['tg_ts']:.2f} t/s")
        try:
            st, m = get("/metrics")
            open(base + f".metrics_{group}_r{rnd}.txt", "w").write(m)
        except Exception as e:
            open(base + f".metrics_{group}_r{rnd}.txt", "w").write(f"# errore: {e}\n")
for path, name in (("/props", "props"), ("/slots", "slots")):
    try:
        st, txt = get(path)
        open(base + f".{name}.json", "w").write(txt)
    except Exception as e:
        open(base + f".{name}.json", "w").write(json.dumps({"errore": str(e)}))
open(base + ".load_s", "w").write(str(load_s))
PY
  RC=$?
  # spegne SOLO il server avviato da questo script
  kill "$SPID" 2>/dev/null; for k in $(seq 1 30); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
  kill -9 "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null
  kill $MON 2>/dev/null; wait $MON 2>/dev/null
  DUR=$(python3 -I -c "import time; print(round(time.time()-$T0,1))")

  python3 -I - "$JSONL" "$BASE" "$MACHINE" "$CFG" "${NC[$CFG]}" "$CM" "${NOTE[$CFG]}" "$RC" "$DUR" "$VRAM0" "$RAM0" "$SWAP0" "$VRAM_LIMIT" "${ARGS[*]}" "$S01_MODEL" "$SERVER_VERSION" "$PROFILE" "$DRIVER" "$THREADS" <<'PY'
import json, sys, os, re, datetime
(jsonl, base, machine, cfg, nc, cm, note, rc, dur, vram0, ram0, swap0, vlim, args, model, sver, profile, driver, threads) = sys.argv[1:]
v = []; r = []; s = []
for l in open(base + ".samples"):
    p = l.split()
    if len(p) == 4 and all(x.isdigit() for x in p[1:]):
        v.append(int(p[1])); r.append(int(p[2])); s.append(int(p[3]))
log = open(base + ".server.log", errors="replace").read()
m = (re.search(r"build (\d+), commit (\w+)", sver) or re.search(r"build: (\d+) \((\w+)\)", log)
     or re.search(r"build_info: b(\d+)-(\w+)", log))
moe_lines = [l.strip() for l in log.splitlines() if "moe" in l.lower() and "cache" in l.lower()][-6:]
status = "ok" if rc == "0" else "error"
vpk = max(v) if v else None
if profile != "z440" and status == "ok" and vpk is not None and vpk > int(vlim): status = "invalid_vram"
if profile == "z440" and status != "ok":
    if re.search(r"out of memory|cudaMalloc failed|failed to allocate|unable to allocate", log, re.I):
        note = note + "; ERRORE: memoria insufficiente al caricamento del modello (vedi " + base + ".server.log)"
    else:
        note = note + "; ERRORE: server non pronto o terminato (rc=" + rc + ", vedi " + base + ".server.log)"
reqs = [json.loads(l) for l in open(base + ".requests.jsonl")] if os.path.exists(base + ".requests.jsonl") else []
common = dict(machine=machine, config=cfg, n_cpu_moe=int(nc), moe_cache_mib=int(cm), note=note,
              date=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), status=status, rc=int(rc),
              llama_cpp=f"b{m.group(1)}" if m else None, build_commit=m.group(2) if m else None,
              model=os.path.basename(model), server_args=args,
              request=dict(n_predict=256, temperature=0, seed=42, cache_prompt=False, ignore_eos=True),
              vram_before_mib=int(vram0), vram_peak_mib=vpk, ram_used_before_mib=int(ram0),
              ram_used_peak_mib=max(r) if r else None, swap_used_before_mib=int(swap0), swap_used_peak_mib=max(s) if s else None,
              session_s=float(dur), load_s=float(open(base + ".load_s").read()) if os.path.exists(base + ".load_s") else None,
              server_moe_cache_log=moe_lines, log_base=base)
if profile == "z440":
    common.update(profile=profile, nvidia_driver=driver, threads=int(threads))
with open(jsonl, "a") as f:
    if not reqs:
        f.write(json.dumps(dict(common, status="error" if status == "ok" else status), ensure_ascii=False) + "\n")
    for q in reqs:
        f.write(json.dumps(dict(common, **q), ensure_ascii=False) + "\n")
print(f"  -> status={status} vram_peak={vpk} ram_peak={common['ram_used_peak_mib']} swap_peak={common['swap_used_peak_mib']} richieste={len(reqs)} durata={dur}s")
for l in moe_lines: print("     log:", l[:200])
PY
done
echo "fine. risultati: $JSONL"
