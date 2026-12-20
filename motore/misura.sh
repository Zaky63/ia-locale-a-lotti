#!/usr/bin/env bash
# OS4IA-S01 — serie di misure llama-bench con -ncmoe (Fase 2).
#
# Uso:   bash misura.sh ETICHETTA_MACCHINA [--redo] [ID_PUNTO ...]
#   ETICHETTA_MACCHINA  es. "pc-wsl-5060ti" o "server-xyz" (obbligatoria)
#   --redo              rimisura i punti indicati (o tutti) anche se già presenti
#   ID_PUNTO ...        limita la corsa a questi punti (default: tutti, vedi POINTS)
#
# Variabili d'ambiente (default: da env.sh accanto a questo script, se esiste):
#   S01_LLAMA     cartella con llama-bench (e le sue librerie)
#   S01_MODEL     file GGUF del modello
#   S01_RESULTS   cartella dei risultati (default: <cartella script>/risultati)
#   S01_LOGS      cartella dei log grezzi (default: $HOME/s01/runs/fase2)
#   SAMPLE_SEC    intervallo di campionamento VRAM/RAM (default 0.5)
#   S01_PROFILE   profilo: "pc" o "z440" (default: dall'etichetta; z440-* -> z440, tutto il resto -> pc)
#   S01_COMMON    sostituisce i parametri comuni di llama-bench (solo per prove brevi), es. "-ngl 99 -fa on -r 1 -p 64 -n 16"
#
# Profilo pc (comportamento originale della Fase 2): risultati in <script>/risultati/misure.jsonl, log in ~/s01/runs/fase2.
# Profilo z440 (Fase 5): 4 thread, risultati in <script>/risultati/misure_<ETICHETTA>.jsonl, log in ~/s01/runs/fase5,
#   ogni riga porta anche la versione del driver NVIDIA; un punto non parte se il servizio llama-server è attivo;
#   un punto che fallisce per VRAM insufficiente viene registrato come errore con il motivo e la serie prosegue.
#   LD_LIBRARY_PATH  deve permettere di trovare libcudart/libcublas/libgomp
#
# Requisiti: bash, python3, nvidia-smi, /proc/meminfo. Nessuna dipendenza da WSL.
# Registra VRAM dedicata, RAM occupata (MemTotal-MemAvailable) e swap usata (SwapTotal-SwapFree), prima e al picco.
# Ogni punto aggiunge una riga JSON a $S01_RESULTS/misure.jsonl.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -z "${S01_LLAMA:-}" ] && [ -f "$HERE/env.sh" ] && source "$HERE/env.sh"
: "${S01_LLAMA:?S01_LLAMA non impostata (cartella di llama-bench)}"
: "${S01_MODEL:?S01_MODEL non impostata (file GGUF)}"
SAMPLE_SEC="${SAMPLE_SEC:-0.5}"
BENCH="$S01_LLAMA/llama-bench"

MACHINE="${1:-}"; [ -z "$MACHINE" ] && { echo "uso: $0 ETICHETTA_MACCHINA [--redo] [ID ...]" >&2; exit 64; }
case "${S01_PROFILE:-}" in
  pc|z440) PROFILE="$S01_PROFILE" ;;
  "") case "$MACHINE" in z440*) PROFILE=z440 ;; *) PROFILE=pc ;; esac ;;
  *) echo "ERRORE: S01_PROFILE deve essere pc o z440" >&2; exit 64 ;;
esac
if [ "$PROFILE" = z440 ]; then
  RESULTS="${S01_RESULTS:-$HERE/risultati}"
  LOGS="${S01_LOGS:-$HOME/s01/runs/fase5}"
  JSONL_NAME="misure_${MACHINE}.jsonl"
else
  RESULTS="${S01_RESULTS:-$HERE/risultati}"
  LOGS="${S01_LOGS:-$HOME/s01/runs/fase2}"
  JSONL_NAME="misure.jsonl"
fi
shift
REDO=0; [ "${1:-}" = "--redo" ] && { REDO=1; shift; }
ONLY=("$@")

command -v nvidia-smi >/dev/null 2>&1 || { echo "ERRORE: nvidia-smi non trovato nel PATH: impossibile misurare la VRAM. Stop." >&2; exit 69; }
command -v python3   >/dev/null 2>&1 || { echo "ERRORE: python3 non trovato. Stop." >&2; exit 69; }
[ -x "$BENCH" ]      || { echo "ERRORE: llama-bench non eseguibile: $BENCH" >&2; exit 69; }
[ -r "$S01_MODEL" ]  || { echo "ERRORE: modello non leggibile: $S01_MODEL" >&2; exit 69; }
mkdir -p "$RESULTS" "$LOGS"
JSONL="$RESULTS/$JSONL_NAME"; touch "$JSONL"

# Parametri comuni (Fase 2); S01_COMMON li sostituisce solo per prove brevi
if [ -n "${S01_COMMON:-}" ]; then read -r -a COMMON <<<"$S01_COMMON"; else COMMON=(-ngl 99 -fa on -r 3 -p 512 -n 128); fi

# Punti: id | ncmoe | thread | depth | load-mode | RAM disponibile minima GiB (0 = nessun controllo) | serie | nota
POINTS=(
  "main-nc12|12|8|0|none|0|principale|"
  "main-nc14|14|8|0|none|0|principale|"
  "main-nc18|18|8|0|none|0|principale|"
  "main-nc24|24|8|0|none|0|principale|"
  "main-nc32|32|8|0|none|0|principale|"
  "main-nc36|36|8|0|none|17|principale|"
  "ctl-nc10|10|8|0|none|0|controllo|VRAM dedicata attesa oltre il limite"
  "ctl-nc40-mmap|40|8|0|mmap|0|controllo|NON CONFRONTABILE: mmap, esperti in page cache"
  "ctl-nc14-t16|14|16|0|none|0|controllo|16 thread"
  "ctl-nc12-d8192|12|8|8192|none|0|controllo|contesto 8192"
  "ctl-nc14-d8192|14|8|8192|none|0|controllo|contesto 8192"
  "ctl-nc18-d8192|18|8|8192|none|0|controllo|contesto 8192"
)
# Profilo z440 (Fase 5): Xeon E5-1620 v3 (4 core / 8 thread), 30974 MiB di RAM, nessun desktop sulla GPU
if [ "$PROFILE" = z440 ]; then
  POINTS=(
    "main-nc12|12|4|0|none|0|principale|"
    "main-nc14|14|4|0|none|0|principale|"
    "main-nc18|18|4|0|none|0|principale|"
    "main-nc24|24|4|0|none|0|principale|"
    "main-nc32|32|4|0|none|20|principale|"
    "main-nc36|36|4|0|none|20|principale|"
    "main-nc40|40|4|0|none|20|principale|tutti gli esperti in RAM, senza mmap (circa 18,4 GiB)"
    "ctl-nc10|10|4|0|none|0|controllo|limite della VRAM"
    "ctl-nc8|8|4|0|none|0|controllo|limite della VRAM"
    "ctl-nc40-mmap|40|4|0|mmap|0|controllo|NON CONFRONTABILE: mmap, esperti in page cache"
    "ctl-nc14-t8|14|8|0|none|0|controllo|8 thread"
    "ctl-nc12-d8192|12|4|8192|none|0|controllo|contesto 8192"
    "ctl-nc14-d8192|14|4|8192|none|0|controllo|contesto 8192"
    "ctl-nc18-d8192|18|4|8192|none|0|controllo|contesto 8192"
  )
fi
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"

vram_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
ram_used()  { awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{printf "%d", (t-a)/1024}' /proc/meminfo; }
swap_used() { awk '/^SwapTotal:/{t=$2} /^SwapFree:/{f=$2} END{printf "%d", (t-f)/1024}' /proc/meminfo; }
ram_avail_gib() { awk '/^MemAvailable:/{printf "%.2f", $2/1048576}' /proc/meminfo; }

already_done() {  # machine id
  python3 -I - "$JSONL" "$1" "$2" <<'PY'
import json, sys
f, m, i = sys.argv[1:]
for l in open(f):
    try: r = json.loads(l)
    except Exception: continue
    if r.get("machine") == m and r.get("point_id") == i and r.get("status") == "ok":
        sys.exit(0)
sys.exit(1)
PY
}

ollama_check() {
  command -v ollama >/dev/null 2>&1 || return 0
  for k in $(seq 1 20); do
    [ -z "$(ollama ps 2>/dev/null | tail -n +2)" ] && return 0
    echo "  ollama ps non vuoto, attendo 30 s ($k/20)"; sleep 30
  done
  echo "ERRORE: ollama ha ancora un modello caricato dopo 10 minuti. Stop." >&2; ollama ps >&2; exit 75
}

for P in "${POINTS[@]}"; do
  IFS='|' read -r ID NC TH DEPTH LM MINFREE SERIES NOTE <<<"$P"
  if [ ${#ONLY[@]} -gt 0 ] && [[ ! " ${ONLY[*]} " =~ " $ID " ]]; then continue; fi
  if [ $REDO -eq 0 ] && already_done "$MACHINE" "$ID"; then echo "[$ID] già misurato, salto"; continue; fi
  ollama_check
  SERVER_ATTIVO=0
  if [ "$PROFILE" = z440 ] && command -v systemctl >/dev/null 2>&1 && [ "$(systemctl is-active llama-server 2>/dev/null)" = active ]; then
    SERVER_ATTIVO=1
  fi

  STAMP="$(date +%Y%m%d-%H%M%S)"; BASE="$LOGS/${MACHINE}_${ID}_${STAMP}"
  AVAIL="$(ram_avail_gib)"; VRAM0="$(vram_used)"; RAM0="$(ram_used)"; SWAP0="$(swap_used)"
  ARGS=("${COMMON[@]}" -ncmoe "$NC" -t "$TH" -lm "$LM"); [ "$DEPTH" != "0" ] && ARGS+=(-d "$DEPTH")

  STATUS=ok; RC=0; DUR=0
  if [ "$SERVER_ATTIVO" = 1 ]; then
    STATUS=skipped_server; NOTE="${NOTE:+$NOTE; }servizio llama-server attivo: punto non eseguito"
    echo "[$ID] SALTATO: $NOTE"
  elif [ "$MINFREE" != "0" ] && python3 -I -c "import sys; sys.exit(0 if float('$AVAIL') < float('$MINFREE') else 1)"; then
    STATUS=skipped_ram; NOTE="${NOTE:+$NOTE; }RAM disponibile ${AVAIL} GiB < ${MINFREE} GiB: non misurabile"
    echo "[$ID] SALTATO: $NOTE"
  else
    echo "[$ID] ncmoe=$NC t=$TH d=$DEPTH lm=$LM  (VRAM prima ${VRAM0} MiB, RAM disp. ${AVAIL} GiB)"
    ( while :; do echo "$(date +%s.%N) $(vram_used) $(ram_used) $(swap_used)"; sleep "$SAMPLE_SEC"; done ) > "$BASE.samples" &
    MON=$!
    T0=$(date +%s.%N)
    "$BENCH" -m "$S01_MODEL" "${ARGS[@]}" -o jsonl > "$BASE.jsonl" 2> "$BASE.err"; RC=$?
    T1=$(date +%s.%N)
    kill $MON 2>/dev/null; wait $MON 2>/dev/null
    DUR=$(python3 -I -c "print(round($T1-$T0,1))")
    [ $RC -ne 0 ] && STATUS=error
    if [ "$PROFILE" = z440 ] && [ $RC -ne 0 ] && grep -q -i -E 'out of memory|cudaMalloc failed|failed to allocate|unable to allocate|CUDA error' "$BASE.err"; then
      NOTE="${NOTE:+$NOTE; }VRAM insufficiente (llama-bench rc=$RC, vedi $BASE.err)"
    fi
  fi

  python3 -I - "$JSONL" "$BASE" "$MACHINE" "$ID" "$SERIES" "$NC" "$TH" "$DEPTH" "$LM" "$STATUS" "$RC" "$DUR" \
      "$VRAM0" "$RAM0" "$SWAP0" "$AVAIL" "$NOTE" "$S01_MODEL" "${ARGS[*]}" "$PROFILE" "$DRIVER" <<'PY'
import json, sys, os, datetime
(jsonl, base, machine, pid, series, nc, th, depth, lm, status, rc, dur,
 vram0, ram0, swap0, avail, note, model, args, profile, driver) = sys.argv[1:]
def argval(flag, default):
    a = args.split()
    return int(a[a.index(flag) + 1]) if flag in a else default
rec = dict(machine=machine, point_id=pid, series=series,
           date=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           status=status, rc=int(rc), duration_s=float(dur), note=note,
           params=dict(n_cpu_moe=int(nc), threads=int(th), n_depth=int(depth), load_mode=lm,
                       ngl=99, flash_attn="on", repetitions=argval("-r", 3), n_prompt=argval("-p", 512),
                       n_gen=argval("-n", 128), args=args),
           model=os.path.basename(model),
           vram_before_mib=int(vram0), ram_used_before_mib=int(ram0), swap_used_before_mib=int(swap0), ram_available_before_gib=float(avail))
tests = []
if os.path.exists(base + ".jsonl"):
    for l in open(base + ".jsonl"):
        l = l.strip()
        if l.startswith("{"):
            try: tests.append(json.loads(l))
            except Exception: pass
for t in tests:
    rec["llama_cpp"] = f"b{t.get('build_number')}"; rec["build_commit"] = t.get("build_commit")
    rec["gpu_info"] = t.get("gpu_info"); rec["cpu_info"] = t.get("cpu_info")
    key = "pp" if t.get("n_prompt", 0) > 0 and t.get("n_gen", 0) == 0 else "tg"
    rec[f"{key}_tokens"] = t.get("n_prompt") if key == "pp" else t.get("n_gen")
    rec[f"{key}_ts_avg"] = round(t["avg_ts"], 2); rec[f"{key}_ts_std"] = round(t["stddev_ts"], 2)
if os.path.exists(base + ".samples"):
    v = []; r = []; sw = []
    for l in open(base + ".samples"):
        p = l.split()
        if len(p) >= 3 and all(x.isdigit() for x in p[1:]):
            v.append(int(p[1])); r.append(int(p[2]))
            if len(p) >= 4: sw.append(int(p[3]))
    if v:
        rec["vram_peak_mib"] = max(v); rec["ram_used_peak_mib"] = max(r); rec["n_samples"] = len(v)
        if sw: rec["swap_used_peak_mib"] = max(sw)
if status == "ok" and not tests:
    rec["status"] = "error"; rec["note"] = (note + "; " if note else "") + "nessun risultato jsonl da llama-bench"
rec["log_base"] = base
if profile == "z440":
    rec["profile"] = profile; rec["nvidia_driver"] = driver; rec["threads"] = int(th)
open(jsonl, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
print("  -> " + json.dumps({k: rec.get(k) for k in ("status", "pp_ts_avg", "pp_ts_std", "tg_ts_avg", "tg_ts_std", "vram_peak_mib", "ram_used_peak_mib", "swap_used_peak_mib", "duration_s")}))
PY
done
echo "fine. risultati: $JSONL"
