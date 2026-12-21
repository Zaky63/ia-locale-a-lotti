#!/usr/bin/env bash
# OS4IA-S02 H21 passo 6 (confermata da Maurizio il 21/12/2026 alle 08:17) — MinervaE (MV, Q4_K_M da 15,4 GB, 6,02 bit per peso) contro Qwen3.6 Q4_K_M (Q36) su 1.000 domande di SQuAD-it.
# Copia di catena_h20.sh: stessi controlli, SMART prima e dopo, VRAM di picco, errori di I/O del kernel, prova su 10 voci per modello, poi le 1.000.
# MV: copia di llama.cpp b12977 con la sola libllama modificata (tokenizzatore): -ngl 99 -fa on -t 4 --parallel 4 -c 16384 --reasoning off --jinja, tutto in VRAM.
# Q36: build di produzione, come in H20 (n-cpu-moe 40, cache 12288, -lm none). Ordine: MV, Q36.
# Riprendibile: rilanciandolo salta i modelli con FATTO o ESCLUSO. Uso:
#   nohup bash ~/s01/h21/script/catena_h21.sh > /mnt/lab/s02/h21/corsa/catena.log 2>&1 < /dev/null &      Ultima riga: CODICE_USCITA=<n>
set -uo pipefail
H="$HOME/s01/h21"; S="$H/script"; OUT="/mnt/lab/s02/h21/corsa"; MD="/mnt/lab/modelli"
PORT=8080; P=4; CTX=16384; VRAM_KILL=16250; RAM_MIN_MIB=768; PRONTO_MAX_S=1800; ATTESA_S=300
ORDINE=(${ORDINE_H21:-MV Q36})
declare -A FILE CONF LM KW LB
FILE[Q36]="$MD/Qwen3.6-35B-A3B-Q4_K_M.gguf";  CONF[Q36]="40:12288"; LM[Q36]="-lm none"; KW[Q36]='{"enable_thinking":false}'; LB[Q36]="$HOME/s01/llama-b12977"
FILE[MV]="$MD/minervae/gguf/MinervaE-20B-A3B-Instruct-Q4_K_M.gguf"; CONF[MV]="0:0"; LM[MV]="--jinja"; KW[MV]=''; LB[MV]="/mnt/lab/s02/h21/llama-minervae"
# controcprova (solo se il verdetto e' "meglio"): MV45 = MinervaE in Q4_0, stesse opzioni di MV
FILE[MV45]="$MD/minervae/gguf/MinervaE-20B-A3B-Instruct-Q4_0.gguf"; CONF[MV45]="0:0"; LM[MV45]="--jinja"; KW[MV45]=''; LB[MV45]="/mnt/lab/s02/h21/llama-minervae"
SPID=""; WPID=""; RC=0
log() { echo "[$(date '+%F %T')] $*"; }
ferma_server() {
  [ -n "$WPID" ] && kill "$WPID" 2>/dev/null; WPID=""
  if [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null; then
    kill "$SPID"; for i in $(seq 1 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SPID" 2>/dev/null
  fi
  SPID=""
}
trap 'ferma_server; echo "CODICE_USCITA=$RC"' EXIT
trap 'log "interrotto"; RC=130; exit 130' INT TERM
frt3() { pgrep -f '^[^ ]*(python[0-9.]*|bash|sh)( -c)? .*/mnt/lab/frt3/' > /dev/null; }  # script o python di FRT3
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
settori_nvme() { awk '{ print $3 }' /sys/block/nvme0n1/stat 2>/dev/null || echo 0; }
errori_io() { sudo -n dmesg 2>/dev/null | grep -ciE 'nvme[0-9a-z]*: .*(I/O error|timeout|reset)|critical medium error|blk_update_request|I/O error, dev nvme|EXT4-fs error' || true; }
smart() { sudo -n smartctl -a /dev/nvme0 2>&1 | sed -E 's/^(Serial Number: *).*/\1(mascherato)/' > "$1"; }

occupato() {
  frt3 || pgrep -x llama-server > /dev/null || pgrep -f "llama-(bench|perplexity|cli)" > /dev/null \
    || [ "$(systemctl is-active llama-server 2>/dev/null)" = "active" ] || [ "$(vram)" -gt 500 ]
}
aspetta_libero() {  # FRT3 ha la precedenza; nessun altro llama.cpp; VRAM sotto 500 MiB. Serve libero per 3 controlli di fila
  local n=0 liberi=0 prima=1
  while [ "$liberi" -lt 3 ]; do
    if occupato; then
      liberi=0; prima=0
      [ $((n % 6)) -eq 0 ] && log "aspetto: FRT3 o un altro llama.cpp in esecuzione, oppure VRAM $(vram) MiB"
      n=$((n + 1))
    else
      liberi=$((liberi + 1))
      [ "$prima" -eq 1 ] && break   # libero al primo controllo: si parte subito
    fi
    sleep "$ATTESA_S"
  done
}

avvia() {  # sigla nc cache [kwargs] -> 0 pronto, 2 memoria, 1 altro
  local s=$1 NC=$2 CACHE=$3 KWA=${4:-} i
  local D="$OUT/$s"; local SL="$D/server_nc${NC}_c${CACHE}.log"; local L="${LB[$s]}"
  local EXTRA=(); [ "$NC" -gt 0 ] && EXTRA+=(--n-cpu-moe "$NC"); [ "$CACHE" -gt 0 ] && EXTRA+=(--moe-cache-mib "$CACHE")
  [ -n "$KWA" ] && EXTRA+=(--chat-template-kwargs "$KWA")
  log "--- $s: n-cpu-moe $NC, cache $CACHE, ${LM[$s]}, parallel $P, ctx $CTX${KWA:+, kwargs $KWA}"
  # shellcheck disable=SC2086
  LD_LIBRARY_PATH="$L:$L/cudart" "$L/llama-server" -m "${FILE[$s]}" ${LM[$s]} -ngl 99 -fa on -t 4 --reasoning off --no-webui \
    "${EXTRA[@]}" --parallel "$P" -c "$CTX" --host 127.0.0.1 --port $PORT >> "$SL" 2>&1 &
  SPID=$!
  rm -f -- "$D/allarme.txt"
  ( pk=$(cat "$D/vram_picco.txt" 2>/dev/null || echo 0); mn=$(cat "$D/ram_min.txt" 2>/dev/null || echo 999999); n=0; f=0
    while kill -0 "$SPID" 2>/dev/null; do
      v=$(vram); m=$(awk '/^MemAvailable:/ { print int($2 / 1024) }' /proc/meminfo)
      echo "$(date +%s) $NC:$CACHE $v $m" >> "$D/memoria.txt"
      [ "$v" -gt "$pk" ] && { pk=$v; echo "$pk" > "$D/vram_picco.txt"; }
      [ "$m" -lt "$mn" ] && { mn=$m; echo "$mn" > "$D/ram_min.txt"; }
      [ "$v" -gt "$VRAM_KILL" ] && { echo "VRAM $v MiB" > "$D/allarme.txt"; kill "$SPID"; }
      [ "$m" -lt "$RAM_MIN_MIB" ] && { echo "RAM disponibile $m MiB" > "$D/allarme.txt"; kill "$SPID"; }
      if frt3; then f=$((f + 1)); else f=0; fi   # due controlli di fila, per non fermarsi su un comando di passaggio
      [ "$f" -ge 2 ] && { echo "FRT3" > "$D/allarme.txt"; kill "$SPID"; }
      n=$((n + 1))
      if [ $((n % 12)) -eq 0 ]; then
        e=$(errori_io); [ "$e" -gt "$E0" ] && { echo "errori di I/O nel kernel: da $E0 a $e" > "$D/allarme.txt"; kill "$SPID"; }
      fi
      sleep 5; done ) &
  WPID=$!
  local t0; t0=$(date +%s)
  for i in $(seq 1 "$PRONTO_MAX_S"); do
    kill -0 "$SPID" 2>/dev/null || break
    python3 -I -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$PORT/health',timeout=3).status==200 else 1)" 2>/dev/null \
      && { log "server pronto in $(( $(date +%s) - t0 )) s"; echo "$(( $(date +%s) - t0 ))" > "$D/pronto_s.txt"; return 0; }
    sleep 1
  done
  log "server non partito: $(grep -iE "out of memory|failed to allocate|error" "$SL" | tail -2 | tr '\n' ' ')"
  ferma_server
  if grep -qiE "out of memory|failed to allocate|cudaMalloc failed" "$SL" || grep -q "VRAM\|RAM" "$D/allarme.txt" 2>/dev/null; then return 2; fi
  return 1
}

controlla_prova() {  # sigla -> stampa "ok" oppure il motivo; legge prova/risposte.jsonl (10 voci)
  python3 -I - "$OUT/$1" "$VRAM_LIMITE" <<'PY'
import json, os, sys
d, lim = sys.argv[1], int(sys.argv[2])
ris = [json.loads(l) for l in open(os.path.join(d, "prova", "risposte.jsonl"), encoding="utf-8") if l.strip()]
ok = [r for r in ris if not r.get("errore")]
ragion = sum(r.get("reasoning_chars") or 0 for r in ok)
vuote = sum(1 for r in ok if not (r.get("content") or "").strip())
try: pk = int(open(os.path.join(d, "vram_picco.txt")).read())
except Exception: pk = None
motivi = []
if len(ris) < 10 or len(ok) < len(ris): motivi.append("risposte %d su 10" % len(ok))
if ragion: motivi.append("RAGIONAMENTO %d caratteri" % ragion)
if vuote > 2: motivi.append("%d risposte vuote su 10" % vuote)
if pk is None or pk > lim: motivi.append("VRAM al picco %s MiB oltre %d" % (pk, lim))
json.dump({"risposte": len(ok), "ragionamento_caratteri": ragion, "vuote": vuote, "vram_picco": pk, "vram_limite": lim, "esito": "ok" if not motivi else "; ".join(motivi),
           "esempi": [(r["id"], (r.get("content") or "")[:80]) for r in ok[:10]]}, open(os.path.join(d, "prova", "controllo.json"), "w"), ensure_ascii=False, indent=1)
print("ok" if not motivi else "; ".join(motivi))
PY
}

riepilogo() {  # sigla nc cache t0 t1 s0 s1 codici
  python3 -I - "$OUT/$1" "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$(basename "${FILE[$1]}")" "$(stat -c %s "${FILE[$1]}")" <<'PY'
import json, os, sys
d, s, nc, cache, t0, t1, s0, s1, codici, file, nbyte = sys.argv[1:]
def leggi(n):
    try: return int(open(os.path.join(d, n)).read().strip())
    except Exception: return None
r = {"modello": s, "file": file, "byte": int(nbyte), "ncmoe": int(nc), "cache_mib": int(cache), "parallel": 4, "ctx": 16384,
     "durata_s": int(t1) - int(t0), "pronto_s": leggi("pronto_s.txt"), "vram_picco": leggi("vram_picco.txt"),
     "ram_min_mib": leggi("ram_min.txt"), "nvme_letti_mib": round((int(s1) - int(s0)) * 512 / 1048576), "codici": codici}
p = os.path.join(d, "squadit.jsonl"); rs = {}
for l in open(p, encoding="utf-8") if os.path.exists(p) else []:
    if l.strip():
        x = json.loads(l)
        if x["id"] not in rs or not x.get("errore"): rs[x["id"]] = x
ok = [x for x in rs.values() if not x.get("errore")]
gen = sum(x.get("completion_tokens") or 0 for x in ok); pms = sum(x.get("predicted_ms") or 0 for x in ok)
r["squadit"] = {"voci": len(rs), "risposte": len(ok), "errori": len(rs) - len(ok), "tagliate": sum(1 for x in ok if x.get("finish_reason") == "length"),
                "ragionamento_caratteri": sum(x.get("reasoning_chars") or 0 for x in ok), "token_generati": gen, "token_letti": sum(x.get("prompt_tokens") or 0 for x in ok),
                "token_s_generazione_per_richiesta": round(gen / pms * 1000, 2) if pms else None}
json.dump(r, open(os.path.join(d, "riepilogo.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(r, ensure_ascii=False))
PY
}

scegli() {  # sigla -> 0 server pronto e scelta.txt scritto; 1 modello escluso; 3 interrotto da FRT3
  local s=$1 D="$OUT/$1" kwtry conf r esito ragion
  for kwtry in "" "${KW[$s]}"; do
    ragion=0
    for conf in ${CONF[$s]}; do
      IFS=: read -r NC CACHE <<< "$conf"
      rm -f -- "$D/vram_picco.txt" "$D/ram_min.txt"
      avvia "$s" "$NC" "$CACHE" "$kwtry"; r=$?
      [ "$(cat "$D/allarme.txt" 2>/dev/null)" = "FRT3" ] && { ferma_server; return 3; }
      [ "$r" -eq 2 ] && { log "$s: memoria esaurita con $conf, provo la successiva"; continue; }
      [ "$r" -ne 0 ] && { echo "server non partito con $conf" > "$D/prova/motivo.txt"; return 1; }
      : > "$D/prova/risposte.jsonl"
      python3 -I "$S/h16_corsa.py" --voci "$OUT/voci_h21.jsonl" --ids "$OUT/ids_prova.txt" --out "$D/prova/risposte.jsonl" --modello "$s" --paralleli $P
      [ "$(cat "$D/allarme.txt" 2>/dev/null)" = "FRT3" ] && { ferma_server; return 3; }
      case "$(cat "$D/allarme.txt" 2>/dev/null)" in VRAM*|RAM*) log "$s: $(cat "$D/allarme.txt") durante la prova con $conf, provo la successiva"; ferma_server; continue ;; esac
      v=$(vram); pv=$(cat "$D/vram_picco.txt" 2>/dev/null || echo 0); [ "$v" -gt "$pv" ] && echo "$v" > "$D/vram_picco.txt"
      esito=$(controlla_prova "$s"); log "$s: prova di carico con $conf${kwtry:+ e kwargs $kwtry}: $esito"
      echo "$esito" > "$D/prova/motivo.txt"
      [ "$esito" = "ok" ] && { echo "$conf $kwtry" > "$D/scelta.txt"; return 0; }
      ferma_server
      case "$esito" in *RAGIONAMENTO*) ragion=1 ;; esac
      case "$esito" in *"VRAM al picco"*) continue ;; esac
      [ "$ragion" -eq 1 ] && [ -n "${KW[$s]}" ] && break
      return 1
    done
    [ "$ragion" -eq 1 ] || return 1
  done
  return 1
}

mkdir -p "$OUT" || { RC=73; exit 73; }
VTOT=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' '); VRAM_LIMITE=$((VTOT - 250))
echo $$ > "$OUT/catena.pid"
log "=== catena_h21.sh (PID $$): ordine ${ORDINE[*]}; VRAM totale $VTOT MiB, limite della prova $VRAM_LIMITE MiB"
for s in "${ORDINE[@]}"; do [ -f "${FILE[$s]}" ] || { log "ERRORE: manca ${FILE[$s]}"; RC=66; exit 66; }; done
( cd "$H" && sha256sum -c --quiet SHA256SUMS_corsa ) || { log "ERRORE: le voci o gli script sono cambiati"; RC=65; exit 65; }
python3 -I "$S/prepara_h21.py" "$H/voci/squad_it_1000.jsonl" "$OUT" || { RC=64; exit 64; }
[ -f "$OUT/smart_prima.txt" ] || smart "$OUT/smart_prima.txt"
E0=$(errori_io); log "errori di I/O nel registro del kernel all'inizio: $E0"

for s in "${ORDINE[@]}"; do
  D="$OUT/$s"; mkdir -p "$D/prova"
  [ -f "$D/FATTO" ] && { log "$s: già fatto"; continue; }
  [ -f "$D/ESCLUSO" ] && { log "$s: escluso ($(cat "$D/ESCLUSO"))"; continue; }
  while :; do
    aspetta_libero
    if [ -f "$D/scelta.txt" ]; then   # collocazione già fissata: si riprende con quella
      read -r usata kwa < "$D/scelta.txt"; IFS=: read -r NC CACHE <<< "$usata"
      if ! avvia "$s" "$NC" "$CACHE" "$kwa"; then
        [ "$(cat "$D/allarme.txt" 2>/dev/null)" = "FRT3" ] && { ferma_server; continue; }
        log "$s: il server non riparte con la collocazione fissata ($usata)"; echo "il server non riparte con $usata" > "$D/ESCLUSO"; break
      fi
    else
      scegli "$s"; r=$?
      [ "$r" -eq 3 ] && { log "$s: prova interrotta perché è partito FRT3; riprendo quando finisce"; continue; }
      if [ "$r" -ne 0 ]; then
        ferma_server; log "$s: escluso dalla serie"; echo "prova di carico non superata: $(cat "$D/prova/motivo.txt" 2>/dev/null)" > "$D/ESCLUSO"; break
      fi
      read -r usata kwa < "$D/scelta.txt"; IFS=: read -r NC CACHE <<< "$usata"
    fi
    s0=$(settori_nvme); t0=$(date +%s); codici=""
    python3 -I "$S/h16_corsa.py" --voci "$OUT/voci_h21.jsonl" --out "$D/squadit.jsonl" --modello "$s" --paralleli $P; codici="squadit=$? "
    t1=$(date +%s); s1=$(settori_nvme)
    allarme=$(cat "$D/allarme.txt" 2>/dev/null || true)
    ferma_server
    if [ "$allarme" = "FRT3" ]; then log "$s: fermato perché è partito FRT3; riprendo quando finisce"; continue; fi
    riepilogo "$s" "$NC" "$CACHE" "$t0" "$t1" "$s0" "$s1" "$codici" > /dev/null
    if [ -n "$allarme" ]; then log "$s: ALLARME $allarme; la catena si ferma"; RC=70; exit 70; fi
    case "$codici" in *"=3 "*) log "$s: server irraggiungibile durante la corsa ($codici); la catena si ferma"; RC=71; exit 71 ;; esac
    log "$s: fatto ($codici)"; date '+%F %T' > "$D/FATTO"; break
  done
done
E1=$(errori_io); log "errori di I/O nel registro del kernel alla fine: $E1"
smart "$OUT/smart_dopo.txt"
log "=== fine della catena ==="
