#!/usr/bin/env bash
# OS4IA-S02 L19 (ratificata da Maurizio il 18/12/2026 alle 08:21) — seconda serie sul banco di H16: copia di catena_h16.sh
# con OUT=/mnt/lab/s02/l19, ordine Q36 Q38 Q8 Q38Q4 e due file nuovi. Tutto il resto è identico a H16.
# Regole in BR/OS4IA-S02-H16-test-standard.md. Per ogni modello, nell'ordine Q36 M4 Q38 G4 Q4 E3K:
#   1. aspetta che non giri FRT3 né un altro llama.cpp (FRT3 ha la precedenza);
#   2. avvia llama-server b12977 con le opzioni comuni e la prima collocazione che parte (le altre sono di riserva);
#   3. prova di carico: 16 voci; serve VRAM al picco <= totale - 250 MiB, ragionamento vuoto, almeno 10 lettere su 12.
#      Se il ragionamento non è vuoto si riprova una volta con --chat-template-kwargs; se ancora no, il modello esce;
#   4. con lo stesso server, i tre test (mmlupro, supergpqa, ifbench); poi arresto e riepilogo.
# Se durante un modello parte un processo di FRT3, il server si ferma, si aspetta e si riprende dalle voci mancanti.
# Riprendibile: rilanciandolo salta i modelli con FATTO o ESCLUSO. Uso:
#   setsid -f bash ~/s01/l19/script/catena_l19.sh > /mnt/lab/s02/l19/catena.log 2>&1 < /dev/null     Ultima riga: CODICE_USCITA=<n>
set -uo pipefail
H="$HOME/s01/h16"; S="$H/script"; V="$H/voci"; OUT="/mnt/lab/s02/l19"; L="$HOME/s01/llama-b12977"; MD="/mnt/lab/modelli"
PORT=8080; P=4; CTX=16384; VRAM_KILL=16250; RAM_MIN_MIB=768; PRONTO_MAX_S=1800; ATTESA_S=300
ORDINE=(Q36 Q38 Q8 Q38Q4)
declare -A FILE CONF LM KW
FILE[Q36]="$MD/Qwen3.6-35B-A3B-Q4_K_M.gguf";                         CONF[Q36]="40:12288 40:11776 40:10240"; LM[Q36]="-lm none"
FILE[E3K]="$MD/Qwen3.6-35B-A3B-E3K.gguf";                            CONF[E3K]="40:12288 40:11776 40:10240"; LM[E3K]="-lm none"
FILE[Q4]="$MD/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf";       CONF[Q4]="40:10240 40:8192 40:6144";    LM[Q4]="-lm mmap"
FILE[Q38]="$MD/qwen38/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"; CONF[Q38]="48:10240 48:8192 48:6144"; LM[Q38]="-lm mmap -lzm on"
FILE[M4]="$MD/mistral4/Mistral-Small-4-119B-2603-UD-IQ3_XXS.gguf";   CONF[M4]="99:12288 99:10240 99:8192 99:6144"; LM[M4]="-lm none"
FILE[G4]="$MD/gemma4/gemma-4-26B_q4_0-it.gguf";                      CONF[G4]="0:0 30:10240 30:8192 30:6144"; LM[G4]="-lm none"
KW[Q36]='{"enable_thinking":false}'; KW[E3K]='{"enable_thinking":false}'; KW[Q4]='{"enable_thinking":false}'
KW[Q38]='{"enable_thinking":false}'; KW[M4]='{"reasoning_effort":"none"}'; KW[G4]='{"enable_thinking":false}'
# L19 (18/12): due file nuovi, caricati con -lm mmap perché più grandi della RAM
FILE[Q8]="$MD/qwen36q8/Qwen3.6-35B-A3B-Q8_0.gguf";                       CONF[Q8]="40:12288 40:11776 40:10240 40:8192"; LM[Q8]="-lm mmap"
FILE[Q38Q4]="$MD/qwen38q4/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"; CONF[Q38Q4]="48:10240 48:8192 48:6144 48:4096"; LM[Q38Q4]="-lm mmap -lzm on"
KW[Q8]='{"enable_thinking":false}'; KW[Q38Q4]='{"enable_thinking":false}'
TEST=(mmlupro supergpqa ifbench)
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
  local D="$OUT/$s"; local SL="$D/server_nc${NC}_c${CACHE}.log"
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

controlla_prova() {  # sigla -> stampa "ok" oppure il motivo; legge prova/*.jsonl
  python3 -I - "$OUT/$1" "$V" "$S" "$VRAM_LIMITE" <<'PY'
import json, os, sys
d, v, s, lim = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sys.path.insert(0, s)
import h16_lettere as hl
voci = {}
for t in ("mmlupro", "supergpqa", "ifbench"):
    for l in open(os.path.join(v, t + ".jsonl"), encoding="utf-8"):
        x = json.loads(l); voci[x["id"]] = x
ris = [json.loads(l) for l in open(os.path.join(d, "prova", "risposte.jsonl"), encoding="utf-8") if l.strip()]
ok = [r for r in ris if not r.get("errore")]
ragion = sum(r.get("reasoning_chars") or 0 for r in ok)
lettere = sum(1 for r in ok if r["test"] != "ifbench" and hl.lettera(r.get("content") or "") is not None)
mcq = sum(1 for r in ris if r["test"] != "ifbench")
vuote_ifb = sum(1 for r in ok if r["test"] == "ifbench" and len((r.get("content") or "").strip()) < 20)
try:
    pk = int(open(os.path.join(d, "vram_picco.txt")).read())
except Exception:
    pk = None
motivi = []
if len(ok) < len(ris) or len(ris) < 16: motivi.append("risposte %d su 16" % len(ok))
if ragion: motivi.append("RAGIONAMENTO %d caratteri" % ragion)
if lettere < 10: motivi.append("lettere estratte %d su %d" % (lettere, mcq))
if vuote_ifb: motivi.append("%d risposte di IFBench vuote" % vuote_ifb)
if pk is None or pk > lim: motivi.append("VRAM al picco %s MiB oltre %d" % (pk, lim))
json.dump({"risposte": len(ok), "ragionamento_caratteri": ragion, "lettere": lettere, "mcq": mcq, "vram_picco": pk,
           "vram_limite": lim, "esito": "ok" if not motivi else "; ".join(motivi),
           "esempi": [(r["id"], (r.get("content") or "")[:60]) for r in ok[:6]]}, open(os.path.join(d, "prova", "controllo.json"), "w"), ensure_ascii=False, indent=1)
print("ok" if not motivi else "; ".join(motivi))
PY
}

riepilogo() {  # sigla nc cache t0 t1 s0 s1 codici
  python3 -I - "$OUT/$1" "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$(basename "${FILE[$1]}")" <<'PY'
import json, os, sys
d, s, nc, cache, t0, t1, s0, s1, codici, file = sys.argv[1:]
def leggi(n):
    try: return int(open(os.path.join(d, n)).read().strip())
    except Exception: return None
r = {"modello": s, "file": file, "ncmoe": int(nc), "cache_mib": int(cache), "parallel": 4, "ctx": 16384,
     "durata_s": int(t1) - int(t0), "pronto_s": leggi("pronto_s.txt"), "vram_picco": leggi("vram_picco.txt"),
     "ram_min_mib": leggi("ram_min.txt"), "nvme_letti_mib": round((int(s1) - int(s0)) * 512 / 1048576), "codici": codici}
for t in ("mmlupro", "supergpqa", "ifbench"):
    p = os.path.join(d, t + ".jsonl"); rs = {}
    for l in open(p, encoding="utf-8") if os.path.exists(p) else []:
        if l.strip():
            x = json.loads(l)
            if x["id"] not in rs or not x.get("errore"): rs[x["id"]] = x
    ok = [x for x in rs.values() if not x.get("errore")]
    gen = sum(x.get("completion_tokens") or 0 for x in ok); pms = sum(x.get("predicted_ms") or 0 for x in ok)
    r[t] = {"voci": len(rs), "risposte": len(ok), "errori": len(rs) - len(ok),
            "tagliate": sum(1 for x in ok if x.get("finish_reason") == "length"),
            "ragionamento_caratteri": sum(x.get("reasoning_chars") or 0 for x in ok),
            "token_generati": gen, "token_letti": sum(x.get("prompt_tokens") or 0 for x in ok),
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
      python3 -I "$S/h16_corsa.py" --voci "$OUT/voci_tutte.jsonl" --ids "$OUT/ids_prova.txt" --out "$D/prova/risposte.jsonl" --modello "$s" --paralleli $P
      [ "$(cat "$D/allarme.txt" 2>/dev/null)" = "FRT3" ] && { ferma_server; return 3; }
      case "$(cat "$D/allarme.txt" 2>/dev/null)" in VRAM*|RAM*) log "$s: $(cat "$D/allarme.txt") durante la prova con $conf, provo la successiva"; ferma_server; continue ;; esac
      v=$(vram); pv=$(cat "$D/vram_picco.txt" 2>/dev/null || echo 0); [ "$v" -gt "$pv" ] && echo "$v" > "$D/vram_picco.txt"
      esito=$(controlla_prova "$s"); log "$s: prova di carico con $conf${kwtry:+ e kwargs $kwtry}: $esito"
      echo "$esito" > "$D/prova/motivo.txt"
      [ "$esito" = "ok" ] && { echo "$conf $kwtry" > "$D/scelta.txt"; return 0; }
      ferma_server
      case "$esito" in *RAGIONAMENTO*) ragion=1 ;; esac               # ragionamento acceso: si riprova con kwargs
      case "$esito" in *"VRAM al picco"*) continue ;; esac            # troppa VRAM: collocazione successiva
      [ "$ragion" -eq 1 ] && break
      return 1
    done
    [ "$ragion" -eq 1 ] || return 1
  done
  return 1
}

mkdir -p "$OUT" || { RC=73; exit 73; }
VTOT=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' '); VRAM_LIMITE=$((VTOT - 250))
echo $$ > "$OUT/catena.pid"
log "=== catena_h16.sh (PID $$): ordine ${ORDINE[*]}; VRAM totale $VTOT MiB, limite della prova $VRAM_LIMITE MiB"
for s in "${ORDINE[@]}"; do [ -f "${FILE[$s]}" ] || { log "ERRORE: manca ${FILE[$s]}"; RC=66; exit 66; }; done
( cd "$H" && sha256sum -c --quiet SHA256SUMS_voci ) || { log "ERRORE: le voci o gli script sono cambiati"; RC=65; exit 65; }
[ -f "$OUT/smart_prima.txt" ] || smart "$OUT/smart_prima.txt"
E0=$(errori_io); log "errori di I/O nel registro del kernel all'inizio: $E0"
{ head -n 6 "$V/mmlupro.jsonl"; head -n 6 "$V/supergpqa.jsonl"; head -n 4 "$V/ifbench.jsonl"; } \
  | python3 -I -c "import sys, json; [print(json.loads(l)['id']) for l in sys.stdin]" > "$OUT/ids_prova.txt"
cat "$V/mmlupro.jsonl" "$V/supergpqa.jsonl" "$V/ifbench.jsonl" > "$OUT/voci_tutte.jsonl"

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
    for t in "${TEST[@]}"; do
      python3 -I "$S/h16_corsa.py" --voci "$V/$t.jsonl" --out "$D/$t.jsonl" --modello "$s" --paralleli $P; codici="$codici$t=$? "
      kill -0 "$SPID" 2>/dev/null || break
    done
    t1=$(date +%s); s1=$(settori_nvme)
    allarme=$(cat "$D/allarme.txt" 2>/dev/null || true)
    ferma_server
    if [ "$allarme" = "FRT3" ]; then log "$s: fermato perché è partito FRT3; riprendo quando finisce"; continue; fi
    riepilogo "$s" "$NC" "$CACHE" "$t0" "$t1" "$s0" "$s1" "$codici" > /dev/null
    if [ -n "$allarme" ]; then log "$s: ALLARME $allarme; la catena si ferma"; RC=70; exit 70; fi
    case "$codici" in *"=3 "*) log "$s: server irraggiungibile durante i test ($codici); la catena si ferma"; RC=71; exit 71 ;; esac
    log "$s: fatto ($codici)"; date '+%F %T' > "$D/FATTO"; break
  done
done
E1=$(errori_io); log "errori di I/O nel registro del kernel alla fine: $E1"
smart "$OUT/smart_dopo.txt"
log "=== fine della catena ==="
