#!/usr/bin/env bash
# OS4IA-S02 H16 — diagnosi del caricamento di Mistral Small 4 (M4), autorizzata da Maurizio il 17/12/2026 alle 22:40
# («la diagnosi ... potresti farla stanotte»). Parte da sola quando la catena H16 è finita.
# Ipotesi: llama.cpp riordina in RAM (repack) una parte dei pesi degli esperti; la copia è memoria anonima e supera i 32 GB.
# Il Qwen3.8 (IQ3_XXS, niente repack) resta in mmap e non scende mai sotto 24 GB di RAM libera; il Qwen3.6 (Q4_K) scende a 1,4.
#   A) caricamento come nella catena (n-cpu-moe 99, cache 8192), misurando RssAnon e RssFile del server; si ferma sotto 1,5 GB liberi;
#   B) lo stesso con --no-repack (cambia solo la disposizione dei pesi in memoria, non le risposte).
# Se B si carica con poca memoria anonima, gira una copia della catena solo per «M4bis» (opzioni di M4 + --no-repack):
# prova di carico e tre test, risultati in /mnt/lab/s02/h16/M4bis/. È un'aggiunta: il verdetto di H16 resta fra Q36 e Q38.
# Uso: setsid -f bash ~/s01/h16/script/diagnosi_m4.sh > /mnt/lab/s02/h16/diagnosi_m4.log 2>&1 < /dev/null   Ultima riga: CODICE_USCITA=<n>
set -uo pipefail
H="$HOME/s01/h16"; S="$H/script"; OUT="/mnt/lab/s02/h16"; D="$OUT/diagnosi_m4"; L="$HOME/s01/llama-b12977"
M="/mnt/lab/modelli/mistral4/Mistral-Small-4-119B-2603-UD-IQ3_XXS.gguf"; PORT=8080; RAM_STOP=1500; PRONTO_MAX_S=900
SPID=""; WPID=""; RC=0
log() { echo "[$(date '+%F %T')] $*"; }
ferma() {
  [ -n "$WPID" ] && kill "$WPID" 2>/dev/null; WPID=""
  if [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null; then
    kill "$SPID"; for i in $(seq 1 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done; kill -9 "$SPID" 2>/dev/null
  fi
  SPID=""
}
trap 'ferma; echo "CODICE_USCITA=$RC"' EXIT
trap 'log "interrotto"; RC=130; exit 130' INT TERM
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
frt3() { pgrep -f '^[^ ]*(python[0-9.]*|bash|sh)( -c)? .*/mnt/lab/frt3/' > /dev/null; }
mkdir -p "$D" || { RC=73; exit 73; }
log "=== diagnosi_m4.sh (PID $$): aspetto la fine della catena H16"
until grep -q "=== fine della catena ===" "$OUT/catena.log" 2>/dev/null && ! pgrep -f "catena_h16.sh" > /dev/null; do sleep 60; done
until ! frt3 && ! pgrep -x llama-server > /dev/null && [ "$(vram)" -le 500 ]; do log "aspetto: FRT3, un llama-server o VRAM $(vram) MiB"; sleep 300; done
log "catena finita, GPU libera"
LD_LIBRARY_PATH="$L:$L/cudart" "$L/llama-server" --help > "$D/help.txt" 2>&1
grep -E -- "--no-repack|--repack|-nr," "$D/help.txt" | head -3 > "$D/opzione_repack.txt"
NR=0; grep -q -- "--no-repack" "$D/help.txt" && NR=1
log "opzione --no-repack disponibile: $NR ($(head -1 "$D/opzione_repack.txt" | cut -c1-120))"

carica() {  # nome opzioni... -> scrive $D/<nome>.txt; 0 pronto, 1 no
  local nome=$1; shift
  local SL="$D/server_$nome.log" t0; t0=$(date +%s)
  log "--- $nome: $*"
  LD_LIBRARY_PATH="$L:$L/cudart" "$L/llama-server" -m "$M" -lm none -ngl 99 -fa on -t 4 --reasoning off --no-webui \
    "$@" --parallel 4 -c 16384 --host 127.0.0.1 --port $PORT > "$SL" 2>&1 &
  SPID=$!
  ( while kill -0 "$SPID" 2>/dev/null; do
      a=$(awk '/^RssAnon:/ {print int($2/1024)}' /proc/$SPID/status 2>/dev/null); f=$(awk '/^RssFile:/ {print int($2/1024)}' /proc/$SPID/status 2>/dev/null)
      m=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo); v=$(vram)
      echo "$(date +%s) anon_mib=${a:-0} file_mib=${f:-0} memavail_mib=$m vram_mib=$v" >> "$D/$nome.txt"
      [ "$m" -lt "$RAM_STOP" ] && { echo "fermato: RAM disponibile $m MiB" >> "$D/$nome.txt"; kill "$SPID"; }
      sleep 2; done ) &
  WPID=$!
  for i in $(seq 1 "$PRONTO_MAX_S"); do
    kill -0 "$SPID" 2>/dev/null || break
    python3 -I -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$PORT/health',timeout=3).status==200 else 1)" 2>/dev/null \
      && { sleep 10; log "$nome: pronto in $(( $(date +%s) - t0 )) s"; echo "pronto in $(( $(date +%s) - t0 )) s" >> "$D/$nome.txt"; ferma; return 0; }
    sleep 1
  done
  log "$nome: non pronto ($(tail -1 "$D/$nome.txt"))"; ferma; return 1
}
sintesi() { awk -v n="$1" '/anon_mib/ { split($2,a,"="); split($3,f,"="); split($4,m,"="); split($5,v,"=");
  if (a[2]>A) A=a[2]; if (f[2]>F) F=f[2]; if (M==""||m[2]<M) M=m[2]; if (v[2]>V) V=v[2] }
  END { printf "%s: anonima max %d MiB, file max %d MiB, RAM disponibile min %d MiB, VRAM max %d MiB\n", n, A, F, M, V }' "$D/$1.txt"; }

carica A --n-cpu-moe 99 --moe-cache-mib 8192; rA=$?
sintesi A | tee -a "$D/riassunto.txt"
rB=1
if [ "$NR" -eq 1 ]; then
  carica B --n-cpu-moe 99 --moe-cache-mib 8192 --no-repack; rB=$?
  sintesi B | tee -a "$D/riassunto.txt"
fi
echo "A pronto: $([ $rA -eq 0 ] && echo sì || echo no); B pronto: $([ $rB -eq 0 ] && echo sì || echo no)" | tee -a "$D/riassunto.txt"
if [ "$rB" -ne 0 ]; then log "B non si carica: niente M4bis. Fine della diagnosi"; exit 0; fi

# copia della catena solo per M4bis; si cambiano solo ordine, sigla, opzioni di caricamento e registro
C="$S/catena_h16_m4bis.sh"
sed -e 's/^ORDINE=(Q36 M4 Q38 G4 Q4 E3K)$/ORDINE=(M4bis)/' \
    -e 's#^FILE\[M4\]="\$MD/mistral4/Mistral-Small-4-119B-2603-UD-IQ3_XXS.gguf";   CONF\[M4\]="99:12288 99:10240 99:8192 99:6144"; LM\[M4\]="-lm none"$#FILE[M4bis]="$MD/mistral4/Mistral-Small-4-119B-2603-UD-IQ3_XXS.gguf";   CONF[M4bis]="99:12288 99:10240 99:8192 99:6144"; LM[M4bis]="-lm none --no-repack"#' \
    -e "s/KW\[M4\]='{\"reasoning_effort\":\"none\"}'/KW[M4bis]='{\"reasoning_effort\":\"none\"}'/" \
    -e 's#^\[ -f "\$OUT/smart_prima.txt" \] || smart "\$OUT/smart_prima.txt"$#[ -f "$OUT/smart_prima_m4bis.txt" ] || smart "$OUT/smart_prima_m4bis.txt"#' \
    -e 's#^smart "\$OUT/smart_dopo.txt"$#smart "$OUT/smart_dopo_m4bis.txt"#' \
    -e 's#echo \$\$ > "\$OUT/catena.pid"#echo $$ > "$OUT/catena_m4bis.pid"#' \
    "$S/catena_h16.sh" > "$C"
n=$(diff "$S/catena_h16.sh" "$C" | grep -c '^>')
[ "$n" -eq 6 ] && grep -q '^ORDINE=(M4bis)$' "$C" && grep -q 'LM\[M4bis\]="-lm none --no-repack"' "$C" \
  || { log "ERRORE: la copia della catena non ha le 6 righe cambiate previste ($n)"; RC=65; exit 65; }
diff "$S/catena_h16.sh" "$C" > "$D/catena_m4bis.diff"
log "parte la catena M4bis ($(sha256sum "$C" | cut -c1-12)…)"
bash "$C" > "$OUT/catena_m4bis.log" 2>&1 < /dev/null
RC=$?
log "catena M4bis finita con codice $RC; $(grep -v 'fatte$' "$OUT/catena_m4bis.log" | tail -3 | tr '\n' ' ')"
