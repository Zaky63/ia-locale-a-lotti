#!/usr/bin/env bash
# OS4IA-S02 H16 — diagnosi di Mistral Small 4, secondo giro (18/12/2026, notte; autorizzazione di Maurizio del 17/12 alle 22:40).
# Il primo giro ha mostrato che la causa non è il repack: «-lm» è --load-mode, e «-lm none» carica tutto il modello in RAM
# fuori dalla mmap (il processo resta a 189 MiB di memoria propria, ma la RAM libera va a zero). Il Qwen3.8 gira con
# «-lm mmap» e non scende sotto 24 GB liberi. Qui M4 si prova con «-lm mmap», cioè come il Qwen3.8: cambia solo dove
# stanno i pesi, non le risposte. Gira una copia della catena solo per «M4bis»: prova di carico e tre test, risultati in
# /mnt/lab/s02/h16/M4bis/. È un'aggiunta: il verdetto di H16 resta fra Q36 e Q38.
# Uso: setsid -f bash ~/s01/h16/script/diagnosi_m4_c.sh > /mnt/lab/s02/h16/diagnosi_m4_c.log 2>&1 < /dev/null   Ultima riga: CODICE_USCITA=<n>
set -uo pipefail
S="$HOME/s01/h16/script"; OUT="/mnt/lab/s02/h16"; RC=0
log() { echo "[$(date '+%F %T')] $*"; }
trap 'echo "CODICE_USCITA=$RC"' EXIT
pgrep -f "catena_h16" > /dev/null && { log "ERRORE: gira già una catena H16"; RC=75; exit 75; }
pgrep -x llama-server > /dev/null && { log "ERRORE: gira già un llama-server"; RC=75; exit 75; }
[ -e "$OUT/M4bis" ] && { log "ERRORE: $OUT/M4bis esiste già"; RC=77; exit 77; }
C="$S/catena_h16_m4bis.sh"
sed -e 's/^ORDINE=(Q36 M4 Q38 G4 Q4 E3K)$/ORDINE=(M4bis)/' \
    -e 's#^FILE\[M4\]="\$MD/mistral4/Mistral-Small-4-119B-2603-UD-IQ3_XXS.gguf";   CONF\[M4\]="99:12288 99:10240 99:8192 99:6144"; LM\[M4\]="-lm none"$#FILE[M4bis]="$MD/mistral4/Mistral-Small-4-119B-2603-UD-IQ3_XXS.gguf";   CONF[M4bis]="99:12288 99:10240 99:8192 99:6144"; LM[M4bis]="-lm mmap"#' \
    -e "s/KW\[M4\]='{\"reasoning_effort\":\"none\"}'/KW[M4bis]='{\"reasoning_effort\":\"none\"}'/" \
    -e 's#^\[ -f "\$OUT/smart_prima.txt" \] || smart "\$OUT/smart_prima.txt"$#[ -f "$OUT/smart_prima_m4bis.txt" ] || smart "$OUT/smart_prima_m4bis.txt"#' \
    -e 's#^smart "\$OUT/smart_dopo.txt"$#smart "$OUT/smart_dopo_m4bis.txt"#' \
    -e 's#echo \$\$ > "\$OUT/catena.pid"#echo $$ > "$OUT/catena_m4bis.pid"#' \
    "$S/catena_h16.sh" > "$C"
n=$(diff "$S/catena_h16.sh" "$C" | grep -c '^>')
[ "$n" -eq 6 ] && grep -q '^ORDINE=(M4bis)$' "$C" && grep -q 'LM\[M4bis\]="-lm mmap"' "$C" \
  || { log "ERRORE: la copia della catena non ha le 6 righe cambiate previste ($n)"; RC=65; exit 65; }
diff "$S/catena_h16.sh" "$C" > "$OUT/diagnosi_m4/catena_m4bis.diff"
log "parte la catena M4bis con -lm mmap ($(sha256sum "$C" | cut -c1-12)…)"
bash "$C" > "$OUT/catena_m4bis.log" 2>&1 < /dev/null
RC=$?
log "catena M4bis finita con codice $RC; $(grep -v 'fatte$' "$OUT/catena_m4bis.log" | tail -3 | tr '\n' ' ')"
