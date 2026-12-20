#!/usr/bin/env bash
# OS4IA-S02 H16 (L17, ratificata da Maurizio il 17/12/2026 alle 16:40) — download dei due GGUF nuovi, commit fissati.
# Usa ~/s01/h11/scarica.sh senza modificarlo: curl -4 con ripresa dal .part, verifica di byte e SHA-256
# (impronte LFS lette dall'API di Hugging Face il 17/12 alle 16:45; depositi senza account né accettazioni, Apache 2.0).
# Uso: setsid -f bash ~/s01/h16/scarica_h16.sh > ~/s01/h16/scarica_h16.log 2>&1 < /dev/null
# Riprendibile. Ultima riga: CODICE_USCITA=<n> (0 = due SHA_OK).
set -u
S="$HOME/s01/h11/scarica.sh"
H="$HOME/s01/h16"
URL=("https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/d1c082be9cf3c8a514acf63b8761f4b41935842e/gemma-4-26B_q4_0-it.gguf"
     "https://huggingface.co/unsloth/Mistral-Small-4-119B-2603-GGUF/resolve/bd93c721735aa32c035c0f19e738cb3371fd56ff/Mistral-Small-4-119B-2603-UD-IQ3_XXS.gguf")
DEST=("/mnt/lab/modelli/gemma4/gemma-4-26B_q4_0-it.gguf" "/mnt/lab/modelli/mistral4/Mistral-Small-4-119B-2603-UD-IQ3_XXS.gguf")
BYTE=(14439363584 42797027008)
SHA=(3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d 9c2b030b565125a456f7eb7adb05bd533f292cd24611fa445421ad9178d5b4c8)
RC=0
log() { echo "[$(date '+%F %T')] $*"; }
trap 'echo "CODICE_USCITA=$RC"' EXIT
[ -f "$S" ] || { log "ERRORE: manca $S"; RC=66; exit 66; }
mkdir -p "$H" /mnt/lab/modelli/gemma4 /mnt/lab/modelli/mistral4 || { log "ERRORE: non riesco a creare le cartelle"; RC=73; exit 73; }
libero=$(df --output=avail -B1 /mnt/lab | tail -1 | tr -d ' ')
log "=== scarica_h16.sh (PID $$): liberi su /mnt/lab $((libero / 1000000000)) GB"
[ "$libero" -gt 100000000000 ] || { log "ERRORE: meno di 100 GB liberi su /mnt/lab"; RC=67; exit 67; }
for i in 0 1; do
  n=$((i + 1))
  log "--- file $n di 2: ${DEST[$i]} (${BYTE[$i]} byte)"
  bash "$S" "${URL[$i]}" "${DEST[$i]}" "${BYTE[$i]}" "${SHA[$i]}" > "$H/scarica_$n.log" 2>&1
  r=$(sed -n 's/^CODICE_USCITA=//p' "$H/scarica_$n.log" | tail -1)
  case "$r" in ''|*[!0-9]*) r=1 ;; esac
  log "file $n: codice $r; $(grep -E '^SHA_' "$H/scarica_$n.log" | tail -1)"
  [ "$r" -eq 0 ] || { RC=$r; exit "$RC"; }
  printf '%s  %s\n' "${SHA[$i]}" "$(basename "${DEST[$i]}")" > "$(dirname "${DEST[$i]}")/SHA256SUMS"
done
cat /mnt/lab/modelli/gemma4/SHA256SUMS /mnt/lab/modelli/mistral4/SHA256SUMS > "$H/SHA256SUMS_modelli"
log "=== fine: due file scaricati, impronte verificate ==="
