#!/usr/bin/env bash
# OS4IA-S02 L19 (ratificata da Maurizio il 18/12/2026 alle 08:21, «Si ratifico tutto») — download dei due file nuovi, commit fissati.
# Qwen3.6-35B-A3B Q8_0 (unsloth @a483e9e6, Apache 2.0) e Qwen3.8-Flash-Next UD-Q4_K_XL in 4 parti (unsloth @f5d175de, Qwen Community License).
# Usa ~/s01/h11/scarica.sh senza modificarlo: curl -4 con ripresa, verifica di byte e SHA-256 (impronte LFS lette il 18/12 alle 08:22).
# Uso: setsid -f bash ~/s01/l19/script/scarica_l19.sh > ~/s01/l19/scarica_l19.log 2>&1 < /dev/null    Ultima riga: CODICE_USCITA=<n>
set -u
S="$HOME/s01/h11/scarica.sh"; H="$HOME/s01/l19"
B6="https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c"
B8="https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-Q4_K_XL"
URL=("$B6/Qwen3.6-35B-A3B-Q8_0.gguf"
     "$B8/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf" "$B8/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf"
     "$B8/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf" "$B8/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf")
DEST=("/mnt/lab/modelli/qwen36q8/Qwen3.6-35B-A3B-Q8_0.gguf"
      "/mnt/lab/modelli/qwen38q4/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf" "/mnt/lab/modelli/qwen38q4/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf"
      "/mnt/lab/modelli/qwen38q4/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf" "/mnt/lab/modelli/qwen38q4/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf")
BYTE=(36903140320 10946618 49720539552 32803030176 28800138432)
SHA=(d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59
     acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858 45792ae869072d8229384c51c7c73dd959e191505252b41dd71852d9746f5ce4
     8c76e79d444b16a663d9c8db54e585ed3b1da13eebd2619c37b0c355da803c82 5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36)
RC=0
log() { echo "[$(date '+%F %T')] $*"; }
trap 'echo "CODICE_USCITA=$RC"' EXIT
[ -f "$S" ] || { log "ERRORE: manca $S"; RC=66; exit 66; }
mkdir -p "$H" /mnt/lab/modelli/qwen36q8 /mnt/lab/modelli/qwen38q4 || { RC=73; exit 73; }
libero=$(df --output=avail -B1 /mnt/lab | tail -1 | tr -d ' ')
log "=== scarica_l19.sh (PID $$): liberi su /mnt/lab $((libero / 1000000000)) GB"
[ "$libero" -gt 200000000000 ] || { log "ERRORE: meno di 200 GB liberi su /mnt/lab"; RC=67; exit 67; }
for i in 0 1 2 3 4; do
  n=$((i + 1))
  log "--- file $n di 5: ${DEST[$i]} (${BYTE[$i]} byte)"
  bash "$S" "${URL[$i]}" "${DEST[$i]}" "${BYTE[$i]}" "${SHA[$i]}" > "$H/scarica_$n.log" 2>&1
  r=$(sed -n 's/^CODICE_USCITA=//p' "$H/scarica_$n.log" | tail -1)
  case "$r" in ''|*[!0-9]*) r=1 ;; esac
  log "file $n: codice $r; $(grep -E '^SHA_' "$H/scarica_$n.log" | tail -1)"
  [ "$r" -eq 0 ] || { RC=$r; exit "$RC"; }
done
printf '%s  %s\n' "${SHA[0]}" "$(basename "${DEST[0]}")" > /mnt/lab/modelli/qwen36q8/SHA256SUMS
for i in 1 2 3 4; do printf '%s  %s\n' "${SHA[$i]}" "$(basename "${DEST[$i]}")"; done > /mnt/lab/modelli/qwen38q4/SHA256SUMS
cat /mnt/lab/modelli/qwen36q8/SHA256SUMS /mnt/lab/modelli/qwen38q4/SHA256SUMS > "$H/SHA256SUMS_modelli"
log "=== fine: cinque file scaricati, impronte verificate ==="
