#!/usr/bin/env bash
# OS4IA-S02 H11 — download di UN file con ripresa e verifica dell'impronta (schema di ~/s01/h9/scarica_bf16.sh).
# Uso: scarica.sh URL DESTINAZIONE BYTE_ATTESI SHA256_ATTESO
# curl -4, ripresa dal .part, si interrompe sotto 3 MB/s per 20 s e riprende (massimo 500 riprese).
# Ultime righe: SHA_OK oppure SHA_DIVERSO, e CODICE_USCITA=<n> (0 ok, 2 dimensione, 3 impronta, altro curl).
set -u
URL="$1"; DEST="$2"; BYTE_ATTESI="$3"; SHA_ATTESO="$4"; PART="$DEST.part"
log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p "$(dirname "$DEST")"
if [ -f "$DEST" ]; then
  log "file finale già presente: $DEST (ricontrollo l'impronta)"; PART="$DEST"
else
  log "download $(basename "$DEST") in $PART (presenti: $(stat -c %s "$PART" 2>/dev/null || echo 0) byte di $BYTE_ATTESI)"
  riprese=0; rc=1
  until curl -4 -L --fail -C - --speed-limit 3000000 --speed-time 20 --connect-timeout 20 -sS \
             -A "os4ia-s01/0.1 (uso personale)" -o "$PART" "$URL"; do
    rc=$?; riprese=$((riprese + 1))
    log "ripresa $riprese (curl codice $rc), byte presenti: $(stat -c %s "$PART" 2>/dev/null || echo 0)"
    [ "$riprese" -ge 500 ] && { log "tetto di 500 riprese raggiunto"; echo "CODICE_USCITA=$rc"; exit "$rc"; }
    sleep 3
  done
  log "download terminato"
fi
dim=$(stat -c %s "$PART")
[ "$dim" -eq "$BYTE_ATTESI" ] || { echo "SHA_DIVERSO (dimensione $dim invece di $BYTE_ATTESI)"; echo "CODICE_USCITA=2"; exit 2; }
log "calcolo SHA-256 ..."
sha=$(sha256sum "$PART" | cut -d' ' -f1)
log "SHA-256: $sha"
if [ "$sha" = "$SHA_ATTESO" ]; then
  [ "$PART" != "$DEST" ] && mv "$PART" "$DEST"
  echo "SHA_OK"; echo "CODICE_USCITA=0"; exit 0
fi
echo "SHA_DIVERSO (atteso $SHA_ATTESO)"; echo "CODICE_USCITA=3"; exit 3
