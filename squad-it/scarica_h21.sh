#!/usr/bin/env bash
# OS4IA-S02 H21 (ratificata da Maurizio il 20/12/2026 alle 17:53) - download di sapienzanlp/MinervaE-20B-A3B-Instruct @3e4e18782f107b5230436071495373038403fec2
# (revisione risolta dall'API di Hugging Face il 20/12; deposito pubblico, Apache 2.0). Usa ~/s01/h11/scarica.sh senza modificarlo
# per i 9 file di pesi (byte + SHA-256 LFS); i file piccoli si scaricano con curl e si verificano per byte e, dove c'e', per impronta.
# Uso: nohup bash ~/s01/h21/script/scarica_h21.sh > /mnt/lab/s02/h21/scarica_h21.log 2>&1 < /dev/null &    Ultima riga: CODICE_USCITA=<n>
set -u
S="$HOME/s01/h11/scarica.sh"; D="/mnt/lab/modelli/minervae/hf"; H="/mnt/lab/s02/h21"
B="https://huggingface.co/sapienzanlp/MinervaE-20B-A3B-Instruct/resolve/3e4e18782f107b5230436071495373038403fec2"
RC=0
log() { echo "[$(date '+%F %T')] $*"; }
trap 'echo "CODICE_USCITA=$RC"' EXIT
[ -f "$S" ] || { log "ERRORE: manca $S"; RC=66; exit 66; }
mkdir -p "$D" "$H" || { RC=73; exit 73; }
libero=$(df --output=avail -B1 /mnt/lab | tail -1 | tr -d ' ')
log "=== scarica_h21.sh (PID $$): liberi su /mnt/lab $((libero / 1000000000)) GB"
[ "$libero" -gt 150000000000 ] || { log "ERRORE: meno di 150 GB liberi su /mnt/lab"; RC=67; exit 67; }
LFS=(
  "model-00001-of-00009.safetensors 4083686782 8696ccec364a3a7fe42134e757b6be477d4481f612632d6a4b157f9bce17606c"
  "model-00002-of-00009.safetensors 4939128058 cdf91bed939bbc6adef1a32078d02152307d534d5cba740877c274c26da3fff4"
  "model-00003-of-00009.safetensors 4939128058 94824ae96347eda693da819762253c4d51276ab1ce9af4a4013b162e90c5f78a"
  "model-00004-of-00009.safetensors 4939128086 96f821e71ee8ba59ff5cb4db8e3d26e3da03eb2fd524a4d8804e0eb5b8be7261"
  "model-00005-of-00009.safetensors 4939128109 a40a6e8aa060ad55dfd994ae395f2d32c3e23e2b23c80e4ed1c0db6d829a2f04"
  "model-00006-of-00009.safetensors 4939128109 a28adf7e4ff052f1d298bc7f45939e0e4c4baff0466c05e331664dd4fc5d560a"
  "model-00007-of-00009.safetensors 4939128109 02cd99cea05a7a85a60cce9985abcc53edd4296459eccb7052ef5b0cbff79567"
  "model-00008-of-00009.safetensors 4939128109 897ce92c03bdde1ee34a0254f20d585eaa686f78f3bc113b105f169ad68e24c5"
  "model-00009-of-00009.safetensors 2330744647 c21dd590eecad5fd9468e9f91c0a015ef666c71e1d3cac32e929e261679cd56c"
)
PICCOLI=(
  ".gitattributes 1519 -"
  "README.md 21689 -"
  "chat_template.jinja 3394 5b3e60459de337c9c74b6d5ec78226a00d7f2232887dd0f90302c2a75fa688ce"
  "config.json 1627 9f772d887320c03076ad80c3978f1cc5c0f16117f583ba435b2130a3d8f72c14"
  "generation_config.json 123 89eb2a0520c2bc193b21ef20d64d46821447feeaf66cb304f58d1fb7447e9755"
  "model.safetensors.index.json 33597 -"
  "special_tokens_map.json 593 b18cc52d0b1b5924e721ad2efe96a3fe38b4d79e396fcd47b117605dce8bedcd"
  "tokenizer.json 9329079 9978313554767ef711597a5a0cc88d29c72a2815030a68f522ce9492fb6293f9"
  "tokenizer_config.json 2657 2e19a9ed7f6829c607b8a5e4ad57ef2e9210319603c49b39c0eab2b20821773a"
)
for x in "${PICCOLI[@]}"; do
  read -r f b h <<< "$x"
  mkdir -p "$D/$(dirname "$f")"
  if [ -f "$D/$f" ] && [ "$(stat -c %s "$D/$f")" = "$b" ]; then log "$f: gia presente"; else
    curl -4 -sSL --fail -m 300 -o "$D/$f.part" "$B/$f" && mv -- "$D/$f.part" "$D/$f" || { log "ERRORE: $f"; RC=1; exit 1; }
  fi
  [ "$(stat -c %s "$D/$f")" = "$b" ] || { log "ERRORE: $f pesa $(stat -c %s "$D/$f") invece di $b"; RC=65; exit 65; }
  if [ "$h" != "-" ]; then [ "$(sha256sum "$D/$f" | cut -c1-64)" = "$h" ] || { log "ERRORE: impronta di $f"; RC=65; exit 65; }; log "$f: SHA_OK ($b byte)"; else log "$f: $b byte, impronta $(sha256sum "$D/$f" | cut -c1-64)"; fi
done
n=0
for x in "${LFS[@]}"; do
  read -r f b h <<< "$x"; n=$((n + 1))
  log "--- file di pesi $n di ${#LFS[@]}: $f ($b byte)"
  bash "$S" "$B/$f" "$D/$f" "$b" "$h" > "$H/scarica_h21_$n.log" 2>&1
  r=$(sed -n 's/^CODICE_USCITA=//p' "$H/scarica_h21_$n.log" | tail -1)
  case "$r" in ''|*[!0-9]*) r=1 ;; esac
  log "$f: codice $r; $(grep -E '^SHA_' "$H/scarica_h21_$n.log" | tail -1)"
  [ "$r" -eq 0 ] || { RC=$r; exit "$RC"; }
done
( cd "$D" && sha256sum *.safetensors *.json *.jinja > "$H/SHA256SUMS_minervae_hf" )
log "=== fine: tutti i file scaricati e verificati ==="
