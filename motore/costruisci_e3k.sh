#!/usr/bin/env bash
# OS4IA-S02 ipotesi 9 (L6, 4/12/2026) — costruzione della variante E3K dal GGUF BF16 di ggml-org.
# E3K = esperti (ffn_gate_exps, ffn_up_exps, ffn_down_exps) in Q3_K; tutto il resto con gli stessi tipi del
# Q4_K_M in uso: tipo di destinazione Q8_0 (come i tensori non esperti del Q4_K_M) e token_embd in Q4_K.
# Uso:  setsid -f bash ~/s01/h9/costruisci_e3k.sh > ~/s01/h9/costruisci_e3k.log 2>&1 < /dev/null
#       bash ~/s01/h9/costruisci_e3k.sh controlla [SORGENTE.gguf]
#         modo di prova: solo dry-run + controllo dei tipi (passo 1) su SORGENTE (di default il BF16), senza costruire;
#         il registro del dry-run va in un file temporaneo di /tmp cancellato all'uscita; se SORGENTE non è il BF16
#         aggiunge --allow-requantize. Codice 0 se i tipi coincidono, 4 se no.
# Passi:
#   1. --dry-run e controllo: i tipi previsti dei tensori NON esperti devono coincidere con ~/s01/h9/q4km_tensori.csv
#      e gli esperti devono andare in q3_K; se qualcosa non coincide si ferma senza costruire nulla.
#   2. corsa vera verso <E3K>.part, rinomina a fine corsa, SHA-256 del file.
#   3. elenco dei tensori con impronte e confronto con il Q4_K_M in uso (sola lettura).
# Ultima riga: CODICE_USCITA=<n>.
set -uo pipefail
H9="$HOME/s01/h9"
LLAMA_DIR="$HOME/s01/llama-b12864"
export LD_LIBRARY_PATH="$LLAMA_DIR:$LLAMA_DIR/cudart:$HOME/s01/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
BF16="$HOME/s01/models/Qwen3.6-35B-A3B-BF16.gguf"
OUTF="$HOME/s01/models/Qwen3.6-35B-A3B-E3K.gguf"; PART="$OUTF.part"
RIF="$H9/q4km_tensori.csv"; RIF_IMP="$H9/q4km_tensori_impronte.csv"
OPZ=(--tensor-type ffn_gate_exps=q3_k --tensor-type ffn_up_exps=q3_k --tensor-type ffn_down_exps=q3_k
     --token-embedding-type q4_k)
THREAD=8
RC=0
MODO=costruisci; DRYLOG="$H9/e3k_dryrun.log"; TMPLOG=""
if [ "${1:-}" = "controlla" ]; then
  MODO=controlla; BF16="${2:-$BF16}"
  TMPLOG=$(mktemp /tmp/e3k_dryrun.XXXXXX); DRYLOG="$TMPLOG"; PART="$TMPLOG.non_scritto.gguf"
  [ "$BF16" = "$HOME/s01/models/Qwen3.6-35B-A3B-BF16.gguf" ] || OPZ+=(--allow-requantize)
fi
log() { echo "[$(date '+%F %T')] $*"; }
trap 'echo "CODICE_USCITA=$RC"; [ -n "$TMPLOG" ] && rm -f -- "$TMPLOG"' EXIT
esci() { RC=$1; log "$2"; exit "$1"; }

log "=== costruisci_e3k.sh $MODO (PID $$) · sorgente $BF16 ==="
[ -x "$LLAMA_DIR/llama-quantize" ] || esci 69 "ERRORE: manca llama-quantize"
[ -r "$BF16" ] || esci 66 "ERRORE: manca $BF16 (il download è finito e verificato? serve il file senza .part)"
[ -r "$RIF" ] || esci 66 "ERRORE: manca $RIF"
[ "$MODO" = costruisci ] && [ -e "$OUTF" ] && esci 73 "ERRORE: $OUTF esiste già: non lo sovrascrivo"
libero=$(df -B1 --output=avail "$(dirname "$OUTF")" | tail -1)
[ "$libero" -gt $((20 * 1024 * 1024 * 1024)) ] || esci 28 "ERRORE: spazio libero insufficiente ($libero byte)"
log "BF16: $(stat -c %s "$BF16") byte; spazio libero $libero byte"

log "--- 1. dry-run"
"$LLAMA_DIR/llama-quantize" --dry-run "${OPZ[@]}" "$BF16" "$PART" Q8_0 "$THREAD" > "$DRYLOG" 2>&1 \
  || { tail -5 "$DRYLOG"; esci 1 "ERRORE: dry-run fallito (vedi $DRYLOG)"; }
grep -E "model size|quant size" "$DRYLOG"
[ -e "$PART" ] && esci 1 "ERRORE: il dry-run ha creato $PART: mi fermo"
python3 -I - "$DRYLOG" "$RIF" <<'PY' || esci 4 "ERRORE: i tipi previsti non coincidono con il Q4_K_M in uso: non costruisco"
import csv, re, sys
log, rif = sys.argv[1:]
prev = {}
for l in open(log, errors="replace"):
    m = re.match(r"\[\s*\d+/\s*\d+\]\s+(\S+)\s+-\s+\[.*\],\s+type\s+=\s+(\w+),.*?(?:\((\w+)\))?\s*$", l.rstrip())
    if m:
        prev[m.group(1)] = (m.group(3) or m.group(2)).upper()
attesi = {r["nome"]: r["tipo"].upper() for r in csv.DictReader(open(rif))}
esperti = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
diversi = []
for n, t in attesi.items():
    p = prev.get(n)
    atteso = "Q3_K" if any("." + e + "." in n for e in esperti) else t
    if p != atteso:
        diversi.append((n, atteso, p))
print("tensori nel dry-run: %d | nel Q4_K_M: %d | diversi: %d" % (len(prev), len(attesi), len(diversi)))
for d in diversi[:40]:
    print("  DIVERSO %s: atteso %s, previsto %s" % d)
conta = {}
for n, t in prev.items():
    g = next((e for e in esperti if "." + e + "." in n), "token_embd" if n.startswith("token_embd.") else "altri")
    conta.setdefault(g, {}).setdefault(t, 0)
    conta[g][t] += 1
print("tipi previsti per gruppo: " + "; ".join("%s %s" % (g, conta[g]) for g in sorted(conta)))
sys.exit(0 if not diversi and len(prev) == len(attesi) else 1)
PY
log "controllo dei tipi superato"
[ "$MODO" = controlla ] && { log "modo controlla: non costruisco nulla"; exit 0; }

log "--- 2. corsa vera"
"$LLAMA_DIR/llama-quantize" "${OPZ[@]}" "$BF16" "$PART" Q8_0 "$THREAD" > "$H9/e3k_quantize.log" 2>&1
q=$?
tail -3 "$H9/e3k_quantize.log"
[ "$q" -eq 0 ] || esci "$q" "ERRORE: llama-quantize uscito con codice $q (resta $PART)"
mv "$PART" "$OUTF" || esci 1 "ERRORE: rinomina fallita"
log "scritto $OUTF ($(stat -c %s "$OUTF") byte)"
sha=$(sha256sum "$OUTF" | cut -d' ' -f1); echo "$sha  $(basename "$OUTF")" > "$H9/e3k.sha256"; log "SHA-256: $sha"

log "--- 3. tensori e confronto con il Q4_K_M in uso"
python3 -I "$H9/gguf_tensori.py" "$OUTF" --csv "$H9/e3k_tensori_impronte.csv" --impronte | tail -12
if [ -r "$RIF_IMP" ]; then
  python3 -I "$H9/confronta_tensori.py" "$RIF_IMP" "$H9/e3k_tensori_impronte.csv" | head -30 || log "ATTENZIONE: i tensori non esperti non coincidono tutti"
fi
log "=== fine costruisci_e3k.sh ==="
