#!/usr/bin/env bash
# H23 passo 7 (ratificata da Maurizio il 25/12/2026 alle 21:30): copia di llama.cpp b12977 con Velvet2, GGUF BF16 e Q4_K_M, cancelli G2 e G1.
# Tutto in /mnt/lab/velvet2; niente sudo, niente token, build di produzione solo letta. Riprendibile: ogni fase lascia un file .ok
set -uo pipefail
S="$HOME/s01/velvet2/z"; B=/mnt/lab/velvet2; HF=$B/hf; G=$B/gguf; PR="$HOME/s01/llama-b12977"; LV=$B/llama-velvet; SR=$B/lcpp; O=$B/cancelli
PY=/mnt/lab/s02/h21/venv/bin/python; CM=/mnt/lab/s02/h21/venv/bin/cmake; RC=1; SPID=""
mkdir -p "$G" "$O"; exec 9>"$B/costruisci.lock"; flock -n 9 || { echo "gia in corso"; exit 1; }
trap '[ -n "$SPID" ] && kill "$SPID" 2>/dev/null; echo "CODICE_USCITA=$RC"' EXIT
log() { echo "[$(date '+%F %T')] $*"; }
libero() { ! pgrep -f '^[^ ]*(python[0-9.]*|bash|sh)( -c)? .*/mnt/lab/frt3/' >/dev/null && ! pgrep -x llama-server >/dev/null && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 500 ]; }
fase() { local n=$1; shift; [ -f "$O/$n.ok" ] && { log "$n: gia fatta"; return 0; }; libero || { log "server occupato, mi fermo prima di $n"; RC=75; exit 75; }
  log "== $n"; local t=$SECONDS; "$@" > "$O/$n.log" 2>&1 || { log "$n: ERRORE"; tail -25 "$O/$n.log"; exit 1; }; touch "$O/$n.ok"; log "$n: ok in $((SECONDS-t)) s"; }
export PYTHONPATH=$B/pylib HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_MODULES_CACHE=$B/hfmod
f_librerie() { HF_HUB_OFFLINE=0 $PY -m pip install -q --target $B/pylib "transformers==5.9.0" && $PY -c "import transformers,torch,tokenizers;print(transformers.__version__,torch.__version__,tokenizers.__version__)"; }
f_sorgente() { rm -rf "$SR" && cp -r /mnt/lab/s02/h21/src/llama.cpp-b12977 "$SR" && $PY "$S/applica_velvet2.py" "$SR"; }
f_compila() { $CM -S "$SR" -B "$B/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF \
  && nice $CM --build "$B/build" --target llama -j 6 && rm -rf "$LV" && cp -a "$PR" "$LV" && cp "$(readlink -f "$B/build/bin/libllama.so")" "$LV/libllama.so.1.1.1" \
  && g++ -w -O2 -I"$SR/include" -I"$SR/ggml/include" "$S/logit.cpp" -o "$LV/logit" -L"$LV" -lllama -lggml -lggml-base -Wl,-rpath-link,"$LV" -Wl,--allow-shlib-undefined \
  && { diff -rq "$PR" "$LV"; true; }; }
f_converti() { $PY "$SR/convert_hf_to_gguf.py" "$HF" --outtype bf16 --outfile "$G/Velvet2-12B-A2.7B-BF16.gguf"; }
f_comprimi() { LD_LIBRARY_PATH="$LV:$LV/cudart" "$LV/llama-quantize" "$G/Velvet2-12B-A2.7B-BF16.gguf" "$G/Velvet2-12B-A2.7B-Q4_K_M.gguf" Q4_K_M 6 && ls -l "$G" && sha256sum "$G"/*.gguf; }
f_prompt() { mkdir -p $B/tok && cp $HF/tokenizer.json $HF/tokenizer_config.json $HF/chat_template.jinja $B/tok/ && $PY "$S/prompt.py" $B/tok "$HOME/s01/h22/voci" "$O"; }
f_riferimento() { $PY "$S/g2_rif.py" "$HF" "$O/g2_ids.txt" "$O/g2_rif.pt"; }
g2() { LD_LIBRARY_PATH="$LV:$LV/cudart" $PY "$S/g2_cfr.py" "$HF" "$O/g2_rif.pt" "$O/$1.json" "$LV/logit" "$G/Velvet2-12B-A2.7B-$2.gguf" "$O/g2_ids.txt" - "$3"; }
f_g2() { FA=1 g2 g2_decide BF16 14; }
f_g2_32bit() { KV32=1 NOFA=1 g2 g2_32bit BF16 14; }
f_g2_q4() { FA=1 g2 g2_q4 Q4_K_M 99; }
f_g1() { LD_LIBRARY_PATH="$LV:$LV/cudart" "$LV/llama-server" -m "$G/Velvet2-12B-A2.7B-Q4_K_M.gguf" -ngl 99 -fa on -t 4 --jinja --reasoning off --no-webui --chat-template-kwargs '{"enable_thinking":false}' --parallel 4 -c 16384 --host 127.0.0.1 --port 8080 > "$O/server_g1.log" 2>&1 9>&- &
  SPID=$!; for i in $(seq 300); do kill -0 $SPID 2>/dev/null || { tail -20 "$O/server_g1.log"; return 1; }; curl -sf http://127.0.0.1:8080/health >/dev/null && break; sleep 1; done
  $PY "$S/g1.py" "$O/g1_rif.jsonl" 8080 "$O/g1.json"; local r=$?; nvidia-smi --query-gpu=memory.used --format=csv,noheader; kill $SPID; wait $SPID 2>/dev/null; SPID=""; return $r; }
cd "$S" && sha256sum -c --quiet SHA256SUMS || { log "script cambiati"; RC=65; exit 65; }
for f in librerie sorgente compila converti comprimi prompt riferimento g2 g2_32bit g2_q4 g1; do fase $f f_$f; done
for x in g2_decide g2_32bit g2_q4 g1; do echo "$x: $($PY -c "import json,sys;print(json.dumps(json.load(open(sys.argv[1]))['esito']))" "$O/$x.json")"; done
RC=0
