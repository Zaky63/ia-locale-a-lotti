#!/usr/bin/env bash
# OS4IA-S02 H21, diagnosi del 21/12: avvia il server della copia sul Q4_K_M di MinervaE. Uso: server_h21.sh <registro> <opzioni di collocazione...>
# Prova di carico: -ngl 99 -fa on -t 4 --parallel 4 -c 16384 --reasoning off. Scrive il PID in /mnt/lab/s02/h21/diagnosi_notte/server.pid
set -u
W=/mnt/lab/s02/h21; mkdir -p $W/diagnosi_notte; L=$1; shift
cd $W/llama-minervae; export LD_LIBRARY_PATH=$PWD:$PWD/cudart
echo $$ > $W/diagnosi_notte/server.pid
exec ./llama-server -m /mnt/lab/modelli/minervae/gguf/MinervaE-20B-A3B-Instruct-Q4_K_M.gguf -fa on -t 4 --parallel 4 -c 16384 --reasoning off --no-webui --jinja --host 127.0.0.1 --port 8080 "$@" > "$L" 2>&1 < /dev/null
