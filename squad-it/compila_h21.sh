#!/usr/bin/env bash
# OS4IA-S02 H21 passo 2: compila solo libllama (CPU, senza CUDA) dal sorgente modificato in /mnt/lab/s02/h21/lcpp. Nulla fuori da /mnt/lab/s02/h21.
set -u
W=/mnt/lab/s02/h21; RC=0; trap 'echo "CODICE_USCITA=$RC"' EXIT
export PATH="$W/venv/bin:$PATH"
cmake -S "$W/${LC:-lcpp}" -B "$W/${BD:-build}" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF || { RC=1; exit 1; }
nice -n 10 cmake --build "$W/${BD:-build}" --target llama -j 6 || { RC=2; exit 2; }
ls -l "$W/${BD:-build}/bin" 2>/dev/null; find "$W/${BD:-build}" -name 'libllama.so*' -exec ls -l {} \;
