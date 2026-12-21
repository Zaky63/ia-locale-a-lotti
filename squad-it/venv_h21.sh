#!/usr/bin/env bash
# OS4IA-S02 H21 passo 3 — venv con pip in /mnt/lab/s02/h21/venv, senza sudo. Pacchetti autorizzati da Maurizio il 20/12 (strada 2):
# torch CPU (indice pytorch cpu), transformers, tokenizers, safetensors, numpy, sentencepiece, cmake, pandas, pyarrow, gguf-py della copia di llama.cpp.
set -u
V=/mnt/lab/s02/h21/venv; L=/mnt/lab/s02/h21/lcpp; RC=0
trap 'echo "CODICE_USCITA=$RC"' EXIT
python3 -c "import ensurepip" || { echo "ERRORE: ensurepip manca"; RC=66; exit 66; }
python3 -m venv --clear "$V" || { RC=73; exit 73; }
"$V/bin/python" -m pip install -q --upgrade pip || { RC=1; exit 1; }
"$V/bin/pip" install -q --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.11.0" || { echo "ERRORE torch"; RC=2; exit 2; }
"$V/bin/pip" install -q "numpy~=2.5.4" "sentencepiece>=0.1.98,<0.3.0" "transformers==4.57.6" tokenizers safetensors "protobuf>=4.21.0,<5.0.0" cmake pandas pyarrow || { echo "ERRORE pacchetti"; RC=3; exit 3; }
"$V/bin/pip" install -q "$L/gguf-py" || { echo "ERRORE gguf-py"; RC=4; exit 4; }
"$V/bin/pip" freeze > /mnt/lab/s02/h21/venv_freeze.txt
"$V/bin/python" -I -c "import torch, transformers, tokenizers, safetensors, numpy, gguf, pandas, pyarrow; print('torch', torch.__version__, 'transformers', transformers.__version__, 'tokenizers', tokenizers.__version__)"
"$V/bin/cmake" --version | head -1
