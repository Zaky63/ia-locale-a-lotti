#!/usr/bin/env bash
# OS4IA-S02 H16 — fotografia dell'ambiente della Z440 per l'articolo di Maurizio (richiesta del 17/12/2026 alle 17:21).
# Solo lettura, comandi leggeri: si può lanciare mentre la catena gira. Non rilegge i GGUF (le impronte verificate
# stanno nei SHA256SUMS dei download) e non avvia llama.cpp (la versione si legge dal registro del server).
# Numeri di serie, UUID e indirizzi MAC vengono mascherati. Uscita: /mnt/lab/s02/h16/ambiente/<data_ora>/
# Uso: bash ~/s01/h16/script/ambiente_h16.sh      Ultima riga: CODICE_USCITA=<n>
set -u
D="/mnt/lab/s02/h16/ambiente/$(date +%Y%m%d_%H%M%S)"; mkdir -p "$D" || { echo "CODICE_USCITA=73"; exit 73; }
maschera() { sed -E 's/((Serial Number|Serial|UUID|Board Serial|Asset Tag|Part Number|GPU UUID|Module Serial)[^:]*: *).*/\1(mascherato)/I; s/([0-9a-f]{2}:){5}[0-9a-f]{2}/(mac)/Ig'; }
{
  echo "data: $(date '+%F %T %Z')"; echo "host: $(hostname)"; echo
  echo "== sistema"; cat /etc/os-release | grep -E '^(PRETTY_NAME|VERSION)='; uname -srmv; cat /proc/cmdline | sed -E 's/root=[^ ]+/root=(…)/'; echo
  echo "== CPU"; lscpu | grep -E '^(Model name|Architecture|CPU\(s\)|Thread|Core|Socket|CPU max MHz|CPU min MHz|L1d|L2|L3|NUMA node\(s\)|Flags)' | cut -c1-200
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"; echo
  echo "== memoria"; grep -E '^(MemTotal|SwapTotal|HugePages_Total|Hugepagesize)' /proc/meminfo
  echo "THP enabled: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"; echo "THP defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
  echo "swappiness: $(cat /proc/sys/vm/swappiness)"
  sudo -n dmidecode -t memory 2>/dev/null | grep -E '^\s*(Size|Type|Speed|Configured Memory Speed|Manufacturer|Rank|Form Factor|Locator|Error Correction Type|Number Of Devices|Maximum Capacity):' | maschera; echo
  echo "== scheda madre e BIOS"; sudo -n dmidecode -t system -t bios 2>/dev/null | grep -E '^\s*(Manufacturer|Product Name|Version|Release Date|Vendor):' | maschera; echo
  echo "== GPU"; nvidia-smi --query-gpu=name,driver_version,vbios_version,memory.total,pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,pcie.link.width.current,power.limit,clocks.max.graphics,clocks.max.memory,temperature.gpu --format=csv
  nvidia-smi | grep -E 'CUDA Version|Driver Version' | head -2
  g=$(lspci | grep -i 'vga.*nvidia\|3d.*nvidia' | head -1 | cut -d' ' -f1); echo "slot PCI: $g"
  [ -n "$g" ] && sudo -n lspci -vv -s "$g" 2>/dev/null | grep -E 'LnkCap:|LnkSta:' | sed 's/^\s*//'; echo
  echo "== dischi"; lsblk -d -o NAME,MODEL,SIZE,ROTA,TRAN | grep -v loop; findmnt -no SOURCE,TARGET,FSTYPE,OPTIONS /mnt/lab; findmnt -no SOURCE,TARGET,FSTYPE,OPTIONS /; echo
  echo "== software"; python3 --version; echo "llama.cpp: $(ls -d ~/s01/llama-b* | xargs -n1 basename | tr '\n' ' ')"
  sha256sum ~/s01/llama-b12977/llama-server
  s=$(ls -t /mnt/lab/s02/h16/*/server_*.log 2>/dev/null | head -1); [ -n "$s" ] && { echo "dal registro del server ($s):"; grep -m5 -iE 'build:|version|system_info|ggml_cuda_init|Device 0' "$s" | cut -c1-300; }
  echo; echo "== modelli (impronte verificate al download, non rilette qui)"
  for f in ~/s01/os4ia/server/SHA256SUMS /mnt/lab/modelli/qwen38/SHA256SUMS /mnt/lab/modelli/gemma4/SHA256SUMS /mnt/lab/modelli/mistral4/SHA256SUMS; do [ -f "$f" ] && { echo "-- $f"; cat "$f"; }; done
  ls -l --time-style=+%F_%T /mnt/lab/modelli /mnt/lab/modelli/qwen4 /mnt/lab/modelli/qwen38 /mnt/lab/modelli/gemma4 /mnt/lab/modelli/mistral4 2>/dev/null | grep -v '^total'
} 2>&1 | maschera > "$D/ambiente.txt"
nvidia-smi -q 2>/dev/null | maschera > "$D/nvidia-smi-q.txt"
cp ~/s01/h16/script/*.sh ~/s01/h16/script/*.py ~/s01/h16/SHA256SUMS_voci "$D/" 2>/dev/null
( cd "$D" && sha256sum * > SHA256SUMS )
echo "scritto in $D: $(ls "$D" | wc -l) file"
echo "CODICE_USCITA=0"
