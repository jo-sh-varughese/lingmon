#!/usr/bin/env bash
# Monitoring stage (translations already done). Compact monitor: ~4 GB.
set -e
cd "$(dirname "$0")/src"
PY="${PY:-/f/new paper/.venv/Scripts/python.exe}"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8 MON_THREADS=12 MON_COMPACT=1
step() { echo "=== $(date '+%F %T') $*"; }
free_gb() { powershell.exe -NoProfile -Command "[math]::Floor((Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue/1024)" | tr -d '\r'; }
step "memory gate (compact monitor): waiting for >= 4 GB available"
until [ "$(free_gb)" -ge 4 ]; do sleep 60; done
step "memory ok: $(free_gb) GB available"
for c in en ml ml_rom ml_cs hi hi_rom hi_cs ta ta_rom sw am fr zh; do
  step "monitor qwen1.5b $c"
  "$PY" run_monitors.py qwen1.5b "$c" raw,piv
  "$PY" analyze.py qwen1.5b > ../results/progress_qwen1.5b.txt 2>&1 || true
done
step "pipeline complete"
