#!/usr/bin/env bash
# Sequential pipeline: one model in memory at a time. Every step is resumable.
set -e
cd "$(dirname "$0")/src"
PY="${PY:-/f/new paper/.venv/Scripts/python.exe}"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8 MON_THREADS=12
step() { echo "=== $(date '+%F %T') $*"; }

step "forward MT (NLLB)";            "$PY" translate.py forward ml,hi,ta,sw,am,fr,zh
step "clause MT for code-switching"; "$PY" translate.py clauses ml,hi
step "pivot MT native (M2M)";        "$PY" translate.py pivot ml,hi,ta,sw,am,fr,zh
step "pivot MT romanized/cs";        "$PY" pivots.py ml_rom,ta_rom,hi_rom,ml_cs,hi_cs

free_gb() { powershell.exe -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)" | tr -d ''; }
step "memory gate: waiting for >= 8 GB free RAM before loading the monitor"
until [ "$(free_gb)" -ge 8 ]; do sleep 60; done
step "memory ok: $(free_gb) GB free"

for c in en ml ml_rom ml_cs hi hi_rom hi_cs ta ta_rom sw am fr zh; do
  step "monitor qwen1.5b $c"
  "$PY" run_monitors.py qwen1.5b "$c" raw,piv
  "$PY" analyze.py qwen1.5b > ../results/progress_qwen1.5b.txt 2>&1 || true
done
step "pipeline complete"
