#!/usr/bin/env bash
# After monitoring: NCD stage-1 pivots + monitor; NCD stage-2 (ABS) pivots + monitor; pivot quality eval.
cd "$(dirname "$0")/src"
PY="${PY:-/f/new paper/.venv/Scripts/python.exe}"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8 MON_THREADS=12 MON_COMPACT=1
step() { echo "=== $(date '+%F %T') $*"; }
R=ml_rom,ta_rom,hi_rom,ml_cs,hi_cs
step "NCD stage-1 pivots";  "$PY" pivots.py $R ncd
for c in ml_rom ml_cs hi_rom hi_cs ta_rom; do step "monitor $c pivncd"; "$PY" run_monitors.py qwen1.5b "$c" pivncd; done
step "NCD stage-2 ABS";     "$PY" ncd_abs.py $R
step "pivot quality eval";  "$PY" eval_pivots.py $R
for c in ml_rom ml_cs hi_rom hi_cs ta_rom; do step "monitor $c pivabs"; "$PY" run_monitors.py qwen1.5b "$c" pivabs; done
"$PY" analyze.py qwen1.5b > ../results/progress_qwen1.5b.txt 2>&1
step "pipeline2 complete"
