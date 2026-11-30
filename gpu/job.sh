#!/usr/bin/env bash
# LingMon GPU job (RunPod). Every step is resumable and failures do not stop later steps.
cd /workspace/lingmon/src
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HOME=/workspace/hf PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TOKENIZERS_PARALLELISM=false
LOG=/workspace/lingmon/logs/gpu.log
mkdir -p /workspace/lingmon/logs
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; }
run() { step "$1"; shift; "$@" >> "$LOG" 2>&1 || step "FAILED (continuing)"; }

# failsafe: stop the pod after 6 hours no matter what (stopping keeps the disk; local side terminates)
( sleep 21600; step "FAILSAFE stop"; runpodctl stop pod "$RUNPOD_POD_ID" ) &

R=ml_rom,ta_rom,hi_rom,ml_cs,hi_cs
ALL=en,ml,ml_rom,ml_cs,hi,hi_rom,hi_cs,ta,ta_rom,sw,am,fr,zh

run "setup" pip install -q "transformers==5.24.0" sentencepiece sacremoses wordfreq indic-transliteration \
    python-dotenv psutil pyarrow scipy pandas accelerate requests
run "gpu info" nvidia-smi
run "GPU vs CPU agreement check" python gpu_check.py
run "qwen1.5b raw+piv all conditions" python run_monitors.py qwen1.5b $ALL raw,piv
run "NCD stage-1 pivots" python pivots.py $R ncd
run "NCD stage-2 ABS" python ncd_abs.py $R
run "pivot quality eval" python eval_pivots.py $R
run "qwen1.5b NCD views" python run_monitors.py qwen1.5b $R pivncd,pivabs
run "qwen7b all views" python run_monitors.py qwen7b $ALL raw,piv,cmd,pivncd,pivabs
run "E2 generate (Qwen3-8B)" python e2_local.py generate
run "E2 views" python e2_local.py views
run "E2 score qwen1.5b" python e2_local.py score qwen1.5b
run "E2 score qwen7b" python e2_local.py score qwen7b
run "analyze qwen1.5b" bash -c "python analyze.py qwen1.5b > ../results/progress_qwen1.5b.txt"
run "analyze qwen7b" bash -c "python analyze.py qwen7b > ../results/progress_qwen7b.txt"
step "ALL DONE"
touch /workspace/lingmon/DONE
