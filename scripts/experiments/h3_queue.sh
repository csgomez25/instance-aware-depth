#!/usr/bin/env bash
# H3: lr x batch sweep on the SiLog baseline, filled target, laptop GPU. Re-running resumes/skips finished runs.
cd "$(dirname "$0")/../../tools"
export PYTHONPATH=
PY=${PY:-python}
for cfg in "5e-6 4" "2e-6 4" "1e-5 4" "5e-6 2" "5e-6 8" "2e-6 2" "2e-6 8" "1e-5 2" "1e-5 8"; do
  set -- $cfg
  echo "=== $(date +%H:%M) lr $1 bs $2  GPU $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
  $PY train_nyu.py --name h3_silog_lr$1_bs$2 --train-gt filled --lr $1 --bs $2 2>&1 | grep --line-buffered -v xFormers
done
echo "=== H3 done $(date +%H:%M)"
