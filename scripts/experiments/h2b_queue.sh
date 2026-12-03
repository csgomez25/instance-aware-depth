#!/usr/bin/env bash
# H2b: lambda_edge curve on the laptop (YOLO masks, lambda_obj 0, filled, bs 4, lr 5e-6), each run scored on val
# right after it finishes. Re-running resumes or skips finished runs and already-scored evals.
cd "$(dirname "$0")/../.."
export PYTHONPATH=  # run inside the depth3d conda env
for lam in 0 0.5 1.0 2.0 0.25; do
  name=h2b_edge_yolo_l${lam}_laptop
  echo "=== $(date +%H:%M) $name  GPU $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
  (cd tools && python train_nyu.py --name "$name" --train-gt filled --masks yolo11s-seg --lambda-edge "$lam" 2>&1 \
     | grep --line-buffered -v xFormers)
  bash scripts/eval_runs.sh "$name"
done
echo "=== H2b done $(date +%H:%M)"
