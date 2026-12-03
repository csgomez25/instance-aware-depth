#!/usr/bin/env bash
# H5: seeds 1 and 2 of the laptop control (lambda_edge 0) and the chosen method (lambda_edge 1); seed 0 of both is
# H2b. Each run is scored on NYU val when it finishes. Re-running resumes or skips finished work.
cd "$(dirname "$0")/../.."
export PYTHONPATH=  # run inside the depth3d conda env
for seed in 1 2; do
  for lam in 0 1.0; do
    name=h5_edge_yolo_l${lam}_s${seed}_laptop
    echo "=== $(date +%H:%M) $name  GPU $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
    (cd tools && python train_nyu.py --name "$name" --train-gt filled --masks yolo11s-seg --lambda-edge "$lam" \
       --seed "$seed" 2>&1 | grep --line-buffered -v xFormers)
    bash scripts/eval_runs.sh "$name"
  done
done
echo "=== H5 done $(date +%H:%M)"
