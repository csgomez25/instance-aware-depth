#!/usr/bin/env bash
# WiSE-FT blends (tools/wise_ft.py): score every runs/wise_*/final.pth on NYU val (to choose alpha), NYU test and
# iBims-1. Finished evaluations are skipped, so re-running resumes.
cd "$(dirname "$0")/../../tools"
export PYTHONPATH=  # run inside the depth3d conda env
for dir in ../runs/wise_*/; do
  tag=$(basename "$dir") ckpt=$dir/final.pth
  for split in val test; do
    [ -f "../results/nyu/${tag}_${split}_filled_per_image.csv" ] && continue
    echo "=== $(date +%H:%M) $tag NYU $split  GPU $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
    python eval_nyu.py --split "$split" --gt filled --tag "$tag" --ckpt "$ckpt" 2>&1 | grep -v xFormers | tail -1
  done
  [ -f "../results/ibims/${tag}_per_image.csv" ] && continue
  echo "=== $(date +%H:%M) $tag iBims-1"
  python eval_ibims.py --tag "$tag" --ckpt "$ckpt" 2>&1 | grep -v xFormers | tail -1
done
echo "=== WiSE done $(date +%H:%M)"
