#!/usr/bin/env bash
# H7 (overnight): rerun the 3 seeds of the control (lambda_edge 0) and the method (lambda_edge 1) with final.pth
# saved, then score the last-epoch weights on NYU val, NYU test (filled and raw) and iBims-1. This removes
# best-epoch selection from the seed comparison. Re-running resumes.
cd "$(dirname "$0")/../.."
export PYTHONPATH=  # run inside the depth3d conda env
names=()
for seed in 0 1 2; do
  for lam in 0 1.0; do
    name=h7_edge_yolo_l${lam}_s${seed}_laptop
    names+=("$name")
    echo "=== $(date +%H:%M) train $name  GPU $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
    (cd tools && python train_nyu.py --name "$name" --train-gt filled --masks yolo11s-seg --lambda-edge "$lam" \
       --seed "$seed" 2>&1 | grep --line-buffered -v -e xFormers -e 'it/s' | tail -3)
  done
done
cd tools
for name in "${names[@]}"; do
  ckpt=../runs/$name/final.pth tag=${name}_final
  for split_gt in "val filled" "test filled" "test raw"; do
    set -- $split_gt
    [ -f "../results/nyu/${tag}_$1_$2_per_image.csv" ] && continue
    echo "=== $(date +%H:%M) $tag NYU $1 $2"
    python eval_nyu.py --split "$1" --gt "$2" --tag "$tag" --ckpt "$ckpt" 2>&1 | grep -v xFormers | tail -1
  done
  [ -f "../results/ibims/${tag}_per_image.csv" ] && continue
  echo "=== $(date +%H:%M) $tag iBims-1"
  python eval_ibims.py --tag "$tag" --ckpt "$ckpt" 2>&1 | grep -v xFormers | tail -1
done
echo "=== H7 done $(date +%H:%M)"
