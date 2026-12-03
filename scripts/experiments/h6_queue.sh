#!/usr/bin/env bash
# H6: final scores of the frozen method. NYU test (654, filled and raw GT) and iBims-1 for the zero-shot model and
# the 3 seeds of the control (lambda_edge 0) and the method (lambda_edge 1). Finished evaluations are skipped.
cd "$(dirname "$0")/../.."
export PYTHONPATH=  # run inside the depth3d conda env
RUNS="zero-shot h2b_edge_yolo_l0_laptop h5_edge_yolo_l0_s1_laptop h5_edge_yolo_l0_s2_laptop
      h2b_edge_yolo_l1.0_laptop h5_edge_yolo_l1.0_s1_laptop h5_edge_yolo_l1.0_s2_laptop"
cd tools
for run in $RUNS; do
  ckpt=(); [ "$run" = zero-shot ] || ckpt=(--ckpt "../runs/$run/best.pth")
  tag=h6_$run
  for gt in filled raw; do
    [ -f "../results/nyu/${tag}_test_${gt}_per_image.csv" ] && continue
    echo "=== $(date +%H:%M) $tag test $gt  GPU $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
    python eval_nyu.py --split test --gt "$gt" --tag "$tag" "${ckpt[@]}" 2>&1 | grep -v xFormers | tail -2
  done
  [ -f "../results/ibims/${tag}_per_image.csv" ] && continue
  echo "=== $(date +%H:%M) $tag iBims-1"
  python eval_ibims.py --tag "$tag" "${ckpt[@]}" 2>&1 | grep -v xFormers | tail -2
done
echo "=== H6 done $(date +%H:%M)"
