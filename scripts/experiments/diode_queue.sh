#!/usr/bin/env bash
# DIODE indoor val (325 images): zero-shot, the H7 last-epoch control and method (3 seeds) and their alpha 0.75
# blends (tools/wise_ft.py). Finished evaluations are skipped.
cd "$(dirname "$0")/../../tools"
export PYTHONPATH=  # run inside the depth3d conda env
run() {  # tag ckpt
  [ -f "../results/diode/$1_per_image.csv" ] && return
  echo "=== $(date +%H:%M) $1  GPU $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
  python eval_diode.py --tag "$1" ${2:+--ckpt "$2"} 2>&1 | grep -v -e xFormers -e 'it/s' | tail -1
}
run h6_zero-shot ""
for lam in 0 1.0; do for s in 0 1 2; do
  r=h7_edge_yolo_l${lam}_s${s}_laptop
  run ${r}_final ../runs/$r/final.pth
  for a in 0.25 0.5 0.75; do run wise_${r}_a$a ../runs/wise_${r}_a$a/final.pth; done
done; done
echo "=== DIODE done $(date +%H:%M)"
