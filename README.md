# Instance-Aware Depth for Single-Image Indoor 3D Scene Parsing

ECE 4990 Computer Vision final project, Cal Poly Pomona, Fall 2026.
Team RGB-D Scene: Christian Gomez, Shrihan Dash, Sugarragchaa Tsevlee.

From one RGB photo of a room we build a **labeled 3D scene**: every object and person becomes its own 3D point
cloud with a position and distance. Depth comes from **[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)**
(Small, metric), fine-tuned on **NYU Depth V2** with an **instance-aware edge loss**: YOLO11-seg object masks mark
where depth has to break cleanly, which cuts the "flying pixels" that smear objects into the background in 3D. The
same masks then split the 3D scene into objects.

```
RGB image ──► Depth Anything V2 (fine-tuned, edge loss) ──► metric depth  (RGB + D = RGB-D)
     │                    ▲ training only                         │
     └─► YOLO11-seg ──────┴── instance masks + classes ───────────┴──► labeled 3D scene (.ply + per-object .json)
```

**Main result.** Compared with fine-tuning on the standard loss alone, the edge loss gives the same depth accuracy
(NYU AbsRel 0.092) with fewer flying pixels and sharper object boundaries. It also gives fewer flying pixels on two
unseen datasets (iBims-1 and DIODE). The full results and analysis are in the paper (`paper/`). The CSV results,
3D scenes and demo videos are in `results/`.

## Setup
```bash
git clone https://github.com/csgomez25/instance-aware-depth.git && cd instance-aware-depth
conda env create -f environment.yml && conda activate depth3d
bash scripts/setup.sh        # Depth Anything V2 code (pinned), checkpoints, NYU, iBims-1, DA-2K, YOLO masks
```
Datasets go to `data/` unless `DATA_ROOT` is set. Re-running `setup.sh` skips finished steps.

Person tracking with OSNet ReID needs boxmot. boxmot pins its own pandas and OpenCV versions, so install it in a
separate venv on top of the main environment:
```bash
python -m venv --system-site-packages ~/venvs/reid && ~/venvs/reid/bin/pip install boxmot==26.0.0
```

**Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csgomez25/instance-aware-depth/blob/main/colab/run_on_colab.ipynb)
opens [`colab/run_on_colab.ipynb`](colab/run_on_colab.ipynb). Pick a T4 runtime; the first session downloads and
prepares the data (about 10 min).

**Trained models:** the six fine-tuned models from the paper (control and method, 3 seeds each, last-epoch
weights) are in the [v1.0-models release](https://github.com/csgomez25/instance-aware-depth/releases/tag/v1.0-models).
`l0` = control (SiLog only), `l1.0` = method (SiLog + edge loss). Download them into `runs/`, from the repo root:
```bash
for r in h7_edge_yolo_l0_s{0,1,2}_laptop h7_edge_yolo_l1.0_s{0,1,2}_laptop; do
  mkdir -p runs/$r && curl -L --fail -o runs/$r/final.pth \
    https://github.com/csgomez25/instance-aware-depth/releases/download/v1.0-models/$r.pth
done
```
Then use e.g. `--ckpt ../runs/h7_edge_yolo_l1.0_s0_laptop/final.pth` in the commands below.

## Usage
Run these from `tools/`.

**Try it on a photo**
```bash
python infer.py path/to/image.png                         # depth png + .npy + coloured .ply -> results/infer/
python scene.py room.jpg --ckpt ../runs/<run>/final.pth   # labeled 3D scene (.ply, objects .json, overview .png) -> results/scene/
python novel_view.py 000921 --orbit                       # rotated-camera renders + turntable video -> results/novel_view/
```

**Train**
```bash
python train_nyu.py --name control --bs 4 --epochs 20                                     # SiLog only
python train_nyu.py --name method --bs 4 --epochs 20 --masks yolo11s-seg --lambda-edge 1  # SiLog + edge loss
```
Training follows the official Depth Anything V2 recipe (AdamW, lr 5e-6 with decoder ×10, poly decay, 518×518
crops, flips), with fp16 to fit one GPU (batch 4 uses about 2 GB). Each run writes `config.json`, `log.csv`,
`best.pth` and `final.pth` to `runs/<name>/`. Re-running the same command resumes it. The scripts that ran every
experiment are in `scripts/experiments/`.

**Evaluate**
```bash
python eval_nyu.py --split test --ckpt ../runs/method/final.pth --tag method     # NYU: depth, boundary and flying-pixel metrics
python eval_ibims.py --ckpt ../runs/method/final.pth --tag method                # iBims-1, official metrics
python eval_diode.py --ckpt ../runs/method/final.pth --tag method                # DIODE indoor
python eval_da2k.py                                                              # DA-2K relative-depth accuracy
python wise_ft.py ../runs/method/final.pth --alphas 0.25 0.5 0.75                # zero-shot / fine-tuned weight blends
```

**People in 3D (TUM RGB-D)**
```bash
~/venvs/reid/bin/python track_demo.py walking_xyz walking_halfsphere sitting_xyz  # tracking + distances -> results/tracking/
~/venvs/reid/bin/python reid_eval.py score                                        # tracker identity scores
```

## Repository layout
```
tools/                 data prep, masks, losses, training, inference, evaluation, 3D scenes, tracking
scripts/               setup.sh, Colab data bundle, experiment queues
colab/                 Colab notebook
paper/                 CVPR LaTeX source of the report (build: tectonic main.tex)
slides/                final presentation (RGB-D_Scene_talk.pptx)
results/               CSV results, figures, 3D scenes and demo videos
data/splits/           NYU split lists (the data itself is downloaded by setup.sh)
```

## Datasets
- NYU Depth V2 (labeled): https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html
- iBims-1: https://www.asg.ed.tum.de/lmf/ibims1/
- DA-2K: https://huggingface.co/datasets/depth-anything/DA-2K
- DIODE, indoor val (not in `setup.sh`):
  `curl -L http://diode-dataset.s3.amazonaws.com/val.tar.gz | tar xz -C data/diode val/indoors`
- TUM RGB-D, freiburg3 (not in `setup.sh`):
  `for s in walking_xyz walking_halfsphere sitting_xyz walking_rpy walking_static sitting_halfsphere; do curl -L https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_$s.tgz | tar xz -C data/tum; done`

## Acknowledgements
Built on Depth Anything V2 (Yang et al., NeurIPS 2024), Ultralytics YOLO11 and BoxMOT.
