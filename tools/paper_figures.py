"""Figures for the report (paper/fig/) from the committed results.

    python paper_figures.py

teaser.jpg    novel views of NYU val 000921 (zero-shot / control / method; flying points red), from novel_view.py
failure.jpg   NYU val 000500 (mirror, near door) from above: GT / zero-shot / control / method
scene.jpg     labelled scene of NYU val 000920 (photo | depth | objects with distances), from scene.py
tracking.jpg  one frame of the TUM walking_xyz demo video, from track_demo.py
lambda.pdf    edge-loss weight sweep (H2b, NYU val): boundary F1 and flying pixels vs lambda
wise.pdf      WiSE-FT blends: AbsRel vs flying pixels on NYU test and iBims-1, control vs method
"""
import subprocess

import cv2
import imageio_ffmpeg
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C

OUT = C.ROOT / "paper" / "fig"
METHOD, CONTROL, ZERO, INK, MUTED = "#257de0", "#f47230", "#666666", "#191919", "#666666"
CELL_W, CELL_H = 640, 480  # novel_view.py grid cell


def style():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
                         "legend.frameon": False, "pdf.fonttype": 42})


def teaser():
    """Rows zero-shot / control / method, columns: input view and the camera rotated 35 degrees."""
    grid = cv2.imread(str(C.RESULTS / "novel_view" / "000921_views.jpg"))
    rows = [grid[r * CELL_H:(r + 1) * CELL_H, c * CELL_W:(c + 1) * CELL_W] for r in (1, 2, 3) for c in (1, 3)]
    img = cv2.vconcat([cv2.hconcat(rows[i:i + 2]) for i in range(0, 6, 2)])
    cv2.imwrite(str(OUT / "teaser.jpg"), cv2.resize(img, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def failure():
    """NYU val 000500 seen from above (pitch +50): GT, zero-shot, control, method side by side."""
    grid = cv2.imread(str(C.RESULTS / "novel_view" / "000500_views.jpg"))
    cells = [grid[r * CELL_H:(r + 1) * CELL_H, 3 * CELL_W:4 * CELL_W] for r in range(4)]
    img = cv2.hconcat(cells)
    cv2.imwrite(str(OUT / "failure.jpg"), cv2.resize(img, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def scene():
    img = cv2.imread(str(C.RESULTS / "scene" / "000920_overview.png"))
    cv2.imwrite(str(OUT / "scene.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def tracking(t=22.0):
    video = C.RESULTS / "tracking" / "walking_xyz_method.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-ss", str(t), "-i", str(video),
                    "-frames:v", "1", "-q:v", "3", str(OUT / "tracking.jpg")], check=True)


def lambda_sweep():
    d = pd.read_csv(C.RESULTS / "h2b_val.csv")
    lam_col = next(c for c in d.columns if "lambda_edge" in c or c in ("lam", "lambda"))
    d = d.sort_values(lam_col)
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.5), constrained_layout=True)
    for ax, (col, label) in zip(axes, [("bf1_obj", "object boundary F1 ↑"), ("flying", "flying pixels ↓")]):
        pos = range(len(d))  # evenly spaced: the lambdas are 0, 0.25, 0.5, 1, 2
        ax.plot(pos, d[col], color=METHOD, marker="o", markersize=4)
        ax.set_xlabel("λ_edge")
        ax.set_title(label, fontsize=8, color=INK, loc="left")
        ax.set_xticks(list(pos), [f"{v:g}" for v in d[lam_col]])
    fig.savefig(OUT / "lambda.pdf")
    plt.close(fig)


def wise():
    d = pd.read_csv(C.RESULTS / "wise_ft.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 2.0), constrained_layout=True)
    for ax, bench in zip(axes, ["NYU test", "iBims-1"]):
        b = d[d.benchmark == bench]
        get = lambda m, g: b[b.metric == m].set_index("alpha")[g]
        for g, col, name in [("control", CONTROL, "control"), ("method", METHOD, "method")]:
            x, y = get("abs_rel", g), get("flying", g)
            ax.plot(x, y, color=col, marker="o", markersize=3.5, label=name)
            ax.annotate(f"{name} (α=1)", (x.loc[1], y.loc[1]), xytext=(0, 5 if g == "control" else -10),
                        textcoords="offset points", fontsize=6.5, color=INK, ha="center")
        x0, y0 = get("abs_rel", "control").loc[0], get("flying", "control").loc[0]
        ax.plot([x0], [y0], marker="o", color=ZERO, markersize=4)
        ax.annotate("zero-shot (α=0)", (x0, y0), xytext=(-4, 4), textcoords="offset points", ha="right",
                    fontsize=6.5, color=INK)
        ax.set_title(bench, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("AbsRel ↓")
        ax.margins(x=0.25, y=0.15)
    axes[0].set_ylabel("flying pixels ↓")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, fontsize=6.5)
    fig.savefig(OUT / "wise.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    for f in (teaser, failure, scene, tracking, lambda_sweep, wise):
        f()
        print(f"{f.__name__} ok")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
