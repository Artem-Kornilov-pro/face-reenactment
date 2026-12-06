"""Figures for the report (static PNG, print-oriented).

fig1_scores.png   - per detector: video scores of both generators, decision threshold marked
fig2_agreement.png- AltFreezing score vs GenConViT score per video, quadrants = decision pairs
fig3_examples.png - frame strips: portrait + frames of G1/G2 videos for selected files

    .venvs/tpsmm/bin/python src/make_figures.py [--examples P001 P030]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from common import ROOT, load_config, p  # noqa: E402

# categorical slots 1-2 of the reference palette (validated all-pairs, light mode)
COLORS = {"G1": "#257de0", "G2": "#f47230"}
NAMES = {"G1": "G1 TPSMM", "G2": "G2 SadTalker"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
THR = {"AltFreezing": 0.04, "GenConViT": 0.5}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def load_long(res: Path) -> list[dict]:
    with open(res / "per_video_long.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("AltFreezing_score", "GenConViT_score"):
            r[k] = float(r[k]) if r.get(k) not in (None, "") else None
    return rows


def fig_scores(rows, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    rng = np.random.default_rng(0)
    for ax, det in zip(axes, ("AltFreezing", "GenConViT")):
        for i, g in enumerate(("G1", "G2")):
            s = np.array([r[f"{det}_score"] for r in rows if r["generator"] == g and r[f"{det}_score"] is not None])
            x = i + rng.uniform(-0.18, 0.18, len(s))
            ax.scatter(x, s, s=28, color=COLORS[g], edgecolor="white", linewidth=1.0, zorder=3)
            if len(s):
                ax.plot([i - 0.28, i + 0.28], [np.median(s)] * 2, color=TEXT, linewidth=2, zorder=4)
                n_f = int((s >= THR[det]).sum()) if det == "AltFreezing" else None
                lab = f"n={len(s)}" + (f", fake {n_f}" if n_f is not None else "")
                ax.text(i, -0.1, lab, ha="center", va="top", color=TEXT2, fontsize=9,
                        transform=ax.get_xaxis_transform())
        ax.axhline(THR[det], color=TEXT2, linestyle=(0, (4, 3)), linewidth=1.2, zorder=2)
        ax.text(-0.53, THR[det], f"порог {THR[det]:g}", va="bottom", ha="left", color=TEXT2, fontsize=9)
        ax.set_xticks([0, 1], [NAMES["G1"], NAMES["G2"]])
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(det, color=TEXT, loc="left", fontsize=11)
        ax.set_ylabel("оценка (выше = fake)")
        ax.grid(axis="x", visible=False)
    fig.text(0.01, 0.005, "Точка = ролик; чёрная черта = медиана. GenConViT: решение по argmax, "
             "порог 0.5 показан ориентировочно.", color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_agreement(rows, out: Path):
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for g in ("G1", "G2"):
        pts = [(r["AltFreezing_score"], r["GenConViT_score"]) for r in rows
               if r["generator"] == g and r["AltFreezing_score"] is not None and r["GenConViT_score"] is not None]
        if pts:
            x, y = zip(*pts)
            ax.scatter(x, y, s=34, color=COLORS[g], edgecolor="white", linewidth=1.0, label=NAMES[g], zorder=3)
    ax.axvline(THR["AltFreezing"], color=TEXT2, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.axhline(THR["GenConViT"], color=TEXT2, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.set_xscale("symlog", linthresh=0.05)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([0, 0.02, 0.04, 0.1, 0.25, 0.5, 1], ["0", "0.02", "0.04", "0.1", "0.25", "0.5", "1"])
    for (x, y, t) in ((0.6, 0.97, "оба fake"), (0.012, 0.97, "только GenConViT"),
                      (0.6, 0.03, "только AltFreezing"), (0.012, 0.03, "оба real")):
        ax.text(x, y, t, color=TEXT2, fontsize=9, ha="center", va="center")
    ax.set_xlabel("AltFreezing: оценка (симлог-шкала), порог 0.04")
    ax.set_ylabel("GenConViT: оценка, решение ~ 0.5")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.5))
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_examples(ids: list[str], out: Path, cfg: dict):
    vdir = p(cfg["output"]["videos_dir"])
    strips = []
    for pid in ids:
        portrait = imageio.imread(p(cfg["data"]["portraits_dir"]) / f"{pid}.png")[..., :3]
        for g in ("G1", "G2"):
            frames = imageio.mimread(vdir / f"{g}_{pid}.mp4", memtest=False)
            idx = np.linspace(0, len(frames) - 1, 5).astype(int)
            row = [portrait] + [frames[i][..., :3] for i in idx]
            row = [np.asarray(Image.fromarray(np.asarray(im)).resize((160, 160), Image.LANCZOS)) for im in row]
            strips.append((f"{g}_{pid}", np.concatenate(row, axis=1)))
    fig, axes = plt.subplots(len(strips), 1, figsize=(9, 1.75 * len(strips)))
    axes = np.atleast_1d(axes)
    for ax, (name, img) in zip(axes, strips):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f"{name}: портрет | кадры 0, 0.75, 1.5, 2.25, 3.0 с", loc="left", fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config()
    res = p(cfg["output"]["results_dir"])
    figs = res / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    rows = load_long(res)
    fig_scores(rows, figs / "fig1_scores.png")
    fig_agreement(rows, figs / "fig2_agreement.png")
    if args.examples:
        fig_examples(args.examples, figs / "fig3_examples.png", cfg)
    print("figures ->", figs)


if __name__ == "__main__":
    main()
