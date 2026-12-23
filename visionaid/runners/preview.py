"""Render a scripted walk: top-down view, camera image, ground-truth depth, labels, hazard distances.

    python -m visionaid.runners.preview pole --out outputs_run/turn1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import visionaid  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..config.loader import load_config  # noqa: E402
from ..sim.ground_truth import GroundTruth  # noqa: E402
from ..sim.scene_builder import SURFACE_CLASSES  # noqa: E402
from ..sim.world import SimWorld  # noqa: E402


def preview(scenario: str, out_dir: str, snapshots: int = 4) -> Path:
    cfg = load_config()
    w = SimWorld(scenario, cfg)
    gt = GroundTruth(w)
    T = w.scn["duration"]
    times = np.linspace(0.0, T, snapshots)

    fig = plt.figure(figsize=(3.6 * snapshots, 12.5))
    gs = fig.add_gridspec(5, snapshots, height_ratios=[1.0, 1.0, 1.0, 1.0, 1.3])
    cls_names = {v: k for k, v in SURFACE_CLASSES.items()}
    for i, t in enumerate(times):
        w.advance_to(float(t))
        rgb, top = w.render_rgb(), w.render_top()
        m = gt.depth_msg()
        ax = fig.add_subplot(gs[0, i]); ax.imshow(top); ax.set_title(f"t = {t:.1f} s  (top-down)"); ax.axis("off")
        ax = fig.add_subplot(gs[1, i]); ax.imshow(rgb); ax.set_title("left camera"); ax.axis("off")
        ax = fig.add_subplot(gs[2, i])
        im = ax.imshow(m.depth, cmap="turbo_r", vmin=0, vmax=6); ax.set_title("GT depth (m, NaN beyond 6 m)"); ax.axis("off")
        if i == snapshots - 1:
            fig.colorbar(im, ax=ax, fraction=0.04)
        ax = fig.add_subplot(gs[3, i]); ax.imshow(m.labels, cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
        present = ", ".join(cls_names[c] for c in np.unique(m.labels))
        ax.set_title(present, fontsize=7); ax.axis("off")

    # hazard distance over time
    ts = np.linspace(0.0, T, 60)
    series: dict[str, list] = {}
    for t in ts:
        w.advance_to(float(t))
        hs = {h.name: h.distance for h in gt.hazards()}
        for name in set(series) | set(hs):
            series.setdefault(name, [np.nan] * 0)
        for name in series:
            series[name].append(hs.get(name, np.nan))
    ax = fig.add_subplot(gs[4, :])
    for name, vals in series.items():
        ax.plot(ts[-len(vals):], vals, label=name)
    ax.set_xlabel("time (s)"); ax.set_ylabel("distance ahead (m)"); ax.set_title("ground-truth hazard distance along heading")
    ax.grid(alpha=0.3); ax.legend()
    fig.suptitle(f"scenario: {scenario}", fontsize=14)
    fig.tight_layout()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    path = out / f"{scenario}.png"
    fig.savefig(path, dpi=70)
    plt.close(fig)
    w.close()
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="+")
    ap.add_argument("--out", default="outputs_run/turn1")
    args = ap.parse_args()
    for s in args.scenarios:
        print(preview(s, args.out))
