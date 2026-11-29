"""Shared bits for the example scripts: the repository on sys.path, a disk
mesh, and a small matplotlib renderer (optional: without matplotlib the
examples still run and print their checks)."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
IMAGES = os.path.join(HERE, "..", "docs", "images")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
except Exception:  # pragma: no cover - matplotlib is optional
    plt = None

SURFACE = "#a9c8e8"
EDGE = (0.17, 0.29, 0.42, 0.35)  # translucent mesh lines
CABLE = "#c0392b"
INK = "#333333"


def out_path(name):
    """Image path: the first command line argument, else docs/images/<name>.png."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    os.makedirs(IMAGES, exist_ok=True)
    return os.path.join(IMAGES, name + ".png")


def disk(n, a=1.0):
    """Concentric rings (6k points on ring k, k = 1..n) zipped into triangles, normals up."""
    rings = [np.array([0])]
    pts = [[0.0, 0.0]]
    for k in range(1, n + 1):
        th = 2 * np.pi * np.arange(6 * k) / (6 * k)
        rings.append(len(pts) + np.arange(6 * k))
        pts += list(np.column_stack([k / n * a * np.cos(th), k / n * a * np.sin(th)]))
    pts = np.array(pts)
    faces = [[0, rings[1][i], rings[1][(i + 1) % 6]] for i in range(6)]
    for k in range(2, n + 1):
        inner, outer = rings[k - 1], rings[k]
        ti = np.arange(len(inner) + 1) / len(inner)  # angles as fractions of a turn
        to = np.arange(len(outer) + 1) / len(outer)
        i = j = 0
        while i < len(inner) or j < len(outer):
            # advance along whichever ring's next point comes first
            if j < len(outer) and (i == len(inner) or to[j + 1] <= ti[i + 1]):
                faces.append([inner[i % len(inner)], outer[j], outer[(j + 1) % len(outer)]])
                j += 1
            else:
                faces.append([inner[i], outer[j % len(outer)], inner[(i + 1) % len(inner)]])
                i += 1
    return np.column_stack([pts, np.zeros(len(pts))]), np.array(faces)


def render(path, x, faces, title, cables=(), elev=24, azim=-58, size=(4.2, 3.4), wire=True, zoom=1.3):
    """Shaded triangle surface plus optional polylines (cables); writes a PNG."""
    if plt is None:
        print("matplotlib not installed: no image")
        return
    fig = plt.figure(figsize=size, dpi=110)
    ax = fig.add_subplot(projection="3d")
    ax.plot_trisurf(x[:, 0], x[:, 1], x[:, 2], triangles=faces, color=SURFACE, shade=True,
                    lightsource=LightSource(azdeg=315, altdeg=45), edgecolor=EDGE if wire else "none",
                    linewidth=0.3, antialiased=True)
    for line in cables:
        ax.plot(line[:, 0], line[:, 1], line[:, 2], color=CABLE, linewidth=1.6)
    lo, hi = x.min(axis=0), x.max(axis=0)
    ax.set_box_aspect(np.maximum(hi - lo, 1e-3 * (hi - lo).max()), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, color=INK, fontsize=9)
    fig.subplots_adjust(0, 0, 1, 0.93)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(path))
