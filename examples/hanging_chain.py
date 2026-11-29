"""A hanging chain against the catenary.

50 stiff links (EA = 1e4 x weight) of total length 3 hang between two
anchors 2 apart. The continuous answer is z = c cosh(x / c) + const with
2 c sinh(1 / c) = 3.
"""

import os

import numpy as np
from _common import CABLE, INK, out_path, plt

import formrelax as fr

n, length, span = 50, 3.0, 2.0
t = np.linspace(0.0, 1.0, n + 1)
points = np.column_stack([span * (t - 0.5), np.zeros(n + 1), -0.5 * np.sin(np.pi * t)])
edges = np.column_stack([np.arange(n), np.arange(1, n + 1)])
chain = fr.ParticleSystem(points)
chain.add(fr.LengthGoal(edges, rest_lengths=length / n, stiffness=1e4 * length / (length / n)),
          fr.AnchorGoal([0, n]),
          fr.LoadGoal(np.arange(1, n), (0.0, 0.0, -length / n)))
r = fr.relax(chain, tol=1e-8)
x = r.positions

lo, hi = 0.1, 2.0  # 2 c sinh(1/c) = 3 by bisection
for _ in range(200):
    c = 0.5 * (lo + hi)
    lo, hi = (c, hi) if 2 * c * np.sinh(1 / c) > length else (lo, c)
xs = np.linspace(-1, 1, 400)
zs = c * (np.cosh(xs / c) - np.cosh(1 / c))
err = np.abs(x[:, 2] - c * (np.cosh(x[:, 0] / c) - np.cosh(1 / c))).max()
print(f"converged {r.converged} in {r.iterations} iterations ({r.newton_steps} Newton steps), stable {r.stable}; "
      f"c = {c:.6f}, largest distance from the catenary {err:.1e}")

if plt is not None:
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=110)
    ax.plot(xs, zs, color=INK, linewidth=1.0, label="catenary")
    ax.plot(x[:, 0], x[:, 2], "o", color=CABLE, markersize=3, label="50 links, relaxed")
    ax.set_aspect("equal")
    ax.set_title(f"Hanging chain: {err:.0e} from the catenary", color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    path = out_path("hanging_chain")
    fig.savefig(path, facecolor="white")
    print("wrote", os.path.relpath(path))
