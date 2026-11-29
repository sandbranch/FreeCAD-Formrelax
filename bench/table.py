"""Regenerate the README's solver performance table.

    python3 bench/table.py            # print the table
    python3 bench/table.py --readme   # also write it into README.md

Runs every case in bench/cases.py with ``method="dr"``, ``"newton"`` and
``"auto"``, and with ``"auto"`` once more as if scipy were missing (what
FreeCAD's flatpak and Blender's snap have: dense Newton steps while one
dense solve fits ``newton.DENSE_SOLVE_BUDGET`` on this machine, dynamic
relaxation above). The last column is
the largest difference of any result from the ``auto`` one (after a rigid
placement, since a free floating body's position is a gauge). Wall times on
whatever machine runs it, one case at a time.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import formrelax as fr  # noqa: E402
from formrelax import newton as nw  # noqa: E402
from cases import CASES  # noqa: E402

START, END = "<!-- bench-table:start -->", "<!-- bench-table:end -->"


def _placed(P, Q):
    """P moved rigidly onto Q (Kabsch), so free floating results compare by shape."""
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    return (Vt.T @ D @ U.T @ (P - pc).T).T + qc


def _run(name, method, max_iter, no_scipy=False):
    system, tol = CASES[name]()
    saved = nw._sp, nw._spla
    if no_scipy:
        nw._sp = nw._spla = None
    try:
        t0 = time.perf_counter()
        r = fr.relax(system, tol=tol, max_iter=max_iter, method=method)
        dt = time.perf_counter() - t0
    finally:
        nw._sp, nw._spla = saved
    return system.n, r, dt


def _cell(r, dt):
    if not r.converged:
        return f"not converged ({r.iterations}), {dt:.2f} s"
    steps = f" ({r.newton_steps})" if r.newton_steps and r.newton_steps != r.iterations else ""
    return f"{r.iterations}{steps}, {dt:.2f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--readme", action="store_true", help="write the table into README.md")
    ap.add_argument("--max-iter", type=int, default=300_000)
    args = ap.parse_args()
    names = args.cases or list(CASES)
    rows = ["| case | nodes | dr | newton | auto | auto, no scipy | max difference |",
            "|---|---|---|---|---|---|---|"]
    for name in names:
        out = {}
        for key, method, ns in (("dr", "dr", False), ("newton", "newton", False), ("auto", "auto", False),
                                ("noscipy", "auto", True)):
            n, r, dt = _run(name, method, args.max_iter, ns)
            out[key] = (r, dt)
        ref = out["auto"][0].positions
        diff = max(np.abs(_placed(out[k][0].positions, ref) - ref).max() for k in ("dr", "newton", "noscipy"))
        row = (f"| {name} | {n} | {_cell(*out['dr'])} | {_cell(*out['newton'])} | {_cell(*out['auto'])} | "
               f"{_cell(*out['noscipy'])} | {diff:.0e} |")
        print(row, flush=True)
        rows.append(row)
    table = "\n".join(rows)
    print()
    print(table)
    if args.readme:
        path = os.path.join(HERE, "..", "README.md")
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        if START not in text or END not in text:
            sys.exit(f"README.md has no {START} ... {END} block")
        text = re.sub(re.escape(START) + ".*?" + re.escape(END), START + "\n" + table + "\n" + END, text,
                      flags=re.DOTALL)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
