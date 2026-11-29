"""Time the solver on the benchmark problems.

    python3 bench/run.py                       # all cases, default method
    python3 bench/run.py chain100_1e5 -m newton
    python3 bench/run.py --profile meshpart_bubble
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

import formrelax as fr  # noqa: E402
from cases import CASES  # noqa: E402


def run(name, max_iter=300_000, **kw):
    system, tol = CASES[name]()
    t0 = time.perf_counter()
    r = fr.relax(system, tol=tol, max_iter=max_iter, **kw)
    dt = time.perf_counter() - t0
    return system, r, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="*")
    ap.add_argument("-m", "--method", default=None)
    ap.add_argument("--max-iter", type=int, default=300_000)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--save", metavar="DIR", help="write each case's final positions to DIR/<case>.npy")
    args = ap.parse_args()
    names = args.cases or list(CASES)
    kw = {} if args.method is None else {"method": args.method}
    for name in names:
        if args.profile:
            import cProfile
            import pstats
            pr = cProfile.Profile()
            pr.enable()
            run(name, args.max_iter, **kw)
            pr.disable()
            pstats.Stats(pr).sort_stats("cumulative").print_stats(25)
            continue
        system, r, dt = run(name, args.max_iter, **kw)
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            np.save(os.path.join(args.save, name + ".npy"), r.positions)
        extra = getattr(r, "newton_steps", None)
        extra = "" if extra is None else f" newton {extra:>3}"
        print(f"{name:18s} n={system.n:5d} conv={r.converged!s:5} it={r.iterations:7d}{extra} "
              f"res={r.residual:.1e} {dt:8.2f} s  {1e6 * dt / max(r.iterations, 1):7.1f} us/it", flush=True)


if __name__ == "__main__":
    main()
