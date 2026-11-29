"""Dense Newton against dynamic relaxation inside a host's own Python.

Runs under FreeCAD's or Blender's interpreter (numpy, no scipy) to measure
where ``relax(method="auto")`` should stop using dense Newton steps:

    FORMRELAX_BENCH_OUT=out.json FreeCADCmd bench/host_bench.py
    FORMRELAX_BENCH_OUT=out.json blender -b --factory-startup --python bench/host_bench.py
    python3 bench/host_bench.py out.json      # plain Python (scipy hidden)

Optional ``FORMRELAX_BENCH_CASES=name,name`` limits the cases. Writes one JSON
record per run (case, nodes, unknowns, method, iterations, Newton steps,
total time, time spent factorising) plus dense solve timings and the
library's own solve probe. See bench/host_limit.py for the analysis.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import formrelax as fr  # noqa: E402
from formrelax import newton as nw  # noqa: E402
import cases as C  # noqa: E402

# Every case scipy free (the Delaunay disk needs scipy; the ring mesh does not).
SIZED = [
    ("chain50_1e4", lambda: C.chain(50, 1e4)),
    ("chain100_1e5", lambda: C.chain(100, 1e5)),
    ("net13", lambda: C.stiff_net(13)), ("net21", lambda: C.stiff_net(21)), ("net29", lambda: C.stiff_net(29)),
    ("cube_bubble162", lambda: C.cube_bubble(2)), ("cube_bubble642", lambda: C.cube_bubble(3)),
    ("gas_bubble162", lambda: C.gas_bubble(2)), ("gas_bubble642", lambda: C.gas_bubble(3)),
    ("meshpart_bubble", C.meshpart_bubble),
    ("scherk13", lambda: C.scherk(13)), ("scherk19", lambda: C.scherk(19)),
    ("scherk25", lambda: C.scherk(25)), ("scherk31", lambda: C.scherk(31)),
    ("pillow13", lambda: C.pillow(13)), ("pillow19", lambda: C.pillow(19)),
    ("pillow25", lambda: C.pillow(25)), ("pillow31", lambda: C.pillow(31)),
    ("cst_pillow13", lambda: C.cst_pillow(13)), ("cst_pillow21", lambda: C.cst_pillow(21)),
    ("cst_pillow29", lambda: C.cst_pillow(29)),
    ("cap_rings8", lambda: C.cap_flat(8, mesh="rings")), ("cap_rings12", lambda: C.cap_flat(12, mesh="rings")),
    ("cap_rings16", lambda: C.cap_flat(16, mesh="rings")),
    ("hencky6", lambda: C.hencky_flat(6)), ("hencky8", lambda: C.hencky_flat(8)),
    ("hencky12", lambda: C.hencky_flat(12)), ("hencky16", lambda: C.hencky_flat(16)),
    ("cst_sheet13", lambda: C.cst_sheet_flat(13)), ("cst_sheet21", lambda: C.cst_sheet_flat(21)),
    ("cst_sheet29", lambda: C.cst_sheet_flat(29)),
    ("cable_film21", lambda: C.cable_film(21)),
    ("flat_bubble162", lambda: C.flat_bubble(2, 0.1)), ("flat_bubble642", lambda: C.flat_bubble(3, 0.05)),
]


def solve_times(sizes=(100, 200, 400, 800, 1200, 1600, 2000, 2500, 3000)):
    rng = np.random.default_rng(0)
    out = {}
    for k in sizes:
        A = rng.standard_normal((k, k)) + k * np.eye(k)
        b = rng.standard_normal(k)
        best = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            np.linalg.solve(A, b)
            best = min(best, time.perf_counter() - t0)
        out[k] = best
    return out


def run(name, build, method, max_iter):
    system, tol = build()
    fac = {"t": 0.0, "calls": 0}
    orig = nw.NewtonSolver.factor

    def timed(self, *a, **k):
        t0 = time.perf_counter()
        try:
            return orig(self, *a, **k)
        finally:
            fac["t"] += time.perf_counter() - t0
            fac["calls"] += 1

    ojac = nw.NewtonSolver.jacobian
    fac["jac"] = 0.0

    def jac(self, *a, **k):
        t0 = time.perf_counter()
        try:
            return ojac(self, *a, **k)
        finally:
            fac["jac"] += time.perf_counter() - t0

    oinit = nw.NewtonSolver.__init__

    def init(self, *a, **k):
        oinit(self, *a, **k)
        fac["ndof"] = self.ndof

    nw.NewtonSolver.factor = timed
    nw.NewtonSolver.__init__ = init
    nw.NewtonSolver.jacobian = jac
    try:
        t0 = time.perf_counter()
        r = fr.relax(system, tol=tol, max_iter=max_iter, method=method)
        dt = time.perf_counter() - t0
    finally:
        nw.NewtonSolver.factor = orig
        nw.NewtonSolver.__init__ = oinit
        nw.NewtonSolver.jacobian = ojac
    ndof = fac.get("ndof")
    return {"case": name, "n": system.n, "ndof": ndof, "method": method, "converged": bool(r.converged),
            "iterations": int(r.iterations), "newton_steps": int(getattr(r, "newton_steps", 0) or 0),
            "time": dt, "factor_time": fac["t"], "jacobian_time": fac["jac"], "factor_calls": fac["calls"], "residual": float(r.residual)}


def main():
    out = os.environ.get("FORMRELAX_BENCH_OUT") or (sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".json")
                                                    else "host_bench.json")
    nw._sp = nw._spla = None  # what the hosts have; harmless where scipy is missing anyway
    only = os.environ.get("FORMRELAX_BENCH_CASES")
    methods = os.environ.get("FORMRELAX_BENCH_METHODS", "dr,newton,auto").split(",")
    max_iter = int(os.environ.get("FORMRELAX_BENCH_MAX_ITER", "300000"))
    cases = list(SIZED)
    if only:
        cases = [c for c in cases if c[0] in only.split(",")]
    info = {"python": sys.version.split()[0], "numpy": np.__version__, "exe": sys.executable,
            "machine": platform.machine(), "cpus": os.cpu_count()}
    rec = {"info": info, "solve_times": solve_times(), "runs": []}
    probe = getattr(nw, "dense_solve_seconds", None)
    if probe is not None:
        rec["probe"] = {str(k): probe(k) for k in (500, 1000, 2000, 3000)}
    print("FORMRELAX_BENCH", json.dumps(info), flush=True)
    for name, build in cases:
        for method in methods:
            row = run(name, build, method, max_iter)
            rec["runs"].append(row)
            print("FORMRELAX_BENCH", json.dumps(row), flush=True)
            with open(out, "w") as fh:
                json.dump(rec, fh, indent=1)
    print("FORMRELAX_BENCH_DONE", flush=True)


main()
