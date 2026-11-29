"""Summarise bench/host_bench.py output: dense Newton vs DR per case.

    python3 bench/host_limit.py fc.json blender.json

Prints, per case: unknowns, DR time, dense Newton time and steps, the
Newton / DR ratio, factorisation time per call, and what ``auto`` did.
"""

from __future__ import annotations

import json
import sys


def main():
    for path in sys.argv[1:]:
        with open(path) as fh:
            rec = json.load(fh)
        print(f"== {path}: python {rec['info']['python']}, numpy {rec['info']['numpy']}")
        st = rec["solve_times"]
        print("   dense solve (s): " + ", ".join(f"{k}: {v * 1e3:.1f} ms" for k, v in st.items()))
        if "probe" in rec:
            print("   probe: " + ", ".join(f"{k}: {v * 1e3:.1f} ms" for k, v in rec["probe"].items()))
        by = {}
        for r in rec["runs"]:
            by.setdefault(r["case"], {})[r["method"]] = r
        print(f"   {'case':18s} {'n':>5s} {'ndof':>5s} {'dr s':>7s} {'newton s':>8s} {'steps':>5s} "
              f"{'ratio':>6s} {'fac/call ms':>11s} {'auto s':>7s}")
        for case, m in by.items():
            dr, nt, au = m.get("dr"), m.get("newton"), m.get("auto")
            ndof = (nt or au or {}).get("ndof") or 0
            ratio = nt["time"] / dr["time"] if dr and nt else float("nan")
            fpc = 1e3 * nt["factor_time"] / max(nt["factor_calls"], 1) if nt else float("nan")
            flag = "" if not nt or nt["converged"] else " (newton not converged)"
            print(f"   {case:18s} {dr['n'] if dr else 0:5d} {ndof:5d} {dr['time'] if dr else 0:7.2f} "
                  f"{nt['time'] if nt else 0:8.2f} {nt['newton_steps'] if nt else 0:5d} {ratio:6.2f} {fpc:11.1f} "
                  f"{au['time'] if au else 0:7.2f}{flag}")


if __name__ == "__main__":
    main()
