"""Run every example and write its image to docs/images/ (needs matplotlib)."""

import os
import runpy
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
for name in ("hanging_chain", "hypar", "catenoid", "cushion", "bubble_on_ring", "sail"):
    print(f"== {name}")
    sys.argv = [name]
    runpy.run_path(os.path.join(here, name + ".py"), run_name="__main__")
