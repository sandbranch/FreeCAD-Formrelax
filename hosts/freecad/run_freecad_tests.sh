#!/bin/sh
# Run the headless FreeCAD adapter test (flatpak org.freecad.FreeCAD) and
# compare its result with this machine's native Python + numpy.
# Memory capped at 2 GB; FreeCADCmd exits 0 even on errors, so we grep a marker.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out_dir="$HOME/.cache/formrelax-fc-test"
mkdir -p "$out_dir"
out="$out_dir/out.json"
rm -f "$out"
log=$(FORMRELAX_OUT="$out" systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 \
    flatpak run --env=FORMRELAX_OUT="$out" --filesystem="$repo" --filesystem="$out_dir" \
    --command=FreeCADCmd org.freecad.FreeCAD "$here/tests/fc_test_adapter.py" 2>&1) || true
echo "$log" | grep -v '^FreeCAD [0-9]\|^(C) \|^FreeCAD is free' || true
echo "$log" | grep -q FORMRELAX_FREECAD_OK || { echo "FreeCAD test FAILED"; exit 1; }
python3 - "$out" "$repo" <<'PY'
import json, sys
sys.path.insert(0, sys.argv[2])
import numpy as np
import formrelax as fr
d = json.load(open(sys.argv[1]))
s = fr.ParticleSystem(d["saddle_start"])
s.add(fr.LengthGoal(fr.mesh.edges_from_faces(d["faces"]), 0.0, 1.0), fr.AnchorGoal(d["corners"]))
native = fr.relax(s, tol=1e-10).positions
diff = np.abs(native - np.array(d["saddle"])).max()
print(f"native numpy {np.__version__} vs FreeCAD numpy {d['numpy']}: max diff {diff:.2e}")
assert diff < 1e-12, diff
print("native comparison OK")
PY

# Offscreen GUI run of the macro (selection driven); one FreeCAD at a time.
rm -f "$out_dir/gui.log"
QT_QPA_PLATFORM=offscreen timeout 300 systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 \
    flatpak run --env=QT_QPA_PLATFORM=offscreen --env=FORMRELAX_OUT="$out" \
    --filesystem="$repo" --filesystem="$out_dir" \
    org.freecad.FreeCAD "$here/tests/fc_gui_macro.py" >/dev/null 2>&1 || true
cat "$out_dir/gui.log" 2>/dev/null || true
grep -q FORMRELAX_GUI_OK "$out_dir/gui.log" 2>/dev/null || { echo "GUI macro test FAILED"; exit 1; }
echo "ALL FREECAD CHECKS PASSED"
