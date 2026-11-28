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
echo "$log" | grep -q FORMRELAX_FREECAD_OK || { cat "$out.progress" 2>/dev/null; echo "FreeCAD test FAILED"; exit 1; }
cat "$out.progress"
python3 "$here/tests/native_check.py" "$out" "$repo"

# Offscreen GUI run of the macro (selection driven); one FreeCAD at a time.
rm -f "$out_dir/gui.log"
QT_QPA_PLATFORM=offscreen timeout 300 systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 \
    flatpak run --env=QT_QPA_PLATFORM=offscreen --env=FORMRELAX_OUT="$out" \
    --filesystem="$repo" --filesystem="$out_dir" \
    org.freecad.FreeCAD "$here/tests/fc_gui_macro.py" >/dev/null 2>&1 || true
cat "$out_dir/gui.log" 2>/dev/null || true
grep -q FORMRELAX_GUI_OK "$out_dir/gui.log" 2>/dev/null || { echo "GUI macro test FAILED"; exit 1; }
# Task panel under Xvfb (real widgets; Qt offscreen hangs in processEvents here).
rm -f "$out_dir/panel.log"
timeout 300 systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 \
    xvfb-run -a -s "-screen 0 1600x1200x24" \
    flatpak run --socket=x11 --env=QT_QPA_PLATFORM=xcb --env=FORMRELAX_OUT="$out" \
    --filesystem="$repo" --filesystem="$out_dir" \
    org.freecad.FreeCAD "$here/tests/fc_gui_panel.py" >/dev/null 2>&1 || true
cat "$out_dir/panel.log" 2>/dev/null || true
grep -q FORMRELAX_PANEL_OK "$out_dir/panel.log" 2>/dev/null || { echo "Task panel test FAILED"; exit 1; }
echo "ALL FREECAD CHECKS PASSED"
