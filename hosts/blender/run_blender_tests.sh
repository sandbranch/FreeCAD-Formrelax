#!/bin/sh
# Headless Blender check of the FormRelax add-on (memory capped at 2 GB).
# Blender exits 0 even when the script raises, so we grep a marker.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
blender=${BLENDER:-blender}
command -v "$blender" >/dev/null 2>&1 || blender=/snap/bin/blender
log=$(timeout 600 systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 \
    "$blender" -b --factory-startup --python "$here/tests/bl_check.py" 2>&1) || true
echo "$log" | grep -v '^Blender quit\|^Read prefs\|^$' || true
echo "$log" | grep -q FORMRELAX_BLENDER_OK || { echo "Blender test FAILED"; exit 1; }
echo "ALL BLENDER CHECKS PASSED"
