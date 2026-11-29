#!/bin/sh
# Build a Blender extension zip of the FormRelax add-on with the formrelax
# package vendored inside it (Blender's Python has numpy but not formrelax).
# Output: hosts/blender/dist/formrelax-<version>.zip. Nothing is installed.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
blender=${BLENDER:-blender}
command -v "$blender" >/dev/null 2>&1 || blender=/snap/bin/blender
stage=$(mktemp -d "$here/.stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
cp "$here/formrelax_blender/__init__.py" "$here/formrelax_blender/blender_manifest.toml" "$stage/"
cp "$repo/LICENSE" "$stage/"
mkdir -p "$stage/vendor"
cp -r "$repo/formrelax" "$stage/vendor/"
find "$stage" -name __pycache__ -type d -prune -exec rm -rf {} +
mkdir -p "$here/dist"
systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 "$blender" -b --factory-startup --command extension build --source-dir "$stage" --output-dir "$here/dist"
ls -l "$here/dist"
