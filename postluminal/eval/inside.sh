#!/bin/sh
# Runs a postluminal module after setup, in the public Halo image or the render image:
#   sh postluminal/eval/inside.sh postluminal.evalcmd run --model M --out /out
# The checkout may be read-only and is left as it was: no bytecode, and Godot gets a copy of its project to write
# its .godot import cache into.
set -eu
PKG=$(cd "$(dirname "$0")/.." && pwd)
sh "$PKG/eval/setup.sh"
# On a GPU node glvnd would hand EGL and GLX to the GPU vendor; the reference pixels are Mesa llvmpipe's, and both
# renderers refuse to start on anything else.
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json __GLX_VENDOR_LIBRARY_NAME=mesa
export LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
# Many renderer pairs share the CPUs; llvmpipe's default of one thread per core oversubscribes them.
export LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
export PYTHONDONTWRITEBYTECODE=1
POSTLUMINAL_GODOT_PROJECT=$(mktemp -d)
cp -R "$PKG/godot/." "$POSTLUMINAL_GODOT_PROJECT"
export POSTLUMINAL_GODOT_PROJECT
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m "$@"
