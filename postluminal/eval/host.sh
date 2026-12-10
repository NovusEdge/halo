# Sourced by run.sh and setup.sh before anything starts. The pinned Godot zip is x86_64, and LLVM on another
# architecture contracts multiply-adds differently.
if [ "$(uname -m)" != x86_64 ]; then
    echo "postluminal renders on x86_64 only; run the eval command on an x86_64 host" >&2
    exit 3
fi
