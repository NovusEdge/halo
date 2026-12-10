#!/bin/sh
# Makes sure the eval command can render: Mesa llvmpipe, Xvfb, Godot 4.7.2 and moderngl. An image that already has
# them (the render image) installs nothing. Otherwise, in the public Halo image (Ubuntu 24.04, root), it installs
# them: Mesa from the Ubuntu snapshot of the day plan 1 measured cross-host agreement on (Mesa
# 25.2.8-0ubuntu0.24.04.5) where this apt takes --snapshot, unpinned otherwise. The record says which happened.
# A Godot or moderngl of another version counts as missing: compile behaviour and pixels can differ.
# POSTLUMINAL_NO_INSTALL=1 turns a missing piece into exit 3 instead of an install.
set -eu
. "$(dirname "$0")/host.sh"
SNAPSHOT=20261206T000000Z
GODOT_ZIP=Godot_v4.7.2-stable_linux.x86_64.zip
GODOT_URL=https://github.com/godotengine/godot/releases/download/4.7.2-stable/$GODOT_ZIP
GODOT_VERSION=4.7.2.stable.official.ed1daf0bf
MODERNGL_VERSION=5.13.0
GODOT_SHA512=9aa00f7a605200940bce3027a567b782f49bd8e940dd06ae9e987bd65aee1b1467edd56ed84fcdcbdd44354bf613bdbb4e5d2913e925850368e150c59ed54c65
PACKAGES="xvfb xauth libgl1-mesa-dri libegl-mesa0 libegl1 libgles2 libxcursor1 libxinerama1 libxrandr2 libxi6 libfontconfig1 unzip curl"
RECORD=${POSTLUMINAL_SETUP_RECORD:-/tmp/postluminal-setup.json}
START=$(date +%s)

record() {
    printf '{"apt_snapshot": "%s", "mesa": "%s", "godot": "%s", "setup_seconds": %s}\n' "$1" \
        "$(dpkg-query -W -f='${Version}' libgl1-mesa-dri 2>/dev/null || echo unknown)" \
        "$(godot --headless --version 2>/dev/null | tail -1)" "$(( $(date +%s) - START ))" > "$RECORD"
    cat "$RECORD"
}

find_missing() {
    MISSING=""
    if command -v godot >/dev/null 2>&1; then
        found=$(godot --headless --version 2>/dev/null | tail -1)
        [ "$found" = "$GODOT_VERSION" ] || MISSING="$MISSING godot(found ${found:-none}, need $GODOT_VERSION)"
    else
        MISSING="$MISSING godot"
    fi
    command -v Xvfb >/dev/null 2>&1 || MISSING="$MISSING Xvfb"
    found=$(python3 -c "import moderngl, numpy, PIL; print(moderngl.__version__)" 2>/dev/null || true)
    if [ -z "$found" ]; then
        MISSING="$MISSING moderngl"
    elif [ "$found" != "$MODERNGL_VERSION" ]; then
        MISSING="$MISSING moderngl(found $found, need $MODERNGL_VERSION)"
    fi
}

find_missing
if [ -z "$MISSING" ]; then
    record preinstalled
    exit 0
fi
if [ -n "${POSTLUMINAL_NO_INSTALL:-}" ]; then
    echo "POSTLUMINAL_NO_INSTALL is set and these are missing:$MISSING" >&2
    exit 3
fi

export DEBIAN_FRONTEND=noninteractive
# shellcheck disable=SC2086 # PACKAGES is a space-separated list
if apt-get update --snapshot "$SNAPSHOT" && apt-get install -y --no-install-recommends --snapshot "$SNAPSHOT" $PACKAGES; then
    PINNED=$SNAPSHOT
else
    # shellcheck disable=SC2086
    apt-get update && apt-get install -y --no-install-recommends $PACKAGES
    PINNED=none
fi
curl -fsSL -o /tmp/godot.zip "$GODOT_URL"
echo "$GODOT_SHA512  /tmp/godot.zip" | sha512sum -c -
unzip -oq /tmp/godot.zip -d /opt
install -m 755 /opt/Godot_v4.7.2-stable_linux.x86_64 /usr/local/bin/godot
python3 -m pip install --no-cache-dir moderngl==$MODERNGL_VERSION glcontext==3.2.0
find_missing
if [ -n "$MISSING" ]; then
    echo "the install left these missing or at another version:$MISSING" >&2
    exit 3
fi
record "$PINNED"
