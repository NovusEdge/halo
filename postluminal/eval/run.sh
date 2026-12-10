#!/bin/sh
# The eval command. Usage: bash postluminal/eval/run.sh MODEL [SEEDS] [OUT_DIR], e.g. SEEDS="1 2 3". No key needed.
#
# In-image mode, when VLLM_URL is set or there is no docker: already inside the public Halo image, it scores the
# server at VLLM_URL (default http://localhost:8000/v1), which must serve MODEL under its own name. The eval command
# refuses a server set up differently and prints the docker command that serves MODEL as the numbers assume.
#
# Docker mode (argument construction tested; not run on a GPU host): it serves MODEL from Halo's public vLLM image
# and scores it in the public Halo image beside it.
#
# POSTLUMINAL_CLIENT_IMAGE  the image the scorer runs in (default: the public Halo image for this GPU)
# POSTLUMINAL_VLLM_KEY      the server's key, when it has one
# POSTLUMINAL_EVAL_ARGS     extra eval-command flags, such as `--fresh 20 --sets set3`
# POSTLUMINAL_NO_INSTALL=1  fail, naming what is missing, instead of installing the renderers
# POSTLUMINAL_DRY_RUN=1     print the docker commands instead of running them
set -eu
. "$(dirname "$0")/host.sh"
MODEL=$1
SEEDS=${2:-1 2 3}
PKG=$(cd "$(dirname "$0")/.." && pwd)
REPO=$(dirname "$PKG")
OUT=${3:-${HALO_SCRATCH:-/tmp}/postluminal-eval/$(printf '%s' "$MODEL" | tr '/:' '__')}
EXTRA=${POSTLUMINAL_EVAL_ARGS:-}
KEY_ARGS=${POSTLUMINAL_VLLM_KEY:+--api-key-env POSTLUMINAL_VLLM_KEY}
mkdir -p "$OUT"

run() {
    if [ -n "${POSTLUMINAL_DRY_RUN:-}" ]; then
        printf '%s\n' "$*"
    else
        "$@"
    fi
}

if [ -n "${VLLM_URL:-}" ] || ! command -v docker >/dev/null 2>&1; then
    # shellcheck disable=SC2086 # SEEDS, KEY_ARGS and EXTRA are space-separated lists
    run sh "$PKG/eval/inside.sh" postluminal.evalcmd run --base-url "${VLLM_URL:-http://localhost:8000/v1}" \
        --model "$MODEL" --label "$MODEL" --seeds $SEEDS --out "$OUT" $KEY_ARGS $EXTRA
    echo "results: $OUT/summary.json"
    exit 0
fi

VARIANT=${POSTLUMINAL_VARIANT:-$(cat "$PKG/configs/chosen.txt")}
VLLM_ARGS=$(cat "$PKG/configs/$VARIANT/vllm.args")
VLLM_IMAGE=${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" in
    *H100* | *H200*) ARCH=hopper ;;
    *) ARCH=blackwell ;;
esac
HALO_IMAGE=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:$ARCH-1.3.0}
CLIENT_IMAGE=${POSTLUMINAL_CLIENT_IMAGE:-$HALO_IMAGE}
SERVER=postluminal-vllm-$$
HF_CACHE=${HF_HOME:-$HOME/.cache/huggingface}
mkdir -p "$HF_CACHE"
# The image's own entrypoint is `vllm serve`, so the command names the entrypoint and passes `serve MODEL` after it.
# shellcheck disable=SC2086 # one vLLM argument per line in vllm.args, none with spaces
run docker run -d --rm --name "$SERVER" --gpus all --ipc=host --network host -e VLLM_SERVER_DEV_MODE=0 \
    -v "$HF_CACHE:/root/.cache/huggingface" --entrypoint vllm "$VLLM_IMAGE" \
    serve "$MODEL" --port 8000 $VLLM_ARGS
if [ -z "${POSTLUMINAL_DRY_RUN:-}" ]; then
    trap 'docker stop "$SERVER" >/dev/null 2>&1 || true' EXIT
    until curl -sf http://localhost:8000/health >/dev/null; do
        docker inspect "$SERVER" >/dev/null 2>&1 || { echo "vLLM exited before it was healthy" >&2; exit 1; }
        sleep 5
    done
fi
# The checkout is mounted read-only: the scorer writes only to /out and its own temporary directories.
# shellcheck disable=SC2086 # SEEDS and EXTRA are space-separated lists
run docker run --rm --network host -e POSTLUMINAL_NO_INSTALL -v "$REPO:/src:ro" -v "$OUT:/out" -w /src \
    "$CLIENT_IMAGE" sh "$(basename "$PKG")/eval/inside.sh" postluminal.evalcmd run --model "$MODEL" --label "$MODEL" \
    --seeds $SEEDS --out /out $EXTRA
echo "results: $OUT/summary.json"
