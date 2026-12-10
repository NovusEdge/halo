#!/bin/bash
# Retrains the submitted model from the published rows with Halo's own script, the commands modal/train.py ran on
# Modal: LoRA SFT and its merge. From the checkout root, inside the Halo image, on one H100:
#   bash postluminal/scripts/retrain.sh OUT_DIR [EXTRA Halo flags, e.g. --max_steps=2]
# Extra flags go to the training line, never to the merge.
# The rows come from the Hub dataset, or from ROWS=/path/train.jsonl when set. DRY_RUN=1 fetches and runs nothing and
# prints the resolved rows path and each command.
set -euo pipefail
OUT=${1:?usage: bash postluminal/scripts/retrain.sh OUT_DIR [extra flags]}
CFG=postluminal/configs/$(cat postluminal/configs/chosen.txt)
PORTS_REPO=${PORTS_REPO:-NovusEdge/postluminal-ports}

run() {
  if [ -n "${DRY_RUN:-}" ]; then echo "+ $*"; else "$@"; fi
}

# The merge reads the run's final adapter, or its last checkpoint when the run saved only checkpoints.
merge() {
  local adapter=$1
  if [ -z "${DRY_RUN:-}" ] && [ ! -f "$adapter/adapter_config.json" ]; then
    adapter=$(ls -d "$1"/checkpoint-* | sort -V | tail -1)
  fi
  run python scripts/after_training/merge_peft_adapters.py --adapter_dir "$adapter" --output_dir "$2"
}

# Halo reads `dataset` only from the YAML (a container field takes no CLI override), and the project's Modal runs
# need the committed path, so training reads a copy of the config with that one line pointed at the published rows.
if [ -z "${ROWS:-}" ]; then
  ROWS=$OUT/data/sft/train.jsonl
  run hf download "$PORTS_REPO" sft/train.jsonl --repo-type dataset --local-dir "$OUT/data"
fi
echo "rows: $ROWS"
mkdir -p "$OUT"
sed "s|^- /mnt/pl/data/sft/train.jsonl\$|- $ROWS|" "$CFG/sft.yaml" > "$OUT/sft.yaml"
grep -q "^- $ROWS\$" "$OUT/sft.yaml" || { echo "$CFG/sft.yaml names no /mnt/pl/data/sft/train.jsonl line" >&2; exit 1; }

run python scripts/training/sft.py "$OUT/sft.yaml" --output_dir="$OUT/sft" --report_to=none "${@:2}"
merge "$OUT/sft" "$OUT/sft-merged"
