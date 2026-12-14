#!/usr/bin/env bash
# Run the full grid (4 conditions x 3 seeds), resuming or skipping finished runs.
#
#   scripts/run_grid.sh                    # local: device from config (auto)
#   DEVICE=cuda scripts/run_grid.sh        # Kaggle / Colab
#   FORCE=1 scripts/run_grid.sh            # redo everything
#   CONDITIONS="both current" SEEDS=13 scripts/run_grid.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

CONDITIONS="${CONDITIONS:-current same other both}"
SEEDS="${SEEDS:-13 42 87}"
DEVICE="${DEVICE:-auto}"
PYTHON="${PYTHON:-python3}"

for condition in $CONDITIONS; do
  for seed in $SEEDS; do
    resume=(--resume)
    if [[ "${FORCE:-0}" == "1" ]]; then resume=(); fi
    echo "=== ${condition} seed ${seed} on ${DEVICE} ==="
    "$PYTHON" -m experiment train \
      --conditions "$condition" \
      --seeds "$seed" \
      --device "$DEVICE" \
      ${resume[@]+"${resume[@]}"} ${EXTRA_ARGS:-}
  done
done

echo
echo "done. summaries: results/runs/*/run.json"
