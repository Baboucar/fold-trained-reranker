#!/bin/bash
# Runs exp/recent_baselines.py (CPU) for each "dataset:model" argument in turn; logs in results/lsr/recent/logs.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
mkdir -p results/lsr/recent/logs
for job in "$@"; do
  ds=${job%%:*}; m=${job##*:}
  echo "$(date +%H:%M:%S) start $ds $m"
  $PY -I exp/recent_baselines.py data/$ds $m --test > results/lsr/recent/logs/${m}_${ds}.log 2>&1
  echo "$(date +%H:%M:%S) end $ds $m (exit $?)"
done
