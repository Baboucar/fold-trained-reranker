#!/usr/bin/env bash
# Starts the extension of the trained baselines' grids (exp/grid_extension.py --run) as one low-priority job.
#   start:  PY=/path/to/python nohup setsid bash exp/grid_extension.sh > /dev/null 2>&1 < /dev/null &
#   log:    exp_ext/logs/driver.out          stop after the current run:  touch exp_ext/STOP
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
mkdir -p exp_ext/logs
echo 1000 > /proc/self/oom_score_adj 2>/dev/null       # if memory runs short, this job is the first to go
exec nice -n 5 "$PY" -u exp/grid_extension.py --run >> exp_ext/logs/driver.out 2>&1
