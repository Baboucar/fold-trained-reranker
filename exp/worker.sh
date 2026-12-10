#!/usr/bin/env bash
# Runs the jobs of the study one at a time on the GPU.
#
# Before every job the run plan (exp/plan.py) rewrites exp/queue.txt from the results on
# disk, so new jobs appear by themselves once the runs they depend on have finished.
#   queue line format:  <tag> <run_exp.py arguments...>      (# starts a comment)
# A job is skipped when exp/results/<tag>.json says "done": true, or when
# exp/results/<tag>.failed exists. A job that crashes is tried once more before it is
# marked failed (delete the .failed file to try again).
# Only one worker runs at a time (lock file). It exits when nothing is left to do, or
# after the current job when the file exp/STOP exists.
#
# start:  (nohup setsid bash exp/worker.sh >> exp/logs/worker.out 2>&1 < /dev/null &)
# It also exits by itself when two jobs in a row fail twice, or when no CUDA device is found.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"      # the repository folder
PY="${PY:-python}"                            # set PY to use another Python interpreter
cd "$ROOT" || exit 1
command -v flock >/dev/null 2>&1 || { echo "$(date '+%F %T') exp/worker.sh needs flock (util-linux, Linux), exiting"; exit 1; }
mkdir -p exp/results exp/logs exp/ckpts
exec 9> exp/.worker.lock
flock -n 9 || { echo "$(date '+%F %T') another worker is running, exiting"; exit 0; }

is_done() { "$PY" - "$1" <<'PY' 2>/dev/null
import json, sys
try:
    sys.exit(0 if json.load(open(f"exp/results/{sys.argv[1]}.json")).get("done") else 1)
except Exception:
    sys.exit(1)
PY
}

fails=0                                   # jobs in a row that failed twice
while true; do
  [ -f exp/STOP ] && { echo "$(date '+%F %T') exp/STOP found, worker exiting"; break; }
  if [ -f exp/plan.py ]; then
    if ! "$PY" exp/plan.py --write > exp/logs/plan.last 2>&1; then
      echo "$(date '+%F %T') plan.py failed (see exp/logs/plan.last)"
      head -1 exp/queue.txt 2>/dev/null | grep -q '^# written by exp/plan.py' \
        || { echo "$(date '+%F %T') exp/queue.txt was not written by plan.py, worker exiting"; break; }
      echo "$(date '+%F %T') using the queue of the last successful plan"
    fi
  fi
  next=""
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%%#*}"; line="$(echo "$line" | xargs 2>/dev/null)"
    [ -z "$line" ] && continue
    tag="${line%% *}"
    [ -f "exp/results/$tag.failed" ] && continue
    is_done "$tag" && continue
    next="$line"; break
  done < exp/queue.txt
  [ -z "$next" ] && { echo "$(date '+%F %T') queue empty, worker exiting"; break; }
  tag="${next%% *}"; args="${next#* }"
  "$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' \
    || { echo "$(date '+%F %T') no CUDA device, worker exiting before $tag (run_exp.py would train on the CPU)"; break; }
  echo "$(date '+%F %T') START $tag"
  # shellcheck disable=SC2086
  "$PY" run_exp.py --tag "$tag" --out exp $args > "exp/logs/$tag.log" 2>&1
  rc=$?
  if is_done "$tag"; then
    fails=0; rm -f "exp/results/$tag.retry"
    echo "$(date '+%F %T') DONE  $tag: $(grep '^FINAL' "exp/logs/$tag.log" | tail -1)"
  elif [ ! -f "exp/results/$tag.retry" ]; then
    echo "$(date '+%F %T') CRASH $tag (exit $rc), will try once more: $(tail -1 "exp/logs/$tag.log")"
    echo "exit $rc at $(date '+%F %T')" > "exp/results/$tag.retry"
    cp "exp/logs/$tag.log" "exp/logs/$tag.attempt1.log"
    sleep 30
  else
    echo "$(date '+%F %T') FAILED $tag (exit $rc): $(tail -1 "exp/logs/$tag.log")"
    echo "exit $rc at $(date '+%F %T')" > "exp/results/$tag.failed"; rm -f "exp/results/$tag.retry"
    fails=$((fails + 1))
    [ "$fails" -ge 2 ] && { echo "$(date '+%F %T') two jobs in a row failed twice (GPU, disk or data problem?), worker exiting"; break; }
  fi
done
