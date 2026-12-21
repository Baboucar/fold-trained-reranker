#!/bin/bash
# Sensitivity of the link-set re-ranker to three of its settings, for one dataset and one fold seed. Made AFTER all
# test results were known; the plan and the rule for reading the result are in NOTES.md ("Sensitivity of LST to three
# of its settings"), written before the runs. The frozen model and exp/lsr.py are not changed here: exp/lsr.py takes
# the settings as options, and each setting below differs from the frozen model (32 hidden units, 2 blocks, 16 link
# tokens per candidate) in one of them.
#   bash exp/lsr_sens.sh <data prefix> <lambda> <cache dir> <fold seed> [--recent]
#   d16, d64   16 and 64 hidden units
#   b1, b3     1 and 3 blocks
#   t8, t32    8 and 32 link tokens per candidate (of the cached tokens, strongest first: the first 4 and the last 4;
#              all 32 that the lists hold, the 24 strongest and the 8 weakest)
#   ref        the frozen settings (only for the check before the runs; not part of SETTINGS by default)
# Needs the cached lists of the fold seed with the validation and the test item (exp/lsr_compare.sh or
# exp/lsr_seeds.sh builds them). Trains three networks per setting and scores both items.
# PY chooses the Python interpreter, OUT the folder of the results (default results/lsr/sens), SETTINGS the list.
#   <OUT>/lsr_<setting>_<name>_s<seed>.npz and .log
# A result that exists is not made again. The script ends with an error if a result is missing after its run.
set -e
PY=${PY:-python}; prefix=$1; lam=$2; cache=$3; s=$4; recent=$5
name=$(basename "$prefix"); here=$(cd "$(dirname "$0")/.." && pwd); out=${OUT:-"$here/results/lsr/sens"}; mkdir -p "$out"
rule=random; [ "$recent" = "--recent" ] && rule=recent
tag="${name}_lam${lam}_${rule}_s$s"
rc=0
for v in ${SETTINGS:-d16 d64 b1 b3 t8 t32}; do
  case "$v" in
    ref) opt="" ;;
    d16) opt="--d 16" ;;
    d64) opt="--d 64" ;;
    b1)  opt="--layers 1" ;;
    b3)  opt="--layers 3" ;;
    t8)  opt="--L 8" ;;
    t32) opt="--L 32" ;;
    *) echo "unknown setting: $v"; exit 1 ;;
  esac
  f="$out/lsr_${v}_${name}_s$s"
  [ -f "$f.npz" ] && continue
  $PY -u "$here/exp/lsr.py" "$cache" "$tag" --variant full $opt --part eval,test --save "$f.npz" 2>&1 | grep -v -e Warn -e run_backward > "$f.log" || true
  [ -f "$f.npz" ] || rc=1
done
exit $rc
