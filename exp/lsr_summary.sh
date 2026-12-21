#!/bin/bash
# LST with fixed summaries of the link tokens in place of the set encoder (exp/lsr_summary.py), for one dataset and
# one fold seed. Made AFTER all test results were known; the plan and the rule for reading the result are in NOTES.md
# ("Fixed summaries in place of the set of tokens"), written before the runs. The frozen model and exp/lsr.py are not
# changed here.
#   bash exp/lsr_summary.sh <data prefix> <lambda> <cache dir> <fold seed> [--recent]
# BRANCH=tokens trains the frozen model through the same program (only for the check before the runs); its result
# is named lsr_same_<name>_s<seed>.
# Needs the cached lists of the fold seed with the validation and the test item (exp/lsr_compare.sh or
# exp/lsr_seeds.sh builds them). Trains three networks and scores both items.
# PY chooses the Python interpreter, OUT the folder of the results (default results/lsr/summary):
#   <OUT>/lsr_summary_<name>_s<seed>.npz and .log
# A result that exists is not made again. The script ends with an error if the result is missing after its run.
set -e
PY=${PY:-python}; prefix=$1; lam=$2; cache=$3; s=$4; recent=$5
name=$(basename "$prefix"); here=$(cd "$(dirname "$0")/.." && pwd); out=${OUT:-"$here/results/lsr/summary"}; mkdir -p "$out"
rule=random; [ "$recent" = "--recent" ] && rule=recent
tag="${name}_lam${lam}_${rule}_s$s"
v=summary; opt="--branch summary"
if [ "${BRANCH:-summary}" = "tokens" ]; then v=same; opt="--branch tokens"; fi
f="$out/lsr_${v}_${name}_s$s"
[ -f "$f.npz" ] && exit 0
$PY -u "$here/exp/lsr_summary.py" "$cache" "$tag" $opt --part eval,test --save "$f.npz" 2>&1 | grep -v -e Warn -e run_backward > "$f.log" || true
[ -f "$f.npz" ]
