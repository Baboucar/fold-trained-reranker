#!/bin/bash
# Final runs of the link-set re-ranker with the frozen settings: for each fold seed the lists are built
# (validation, test and folds), the networks are trained once and both targets are scored.
#     bash exp/lsr_final.sh <data prefix> <lambda> <cache dir> [--recent]
# PY chooses the Python interpreter. Results: results/lsr/final/lsr_final_<name>_s<seed>.npz and logs beside them.
set -e
PY=${PY:-python}; prefix=$1; lam=$2; cache=$3; recent=$4
name=$(basename "$prefix"); here=$(cd "$(dirname "$0")/.." && pwd); out="$here/results/lsr/final"; mkdir -p "$out" "$cache"
rule=random; [ "$recent" = "--recent" ] && rule=recent
$PY "$here/exp/link_lists.py" "$prefix" "$lam" "$cache" $recent --selfcheck > "$out/selfcheck_$name.log" 2>&1
grep -q "identical under different test targets: True; validation item absent from every test shortlist: True; training items absent from the test shortlists: True" "$out/selfcheck_$name.log"
for s in ${SEEDS:-0 1 2 3 4}; do
  [ -f "$out/lsr_final_${name}_s$s.npz" ] && continue
  tag="${name}_lam${lam}_${rule}_s$s"
  $PY "$here/exp/link_lists.py" "$prefix" "$lam" "$cache" $recent --seed $s --test > "$out/lists_${name}_s$s.log" 2>&1
  $PY -u "$here/exp/lsr.py" "$cache" "$tag" --part eval,test --save "$out/lsr_final_${name}_s$s.npz" 2>&1 | grep -v -e Warn -e run_backward > "$out/lsr_final_${name}_s$s.log"
  rm -f "$cache/${tag}"_*.npz
done
$PY "$here/exp/lsr_report.py" "$out" "$name" > "$out/summary_$name.log"
