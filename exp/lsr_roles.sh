#!/bin/bash
# Roles of the EASE weights in the link-set re-ranker, fold seed 0 (analysis of 19 December 2026, made AFTER the
# test runs; the plan is in NOTES.md, Part 3, "Roles of the EASE weights"). The frozen model is not changed here.
#   bash exp/lsr_roles.sh <data prefix> <lambda> <cache dir> <dir for the new arrays> [--recent]
# Needs the cached lists of fold seed 0 with the test world; exp/lsr_compare.sh builds them. First
# exp/link_roles.py writes, for the same shortlists, the tokens under two other rules for the choice of the links
# and the cosine between the candidates (about as long as building the lists). Then the variants sel-cos, sel-rand,
# bias-cos and noweights of exp/lsr_roles.py are trained and score the validation item and the test item (ROLES can
# change the list; ROLES="" writes the arrays only).
# PY chooses the Python interpreter. Results: results/lsr/roles/lsr_role-<variant>_<name>.npz and .log
set -e -o pipefail
PY=${PY:-python}; prefix=$1; lam=$2; cache=$3; alt=$4; recent=$5
name=$(basename "$prefix"); here=$(cd "$(dirname "$0")/.." && pwd); out="$here/results/lsr/roles"; mkdir -p "$out" "$alt"
rule=random; [ "$recent" = "--recent" ] && rule=recent
tag="${name}_lam${lam}_${rule}_s0"
[ -f "$cache/${tag}_test.npz" ] || { echo "missing $cache/${tag}_test.npz: run exp/lsr_compare.sh first"; exit 1; }
if [ ! -f "$alt/${tag}.done" ]; then
  $PY -u "$here/exp/link_roles.py" "$prefix" "$lam" "$cache" "$alt" $recent > "$out/link_roles_$name.log" 2>&1
  touch "$alt/${tag}.done"
fi
[ -f "$out/hist_$name.npz" ] || cp "$alt/${tag}_test_hist.npz" "$out/hist_$name.npz"   # history length of every test list
for t in ${ROLES-sel-cos sel-rand bias-cos noweights}; do
  [ -f "$out/lsr_role-${t}_$name.npz" ] && continue
  $PY -u "$here/exp/lsr_roles.py" "$cache" "$tag" --roles $t --alt "$alt" --part eval,test --save "$out/part_${t}_$name.npz" 2>&1 | grep -v -e Warn -e run_backward > "$out/lsr_role-${t}_$name.log"
  mv "$out/part_${t}_$name.npz" "$out/lsr_role-${t}_$name.npz"
done
