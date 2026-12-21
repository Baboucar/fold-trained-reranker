#!/bin/bash
# Comparison and ablation runs of the link-set re-ranker for one fold seed: the commands of exp/lsr_compare.sh
# with the fold seed as an argument, in parts. Made AFTER all test results of LST were known. The frozen model
# and the programs that it calls (exp/link_lists.py, exp/lsr.py, exp/rerank_baselines.py) are not changed here.
#   bash exp/lsr_seeds.sh <data prefix> <lambda> <cache dir> <fold seed> <part> [--recent]
# part  lists  builds the lists of the fold seed with the test world, unless the cache holds them complete
#       1      the plain list transformer (variant plain), and the re-rankers agg and lgbm
#       2      the variants nolinks, nolist and nocc
#       3      the re-rankers prm, din and mir and the control smooth
# The full model of a fold seed is the one of the final runs (results/lsr/final/lsr_final_<name>_s<seed>.npz);
# it is not trained again. All models score the validation item and the test item. The option --lsr of
# exp/rerank_baselines.py, which only prints differences against a result file of LST, is not used.
# PY chooses the Python interpreter, OUT the folder of the results (default results/lsr/seeds):
#   <OUT>/lists_<name>_s<seed>.log                    the log of the lists
#   <OUT>/lsr_<variant>_<name>_s<seed>.npz and .log   one variant
#   <OUT>/closest_<name>_s<seed>.npz and .log         agg and lgbm
#   <OUT>/others_<name>_s<seed>.npz and .log          smooth, prm, din and mir
# A result that exists is not made again. The script ends with an error if a result is missing after its run.
set -e
PY=${PY:-python}; prefix=$1; lam=$2; cache=$3; s=$4; part=$5; recent=$6
name=$(basename "$prefix"); here=$(cd "$(dirname "$0")/.." && pwd); out=${OUT:-"$here/results/lsr/seeds"}; mkdir -p "$out" "$cache"
rule=random; [ "$recent" = "--recent" ] && rule=recent
tag="${name}_lam${lam}_${rule}_s$s"

variant() {      # one variant of the frozen model
  local f="$out/lsr_${1}_${name}_s$s"
  [ -f "$f.npz" ] && return 0
  $PY -u "$here/exp/lsr.py" "$cache" "$tag" --variant $1 --part eval,test --save "$f.npz" 2>&1 | grep -v -e Warn -e run_backward > "$f.log" || true
  [ -f "$f.npz" ]
}

rerank() {       # re-rankers of exp/rerank_baselines.py: file name, list of models
  local f="$out/${1}_${name}_s$s"
  [ -f "$f.npz" ] && return 0
  $PY -u "$here/exp/rerank_baselines.py" "$cache" "$tag" "$prefix" --models $2 --part eval,test --save "$f.npz" 2>&1 | grep -v -e Warn -e run_backward > "$f.log" || true
  [ -f "$f.npz" ]
}

case "$part" in
  lists)
    if [ ! -f "$cache/$tag.done" ]; then
      $PY "$here/exp/link_lists.py" "$prefix" "$lam" "$cache" $recent --seed $s --test > "$out/lists_${name}_s$s.log" 2>&1
      touch "$cache/$tag.done"
    fi ;;
  1) rc=0; variant plain || rc=1; rerank closest agg,lgbm || rc=1; exit $rc ;;
  2) rc=0; for v in nolinks nolist nocc; do variant $v || rc=1; done; exit $rc ;;
  3) rerank others smooth,prm,din,mir ;;
  *) echo "unknown part: $part"; exit 1 ;;
esac
