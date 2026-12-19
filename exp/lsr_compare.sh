#!/bin/bash
# Ablation and comparison runs of the link-set re-ranker with fold seed 0, made AFTER the final runs
# (exp/lsr_final.sh) and after the first test results were known. The frozen model is not changed here.
#   bash exp/lsr_compare.sh <data prefix> <lambda> <cache dir> [--recent]
# Builds the lists of fold seed 0 with the test world (unless they are in the cache), then trains on them:
#   the variants nolinks, nolist, nocc, plain of the frozen model (exp/lsr.py);
#   the comparison re-rankers agg, prm, din, mir, lgbm and the control smooth (exp/rerank_baselines.py;
#   MODELS can change the list).
# The full model of fold seed 0 is the one of the final runs (results/lsr/final/lsr_final_<name>_s0.npz),
# which used the same lists; it is not trained again. All models score the validation item and the test item.
# PY chooses the Python interpreter. Results: results/lsr/compare/<model>_<name>.npz and .log
set -e
PY=${PY:-python}; prefix=$1; lam=$2; cache=$3; recent=$4
name=$(basename "$prefix"); here=$(cd "$(dirname "$0")/.." && pwd); out="$here/results/lsr/compare"; mkdir -p "$out" "$cache"
rule=random; [ "$recent" = "--recent" ] && rule=recent
tag="${name}_lam${lam}_${rule}_s0"; full="$here/results/lsr/final/lsr_final_${name}_s0.npz"
[ -f "$full" ] || { echo "missing $full: run exp/lsr_final.sh first"; exit 1; }
[ -f "$cache/${tag}_test.npz" ] || $PY "$here/exp/link_lists.py" "$prefix" "$lam" "$cache" $recent --seed 0 --test > "$out/lists_$name.log" 2>&1
for v in nolinks nolist nocc plain; do
  [ -f "$out/lsr_${v}_$name.npz" ] && continue
  $PY -u "$here/exp/lsr.py" "$cache" "$tag" --variant $v --part eval,test --save "$out/lsr_${v}_$name.npz" 2>&1 | grep -v -e Warn -e run_backward > "$out/lsr_${v}_$name.log"
done
models=${MODELS:-smooth,agg,prm,din,mir,lgbm}
[ -f "$out/baselines_$name.npz" ] || $PY -u "$here/exp/rerank_baselines.py" "$cache" "$tag" "$prefix" --models $models --part eval,test \
    --lsr "$full" --save "$out/baselines_$name.npz" 2>&1 | grep -v -e Warn -e run_backward > "$out/baselines_$name.log"
