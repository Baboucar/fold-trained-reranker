#!/bin/bash
# LST trained on the shortlists and links of another first stage than EASE (exp/link_lists_first.py), for one dataset
# and one fold seed. Made AFTER all test results were known; the plan and the rule for reading the result are in
# NOTES.md ("LST on the shortlists of DEQL"), written before any run. The frozen model, exp/lsr.py and
# exp/link_lists.py are not changed.
#     bash exp/lsr_first.sh <data prefix> <cache dir> <fold seed> [--recent]
# FIRST chooses the first stage (deql). The cache dir must be a folder of its own: the names of the cached lists do
# not say which first stage built them, and the lists of this run are removed after the training. PY chooses the
# Python interpreter, OUT the folder of the results (default results/lsr/first):
#     <OUT>/lsr_<first>_<name>_s<seed>.npz and .log, <OUT>/lists_<first>_<name>_s<seed>.log
# A result that exists is not made again. The script ends with an error if the result is missing after its run.
set -e
PY=${PY:-python}; prefix=$1; cache=$2; s=$3; recent=$4; first=${FIRST:-deql}
name=$(basename "$prefix"); here=$(cd "$(dirname "$0")/.." && pwd); out=${OUT:-"$here/results/lsr/first"}; mkdir -p "$out" "$cache"
rule=random; [ "$recent" = "--recent" ] && rule=recent
lam=$($PY -c "import json, sys; print('%g' % json.load(open(sys.argv[1]))['selected']['lam'])" "$here/results/lsr/recent/${first}_${name}.json")
tag="${name}_lam${lam}_${rule}_s$s"; f="$out/lsr_${first}_${name}_s$s"
[ -f "$f.npz" ] && exit 0
if ls "$cache/${tag}"_*.npz > /dev/null 2>&1; then echo "the cache folder $cache already holds lists named $tag: use a folder of its own" >&2; exit 1; fi
$PY "$here/exp/link_lists_first.py" "$first" "$prefix" "$lam" "$cache" $recent --seed "$s" --test > "$out/lists_${first}_${name}_s$s.log" 2>&1
$PY -u "$here/exp/lsr.py" "$cache" "$tag" --part eval,test --save "$f.npz" 2>&1 | grep -v -e Warn -e run_backward > "$f.log" || true
rm -f "$cache/${tag}"_eval.npz "$cache/${tag}"_test.npz "$cache/${tag}"_fold[0-4].npz
[ -f "$f.npz" ]
