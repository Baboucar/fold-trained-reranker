#!/bin/bash
# Token-channel variants of the link-set re-ranker with fold seed 0 (analysis of 19 December 2026, made AFTER the
# test runs; the plan is in NOTES.md, Part 3, "Token channels"). The frozen model is not changed here.
#   bash exp/lsr_tokens.sh <data prefix> <lambda> <cache dir> [--recent]
# Needs the cached lists of fold seed 0 with the test world; exp/lsr_compare.sh builds them. Trains the variants
# full, weights, terms and stats of exp/lsr_tokens.py on them (TOKENS can change the list) and scores the
# validation item and the test item.
# PY chooses the Python interpreter. Results: results/lsr/tokens/lsr_tok-<variant>_<name>.npz and .log
set -e -o pipefail
PY=${PY:-python}; prefix=$1; lam=$2; cache=$3; recent=$4
name=$(basename "$prefix"); here=$(cd "$(dirname "$0")/.." && pwd); out="$here/results/lsr/tokens"; mkdir -p "$out"
rule=random; [ "$recent" = "--recent" ] && rule=recent
tag="${name}_lam${lam}_${rule}_s0"
[ -f "$cache/${tag}_test.npz" ] || { echo "missing $cache/${tag}_test.npz: run exp/lsr_compare.sh first"; exit 1; }
for t in ${TOKENS:-full weights terms stats}; do
  [ -f "$out/lsr_tok-${t}_$name.npz" ] && continue
  $PY -u "$here/exp/lsr_tokens.py" "$cache" "$tag" --tokens $t --part eval,test --save "$out/part_${t}_$name.npz" 2>&1 | grep -v -e Warn -e run_backward > "$out/lsr_tok-${t}_$name.log"
  mv "$out/part_${t}_$name.npz" "$out/lsr_tok-${t}_$name.npz"
done
