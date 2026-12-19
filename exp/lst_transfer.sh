#!/bin/bash
# Transfer of the link-set transformer across datasets. The protocol is in NOTES.md and was written down
# before the first run. Run after the final runs (exp/lsr_final.sh) of all five datasets.
#   bash exp/lst_transfer.sh <cache dir>
# Uses the lists of fold seed 0 with the test world of the five datasets in <cache dir> and builds the
# missing ones (same lambda and fold rule as the final runs). Trains one model set per single source and one
# per leave-one-dataset-out pool (exp/lst_transfer.py train), then re-ranks the validation and test lists of
# every target with every single-source set and with the pool that leaves the target out.
# PY chooses the Python interpreter. Results: results/lsr/transfer/
set -e
PY=${PY:-python}; cache=$1; here=$(cd "$(dirname "$0")/.." && pwd); out="$here/results/lsr/transfer"; mkdir -p "$out" "$cache"
SETS="ml-1m:1000:recent amazon-beauty:100:recent pinterest-20:300:random gowalla:30:random yelp2018:300:random"
tags=()
for s in $SETS; do
  IFS=: read -r name lam rule <<< "$s"; tag="${name}_lam${lam}_${rule}_s0"; tags+=("$tag")
  fl=""; [ "$rule" = recent ] && fl="--recent"
  [ -f "$cache/${tag}_test.npz" ] || $PY "$here/exp/link_lists.py" "$here/data/$name" "$lam" "$cache" $fl --seed 0 --test > "$out/lists_$name.log" 2>&1
done
for t in "${tags[@]}"; do
  n=${t%%_lam*}
  [ -f "$out/models_$n.pt" ] || $PY -u "$here/exp/lst_transfer.py" train "$out/models_$n.pt" "$cache:$t" 2>&1 | grep -v -e Warn -e run_backward > "$out/train_$n.log"
  srcs=(); for u in "${tags[@]}"; do [ "$u" != "$t" ] && srcs+=("$cache:$u"); done
  [ -f "$out/models_not_$n.pt" ] || $PY -u "$here/exp/lst_transfer.py" train "$out/models_not_$n.pt" "${srcs[@]}" 2>&1 | grep -v -e Warn -e run_backward > "$out/train_not_$n.log"
done
for t in "${tags[@]}"; do
  n=${t%%_lam*}; ms=(); for u in "${tags[@]}"; do ms+=("$out/models_${u%%_lam*}.pt"); done
  [ -f "$out/apply_$n.npz" ] || $PY -u "$here/exp/lst_transfer.py" apply "$cache" "$t" "${ms[@]}" "$out/models_not_$n.pt" --part eval,test \
      --save "$out/apply_$n.npz" 2>&1 | grep -v -e Warn -e run_backward > "$out/apply_$n.log"
done
