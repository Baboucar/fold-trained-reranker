#!/usr/bin/env python3
"""Counts on the data files that the paper quotes (CPU, a few seconds, no model is fitted).

    python exp/data_checks.py

1. Users, items, interactions and training pairs of every dataset (training pairs = pairs of the
   training file without the validation item of the validation split), and the number of rows of the
   training file that repeat an earlier row.
2. NCF test files: number of users whose held-out item is also among its own 99 negatives.
3. MovieLens-1M: number of users for whom the fold seed matters when the folds take the most
   recent training items, that is, users with equal timestamps among their five most recent
   training items or between the fifth and the sixth.
4. Row order of the MovieLens-1M training file: number of steps inside a user's block where the
   timestamp increases (0 means that the rows of every user run from the latest to the earliest).

No test item is used for any model here: the test files are only counted.
"""
import os, re
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def train_pairs(name):
    """(user, item, last timestamp) of the distinct pairs of the training file."""
    raw = np.loadtxt(os.path.join(DATA, name + ".train.rating"), dtype=np.int64)
    ts = {}
    for row in raw.tolist():
        k = (row[0], row[1]); t = row[3] if len(row) > 3 else 0
        ts[k] = max(ts.get(k, -1), t)
    return raw, ts


def main():
    for name in ("ml-1m", "pinterest-20", "gowalla"):
        raw, ts = train_pairs(name)
        z = np.load(os.path.join(DATA, name + ".val2026.npz"))
        val = set(zip(z["val_users"].tolist(), z["val_mat"][:, 0].tolist()))
        test = np.loadtxt(os.path.join(DATA, name + ".test.rating"), dtype=np.int64)
        n_items = int(max(raw[:, 1].max(), test[:, 1].max(), z["val_mat"].max())) + 1
        print(f"{name}: {len(test)} users, {n_items} items, {len(ts) + len(test)} interactions "
              f"({len(ts)} distinct pairs in the training file + {len(test)} test items), "
              f"{len(val)} validation items, {len(set(ts) - val)} training pairs")
        print(f"{name}: {len(raw)} rows in the training file, {len(raw) - len(ts)} of them repeat an earlier row; "
              f"{len(raw) + len(test)} rows in the released training and test files")

    print()
    for name in ("ml-1m", "pinterest-20", "gowalla"):
        n = tot = 0; sizes = set()
        for line in open(os.path.join(DATA, name + ".test.negative")):
            p = line.rstrip("\n").split("\t")
            item = re.match(r"\((\d+),(\d+)\)", p[0]).group(2)
            negs = [x for x in p[1:] if x != ""]
            sizes.add(len(negs)); tot += 1; n += item in negs
        print(f"{name}: held-out item among its own negatives for {n} of {tot} users; negatives per user {sorted(sizes)}")

    print()
    raw, ts = train_pairs("ml-1m")
    z = np.load(os.path.join(DATA, "ml-1m.val2026.npz"))
    val = set(zip(z["val_users"].tolist(), z["val_mat"][:, 0].tolist()))
    per = defaultdict(list)
    for k, t in ts.items():
        if k not in val:
            per[k[0]].append(t)
    users = dep = 0
    for u, t in per.items():
        if len(t) < 6:
            continue
        users += 1; t = sorted(t, reverse=True)
        dep += len(set(t[:5])) < 5 or t[4] == t[5]
    print(f"ml-1m: the fold seed matters for {dep} of {users} users ({100 * dep / users:.2f}%)")

    u, t = raw[:, 0], raw[:, 3]
    same = np.diff(u) == 0
    blocks = len(np.flatnonzero(~same)) + 1 == len(np.unique(u))
    up = int(((np.diff(t) > 0) & same).sum())
    print(f"ml-1m: training rows grouped by user: {blocks}; steps inside a user where the timestamp increases: {up} of {int(same.sum())}")


if __name__ == "__main__":
    main()
