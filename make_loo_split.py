"""
Build a leave-one-out split, in the file format of He et al. (2017), from a dataset
released as LightGCN-style adjacency lists (one line per user: "user item item ...").

  python make_loo_split.py --train gowalla/train.txt --test gowalla/test.txt --out data/gowalla

The released train and test lists are merged, so every interaction of a user is used.
One interaction per user, chosen uniformly at random (the release has no timestamps),
becomes the held-out test item; it is ranked against 99 items the user never interacted
with. Output files: <out>.train.rating, <out>.test.rating, <out>.test.negative.
The split is deterministic for a given --seed.
"""
import argparse
import numpy as np


def read_lists(path, inter):
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 2:
                continue
            u = int(p[0])
            inter.setdefault(u, [])
            inter[u].extend(int(x) for x in p[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--negs", type=int, default=99)
    a = ap.parse_args()

    inter = {}
    read_lists(a.train, inter)
    read_lists(a.test, inter)
    users = sorted(inter)
    assert users == list(range(len(users))), "user ids must be 0..U-1"
    items_of = [sorted(set(inter[u])) for u in users]            # distinct items per user
    n_items = max(max(s) for s in items_of) + 1
    n_inter = sum(len(s) for s in items_of)
    print(f"users={len(users)} items={n_items} interactions={n_inter} "
          f"density={n_inter / (len(users) * n_items):.5%} min/user={min(len(s) for s in items_of)}")

    rng = np.random.default_rng(a.seed)
    n_train = 0
    with open(a.out + ".train.rating", "w") as ftr, open(a.out + ".test.rating", "w") as fte, \
         open(a.out + ".test.negative", "w") as fng:
        for u in users:
            its = items_of[u]
            assert len(its) >= 2, f"user {u} has fewer than two interactions"
            t = its[int(rng.integers(len(its)))]
            seen = set(its); negs = []
            while len(negs) < a.negs:
                for x in rng.integers(0, n_items, size=2 * a.negs).tolist():
                    if x not in seen:
                        seen.add(x); negs.append(x)
                        if len(negs) == a.negs:
                            break
            for i in its:
                if i != t:
                    ftr.write(f"{u}\t{i}\t1\t0\n"); n_train += 1
            fte.write(f"{u}\t{t}\t1\t0\n")
            fng.write(f"({u},{t})\t" + "\t".join(map(str, negs)) + "\n")
    print(f"wrote {a.out}.train.rating ({n_train} rows), .test.rating and .test.negative ({len(users)} users)")


if __name__ == "__main__":
    main()
