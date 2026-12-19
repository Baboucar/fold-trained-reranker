"""
Build a leave-one-out split by time, in the file format of He et al. (2017), from a review file of the
Amazon product data (McAuley et al., 2015; one JSON object per line with reviewerID, asin, unixReviewTime).

  python make_loo_split_time.py --reviews data/amazon-beauty_raw/reviews_Beauty_5.json.gz --out data/amazon-beauty

The "5-core" files of that release are used as they are: no further filtering. A (user, item) pair that
occurs more than once is kept once, with its latest time. Users and items are numbered in the order of their
first occurrence in the file. The held-out test item of a user is the interaction with the latest time (ties
broken uniformly at random); it is ranked against 99 items the user never interacted with. The training file
keeps the time of every pair in its fourth column, as the MovieLens-1M file does, so that folds of the most
recent items can be formed. Output: <out>.train.rating, <out>.test.rating, <out>.test.negative.
The split is deterministic for a given --seed.
"""
import argparse, gzip, json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--negs", type=int, default=99)
    a = ap.parse_args()

    uid, iid, last = {}, {}, {}
    op = gzip.open if a.reviews.endswith(".gz") else open
    with op(a.reviews, "rt") as f:
        for line in f:
            r = json.loads(line)
            u = uid.setdefault(r["reviewerID"], len(uid)); i = iid.setdefault(r["asin"], len(iid))
            t = int(r["unixReviewTime"]); k = (u, i)
            if t > last.get(k, -1):
                last[k] = t
    n_users, n_items = len(uid), len(iid)
    per_user = [[] for _ in range(n_users)]
    for (u, i), t in last.items():
        per_user[u].append((i, t))
    n_inter = len(last)
    print(f"users={n_users} items={n_items} interactions={n_inter} density={n_inter / (n_users * n_items):.5%} "
          f"min/user={min(len(p) for p in per_user)}")

    rng = np.random.default_rng(a.seed)
    n_train = n_tied = 0
    with open(a.out + ".train.rating", "w") as ftr, open(a.out + ".test.rating", "w") as fte, \
         open(a.out + ".test.negative", "w") as fng:
        for u in range(n_users):
            its = sorted(per_user[u])                             # by item id: the order does not depend on the file
            assert len(its) >= 2, f"user {u} has fewer than two interactions"
            tmax = max(t for _, t in its); latest = [i for i, t in its if t == tmax]
            n_tied += len(latest) > 1
            t_item = latest[int(rng.integers(len(latest)))]
            seen = {i for i, _ in its}; negs = []
            while len(negs) < a.negs:
                for x in rng.integers(0, n_items, size=2 * a.negs).tolist():
                    if x not in seen:
                        seen.add(x); negs.append(x)
                        if len(negs) == a.negs:
                            break
            for i, t in its:
                if i != t_item:
                    ftr.write(f"{u}\t{i}\t1\t{t}\n"); n_train += 1
            fte.write(f"{u}\t{t_item}\t1\t{tmax}\n")
            fng.write(f"({u},{t_item})\t" + "\t".join(map(str, negs)) + "\n")
    print(f"wrote {a.out}.train.rating ({n_train} rows), .test.rating and .test.negative ({n_users} users); "
          f"{n_tied} users have more than one interaction at their latest time")


if __name__ == "__main__":
    main()
