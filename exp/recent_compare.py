#!/usr/bin/env python
"""LST against the recent baselines (EDLAE, DEQL, Turbo-CF from exp/recent_baselines.py) and EASE.

    python exp/recent_compare.py [results/lsr]

Test item, full ranking, paired per user, as in exp/lsr_bar_check.py: LST and EASE from the final run of fold seed 0
(results/lsr/final), each baseline from results/lsr/recent/<model>_<name>.npz. A difference of at least 2 SE is a
win or a loss, anything smaller a tie (NOTES.md). The last columns repeat LST minus the model for each of the five
fold seeds of LST and give their mean, to show how much the fold seed moves the comparison.
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fold_head as FH

NAMES = ("ml-1m", "amazon-beauty", "pinterest-20", "gowalla", "yelp2018")
MODELS = (("ease", "EASE"), ("edlae", "EDLAE"), ("deql", "DEQL"), ("turbocf", "Turbo-CF"))


def ndcg_paired(ra, rb, k=10):
    g = lambda r: np.where(r < k, 1.0 / np.log2(r + 2.0), 0.0)
    d = g(ra) - g(rb)
    return 100 * d.mean(), 100 * d.std(ddof=1) / np.sqrt(len(d))


def verdict(d, se):
    return "win" if d >= 2 * se and d > 0 else ("loss" if d <= -2 * se and d < 0 else "tie")


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "results", "lsr")
    for name in NAMES:
        f0 = os.path.join(base, "final", f"lsr_final_{name}_s0.npz")
        if not os.path.exists(f0):
            continue
        F = np.load(f0); users = F["test_users"]; lst = F["test_lsr"]
        seeds = []
        for s in range(5):
            fs = os.path.join(base, "final", f"lsr_final_{name}_s{s}.npz")
            if os.path.exists(fs):
                Z = np.load(fs); assert np.array_equal(Z["test_users"], users); seeds.append(Z["test_lsr"])
        rows = {"ease": F["test_ease"]}
        for m, _ in MODELS[1:]:
            fm = os.path.join(base, "recent", f"{m}_{name}.npz")
            if os.path.exists(fm):
                Z = np.load(fm); assert np.array_equal(Z["test_users"], users), (name, m); rows[m] = Z["test_ranks"]
        h, n = FH.met(lst)
        print(f"{name}: test item, full ranking, {len(users)} users; LST (fold seed 0) HR@10 {h:.2f} NDCG@10 {n:.2f}"
              f"; LST mean over {len(seeds)} fold seeds HR@10 {np.mean([FH.met(r)[0] for r in seeds]):.2f}")
        for m, label in MODELS:
            if m not in rows:
                print(f"  {label:9s} no result yet"); continue
            r = rows[m]; h, n = FH.met(r)
            dh, sh = FH.paired(lst, r); dn, sn = ndcg_paired(lst, r)
            per_seed = [FH.paired(x, r)[0] for x in seeds]
            print(f"  {label:9s} HR@10 {h:6.2f} NDCG@10 {n:6.2f} | LST minus it: HR@10 {dh:+.2f} (SE {sh:.2f}, "
                  f"{dh / sh:+.1f} SE, {verdict(dh, sh)}), NDCG@10 {dn:+.2f} (SE {sn:.2f}, {verdict(dn, sn)}) | per fold "
                  f"seed HR@10 " + " ".join(f"{x:+.2f}" for x in per_seed) + f", mean {np.mean(per_seed):+.2f}")
        print()


if __name__ == "__main__":
    main()
