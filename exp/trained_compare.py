#!/usr/bin/env python
"""LST against the trained baselines (MF, NeuMF, LightGCN, SGL, SimGCL, XSimGCL), test item, full ranking, paired.

    python exp/trained_compare.py [results/lsr]

The trained baselines come from the study's runner (run_exp.py) with the setting selected on the validation item
(exp/trained_runs.py: the grid of exp/plan.py, and the values that exp/grid_extension.py added at its edges where
such runs are present). Their run files (<tag>.npz) hold users and rank_full, the full-ranking rank of the test
item with the user's training and validation items masked, mid-rank ties, as graph_filter.full_ranks.
For each method, the per-user hit (or NDCG gain) is averaged over its seeds; LST is fold seed 0 of the final run,
as in exp/lsr_bar_check.py, and, in the last column, the per-user average over its five fold seeds. A difference
of at least 2 SE is a win or a loss, anything smaller a tie (NOTES.md). Where the added values changed a
selection, the line of the original selection follows, marked "grid only".
"""
import os, sys, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trained_runs
NAMES = [("ml", "ml-1m"), ("bty", "amazon-beauty"), ("pin", "pinterest-20"), ("gow", "gowalla"), ("yelp", "yelp2018")]
METHODS = [("mf", "MF"), ("neumf", "NeuMF"), ("lgn", "LightGCN"), ("sgl", "SGL"), ("simgcl", "SimGCL"), ("xsimgcl", "XSimGCL")]


def hit(r): return (r < 10).astype(float)
def gain(r): return np.where(r < 10, 1.0 / np.log2(r + 2.0), 0.0)
def pair(a, b): d = a - b; return 100 * d.mean(), 100 * d.std(ddof=1) / np.sqrt(len(d))
def verdict(d, se): return "win" if d >= 2 * se and d > 0 else ("loss" if d <= -2 * se and d < 0 else "tie")


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "results", "lsr")
    sel = trained_runs.selected()
    for key, name in NAMES:
        L = [np.load(os.path.join(base, "final", f"lsr_final_{name}_s{s}.npz")) for s in range(5)]
        users = L[0]["test_users"]; assert all(np.array_equal(z["test_users"], users) for z in L)
        lst0 = L[0]["test_lsr"]; lst_all = [z["test_lsr"] for z in L]
        print(f"{name}: test item, full ranking, {len(users)} users; LST fold seed 0 HR@10 {100 * hit(lst0).mean():.2f} "
              f"NDCG@10 {100 * gain(lst0).mean():.2f}")
        rows = []
        for m, label in METHODS:
            rows.append((label, sel[key][m]))
            if sel[key][m]["changed"]:
                rows.append((label + ", grid only", sel[key][m]["original"]))
        for label, v in rows:
            R = []
            for t, fz in zip(v["tags"], v["files"]):
                z = np.load(fz); assert np.array_equal(z["users"], users), (name, t)
                R.append(z["rank_full"])
            H = np.mean([hit(r) for r in R], 0); G = np.mean([gain(r) for r in R], 0)
            dh, sh = pair(hit(lst0), H); dn, sn = pair(gain(lst0), G)
            da, sa = pair(np.mean([hit(r) for r in lst_all], 0), H)
            cfg = " ".join(f"{k} {x:g}" for k, x in v["cfg"].items())
            print(f"  {label:20s} HR@10 {100 * H.mean():6.2f} NDCG@10 {100 * G.mean():6.2f} ({len(R)} seed{'s' if len(R) > 1 else ''}; "
                  f"{cfg}) | LST minus it: HR@10 {dh:+.2f} (SE {sh:.2f}, {dh / sh:+.1f} SE, {verdict(dh, sh)}), NDCG@10 "
                  f"{dn:+.2f} (SE {sn:.2f}, {verdict(dn, sn)}) | LST over 5 fold seeds: HR@10 {da:+.2f} (SE {sa:.2f}, {verdict(da, sa)})")
        print()


if __name__ == "__main__":
    main()
