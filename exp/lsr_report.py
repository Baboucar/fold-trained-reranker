#!/usr/bin/env python
"""Summary of the final runs of the link-set re-ranker (exp/lsr.py --part eval,test --save ...), one file per fold seed.

    python exp/lsr_report.py <results dir> <name>        e.g.  python exp/lsr_report.py exp/results yelp2018

Reads <results dir>/lsr_final_<name>_s<seed>.npz and prints, for the validation and the test target, the full-ranking
HR@10, NDCG@10, HR@20 and NDCG@20 of EASE, of the six-feature head (FTR) and of the link-set re-ranker (LSR): one row per
fold seed, the mean and standard deviation over the fold seeds, and the paired differences over users (the user's hit or
gain averaged over the fold seeds, minus the other model's), as exp/ease_head_final.py does for the six-feature head.
"""
import glob, os, re, sys
import numpy as np


def hit(r, k): return (r < k).astype(float)
def gain(r, k): return np.where(r < k, 1 / np.log2(r + 2), 0.0)


def row(name, r):
    return f"  {name:34s}" + "".join(f" HR@{k} {100 * hit(r, k).mean():6.2f} NDCG@{k} {100 * gain(r, k).mean():6.2f}" for k in (10, 20))


def main():
    d, name = sys.argv[1], sys.argv[2]
    files = sorted(glob.glob(os.path.join(d, f"lsr_final_{name}_s*.npz")), key=lambda f: int(re.search(r"_s(\d+)\.npz$", f).group(1)))
    assert files, "no result files"
    Z = [np.load(f) for f in files]; seeds = [int(re.search(r"_s(\d+)\.npz$", f).group(1)) for f in files]
    print(f"{name}: fold seeds {seeds}")
    for part, title in (("eval", "VALIDATION"), ("test", "TEST")):
        if f"{part}_ease" not in Z[0].files: continue
        e = Z[0][f"{part}_ease"]; assert all((z[f"{part}_ease"] == e).all() and (z[f"{part}_users"] == Z[0][f"{part}_users"]).all() for z in Z)
        print(f"\n{title} ({len(e)} users)"); print(row("EASE", e))
        R = {m: [z[f"{part}_{m}"] for z in Z] for m in ("ftr", "lsr")}
        for m, lab in (("ftr", "EASE + FTR"), ("lsr", "EASE + LSR")):
            for s, r in zip(seeds, R[m]): print(row(f"{lab}, fold seed {s}", r))
            for k in (10, 20):
                hr = np.array([100 * hit(r, k).mean() for r in R[m]]); nd = np.array([100 * gain(r, k).mean() for r in R[m]])
                sd = lambda x: x.std(ddof=1) if len(x) > 1 else 0.0
                print(f"  {lab} over {len(seeds)} fold seeds: HR@{k} {hr.mean():.2f} (sd {sd(hr):.2f})  NDCG@{k} {nd.mean():.2f} (sd {sd(nd):.2f})")
        print("  paired over users, seed-averaged:")
        for lab, a, b in (("FTR minus EASE", R["ftr"], [e]), ("LSR minus EASE", R["lsr"], [e]), ("LSR minus FTR ", R["lsr"], R["ftr"])):
            out = []
            for k in (10, 20):
                for nm, fn in (("HR", hit), ("NDCG", gain)):
                    x = np.mean([fn(r, k) for r in a], 0) - np.mean([fn(r, k) for r in b], 0)
                    m, se = 100 * x.mean(), 100 * x.std(ddof=1) / np.sqrt(len(x)); out.append(f"{nm}@{k} {m:+.2f} (SE {se:.2f}, z {m / se:+.1f})")
            print(f"    {lab}: " + "; ".join(out))
        if f"{part}_ease_samp" in Z[0].files:
            s = lambda r: f"HR@10 {100 * hit(r, 10).mean():.2f} NDCG@10 {100 * gain(r, 10).mean():.2f}"
            print(f"  sampled negatives (secondary): EASE {s(Z[0][f'{part}_ease_samp'])}; FTR {s(Z[0][f'{part}_ftr_samp'])}; LSR {s(Z[0][f'{part}_lsr_samp'])} (fold seed {seeds[0]})")


if __name__ == "__main__":
    main()
