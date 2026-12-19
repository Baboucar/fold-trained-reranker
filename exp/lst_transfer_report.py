#!/usr/bin/env python
"""Summary of the transfer experiment (protocol in NOTES.md), from results/lsr/transfer/apply_<name>.npz.

    python exp/lst_transfer_report.py <results/lsr/transfer dir> [--part test|eval]

For every target: EASE, the target's own LST and FTR-MLP (scaled with the target lists' statistics, and with
their own training statistics), the model sets trained on each other single dataset, and the pool of the
other four datasets. Primary outcome: HR@10 of the pooled LST minus EASE on each target, two-sided p from the
paired normal approximation, Holm correction over the five targets. Secondary: pooled LST minus the target's
own FTR-MLP and minus the target's own LST.
"""
import os, sys, argparse, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fold_head as FH

TARGETS = ("ml-1m", "amazon-beauty", "pinterest-20", "gowalla", "yelp2018")


def pval(d, se):
    return math.erfc(abs(d / se) / math.sqrt(2)) if se > 0 else 1.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--part", default="test"); a = ap.parse_args(); p = a.part
    prim = []
    for t in TARGETS:
        f = os.path.join(a.dir, f"apply_{t}.npz")
        if not os.path.exists(f): print(f"{t}: no result yet\n"); continue
        z = np.load(f); R = {k.split("|", 1)[1]: z[k] for k in z.files if k.startswith(p + "|") and not k.endswith("|users")}
        pool = [k for k in R if k.startswith("LST from ") and "+" in k]; assert len(pool) == 1, pool; pool = pool[0]
        own = f"LST from {t}"; own_ftr = f"FTR-MLP from {t}"
        print(f"{t}: {'TEST' if p == 'test' else 'VALIDATION'} item, full ranking ({len(R['EASE'])} users)")
        order = ["EASE", f"{own_ftr}, own training statistics", f"{own}, own training statistics", own_ftr, own,
                 pool.replace("LST", "FTR-MLP"), pool] + sorted(k for k in R if k.startswith(("LST from ", "FTR-MLP from ")) and "+" not in k
                                                               and not k.startswith((own, own_ftr)))
        for k in order:
            if k not in R: continue
            r = R[k]; h10, n10 = FH.met(r); h20, n20 = FH.met(r, 20)
            de = "" if k == "EASE" else "%+6.2f (SE %.2f)" % FH.paired(r, R["EASE"])
            print(f"  {k:62s} HR@10 {h10:6.2f} NDCG@10 {n10:6.2f} HR@20 {h20:6.2f} NDCG@20 {n20:6.2f}  minus EASE {de}")
        d, se = FH.paired(R[pool], R["EASE"]); prim.append((t, d, se, pval(d, se)))
        for ref in (f"{own_ftr}, own training statistics", f"{own}, own training statistics"):
            if ref in R:
                d2, se2 = FH.paired(R[pool], R[ref]); print(f"  secondary: pooled LST minus {ref}: HR@10 {d2:+.2f} (SE {se2:.2f})")
        print()
    if prim:
        m = len(prim); srt = sorted(prim, key=lambda x: x[3]); adj = {}; run = 0.0
        for i, (t, d, se, pv) in enumerate(srt):
            run = max(run, min(1.0, (m - i) * pv)); adj[t] = run
        print("PRIMARY: pooled LST (trained on the other datasets) minus EASE, HR@10, Holm over the targets present")
        for t, d, se, pv in prim:
            print(f"  {t:14s} {d:+6.2f} (SE {se:.2f})  p {pv:.2g}  Holm-adjusted p {adj[t]:.2g}")
        if m < len(TARGETS): print(f"  ({len(TARGETS) - m} target(s) missing: the correction is over {m} only)")


if __name__ == "__main__":
    main()
