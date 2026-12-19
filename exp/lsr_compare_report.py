#!/usr/bin/env python
"""Table of the comparison and ablation runs of one dataset (fold seed 0), made by exp/lsr_compare.sh.

    python exp/lsr_compare_report.py <results/lsr dir> <dataset name> [--part test|eval]

Rows: EASE, FTR-MLP and LST from the final run of fold seed 0 (results/lsr/final/lsr_final_<name>_s0.npz);
the LST variants (compare/lsr_<variant>_<name>.npz); the comparison re-rankers (compare/baselines_<name>.npz).
Every row is paired over the same users with EASE and with LST (HR@10). The EASE rows that every run
recomputes are compared with the final run's EASE row as a check that the lists are the same.
"""
import os, sys, argparse, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fold_head as FH

NAMES = [("EASE", "EASE"), ("FTR", "FTR-MLP (six list features)"),
         ("smooth", "smoothing over the shortlist's EASE graph (no training)"),
         ("agg", "MLP on fixed statistics of the link tokens"), ("lgbm", "LambdaMART, same information hand-made"),
         ("prm", "PRM-style list transformer (positions)"), ("din", "DIN-style (item IDs, attention to history)"),
         ("mir", "MIR-style (DIN plus attention across the list)"),
         ("v_plain", "plain list transformer, no links, no bias (SetRank-style)"), ("v_nolinks", "LST without link tokens"),
         ("v_nolist", "LST without attention across the list"), ("v_nocc", "LST without the EASE bias"),
         ("LST", "LST (ours)")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("res"); ap.add_argument("name"); ap.add_argument("--part", default="test")
    a = ap.parse_args(); p = a.part; R = {}
    F = np.load(os.path.join(a.res, "final", f"lsr_final_{a.name}_s0.npz")); users = F[f"{p}_users"]
    R["EASE"], R["FTR"], R["LST"] = F[f"{p}_ease"], F[f"{p}_ftr"], F[f"{p}_lsr"]
    checks = []
    for v in ("plain", "nolinks", "nolist", "nocc"):
        f = os.path.join(a.res, "compare", f"lsr_{v}_{a.name}.npz")
        if os.path.exists(f):
            z = np.load(f); assert (z[f"{p}_users"] == users).all(), f"user order differs in {f}"
            R[f"v_{v}"] = z[f"{p}_lsr"]; checks.append((f"lsr_{v}", FH.paired(z[f"{p}_ease"], R["EASE"])[0]))
    f = os.path.join(a.res, "compare", f"baselines_{a.name}.npz")
    if os.path.exists(f):
        z = np.load(f); assert (z[f"{p}_users"] == users).all(), f"user order differs in {f}"
        for m in ("smooth", "agg", "lgbm", "prm", "din", "mir"):
            if f"{p}_{m}" in z.files: R[m] = z[f"{p}_{m}"]
        checks.append(("baselines", FH.paired(z[f"{p}_EASE"], R["EASE"])[0]))
    print(f"{a.name}, {'TEST' if p == 'test' else 'VALIDATION'} item, full ranking, fold seed 0 ({len(users)} users)")
    print(f"  {'model':58s} {'HR@10':>6s} {'NDCG@10':>7s} {'HR@20':>6s} {'NDCG@20':>7s}   HR@10 minus EASE   HR@10 minus LST")
    for k, label in NAMES:
        if k not in R: continue
        r = R[k]; h10, n10 = FH.met(r); h20, n20 = FH.met(r, 20)
        de = "" if k == "EASE" else "%+6.2f (SE %.2f)" % FH.paired(r, R["EASE"])
        dl = "" if k == "LST" else "%+6.2f (SE %.2f)" % FH.paired(r, R["LST"])
        print(f"  {label:58s} {h10:6.2f} {n10:7.2f} {h20:6.2f} {n20:7.2f}   {de:17s}  {dl}")
    print("  check, EASE of each run minus EASE of the final run (HR@10): " + ", ".join(f"{n} {d:+.2f}" for n, d in checks))


if __name__ == "__main__":
    main()
