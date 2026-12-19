"""Judge the decision rule written in NOTES.md (17 Dec 2026) on the test item, fold seed 0. Read-only.

    python judge_bar.py <results/lsr dir>

For every dataset: each model minus LST, in HR@10 and NDCG@10, with SE and the ratio diff/SE
(a win needs |ratio| >= 2). Then condition 1 and condition 2 exactly as written.
"""
import os, sys, numpy as np

RES = sys.argv[1]
DATA = ["ml-1m", "amazon-beauty", "pinterest-20", "gowalla", "yelp2018"]
NOTIME = {"pinterest-20", "gowalla", "yelp2018"}
COMP = ["din", "mir", "prm", "lgbm"]                      # the four comparison re-rankers of condition 1
ROWS = ["lgbm", "prm", "din", "mir", "agg", "smooth", "FTR", "v_plain", "v_nolinks", "v_nolist", "v_nocc"]


def hit(r, k=10): return (r < k).astype(float)
def gain(r, k=10): return np.where(r < k, 1.0 / np.log2(r + 2.0), 0.0)
def pair(a, b):
    d = a - b; return 100 * d.mean(), 100 * d.std(ddof=1) / np.sqrt(len(d))


def load(name):
    F = np.load(os.path.join(RES, "final", f"lsr_final_{name}_s0.npz")); users = F["test_users"]
    R = {"EASE": F["test_ease"], "FTR": F["test_ftr"], "LST": F["test_lsr"]}
    for v in ("plain", "nolinks", "nolist", "nocc"):
        z = np.load(os.path.join(RES, "compare", f"lsr_{v}_{name}.npz")); assert (z["test_users"] == users).all()
        assert np.array_equal(z["test_ease"], R["EASE"]); R[f"v_{v}"] = z["test_lsr"]
    z = np.load(os.path.join(RES, "compare", f"baselines_{name}.npz")); assert (z["test_users"] == users).all()
    assert np.array_equal(z["test_EASE"], R["EASE"])
    for m in ("smooth", "agg", "lgbm", "prm", "din", "mir"): R[m] = z[f"test_{m}"]
    return R


D = {}
for name in DATA:
    R = load(name); L = R["LST"]; D[name] = {}
    print(f"\n{name} ({len(L)} users)   model minus LST:  HR@10 diff (SE) ratio | NDCG@10 diff (SE) ratio")
    for k in ROWS:
        dh, sh = pair(hit(R[k]), hit(L)); dn, sn = pair(gain(R[k]), gain(L))
        D[name][k] = (dh, sh, dn, sn)
        tag = lambda d, s: "WIN for LST" if d / s <= -2 else ("WIN over LST" if d / s >= 2 else "tie")
        print(f"  {k:10s} {dh:+.3f} ({sh:.3f}) {dh / sh:+5.2f} {tag(dh, sh):12s} | {dn:+.3f} ({sn:.3f}) {dn / sn:+5.2f} {tag(dn, sn)}")

print("\nCondition 1: LST's HR@10 higher than each of DIN, MIR, PRM, LambdaMART")
ok1 = []
for name in DATA:
    above = all(D[name][m][0] < 0 for m in COMP)
    wins = [m for m in COMP if D[name][m][0] / D[name][m][1] <= -2]
    if above: ok1.append(name)
    print(f"  {name:14s} higher than all four: {above}   (at least 2 SE against: {', '.join(wins) or 'none'})")
c1 = len(ok1) >= 3 and NOTIME <= set(ok1)
print(f"  -> on {len(ok1)} of 5 ({', '.join(ok1)}); all three without time information: {NOTIME <= set(ok1)}; CONDITION 1 {'HOLDS' if c1 else 'FAILS'}")

print("\nCondition 2: nolinks and nocc lower HR@10 on >= 3 of 5; plain below LST on >= 3")
cnt = {}
for v in ("v_nolinks", "v_nocc", "v_plain"):
    below = [n for n in DATA if D[n][v][0] < 0]; wins = [n for n in DATA if D[n][v][0] / D[n][v][1] <= -2]
    cnt[v] = len(below)
    print(f"  {v:10s} below LST on {len(below)} of 5 ({', '.join(below)}); at least 2 SE on {len(wins)} ({', '.join(wins)})")
strict = cnt["v_nolinks"] >= 3 and cnt["v_nocc"] >= 3 and cnt["v_plain"] >= 3
loose = max(cnt["v_nolinks"], cnt["v_nocc"]) >= 3 and cnt["v_plain"] >= 3
print(f"  -> strict reading (each of nolinks and nocc): {'HOLDS' if strict else 'FAILS'}; "
      f"loose reading (either): {'HOLDS' if loose else 'FAILS'}")
print(f"\nBAR: {'PASSES' if c1 and strict else ('PASSES ONLY ON THE LOOSE READING' if c1 and loose else 'FAILS')}")
