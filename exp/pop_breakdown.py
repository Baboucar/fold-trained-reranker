"""POST HOC DESCRIPTION, VALIDATION DATA ONLY (CPU, no model is fitted). Written on 2026-12-08 after a review.
Reads the saved per-user validation ranks of EASE and of EASE + re-ranker (final_ease_head_<name>.npz) and splits
the users into four groups at the quartiles of the popularity of their validation item (its number of training
users). Prints and saves the full-ranking HR@10 of EASE, of the re-ranker (mean over fold seeds) and the paired
difference with its standard error for every group. The test ranks in the file are not read.

    python exp/pop_breakdown.py <data prefix> <final npz> --out <file.json>
"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R

prefix, fz = sys.argv[1], sys.argv[2]; out = sys.argv[sys.argv.index("--out") + 1]
D = R.load_data(prefix); z = np.load(fz, allow_pickle=True)
assert (np.asarray(z["val_users"]) == np.asarray(D["val_users"])).all()
vi = np.asarray(D["val_mat"])[:, 0]; pop = np.bincount(np.asarray(D["ti"]), minlength=D["n_items"])[vi]
seeds = [int(s) for s in z["seeds"]]
e = (z["val_ease_full"] < 10).astype(float); h = np.mean([(z[f"val_head_full_s{s}"] < 10).astype(float) for s in seeds], 0)
q = np.quantile(pop, [0.25, 0.5, 0.75]); g = np.searchsorted(q, pop, side="left")      # group 0: least popular items
res = dict(data=os.path.basename(prefix), seeds=seeds, quartiles=[float(x) for x in q], groups=[])
print(f"{res['data']}: {len(vi)} users; popularity quartiles of the validation item {q}; fold seeds {seeds}")
for k in range(4):
    m = g == k; d = h[m] - e[m]
    r = dict(n=int(m.sum()), pop_min=int(pop[m].min()), pop_max=int(pop[m].max()), ease=100 * e[m].mean(), ftr=100 * h[m].mean(),
             diff=100 * d.mean(), se=100 * d.std(ddof=1) / np.sqrt(m.sum()))
    res["groups"].append(r)
    print(f"  group {k + 1} (popularity {r['pop_min']} to {r['pop_max']}, {r['n']} users): EASE HR@10 {r['ease']:.2f}; re-ranker {r['ftr']:.2f}; "
          f"difference {r['diff']:+.2f} (SE {r['se']:.2f})")
d = h - e; print(f"  all users: difference {100 * d.mean():+.2f} (SE {100 * d.std(ddof=1) / np.sqrt(len(d)):.2f})")
json.dump(res, open(out, "w"), indent=1)
