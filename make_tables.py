#!/usr/bin/env python3
"""Tables and quoted numbers of the paper (EASE + fold-trained re-ranker), computed from saved result files only.

    python make_tables.py

Reads
    exp/report/stats.json                  trained baselines of the GPU study (written by exp/aggregate.py)
    results/final/final_ease_head_*.npz    per-user ranks of EASE and of the re-ranker (five fold seeds)
    results/final/gfcf_test_*.log          GF-CF
    results/ablation/*.json                validation-only ablations and the popularity breakdown
Writes to tables/: numbers.txt (every number quoted in the text, in plain text) and the LaTeX rows
tab_main.tex, tab_gain.tex and tab_ablation.tex. A cell is a dash until its runs exist.
"""
import json, os, re, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "tables"); os.makedirs(OUT, exist_ok=True)
BK = os.path.join(HERE, "results")
STATS = os.path.join(HERE, "exp", "report", "stats.json")
DS = [("ml", "ml-1m", "MovieLens-1M"), ("pin", "pinterest-20", "Pinterest-20"), ("gow", "gowalla", "Gowalla")]
BASE = [("mf", "MF"), ("neumf", "NeuMF"), ("lgn", "LightGCN"), ("sgl", "SGL"), ("simgcl", "SimGCL"), ("xsimgcl", "XSimGCL")]
PLANNED = lambda ds, m: (5 if m == "lgn" else 3) if ds == "ml" else (3 if m == "lgn" else 1)
N_RES = 100_000
L = []
say = lambda *x: (print(*x), L.append(" ".join(str(v) for v in x)))


def hr(r, k=10): return (r < k).astype(float)
def nd(r, k=10): return np.where(r < k, 1 / np.log2(r + 2), 0.0)


def paired(d, seed=0):
    """Mean of the per-user differences d, 95% percentile-bootstrap interval over users, two-sided randomisation p."""
    rng = np.random.default_rng(seed); n = len(d); obs = d.mean(); boot = np.empty(N_RES); flip = np.empty(N_RES)
    nz = d[d != 0]                                           # users with d = 0 change neither a resampled sum nor a sign flip
    for s0 in range(0, N_RES, 500):
        cnt = rng.binomial(n, len(nz) / n, 500)              # number of non-zero users in each resample
        boot[s0:s0 + 500] = [nz[rng.integers(0, len(nz), c)].sum() / n for c in cnt]
        flip[s0:s0 + 500] = ((rng.integers(0, 2, (500, len(nz)), dtype=np.int8) * 2 - 1) * nz.astype(np.float32)).sum(1) / n
    lo, hi = np.percentile(boot, [2.5, 97.5]); p = (1 + (np.abs(flip) >= abs(obs) - 1e-15).sum()) / (N_RES + 1)
    return 100 * obs, 100 * lo, 100 * hi, p, 100 * d.std(ddof=1) / np.sqrt(n)


def exact_p(di):
    """Exact two-sided sign-flip p-value for integer per-user differences di (HR rows: number of fold seeds times the
    difference). The sum of the flipped differences of the users with |di| = m is m * (2 * Binomial(n_m, 1/2) - n_m);
    the distributions of the magnitudes are convolved. Flips that tie with the observed sum are counted."""
    from scipy.stats import binom
    from scipy.signal import fftconvolve
    obs = abs(int(di.sum())); pmf = np.ones(1); half = 0
    for m in range(1, int(np.abs(di).max()) + 1):
        nm = int((np.abs(di) == m).sum())
        if not nm: continue
        a = np.zeros(2 * m * nm + 1); a[::2 * m] = binom.pmf(np.arange(nm + 1), nm, 0.5)
        pmf = np.clip(fftconvolve(pmf, a), 0, None); half += m * nm
    v = np.arange(-half, half + 1)
    return float(pmf[np.abs(v) >= obs].sum() / pmf.sum())


def main():
    S = json.load(open(STATS))
    cells = {}                                               # (row, ds) -> [f_hr, f_ndcg, s_hr, s_ndcg] in %, or None; marks
    mark = {}
    for ds, _, _ in DS:
        for m, name in BASE:
            v = S[ds]["methods"].get(m) or {}
            if v.get("f_hr"):
                cells[name, ds] = [100 * v[k]["mean"] for k in ("f_hr", "f_ndcg", "s_hr", "s_ndcg")]
                mark[name, ds] = "*" if len(v["seeds"]) < PLANNED(ds, m) else ""
                say(f"{ds} {name}: selected {v['selected']}, seeds {v['seeds']} of {PLANNED(ds, m)} planned, " + " ".join(f"{x:.2f}" for x in cells[name, ds]))
    gain = []; primary = {}
    for ds, fn, _ in DS:
        f = os.path.join(BK, "final", f"gfcf_test_{fn}.log")
        if os.path.exists(f):
            mt = re.search(r"test\s+full ranking HR@10 ([\d.]+) NDCG@10 ([\d.]+) \| sampled HR@10 ([\d.]+) NDCG@10 ([\d.]+)", open(f).read())
            if mt: cells["GF-CF", ds] = [float(x) for x in mt.groups()]; say(f"{ds} GF-CF: " + " ".join(mt.groups()))
        f = os.path.join(BK, "final", f"final_ease_head_{fn}.npz")
        if not os.path.exists(f): continue
        z = np.load(f, allow_pickle=True); seeds = [int(s) for s in z["seeds"]]; n = len(z["test_users"])
        ef, es = z["test_ease_full"], z["test_ease_samp"]
        hf = [z[f"test_head_full_s{s}"] for s in seeds]; hs = [z[f"test_head_samp_s{s}"] for s in seeds]
        cells["EASE", ds] = [100 * hr(ef).mean(), 100 * nd(ef).mean(), 100 * hr(es).mean(), 100 * nd(es).mean()]
        cells["OURS", ds] = [100 * np.mean([hr(r).mean() for r in hf]), 100 * np.mean([nd(r).mean() for r in hf]),
                             100 * np.mean([hr(r).mean() for r in hs]), 100 * np.mean([nd(r).mean() for r in hs])]
        say(f"{ds} EASE (lam {float(z['lam']):g}): " + " ".join(f"{x:.2f}" for x in cells['EASE', ds]) + f"; n = {n}; code {z['code']}")
        say(f"{ds} EASE+FTR ({'recent' if bool(z['recent']) else 'random'} folds, fold seeds {seeds}): " + " ".join(f"{x:.2f}" for x in cells['OURS', ds]))
        say(f"{ds} target inside the test shortlist of 50: {100 * (ef < 50).mean():.2f}%")
        for split in ("val", "test"):
            e = z[f"{split}_ease_full"]; h = [z[f"{split}_head_full_s{s}"] for s in seeds]
            for k in (10, 20):
                for nm, fn_ in (("HR", hr), ("NDCG", nd)):
                    per = np.array([100 * fn_(r, k).mean() for r in h]); d = np.mean([fn_(r, k) for r in h], 0) - fn_(e, k)
                    m, lo, hi, p, se = paired(d)
                    if nm == "HR": p = exact_p(np.rint(d * len(h)).astype(int))       # exact for the hit ratio
                    say(f"{ds} {split} {nm}@{k}: EASE {100 * fn_(e, k).mean():.2f}; FTR {per.mean():.2f} (sd {per.std(ddof=1):.2f}; seeds " + "/".join(f"{x:.2f}" for x in per)
                        + f"); diff {m:+.2f} [{lo:+.2f}, {hi:+.2f}], SE {se:.2f}, p = {p:.4f}; users with a changed outcome: {100 * (d != 0).mean():.1f}%")
                    if split == "test": gain.append((ds, f"{nm}@{k}", 100 * fn_(e, k).mean(), per.mean(), per.std(ddof=1), m, lo, hi, p))
                    if split == "test" and nm == "HR" and k == 10:
                        primary[ds] = p; one = []
                        for r in h:
                            d1 = fn_(r, k) - fn_(e, k); one.append((100 * d1.mean(), d1.mean() / (d1.std(ddof=1) / np.sqrt(len(d1)))))
                        say(f"{ds} test HR@10, one fold seed at a time: gains " + "/".join(f"{g:+.2f}" for g, _ in one) + "; z " + "/".join(f"{zz:.1f}" for _, zz in one))
        ev, et = z["val_ease_full"], z["test_ease_full"]
        if (z["val_users"] == z["test_users"]).all():
            dv = hr(ev) - hr(et); say(f"{ds} EASE HR@10 on the validation item {100 * hr(ev).mean():.2f} against the test item {100 * hr(et).mean():.2f}: "
                                      f"paired difference {100 * dv.mean():+.2f} (SE {100 * dv.std(ddof=1) / np.sqrt(len(dv)):.2f})")

    order = sorted(primary, key=primary.get); adj = {}; run = 0.0
    for j, ds in enumerate(order): run = max(run, min(1.0, (len(order) - j) * primary[ds])); adj[ds] = run
    say("Holm-adjusted p of the primary outcome (test HR@10, three datasets): " + "; ".join(f"{ds} raw {primary[ds]:.5f} adjusted {adj[ds]:.5f}" for ds in order))

    # ---- main table
    rows = [n for _, n in BASE] + ["GF-CF", "EASE", "OURS"]; shown = {"OURS": "EASE+FTR"}
    best = {}
    for ds, _, _ in DS:
        for j in range(4):
            vals = sorted({round(cells[r, ds][j], 2) for r in rows if (r, ds) in cells}, reverse=True)
            best[ds, j] = (vals[0] if vals else None, vals[1] if len(vals) > 1 else None)
    out = []
    for r in rows:
        if r == "GF-CF": out.append("\\midrule")
        c = []
        for ds, _, _ in DS:
            for j in range(4):
                if (r, ds) not in cells: c.append("--"); continue
                x = round(cells[r, ds][j], 2); s = f"{x:.2f}"
                s = f"\\textbf{{{s}}}" if x == best[ds, j][0] else s
                c.append(s + ("\\rlap{$^{*}$}" if mark.get((r, ds)) else ""))
        out.append(f"{shown.get(r, r):9s} & " + " & ".join(c) + "\\\\")
    open(os.path.join(OUT, "tab_main.tex"), "w").write("\n".join(out) + "\n")

    # ---- gain table
    out = []; fmt_p = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
    for ds, _, name in DS:
        g = [x for x in gain if x[0] == ds]
        if not g: continue
        out.append(("\\midrule\n" if out else "") + f"\\multicolumn{{5}}{{l}}{{\\emph{{{name}}}}}\\\\")
        for _, metric, e, m, sd, d, lo, hi, p in g:
            q = 3 if ds == "pin" and metric.startswith("NDCG") else 2     # small values: one more digit
            out.append(f"{metric} & {e:.{q}f} & {m:.{q}f} $\\pm$ {sd:.{q}f} & {d:+.{q}f} [{lo:+.{q}f}, {hi:+.{q}f}] & {fmt_p(p)}\\\\".replace("+", "$+$").replace("-0", "$-$0"))
    open(os.path.join(OUT, "tab_gain.tex"), "w").write("\n".join(out) + "\n")

    # ---- ablation table (validation)
    A = {}
    for ds, fn, _ in DS:
        f = os.path.join(BK, "ablation", f"ablate_{fn}.json")
        if os.path.exists(f): A[ds] = json.load(open(f))
    for ds, fn, _ in DS:                                     # the three variants added after the review (--extra)
        f = os.path.join(BK, "ablation", f"ablate_extra_{fn}.json")
        if os.path.exists(f) and ds in A:
            E = json.load(open(f)); say(f"{ds} extra run, frozen variant again: HR@10 {E['variants'][0]['hr10']:.2f}")
            A[ds]["variants"] += [x for x in E["variants"] if x["name"] != "frozen"]
    names = [("frozen", "Full re-ranker"), ("no folds (in-sample labels)", "Trained without folds"), ("all features, linear, no folds", "Linear scorer, without folds"), ("linear head", "Linear scorer"),
             ("hidden 128", "128 hidden units"), ("without popularity", "Without popularity"), ("without link features", "Without link features"),
             ("score and position only", "Score and position only"),
             ("score and popularity, network", "Score and popularity only"), ("score and popularity, linear", "Score and popularity, linear"), ("shortlist 20", "Shortlist of 20"), ("shortlist 100", "Shortlist of 100"),
             ("1 fold", "One fold"), ("2 folds", "Two folds")]
    out = ["EASE (first stage) & " + " & ".join(f"{A[ds]['ease']['hr10']:.2f}" if ds in A else "--" for ds, _, _ in DS) + "\\\\", "\\midrule"]
    for key, label in names:
        c = []
        for ds, _, _ in DS:
            v = next((x for x in A.get(ds, {}).get("variants", []) if x["name"] == key), None)
            if v is None: c.append("--"); continue
            c.append(f"{v['d_hr10']:+.2f} $\\pm$ {v['se_hr10']:.2f}".replace("+", "$+$").replace("-", "$-$"))
            say(f"{ds} ablation {key}: HR@10 {v['hr10']:.2f}, minus EASE {v['d_hr10']:+.2f} (SE {v['se_hr10']:.2f}); NDCG@10 {v['ndcg10']:.2f} ({v['d_ndcg10']:+.2f}, SE {v['se_ndcg10']:.2f}); {v['lists']} lists")
        out.append(f"{label} & " + " & ".join(c) + "\\\\")
    open(os.path.join(OUT, "tab_ablation.tex"), "w").write("\n".join(out) + "\n")
    for ds in A: say(f"{ds} validation cover: {A[ds]['cover']}")
    for ds, fn, _ in DS:                                     # validation gain by popularity of the validation item (exp/pop_breakdown.py)
        f = os.path.join(BK, "ablation", f"pop_breakdown_{fn}.json")
        if os.path.exists(f):
            P = json.load(open(f))
            say(f"{ds} validation HR@10 by popularity quartile of the validation item (least to most popular): " + "; ".join(
                f"{g['pop_min']}-{g['pop_max']} ({g['n']} users) EASE {g['ease']:.2f}, re-ranker {g['ftr']:.2f}, diff {g['diff']:+.2f} (SE {g['se']:.2f})" for g in P["groups"]))
    open(os.path.join(OUT, "numbers.txt"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
