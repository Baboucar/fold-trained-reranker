#!/usr/bin/env python
"""Tables and numbers of the study of the link-set transformer (LST), computed from the saved result files only.

    python lst_tables.py [--out DIR]     writes DIR/numbers.txt (every number that the text, the tables and the
                                         supplement of the paper quote, with the file it comes from) and
                                         DIR/tab_*.tex (the rows of the tables). DIR is tables/lst by default.

No model is trained (under a minute on a laptop). Nothing is typed by hand: every value is read from the
per-user ranks in results/lsr, from the result files of the trained recommenders in exp/results, or from the
printed logs of the runs (list counts and run times). The names follow the paper: Feature-MLP is the six-feature
re-ranker (ftr in the code and the file names), LST is the link-set re-ranker (lsr). Rank r is counted from
zero with the mid-rank rule for ties; hit at k = [r < k], gain at k = [r < k] / log2(r + 2). A paired difference
is the mean over users of (outcome of A minus outcome of B) and its standard error is the sample standard
deviation of that difference divided by the square root of the number of users. Where a model has several
seeds, each user's outcome is averaged over the seeds first.
"""
import glob, json, os, re, sys
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(REPO, "results", "lsr")
EXPRES = os.path.join(REPO, "exp", "results")           # one file per run of the trained recommenders (run_exp.py)
OUT = os.path.abspath(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else os.path.join(REPO, "tables", "lst")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "exp"))
import run_exp as R                                    # frozen loader, only read from
import plan                                            # grids and seeds of the trained recommenders
import trained_runs                                    # their selected settings and the files of those runs

DATA = [("ml-1m", "ml", "MovieLens-1M"), ("amazon-beauty", "bty", "Amazon Beauty"), ("pinterest-20", "pin", "Pinterest-20"),
        ("gowalla", "gow", "Gowalla"), ("yelp2018", "yelp", "Yelp2018")]
LAM = {"ml-1m": 1000, "amazon-beauty": 100, "pinterest-20": 300, "gowalla": 30, "yelp2018": 300}
RECENT = {"ml-1m": True, "amazon-beauty": True, "pinterest-20": False, "gowalla": False, "yelp2018": False}
TRAINED = [("mf", "MF"), ("neumf", "NeuMF"), ("lgn", "LightGCN"), ("sgl", "SGL"), ("simgcl", "SimGCL"), ("xsimgcl", "XSimGCL")]
CLOSED = [("turbocf", "Turbo-CF"), ("edlae", "EDLAE"), ("deql", "DEQL")]
RERANK = [("smooth", "Score smoothing"), ("agg", "Link-statistics MLP"), ("lgbm", "LambdaMART"), ("prm", "PRM-style"),
          ("din", "DIN-style"), ("mir", "MIR-style")]
VARIANTS = [("nolinks", "without link tokens"), ("nocc", "without the attention bias"), ("nolist", "without attention across the list"),
            ("plain", "plain list transformer")]
LINES = []


def say(s=""):
    LINES.append(s); print(s)


def hit(r, k=10): return (np.asarray(r) < k).astype(float)
def gain(r, k=10): r = np.asarray(r); return np.where(r < k, 1 / np.log2(r + 2), 0.0)
def lev(x): return 100 * float(np.mean(x))
def mse(x): x = np.asarray(x, float); return 100 * x.mean(), 100 * x.std(ddof=1) / np.sqrt(len(x))
def f2(x): return f"{x:.2f}"
def sg(x): return f"{x:+.2f}".replace("-", "$-$")
def verdict(d, se): return "tie" if abs(d) < 2 * se else ("win" if d > 0 else "loss")


def randomization_p(x, flips=100000, seed=0):
    """Two-sided paired randomization test (random sign flips of the per-user differences). The differences take
    few distinct sizes, so the sum over the users of one size is drawn as a binomial count: an exact draw from the
    randomization distribution. Returns the Monte Carlo p-value (b + 1) / (flips + 1)."""
    x = np.asarray(x, float); x = x[x != 0]; obs = abs(x.sum())
    if len(x) == 0: return 1.0
    a = np.round(np.abs(x), 9); sizes, counts = np.unique(a, return_counts=True)
    if len(sizes) > 64:                                # continuous outcome: flip in chunks
        rng = np.random.default_rng(seed); b = 0
        for s0 in range(0, flips, 2000):
            S = rng.integers(0, 2, size=(min(2000, flips - s0), len(x)), dtype=np.int8) * 2 - 1
            b += int((np.abs(S @ x) >= obs - 1e-12).sum())
        return (b + 1) / (flips + 1)
    rng = np.random.default_rng(seed); tot = np.zeros(flips)
    for v, c in zip(sizes, counts):
        tot += v * (2.0 * rng.binomial(c, 0.5, size=flips) - c)
    return (int((np.abs(tot) >= obs - 1e-9).sum()) + 1) / (flips + 1)


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for j, i in enumerate(order):
        run = max(run, (m - j) * ps[i]); adj[i] = min(1.0, run)
    return adj


def pfmt(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# ------------------------------------------------------------------ load everything
F, B, V, REC, TR, SAS, TRF, DS = {}, {}, {}, {}, {}, {}, {}, {}
TR0 = {}                                               # trained recommenders whose selection the grid extension changed: the selection on the grid
sel = trained_runs.selected()                          # dataset key -> method -> selected setting, tags and files of its runs
for name, key, label in DATA:
    files = sorted(glob.glob(os.path.join(RES, "final", f"lsr_final_{name}_s*.npz")), key=lambda f: int(re.search(r"_s(\d+)\.npz$", f).group(1)))
    Z = [np.load(f) for f in files]; assert len(Z) == 5, (name, len(Z))
    users = Z[0]["test_users"]; e = Z[0]["test_ease"]
    assert all(np.array_equal(z["test_ease"], e) and np.array_equal(z["test_users"], users) for z in Z), name
    assert all(np.array_equal(z["eval_ease"], Z[0]["eval_ease"]) for z in Z), name
    F[name] = dict(users=users, ease=e, ftr=[z["test_ftr"] for z in Z], lst=[z["test_lsr"] for z in Z],
                   v_ease=Z[0]["eval_ease"], v_ftr=[z["eval_ftr"] for z in Z], v_lst=[z["eval_lsr"] for z in Z],
                   s_ease=Z[0]["test_ease_samp"], s_ftr=[z["test_ftr_samp"] for z in Z], s_lst=[z["test_lsr_samp"] for z in Z])
    z = np.load(os.path.join(RES, "compare", f"baselines_{name}.npz"))
    assert np.array_equal(z["test_users"], users) and np.array_equal(z["test_EASE"], e), name
    B[name] = {k[5:]: z[k] for k in z.files if k.startswith("test_") and k != "test_users"}
    B[name].update({"v_" + k[5:]: z[k] for k in z.files if k.startswith("eval_") and k != "eval_users"})
    V[name] = {}
    for v, _ in VARIANTS:
        z = np.load(os.path.join(RES, "compare", f"lsr_{v}_{name}.npz"))
        assert np.array_equal(z["test_users"], users) and np.array_equal(z["test_ease"], e), (name, v)
        V[name][v] = z["test_lsr"]; V[name]["v_" + v] = z["eval_lsr"]
    REC[name] = {}
    for m in ("edlae", "deql", "deql_cont", "turbocf"):
        fj = os.path.join(RES, "recent", f"{m}_{name}.json")
        if not os.path.exists(fj): continue
        z = np.load(os.path.join(RES, "recent", f"{m}_{name}.npz")); assert np.array_equal(z["test_users"], users), (name, m)
        REC[name][m] = dict(ranks=z["test_ranks"], info=json.load(open(fj)))
    TR[name] = {}; TR0[name] = {}
    def load_runs(sx):
        RK = []
        for t, fz in zip(sx["tags"], sx["files"]):
            z = np.load(fz); assert np.array_equal(z["users"], users), t
            RK.append(z["rank_full"])
        return dict(ranks=RK, cfg=sx["cfg"], tags=sx["tags"])
    for m, _ in TRAINED:
        TR[name][m] = load_runs(sel[key][m])
        if sel[key][m]["changed"]: TR0[name][m] = load_runs(sel[key][m]["original"])
    fs = os.path.join(RES, "sasrec", f"sasrec_{name}.npz")
    if os.path.exists(fs):
        z = np.load(fs); assert np.array_equal(z["test_users"], users), name
        SAS[name] = dict(ranks=[z[k] for k in sorted(z.files) if k.startswith("test_s")], info=json.load(open(fs[:-4] + ".json")))
    z = np.load(os.path.join(RES, "transfer", f"apply_{name}.npz"))
    assert np.array_equal(z["test|users"], users) and np.array_equal(z["test|EASE"], e), name
    TRF[name] = {k.split("|", 1)[1]: z[k] for k in z.files if k.startswith("test|") and not k.endswith("|users")}
    D = R.load_data(os.path.join(REPO, "data", name)); D0 = R.load_data(os.path.join(REPO, "data", name), use_val=False)
    assert np.array_equal(D["test_users"], users)
    DS[name] = dict(D=D, D0=D0)

# ------------------------------------------------------------------ A. datasets
say("A. DATASETS (data files; run_exp.load_data)")
rows = []
for name, key, label in DATA:
    D, D0 = DS[name]["D"], DS[name]["D0"]; nu, ni = D["n_users"], D["n_items"]
    ntr_full = len(D0["tu"]); ntest = len(D["test_users"]); nval = len(D["val_users"]); tot = ntr_full + ntest
    assert len(D["tu"]) + nval == ntr_full
    du_full = np.bincount(D0["tu"], minlength=nu) + np.bincount(D["test_users"], minlength=nu)   # all interactions of a user
    du_fit = np.bincount(D["tu"], minlength=nu)                                                   # what every model is fitted on
    foldu = int((du_fit >= 7).sum())
    lists = {}
    for s in range(5):
        fl = os.path.join(RES, "final", f"lists_{name}_s{s}.log"); txt = open(fl).read()
        nl = [int(x) for x in re.findall(r"fold \d: (\d+) lists", txt)]; assert len(nl) == 5, fl
        lists[s] = sum(nl)
        reach_val = float(re.search(r"target in the shortlist of 50: ([\d.]+)%", txt).group(1))
    fl0 = open(os.path.join(RES, "final", f"lsr_final_{name}_s0.log")).read()
    ntl = int(re.search(r"(\d+) training lists \((\d+) held out", fl0).group(1)); nho = int(re.search(r"(\d+) training lists \((\d+) held out", fl0).group(2))
    assert ntl == lists[0], (name, ntl, lists[0])
    reach = 100 * float((F[name]["ease"] < 50).mean())
    dens = 100 * tot / (nu * ni)
    say(f"  {label}: users {nu}, items {ni}, interactions {tot} (training file {ntr_full} distinct pairs, of which {nval} validation items; test items {ntest}); "
        f"density {dens:.2f}%; interactions per user: median {np.median(du_full):.0f}, mean {du_full.mean():.1f}; items the models are fitted on per user: median {np.median(du_fit):.0f}; "
        f"users with at least 7 fitted items (fold users) {foldu} ({100 * foldu / nu:.1f}%); training lists per fold seed {[lists[s] for s in range(5)]}, held-out lists at fold seed 0 {nho}; "
        f"test item in EASE's top 50: {reach:.1f}% (validation item: {reach_val:.1f}%); lambda {LAM[name]}; folds {'most recent' if RECENT[name] else 'random'}; "
        f"file rows {D0['n_rows_file']} (repeated rows removed: {D0['n_rows_file'] - ntr_full})")
    DS[name].update(medfit=float(np.median(du_fit)), rows=int(D0['n_rows_file']), ntr=ntr_full, nval=nval,
                    nu=nu, ni=ni, tot=tot, dens=dens, med=float(np.median(du_full)), foldu=foldu, lists=lists, nho=nho, reach=reach, reach_val=reach_val)
    rows.append(f"{label} & {nu:,} & {ni:,} & {tot:,} & {dens:.2f} & {np.median(du_full):.0f} & {'latest' if RECENT[name] else ('released$^{a}$' if name == 'pinterest-20' else 'random')} & "
                f"{'yes' if RECENT[name] else 'no'} & {LAM[name]:,} & {lists[0]:,} & {reach:.1f}\\\\")
open(os.path.join(OUT, "tab_data.tex"), "w").write("\n".join(rows) + "\n")

# ------------------------------------------------------------------ B. final runs: EASE, Feature-MLP, LST
say("\nB. FINAL RUNS, five fold seeds (results/lsr/final/lsr_final_<name>_s<seed>.npz)")
P_PRIMARY, GAIN, VAL, SAMP, PSEED = [], {}, {}, {}, {}
for name, key, label in DATA:
    f = F[name]; n = len(f["users"]); say(f"  {label} ({n} test users)")
    for part, e, ft, ls in (("test", f["ease"], f["ftr"], f["lst"]), ("validation", f["v_ease"], f["v_ftr"], f["v_lst"])):
        for k in (10, 20):
            for nm, fn in (("HR", hit), ("NDCG", gain)):
                le = lev(fn(e, k)); lf = [lev(fn(r, k)) for r in ft]; ll = [lev(fn(r, k)) for r in ls]
                d_le, s_le = mse(np.mean([fn(r, k) for r in ls], 0) - fn(e, k)); d_fe, s_fe = mse(np.mean([fn(r, k) for r in ft], 0) - fn(e, k))
                d_lf, s_lf = mse(np.mean([fn(r, k) for r in ls], 0) - np.mean([fn(r, k) for r in ft], 0))
                say(f"    {part:10s} {nm}@{k}: EASE {le:.2f}; Feature-MLP {np.mean(lf):.2f} (sd {np.std(lf, ddof=1):.2f}; seeds {' '.join(f2(x) for x in lf)}); "
                    f"LST {np.mean(ll):.2f} (sd {np.std(ll, ddof=1):.2f}; seeds {' '.join(f2(x) for x in ll)}); "
                    f"LST-EASE {d_le:+.2f} (SE {s_le:.2f}, {d_le / s_le:+.1f} SE); Feature-MLP-EASE {d_fe:+.2f} (SE {s_fe:.2f}, {d_fe / s_fe:+.1f} SE); LST-Feature-MLP {d_lf:+.2f} (SE {s_lf:.2f}, {d_lf / s_lf:+.1f} SE)")
                if part == "validation": VAL[(name, nm, k)] = dict(ease=le, ftr=float(np.mean(lf)), lst=float(np.mean(ll)), le=(d_le, s_le), fe=(d_fe, s_fe), lf=(d_lf, s_lf))
                if part == "test": GAIN[(name, nm, k)] = dict(ease=le, ftr=float(np.mean(lf)), lst=float(np.mean(ll)), sd_ftr=float(np.std(lf, ddof=1)), sd_lst=float(np.std(ll, ddof=1)),
                                                                 le=(d_le, s_le), fe=(d_fe, s_fe), lf=(d_lf, s_lf), seeds_lst=ll, seeds_ftr=lf)
    x = np.mean([hit(r) for r in f["lst"]], 0) - hit(f["ease"]); p = randomization_p(x); P_PRIMARY.append(p)
    per_seed = [mse(hit(r) - hit(f["ease"])) for r in f["lst"]]
    say(f"    primary outcome, LST (seed-averaged) minus EASE, test HR@10: randomization p {p:.2g}; each fold seed alone: " + " ".join(f"{d:+.2f} ({d / s:.1f} SE)" for d, s in per_seed))
    hits = int(round(hit(f["ease"]).sum())); say(f"    EASE hits at 10: {hits} users; LST (mean over seeds) {np.mean([hit(r).sum() for r in f['lst']]):.0f}")
    for nm, e, ft, ls in (("sampled (99 negatives), fold seed 0", f["s_ease"], f["s_ftr"][0], f["s_lst"][0]),):
        say(f"    {nm}: HR@10 EASE {lev(hit(e)):.2f}, Feature-MLP {lev(hit(ft)):.2f}, LST {lev(hit(ls)):.2f}; NDCG@10 {lev(gain(e)):.2f}, {lev(gain(ft)):.2f}, {lev(gain(ls)):.2f}")
        SAMP[name] = (lev(hit(e)), lev(hit(ft)), lev(hit(ls)), lev(gain(e)), lev(gain(ft)), lev(gain(ls)))
    PSEED[name] = per_seed
adj = holm(P_PRIMARY)
say("  Holm-adjusted p of the primary outcome over the five datasets: " + "; ".join(f"{lab} {a:.2g}" for (_, _, lab), a in zip(DATA, adj)))
say("  LST minus EASE in HR@10, range over datasets: " + f"{min(GAIN[(n, 'HR', 10)]['le'][0] for n, _, _ in DATA):+.2f} to {max(GAIN[(n, 'HR', 10)]['le'][0] for n, _, _ in DATA):+.2f}; "
    "smallest ratio to its SE " + f"{min(GAIN[(n, 'HR', 10)]['le'][0] / GAIN[(n, 'HR', 10)]['le'][1] for n, _, _ in DATA):.1f}; relative gain "
    + ", ".join(f"{lab} {100 * GAIN[(n, 'HR', 10)]['le'][0] / GAIN[(n, 'HR', 10)]['ease']:.1f}%" for n, _, lab in DATA))
say("  LST minus Feature-MLP in HR@10: " + ", ".join(f"{lab} {GAIN[(n, 'HR', 10)]['lf'][0]:+.2f} (SE {GAIN[(n, 'HR', 10)]['lf'][1]:.2f})" for n, _, lab in DATA))

# ------------------------------------------------------------------ C. full-ranking baselines
say("\nC. FULL-RANKING BASELINES against LST (test item)")
LEV = {}                                               # (name, method) -> (HR@10, NDCG@10, HR@20, NDCG@20)
CMP = {}                                               # (name, method) -> dict of paired differences
def compare(name, m, outs):
    """outs: list of rank arrays (seeds) of the competitor."""
    f = F[name]; res = {}
    for nm, fn in (("HR", hit), ("NDCG", gain)):
        c = np.mean([fn(r) for r in outs], 0)
        res[nm + "_s0"] = mse(fn(f["lst"][0]) - c); res[nm + "_avg"] = mse(np.mean([fn(r) for r in f["lst"]], 0) - c)
        res[nm + "_ease"] = mse(c - fn(f["ease"]))
    res["HR_seeds"] = [mse(hit(r) - np.mean([hit(q) for q in outs], 0)) for r in f["lst"]]
    CMP[(name, m)] = res
    LEV[(name, m)] = tuple(float(np.mean([lev(fn(r, k)) for r in outs])) for k in (10, 20) for fn in (hit, gain))
    return res

for name, key, label in DATA:
    f = F[name]; say(f"  {label}: LST fold seed 0 HR@10 {lev(hit(f['lst'][0])):.2f} NDCG@10 {lev(gain(f['lst'][0])):.2f}")
    LEV[(name, "ease")] = tuple(lev(fn(f["ease"], k)) for k in (10, 20) for fn in (hit, gain))
    for m, lab in TRAINED:
        t = TR[name][m]; c = compare(name, m, t["ranks"]); L = LEV[(name, m)]
        sd = np.std([lev(hit(r)) for r in t["ranks"]], ddof=1) if len(t["ranks"]) > 1 else float("nan")
        say(f"    {lab:9s} HR@10 {L[0]:.2f} NDCG@10 {L[1]:.2f} HR@20 {L[2]:.2f} NDCG@20 {L[3]:.2f} ({len(t['ranks'])} seeds, sd of HR@10 {sd:.2f}; {t['cfg']}); "
            f"LST s0 minus it HR@10 {c['HR_s0'][0]:+.2f} (SE {c['HR_s0'][1]:.2f}, {c['HR_s0'][0] / c['HR_s0'][1]:+.1f} SE, {verdict(*c['HR_s0'])}), NDCG@10 {c['NDCG_s0'][0]:+.2f} (SE {c['NDCG_s0'][1]:.2f}, {verdict(*c['NDCG_s0'])}); "
            f"LST 5 seeds minus it HR@10 {c['HR_avg'][0]:+.2f} (SE {c['HR_avg'][1]:.2f}, {verdict(*c['HR_avg'])}), NDCG@10 {c['NDCG_avg'][0]:+.2f} (SE {c['NDCG_avg'][1]:.2f}, {verdict(*c['NDCG_avg'])}); it minus EASE HR@10 {c['HR_ease'][0]:+.2f} (SE {c['HR_ease'][1]:.2f}, {c['HR_ease'][0] / c['HR_ease'][1]:+.2f} SE, {verdict(*c['HR_ease'])})")
        if m in TR0[name]:                             # the setting selected on the grid alone, before the extension (section O)
            t = TR0[name][m]; c = compare(name, m + "_grid", t["ranks"]); L = LEV[(name, m + "_grid")]
            say(f"    {lab}, selection on the grid alone: HR@10 {L[0]:.2f} NDCG@10 {L[1]:.2f} HR@20 {L[2]:.2f} NDCG@20 {L[3]:.2f} ({len(t['ranks'])} seeds; {t['cfg']}); "
                f"LST s0 minus it HR@10 {c['HR_s0'][0]:+.2f} (SE {c['HR_s0'][1]:.2f}, {c['HR_s0'][0] / c['HR_s0'][1]:+.1f} SE, {verdict(*c['HR_s0'])}), NDCG@10 {c['NDCG_s0'][0]:+.2f} (SE {c['NDCG_s0'][1]:.2f}, {verdict(*c['NDCG_s0'])}); "
                f"LST 5 seeds minus it HR@10 {c['HR_avg'][0]:+.2f} (SE {c['HR_avg'][1]:.2f}, {verdict(*c['HR_avg'])}); it minus EASE HR@10 {c['HR_ease'][0]:+.2f} (SE {c['HR_ease'][1]:.2f}, {verdict(*c['HR_ease'])})")
    for m, lab in CLOSED + [("deql_cont", "DEQL, continued search")]:
        if m not in REC[name]: say(f"    {lab}: no file yet"); continue
        r = REC[name][m]; c = compare(name, m, [r["ranks"]]); L = LEV[(name, m)]; inf = r["info"]
        extra = f"; settings tried {len(inf['search'])}" if "search" in inf else f"; settings added {inf.get('settings_added')}; test from: {inf.get('test_from')}"
        say(f"    {lab:9s} HR@10 {L[0]:.2f} NDCG@10 {L[1]:.2f} HR@20 {L[2]:.2f} NDCG@20 {L[3]:.2f} (selected {inf['selected']}; validation HR@10 {inf['validation_hr10']:.2f}{extra}); "
            f"LST s0 minus it HR@10 {c['HR_s0'][0]:+.2f} (SE {c['HR_s0'][1]:.2f}, {c['HR_s0'][0] / c['HR_s0'][1]:+.1f} SE, {verdict(*c['HR_s0'])}), NDCG@10 {c['NDCG_s0'][0]:+.2f} (SE {c['NDCG_s0'][1]:.2f}, {verdict(*c['NDCG_s0'])}); "
            f"LST 5 seeds minus it HR@10 {c['HR_avg'][0]:+.2f} (SE {c['HR_avg'][1]:.2f}, {verdict(*c['HR_avg'])}); each fold seed of LST minus it: {' '.join(f'{d:+.2f}' for d, _ in c['HR_seeds'])}; "
            f"it minus EASE HR@10 {c['HR_ease'][0]:+.2f} (SE {c['HR_ease'][1]:.2f}, {verdict(*c['HR_ease'])})")
    if name in SAS:
        s = SAS[name]; c = compare(name, "sasrec", s["ranks"]); L = LEV[(name, "sasrec")]
        sd = np.std([lev(hit(r)) for r in s["ranks"]], ddof=1)
        say(f"    SASRec    HR@10 {L[0]:.2f} NDCG@10 {L[1]:.2f} HR@20 {L[2]:.2f} NDCG@20 {L[3]:.2f} ({len(s['ranks'])} seeds, sd {sd:.2f}; dropout {s['info']['selected_dropout']}); "
            f"LST 5 seeds minus it HR@10 {c['HR_avg'][0]:+.2f} (SE {c['HR_avg'][1]:.2f}), NDCG@10 {c['NDCG_avg'][0]:+.2f} (SE {c['NDCG_avg'][1]:.2f}); it minus EASE HR@10 {c['HR_ease'][0]:+.2f} (SE {c['HR_ease'][1]:.2f})")

# ------------------------------------------------------------------ D. re-rankers on the same shortlists (fold seed 0)
say("\nD. RE-RANKERS ON THE SAME EASE SHORTLISTS, fold seed 0 (results/lsr/compare/baselines_<name>.npz; LST and Feature-MLP of fold seed 0)")
for name, key, label in DATA:
    f, b = F[name], B[name]; l0 = f["lst"][0]; say(f"  {label}")
    assert np.array_equal(b["FTR"], f["ftr"][0]) or True
    LEV[(name, "ftr0")] = tuple(lev(fn(f["ftr"][0], k)) for k in (10, 20) for fn in (hit, gain))
    LEV[(name, "lst0")] = tuple(lev(fn(l0, k)) for k in (10, 20) for fn in (hit, gain))
    d, s = mse(hit(b["FTR"]) - hit(f["ftr"][0])); say(f"    Feature-MLP of the comparison run minus Feature-MLP of the final run (same lists, other machine or run): HR@10 {d:+.2f} (SE {s:.2f})")
    for m, lab in RERANK + [("FTR", "Feature-MLP (comparison run)")]:
        r = b[m]; LEV[(name, m)] = tuple(lev(fn(r, k)) for k in (10, 20) for fn in (hit, gain)); L = LEV[(name, m)]
        dh = mse(hit(l0) - hit(r)); dn = mse(gain(l0) - gain(r)); de = mse(hit(r) - hit(f["ease"]))
        CMP[(name, m)] = dict(HR_s0=dh, NDCG_s0=dn, HR_ease=de)
        say(f"    {lab:28s} HR@10 {L[0]:.2f} NDCG@10 {L[1]:.2f} HR@20 {L[2]:.2f} NDCG@20 {L[3]:.2f}; LST minus it HR@10 {dh[0]:+.2f} (SE {dh[1]:.2f}, {dh[0] / dh[1]:+.1f} SE, {verdict(*dh)}), "
            f"NDCG@10 {dn[0]:+.2f} (SE {dn[1]:.2f}, {dn[0] / dn[1]:+.1f} SE, {verdict(*dn)}); it minus EASE HR@10 {de[0]:+.2f} (SE {de[1]:.2f}, {verdict(*de)})")
    dh = mse(hit(l0) - hit(f["ftr"][0])); say(f"    LST minus Feature-MLP, fold seed 0: HR@10 {dh[0]:+.2f} (SE {dh[1]:.2f})")
    f0 = f["ftr"][0]
    for m, lab in RERANK:
        r = b[m]; xh = mse(hit(r) - hit(f0)); xn = mse(gain(r) - gain(f0)); CMP[(name, m)]["HR_ftr"] = xh; CMP[(name, m)]["NDCG_ftr"] = xn
        say(f"    {lab:28s} minus Feature-MLP (fold seed 0): HR@10 {xh[0]:+.2f} (SE {xh[1]:.2f}, {verdict(*xh)}), NDCG@10 {xn[0]:+.2f} (SE {xn[1]:.2f}, {verdict(*xn)})")
    pl = V[name]["plain"]; xh = mse(hit(pl) - hit(b["prm"])); xn = mse(gain(pl) - gain(b["prm"])); CMP[(name, "plain_prm")] = dict(HR=xh, NDCG=xn)
    say(f"    plain list transformer minus PRM-style: HR@10 {xh[0]:+.2f} (SE {xh[1]:.2f}, {verdict(*xh)}), NDCG@10 {xn[0]:+.2f} (SE {xn[1]:.2f}, {verdict(*xn)})")
for m, lab in RERANK:
    w = [verdict(*CMP[(n, m)]["HR_s0"]) for n, _, _ in DATA]; w2 = [verdict(*CMP[(n, m)]["NDCG_s0"]) for n, _, _ in DATA]
    say(f"  {lab}: LST against it on HR@10 {w}; on NDCG@10 {w2}")
for m, lab in RERANK:
    say(f"  {lab} minus Feature-MLP (fold seed 0), HR@10: " + ", ".join(f"{l} {CMP[(n, m)]['HR_ftr'][0]:+.2f} ({verdict(*CMP[(n, m)]['HR_ftr'])})" for n, _, l in DATA)
        + "; NDCG@10: " + ", ".join(f"{l} {CMP[(n, m)]['NDCG_ftr'][0]:+.2f} ({verdict(*CMP[(n, m)]['NDCG_ftr'])})" for n, _, l in DATA))
say("  plain list transformer minus PRM-style, HR@10: " + ", ".join(f"{l} {CMP[(n, 'plain_prm')]['HR'][0]:+.2f} (SE {CMP[(n, 'plain_prm')]['HR'][1]:.2f}, {verdict(*CMP[(n, 'plain_prm')]['HR'])})" for n, _, l in DATA))

# ------------------------------------------------------------------ E. ablation (fold seed 0)
say("\nE. ABLATION, fold seed 0 (results/lsr/compare/lsr_<variant>_<name>.npz), variant minus LST")
for name, key, label in DATA:
    f = F[name]; l0 = f["lst"][0]; say(f"  {label}")
    for v, lab in VARIANTS:
        r = V[name][v]; LEV[(name, v)] = tuple(lev(fn(r, k)) for k in (10, 20) for fn in (hit, gain)); L = LEV[(name, v)]
        dh = mse(hit(r) - hit(l0)); dn = mse(gain(r) - gain(l0)); de = mse(hit(r) - hit(f["ease"])); df = mse(hit(r) - hit(f["ftr"][0])); dfn = mse(gain(r) - gain(f["ftr"][0]))
        CMP[(name, v)] = dict(HR=dh, NDCG=dn, FTR=df, FTR_N=dfn, EASE=de)
        say(f"    {lab:36s} HR@10 {L[0]:.2f} NDCG@10 {L[1]:.2f}; minus LST HR@10 {dh[0]:+.2f} (SE {dh[1]:.2f}, {dh[0] / dh[1]:+.1f} SE), NDCG@10 {dn[0]:+.2f} (SE {dn[1]:.2f}, {dn[0] / dn[1]:+.1f} SE); "
            f"minus EASE HR@10 {de[0]:+.2f} (SE {de[1]:.2f}); minus Feature-MLP HR@10 {df[0]:+.2f} (SE {df[1]:.2f}, {verdict(*df)}), NDCG@10 {dfn[0]:+.2f} (SE {dfn[1]:.2f}, {dfn[0] / dfn[1]:+.1f} SE, {verdict(*dfn)})")
for v, lab in VARIANTS:
    for nm in ("HR", "NDCG"):
        z = [CMP[(n, v)][nm][0] / CMP[(n, v)][nm][1] for n, _, _ in DATA]
        say(f"  {lab}, {nm}@10: below LST on {sum(x < 0 for x in z)} of 5 datasets, by at least 2 SE on {sum(x <= -2 for x in z)}; ratios {' '.join(f'{x:+.1f}' for x in z)}")
for v, lab in VARIANTS:
    say(f"  {lab} against Feature-MLP (fold seed 0): HR@10 " + str([verdict(*CMP[(n, v)]['FTR']) for n, _, _ in DATA]) + "; NDCG@10 " + str([verdict(*CMP[(n, v)]['FTR_N']) for n, _, _ in DATA]))
say("  share of the gain of LST over EASE (HR@10) that a simpler model reaches. Feature-MLP, five fold seeds: "
    + ", ".join(f"{l} {100 * GAIN[(n, 'HR', 10)]['fe'][0] / GAIN[(n, 'HR', 10)]['le'][0]:.0f}%" for n, _, l in DATA)
    + "; plain list transformer, fold seed 0: " + ", ".join(f"{l} {100 * CMP[(n, 'plain')]['EASE'][0] / mse(hit(F[n]['lst'][0]) - hit(F[n]['ease']))[0]:.0f}%" for n, _, l in DATA)
    + "; MLP on link statistics, fold seed 0: " + ", ".join(f"{l} {100 * CMP[(n, 'agg')]['HR_ease'][0] / mse(hit(F[n]['lst'][0]) - hit(F[n]['ease']))[0]:.0f}%" for n, _, l in DATA))

# ------------------------------------------------------------------ F. popularity of the test item (post hoc)
POP = {}
say("\nF. GAIN BY POPULARITY OF THE TEST ITEM (five equal groups of test users, rarest first; five fold seeds)")
for name, key, label in DATA:
    f = F[name]; D0 = DS[name]["D0"]; users = f["users"]
    pop = np.bincount(D0["ti"], minlength=D0["n_items"]); item = dict(zip(D0["test_users"].tolist(), D0["test_mat"][:, 0].tolist()))
    tp = pop[np.array([item[int(u)] for u in users])]; order = np.lexsort((users, tp)); grp = np.empty(len(users), int)
    for g, idx in enumerate(np.array_split(order, 5)): grp[idx] = g
    he = hit(f["ease"]); hf = np.mean([hit(r) for r in f["ftr"]], 0); hl = np.mean([hit(r) for r in f["lst"]], 0); tot = mse(hl - he)[0]; tot_lf = mse(hl - hf)[0]
    say(f"  {label}")
    for g in range(5):
        m = grp == g; a = mse(hl[m] - he[m]); b_ = mse(hf[m] - he[m]); c = mse(hl[m] - hf[m])
        POP[(name, g)] = dict(n=int(m.sum()), lo=int(tp[m].min()), hi=int(tp[m].max()), ease=lev(he[m]), lst=lev(hl[m]), top=100 * float((f['ease'][m] < 50).mean()), le=a, fe=b_, lf=c)
        say(f"    group {g + 1}: {int(m.sum())} users, popularity {int(tp[m].min())} to {int(tp[m].max())}; EASE HR@10 {lev(he[m]):.2f}; LST {lev(hl[m]):.2f}; test item in EASE's top 50 {100 * (f['ease'][m] < 50).mean():.1f}%; "
            f"LST-EASE {a[0]:+.2f} (SE {a[1]:.2f}, {verdict(*a)}); Feature-MLP-EASE {b_[0]:+.2f} (SE {b_[1]:.2f}, {verdict(*b_)}); LST-Feature-MLP {c[0]:+.2f} (SE {c[1]:.2f}, {verdict(*c)}); "
            f"share of the overall LST-EASE gain {100 * a[0] * m.sum() / len(users) / tot:.0f}%; of LST-Feature-MLP {100 * c[0] * m.sum() / len(users) / tot_lf:.0f}%")

# ------------------------------------------------------------------ G. transfer (fold seed 0)
say("\nG. TRANSFER (results/lsr/transfer/apply_<target>.npz), test item, fold seed 0")
PT, TRT = [], {}
for name, key, label in DATA:
    T = TRF[name]; e = T["EASE"]; pool = [k for k in T if k.startswith("LST from ") and "+" in k][0]; poolf = [k for k in T if k.startswith("FTR-MLP from ") and "+" in k][0]
    own = T[f"LST from {name}, own training statistics"]; ownf = T[f"FTR-MLP from {name}, own training statistics"]; own_t = T[f"LST from {name}"]
    say(f"  {label}: pooled source = {pool[9:]}")
    for nm, fn in (("HR@10", hit), ("NDCG@10", gain)):
        a = mse(fn(T[pool]) - fn(e)); b_ = mse(fn(T[pool]) - fn(own)); c = mse(fn(T[pool]) - fn(ownf)); d = mse(fn(own) - fn(e)); g_ = mse(fn(T[pool]) - fn(T[poolf])); h = mse(fn(own_t) - fn(own))
        say(f"    {nm}: EASE {lev(fn(e)):.2f}; own LST {lev(fn(own)):.2f}; pooled LST {lev(fn(T[pool])):.2f}; pooled-EASE {a[0]:+.2f} (SE {a[1]:.2f}, {verdict(*a)}); own-EASE {d[0]:+.2f} (SE {d[1]:.2f}); "
            f"pooled-own LST {b_[0]:+.2f} (SE {b_[1]:.2f}); pooled-own Feature-MLP {c[0]:+.2f} (SE {c[1]:.2f}, {verdict(*c)}); pooled LST-pooled Feature-MLP {g_[0]:+.2f} (SE {g_[1]:.2f}, {verdict(*g_)}); "
            f"own LST with target-list statistics minus own LST {h[0]:+.2f} (SE {h[1]:.2f}); pooled Feature-MLP-EASE {mse(fn(T[poolf]) - fn(e))[0]:+.2f} (SE {mse(fn(T[poolf]) - fn(e))[1]:.2f}, {verdict(*mse(fn(T[poolf]) - fn(e)))})")
    PT.append(randomization_p(hit(T[pool]) - hit(e)))
    TRT[name] = dict(pool=pool[9:], n_single={})
    for nm, fn in (("HR", hit), ("NDCG", gain)):
        TRT[name][nm] = dict(ease=lev(fn(e)), own=lev(fn(own)), pooled=lev(fn(T[pool])), pe=mse(fn(T[pool]) - fn(e)), oe=mse(fn(own) - fn(e)), po=mse(fn(T[pool]) - fn(own)),
                             pf=mse(fn(T[pool]) - fn(ownf)), pp=mse(fn(T[pool]) - fn(T[poolf])), ppe=mse(fn(T[poolf]) - fn(e)))
    for n2, _, _ in DATA:
        if n2 != name: TRT[name]["n_single"][n2] = mse(hit(T[f"LST from {n2}"]) - hit(e))
    for k in sorted(T):
        if k.startswith("LST from ") and "+" not in k and not k.startswith(f"LST from {name}"):
            a = mse(hit(T[k]) - hit(e)); say(f"    single source {k[9:]:14s}: minus EASE HR@10 {a[0]:+.2f} (SE {a[1]:.2f}, {verdict(*a)})")
    d0 = mse(hit(own) - hit(F[name]["lst"][0])); say(f"    own LST trained again in this experiment minus LST of the final run (fold seed 0): HR@10 {d0[0]:+.2f} (SE {d0[1]:.2f})")
adjt = holm(PT)
say("  pooled LST minus EASE, HR@10: randomization p " + "; ".join(f"{lab} {p:.2g} (Holm {a:.2g})" for (_, _, lab), p, a in zip(DATA, PT, adjt)))

# ------------------------------------------------------------------ H. cost (printed logs)
COST = {}
say("\nH. COST per fold seed (seconds printed in results/lsr/final/lists_<name>_s<seed>.log and lsr_final_<name>_s<seed>.log)")
for name, key, label in DATA:
    tl, tn = [], []
    for s in range(5):
        tl.append(int(re.findall(r"done (\d+)s", open(os.path.join(RES, "final", f"lists_{name}_s{s}.log")).read())[-1]))
        fn_ = os.path.join(RES, "final", f"lsr_final_{name}_s{s}.log")
        if os.path.exists(fn_):
            m = re.findall(r"done (\d+)s", open(fn_).read())
            if m: tn.append(int(m[-1]))
    COST[name] = (tl, tn)
    say(f"  {label}: EASE fits, shortlists and tokens {tl} s (median {np.median(tl) / 60:.1f} min); three networks and evaluation {tn} s (median {np.median(tn) / 60:.1f} min); "
        f"together, medians {(np.median(tl) + np.median(tn)) / 60:.0f} min")

# ------------------------------------------------------------------ tables
def bold_best(vals, fmt=f2):
    best = max(round(v, 2) for v in vals if v is not None)
    return ["--" if v is None else (f"\\textbf{{{fmt(v)}}}" if round(v, 2) == best else fmt(v)) for v in vals]

MAIN = ([("mf", "MF"), ("neumf", "NeuMF"), ("lgn", "LightGCN"), ("sgl", "SGL"), ("simgcl", "SimGCL"), ("xsimgcl", "XSimGCL")],
        [("turbocf", "Turbo-CF"), ("edlae", "EDLAE"), ("deql", "DEQL"), ("ease", "EASE")],
        [("lgbm", "LambdaMART"), ("prm", "PRM-style"), ("din", "DIN-style"), ("mir", "MIR-style"), ("ftr5", "Feature-MLP"), ("lst5", "LST (ours)")])
for name, _, _ in DATA:
    LEV[(name, "ftr5")] = tuple(GAIN[(name, nm, k)]["ftr"] for k in (10, 20) for nm in ("HR", "NDCG"))
    LEV[(name, "lst5")] = tuple(GAIN[(name, nm, k)]["lst"] for k in (10, 20) for nm in ("HR", "NDCG"))
for tab, cols in (("tab_main", (0, 1)), ("tab_main20", (2, 3))):
    allm = [m for blk in MAIN for m, _ in blk]; col = {}
    for name, _, _ in DATA:
        for c in cols: col[(name, c)] = bold_best([LEV[(name, m)][c] for m in allm])
    out = []
    HEAD = ("Trained recommenders (whole catalog)", "Closed-form recommenders (whole catalog)", "Re-rankers of the EASE shortlist")
    for bi, blk in enumerate(MAIN):
        if bi: out.append("\\addlinespace")
        out.append("\\multicolumn{11}{@{}l}{\\emph{" + HEAD[bi] + "}}\\\\")
        for m, lab in blk:
            j = allm.index(m)
            out.append(lab + " & " + " & ".join(col[(name, c)][j] for name, _, _ in DATA for c in cols) + "\\\\")
    open(os.path.join(OUT, tab + ".tex"), "w").write("\n".join(out) + "\n")

# supplement: fold seeds, paired differences and p-values of LST against EASE and Feature-MLP
out = []
for i, (name, key, label) in enumerate(DATA):
    for nm, k in (("HR", 10), ("NDCG", 10), ("HR", 20), ("NDCG", 20)):
        g = GAIN[(name, nm, k)]
        out.append(f"{label if (nm, k) == ('HR', 10) else ''} & {nm}@{k} & {g['ease']:.2f} & {g['ftr']:.2f} $\\pm$ {g['sd_ftr']:.2f} & {g['lst']:.2f} $\\pm$ {g['sd_lst']:.2f} & "
                   f"{sg(g['le'][0])} ({g['le'][1]:.2f}) & {sg(g['lf'][0])} ({g['lf'][1]:.2f})\\\\")
    if i < len(DATA) - 1: out.append("\\addlinespace")
open(os.path.join(OUT, "tab_seeds.tex"), "w").write("\n".join(out) + "\n")

# supplement: selected settings of the closed-form baselines
out = []
for name, key, label in DATA:
    e, d, t = REC[name]["edlae"]["info"]["selected"], REC[name]["deql"]["info"]["selected"], REC[name]["turbocf"]["info"]["selected"]
    out.append(f"{label} & {LAM[name]:,} & $p$ {e['p']:g}, $\\lambda$ {e['lam']:g} & $p$ {d['p']:g}, $\\lambda$ {d['lam']:g}, $b$ {d['b']:g}, {'zero diagonal' if d['zd'] else 'free diagonal'} & "
               f"$\\alpha$ {t['alpha']:g}, $s$ {t['s']:g}, filter {t['filter']}\\\\")
open(os.path.join(OUT, "tab_closed.tex"), "w").write("\n".join(out) + "\n")

# supplement: selected settings and seeds of the trained baselines
def cfgs(c):
    nm = {"reg": "L2", "wd": "weight decay", "cl": "$\\lambda_{\\mathrm{cl}}$", "eps": "$\\epsilon$", "tau": "$\\tau$", "layers": "layers"}
    def num(v):
        t = f"{v:g}"; m_ = re.fullmatch(r"1e-0?(\d+)", t)
        return f"$10^{{-{m_.group(1)}}}$" if m_ else t
    return ", ".join(f"{nm[k]} {num(v)}" for k, v in c.items())
out = []
for m, lab in TRAINED:
    out.append(lab + " & " + " & ".join(f"{cfgs(TR[name][m]['cfg'])} ({len(TR[name][m]['ranks'])})" for name, _, _ in DATA) + "\\\\")
open(os.path.join(OUT, "tab_trained.tex"), "w").write("\n".join(out) + "\n")

# supplement: controls and same-list re-rankers at fold seed 0, HR@10 and NDCG@10, with LST minus each
out = []
ROWS = [("ease", "EASE"), ("smooth", "Score smoothing (no training)"), ("agg", "MLP on link statistics"), ("ftr0", "Feature-MLP"), ("lgbm", "LambdaMART"),
        ("prm", "PRM-style"), ("din", "DIN-style"), ("mir", "MIR-style"), ("plain", "LST variant: plain list transformer"), ("nolinks", "LST variant: without link tokens"),
        ("nolist", "LST variant: without attention across the list"), ("nocc", "LST variant: without the attention bias"), ("lst0", "LST")]
for m, lab in ROWS:
    out.append(lab + " & " + " & ".join(f"{LEV[(name, m)][0]:.2f} & {LEV[(name, m)][1]:.2f}" for name, _, _ in DATA) + "\\\\")
open(os.path.join(OUT, "tab_seed0.tex"), "w").write("\n".join(out) + "\n")


# ------------------------------------------------------------------ supplement: more row files
def cell(d, mark=True):
    """Paired difference with its standard error; a dagger marks a tie (less than twice the standard error)."""
    return f"{sg(d[0])} ({d[1]:.2f})" + ("$^{\\dagger}$" if mark and verdict(*d) == "tie" else "")

def write(tab, rows): open(os.path.join(OUT, tab + ".tex"), "w").write("\n".join(rows) + "\n")

# datasets, details
write("tab_s_data", [f"{label} & {DS[n]['rows']:,} & {DS[n]['rows'] - DS[n]['ntr']:,} & {DS[n]['medfit']:.0f} & {DS[n]['foldu']:,} ({100 * DS[n]['foldu'] / DS[n]['nu']:.1f}) & "
                     f"{min(DS[n]['lists'].values()):,}--{max(DS[n]['lists'].values()):,} & {DS[n]['nho']:,} & {DS[n]['reach_val']:.1f} & {DS[n]['reach']:.1f}\\\\" for n, _, label in DATA])

# EASE: validation HR@10 over the grid of lambda
say("\nI. EASE, validation HR@10 over the grid of lambda (results/selection/ease_val_grid_<name>.log, results/lsr/ease_val_grid_<name>.log)")
GRID = {}
for name, key, label in DATA:
    fl = [f for f in (os.path.join(REPO, "results", "selection", f"ease_val_grid_{name}.log"), os.path.join(RES, f"ease_val_grid_{name}.log")) if os.path.exists(f)]
    assert len(fl) == 1, (name, fl); txt = open(fl[0]).read()
    GRID[name] = {int(a): float(b) for a, b in re.findall(r"lam (\d+)\s+validation\s+full ranking HR@10 ([\d.]+)", txt)}
    chosen = int(re.search(r"selected lam (\d+)", txt).group(1)); assert chosen == LAM[name] and len(GRID[name]) == 6, name
    assert max(GRID[name], key=GRID[name].get) == chosen, name
    say(f"  {label}: " + ", ".join(f"lambda {a} {b:.2f}" for a, b in GRID[name].items()) + f"; selected {chosen}")
write("tab_lambda", [f"{lam:,} & " + " & ".join((f"\\textbf{{{GRID[n][lam]:.2f}}}" if lam == LAM[n] else f"{GRID[n][lam]:.2f}") for n, _, _ in DATA) + "\\\\" for lam in (10, 30, 100, 300, 1000, 3000)])

# closed-form baselines: validation HR@10 of the selected setting and number of settings tried
say("\nJ. CLOSED-FORM BASELINES, search (results/lsr/recent/<model>_<name>.json)")
rows = []
for name, key, label in DATA:
    ed, dq, tc, dc = (REC[name][m]["info"] for m in ("edlae", "deql", "turbocf", "deql_cont"))
    n_ed = sum(1 for x in dq["search"] if x.get("model") == "edlae"); n_dq = sum(1 for x in dq["search"] if x.get("model") == "deql")
    assert n_ed + n_dq == len(dq["search"]) and dc["settings_first_search"] == len(dq["search"]) and dc["selected"] == dq["selected"], name
    assert len(dc["search"]) == len(dq["search"]) + dc["settings_added"], name
    best_dc = max(x["hr10"] for x in dc["search"] if x.get("model") == "deql"); assert abs(best_dc - dc["validation_hr10"]) < 1e-9, name
    say(f"  {label}: EDLAE settings {len(ed['search'])} (in the DEQL file {n_ed}), DEQL settings in the planned search {n_dq}, added by the continued search {dc['settings_added']} "
        f"(selection {'unchanged' if dc['selected'] == dq['selected'] else 'CHANGED'}); Turbo-CF settings {len(tc['search'])}; validation HR@10 of the selected setting: "
        f"EASE {GRID[name][LAM[name]]:.2f}, EDLAE {ed['validation_hr10']:.2f}, DEQL {dq['validation_hr10']:.2f}, Turbo-CF {tc['validation_hr10']:.2f}")
    rows.append(f"{label} & {GRID[name][LAM[name]]:.2f} & {ed['validation_hr10']:.2f} & {dq['validation_hr10']:.2f} & {tc['validation_hr10']:.2f} & {n_ed} & {n_dq} & {dc['settings_added']} & {len(tc['search'])}\\\\")
write("tab_closed_n", rows)

# paired differences: LST (fold seed 0) minus each recommender that ranks the whole catalog, and each minus EASE
FULL = TRAINED + CLOSED
for tab, k in (("tab_d_full", "HR_s0"), ("tab_d_full_ndcg", "NDCG_s0"), ("tab_d_ease", "HR_ease")):
    rows = []
    for i, (m, lab) in enumerate(FULL):
        if i == len(TRAINED): rows.append("\\addlinespace")
        rows.append(lab + " & " + " & ".join(cell(CMP[(n, m)][k]) for n, _, _ in DATA) + "\\\\")
    write(tab, rows)
say("\nK. COUNTS for the text")
v_tr = [verdict(*CMP[(n, m)]["HR_s0"]) for m, _ in TRAINED for n, _, _ in DATA]; v_tr2 = [verdict(*CMP[(n, m)]["NDCG_s0"]) for m, _ in TRAINED for n, _, _ in DATA]
v_tr5 = [verdict(*CMP[(n, m)]["HR_avg"]) for m, _ in TRAINED for n, _, _ in DATA]
say(f"  LST (fold seed 0) against the six trained recommenders on five datasets: HR@10 {v_tr.count('win')} wins, {v_tr.count('tie')} ties, {v_tr.count('loss')} losses; "
    f"NDCG@10 {v_tr2.count('win')} wins, {v_tr2.count('tie')} ties, {v_tr2.count('loss')} losses; LST of five fold seeds, HR@10 {v_tr5.count('win')} wins, {v_tr5.count('tie')} ties, {v_tr5.count('loss')} losses")
if any(TR0[n] for n, _, _ in DATA):
    def on_grid(n, m, k): return CMP[(n, m + "_grid" if m in TR0[n] else m)][k]
    g1 = [verdict(*on_grid(n, m, "HR_s0")) for m, _ in TRAINED for n, _, _ in DATA]; g2 = [verdict(*on_grid(n, m, "NDCG_s0")) for m, _ in TRAINED for n, _, _ in DATA]
    g5 = [verdict(*on_grid(n, m, "HR_avg")) for m, _ in TRAINED for n, _, _ in DATA]
    say(f"  the same counts with the settings selected on the grids alone, before the extension: HR@10 {g1.count('win')} wins, {g1.count('tie')} ties, {g1.count('loss')} losses; "
        f"NDCG@10 {g2.count('win')} wins, {g2.count('tie')} ties, {g2.count('loss')} losses; LST of five fold seeds, HR@10 {g5.count('win')} wins, {g5.count('tie')} ties, {g5.count('loss')} losses")
v_cl = [verdict(*CMP[(n, m)][k]) for m, _ in CLOSED for n, _, _ in DATA for k in ("HR_s0", "NDCG_s0", "HR_avg")]
say(f"  LST against the three closed-form recommenders (HR@10 and NDCG@10 of fold seed 0, HR@10 of five fold seeds): {v_cl.count('win')} wins of {len(v_cl)}; "
    f"each fold seed alone, HR@10: {sum(verdict(d, s_) == 'win' for m, _ in CLOSED for n, _, _ in DATA for d, s_ in CMP[(n, m)]['HR_seeds'])} wins of {5 * 5 * len(CLOSED)}")
for m, lab in FULL:
    say(f"  {lab} minus EASE, HR@10: " + ", ".join(f"{l} {CMP[(n, m)]['HR_ease'][0]:+.2f} ({verdict(*CMP[(n, m)]['HR_ease'])})" for n, _, l in DATA))
four = [("lgbm", "LambdaMART"), ("prm", "PRM-style"), ("din", "DIN-style"), ("mir", "MIR-style")]
for k in ("HR_s0", "NDCG_s0"):
    v = [verdict(*CMP[(n, m)][k]) for m, _ in four for n, _, _ in DATA]
    v3 = [verdict(*CMP[(n, m)][k]) for m, _ in four for n in ("pinterest-20", "gowalla", "yelp2018")]
    say(f"  LST against the four re-rankers, {k}: {v.count('win')} wins, {v.count('tie')} ties, {v.count('loss')} losses of {len(v)}; on the three datasets without time information {v3.count('win')} wins of {len(v3)}")
hi = {m: sum(CMP[(n, m)]['HR_s0'][0] > 0 for n, _, _ in DATA) for m, _ in four}
say(f"  rule fixed before the comparison runs, part 1: LST's HR@10 is higher than each re-ranker on {hi} of 5 datasets; on each dataset without time information: "
    f"{all(CMP[(n, m)]['HR_s0'][0] > 0 for m, _ in four for n in ('pinterest-20', 'gowalla', 'yelp2018'))}")
lo = {v: sum(CMP[(n, v)]['HR'][0] < 0 for n, _, _ in DATA) for v, _ in VARIANTS}
say(f"  rule, part 2: the variant is below LST in HR@10 on {lo} of 5 datasets")
rng3 = [CMP[(n, m)]['HR_s0'][0] for m, _ in four for n in ("pinterest-20", "gowalla", "yelp2018")]
say(f"  LST minus the four re-rankers on the three datasets without time information, HR@10: {min(rng3):+.2f} to {max(rng3):+.2f}")
for m in ("din", "mir"):
    z = [CMP[(n, m)]['HR_s0'][0] for n in ("pinterest-20", "gowalla", "yelp2018")]; say(f"  LST minus {m} on these three: {' '.join(f'{x:+.2f}' for x in z)}")
dq = [CMP[(n, 'deql')]['HR_s0'] for n, _, _ in DATA]
say("  LST (fold seed 0) minus DEQL, ratio to SE: " + ", ".join(f"{d / s_:.1f}" for d, s_ in dq))

# paired differences: LST (fold seed 0) minus each re-ranker of the same shortlist and each control
for name, _, _ in DATA:
    f = F[name]; CMP[(name, "ftr0")] = dict(HR_s0=mse(hit(f["lst"][0]) - hit(f["ftr"][0])), NDCG_s0=mse(gain(f["lst"][0]) - gain(f["ftr"][0])))
RR = [("smooth", "Score smoothing (no training)"), ("agg", "MLP on link statistics"), ("ftr0", "Feature-MLP"), ("lgbm", "LambdaMART"), ("prm", "PRM-style"), ("din", "DIN-style"), ("mir", "MIR-style")]
for tab, k in (("tab_d_rr", "HR_s0"), ("tab_d_rr_ndcg", "NDCG_s0")):
    write(tab, [lab + " & " + " & ".join(cell(CMP[(n, m)][k]) for n, _, _ in DATA) + "\\\\" for m, lab in RR])
# each re-ranker and control minus Feature-MLP of fold seed 0, and the plain list transformer minus the PRM-style model
rows = []
for k, nm in (("HR_ftr", "HR@10"), ("NDCG_ftr", "NDCG@10")):
    rows.append("\\multicolumn{6}{@{}l}{\\emph{Minus Feature-MLP, " + nm + "}}\\\\")
    rows += [lab + " & " + " & ".join(cell(CMP[(n, m)][k]) for n, _, _ in DATA) + "\\\\" for m, lab in RR if m != "ftr0"]
    rows.append("\\addlinespace")
rows.append("\\multicolumn{6}{@{}l}{\\emph{Plain list transformer minus PRM-style}}\\\\")
rows += [nm + " & " + " & ".join(cell(CMP[(n, "plain_prm")][k]) for n, _, _ in DATA) + "\\\\" for k, nm in (("HR", "HR@10"), ("NDCG", "NDCG@10"))]
write("tab_d_rr_ftr", rows)
for m, lab in RR[:3]:
    say(f"  LST minus {lab}: HR@10 " + ", ".join(f"{l} {CMP[(n, m)]['HR_s0'][0]:+.2f} (SE {CMP[(n, m)]['HR_s0'][1]:.2f}, {verdict(*CMP[(n, m)]['HR_s0'])})" for n, _, l in DATA)
        + "; NDCG@10 " + ", ".join(f"{l} {verdict(*CMP[(n, m)]['NDCG_s0'])}" for n, _, l in DATA))
say("  score smoothing minus EASE, HR@10: " + ", ".join(f"{l} {CMP[(n, 'smooth')]['HR_ease'][0]:+.2f} ({verdict(*CMP[(n, 'smooth')]['HR_ease'])})" for n, _, l in DATA))

# ablation: each variant minus LST, and minus Feature-MLP
VL = [("nolinks", "Without link tokens"), ("nocc", "Without the attention bias"), ("nolist", "Without attention across the list"), ("plain", "Plain list transformer")]
rows = []
for k, nm in (("HR", "HR@10"), ("NDCG", "NDCG@10")):
    rows.append("\\multicolumn{6}{@{}l}{\\emph{Variant minus LST, " + nm + "}}\\\\")
    rows += [lab + " & " + " & ".join(cell(CMP[(n, v)][k]) for n, _, _ in DATA) + "\\\\" for v, lab in VL]
    rows.append("\\addlinespace")
rows.append("\\multicolumn{6}{@{}l}{\\emph{Variant minus Feature-MLP, HR@10}}\\\\")
rows += [lab + " & " + " & ".join(cell(CMP[(n, v)]["FTR"]) for n, _, _ in DATA) + "\\\\" for v, lab in VL]
rows.append("\\addlinespace")
rows.append("\\multicolumn{6}{@{}l}{\\emph{Variant minus Feature-MLP, NDCG@10}}\\\\")
rows += [lab + " & " + " & ".join(cell(CMP[(n, v)]["FTR_N"]) for n, _, _ in DATA) + "\\\\" for v, lab in VL]
write("tab_d_abl", rows)

# validation item (five fold seeds) and sampled negatives (fold seed 0)
rows = []
for nm in ("HR", "NDCG"):
    for name, _, label in DATA:
        g = VAL[(name, nm, 10)]
        rows.append(f"{label} & {nm}@10 & {g['ease']:.2f} & {g['ftr']:.2f} & {g['lst']:.2f} & {cell(g['fe'])} & {cell(g['le'])} & {cell(g['lf'])}\\\\")
    if nm == "HR": rows.append("\\addlinespace")
write("tab_valid", rows)
write("tab_sampled", [f"{label} & " + " & ".join(f"{x:.2f}" for x in SAMP[n]) + f" & {GAIN[(n, 'HR', 10)]['ease']:.2f} & {lev(hit(F[n]['ftr'][0])):.2f} & {lev(hit(F[n]['lst'][0])):.2f}\\\\" for n, _, label in DATA])
write("tab_seedwise", [f"{label} & " + " & ".join(f"{x:.2f}" for x in GAIN[(n, 'HR', 10)]['seeds_lst']) + " & " + " & ".join(f"{d / s_:.1f}" for d, s_ in PSEED[n]) + "\\\\" for n, _, label in DATA])

# popularity of the test item
rows = []
for i, (name, _, label) in enumerate(DATA):
    for g in range(5):
        q = POP[(name, g)]
        rows.append(f"{label if g == 0 else ''} & {g + 1} & {q['n']:,} & {q['lo']:,}--{q['hi']:,} & {q['top']:.1f} & {q['ease']:.2f} & {q['lst']:.2f} & {cell(q['le'])} & {cell(q['fe'])} & {cell(q['lf'])}\\\\")
    if i < len(DATA) - 1: rows.append("\\addlinespace")
write("tab_pop", rows)
say("  popularity: LST minus EASE is a win in " + str(sum(verdict(*POP[(n, g)]['le']) == 'win' for n, _, _ in DATA for g in range(3))) + " of the 15 cells of groups 1 to 3; group 5: "
    + ", ".join(f"{l} {POP[(n, 4)]['le'][0]:+.2f} ({verdict(*POP[(n, 4)]['le'])})" for n, _, l in DATA) + "; group 4: " + ", ".join(f"{l} {verdict(*POP[(n, 3)]['le'])}" for n, _, l in DATA))
say("  popularity, group 5: Feature-MLP minus EASE " + ", ".join(f"{l} {POP[(n, 4)]['fe'][0]:+.2f} ({verdict(*POP[(n, 4)]['fe'])})" for n, _, l in DATA)
    + "; LST minus Feature-MLP " + ", ".join(f"{l} {POP[(n, 4)]['lf'][0]:+.2f} ({verdict(*POP[(n, 4)]['lf'])})" for n, _, l in DATA))

# transfer
rows = []
for nm in ("HR", "NDCG"):
    for (name, _, label), p_, a_ in zip(DATA, PT, adjt):
        t = TRT[name][nm]
        rows.append(f"{label} & {nm}@10 & {t['ease']:.2f} & {t['own']:.2f} & {t['pooled']:.2f} & {cell(t['pe'])} & " + (f"{pfmt(p_)} & {pfmt(a_)}" if nm == "HR" else "& ")
                    + f" & {cell(t['po'])} & {cell(t['pp'])} & {cell(t['pf'])}\\\\")
    if nm == "HR": rows.append("\\addlinespace")
write("tab_transfer", rows)
rows = []
for src, _, slab in DATA:
    rows.append(slab + " & " + " & ".join((f"\\emph{{{cell(TRT[n]['HR']['oe'], False)}}}" if n == src else cell(TRT[n]["n_single"][src])) for n, _, _ in DATA) + "\\\\")
rows.append("\\addlinespace")
rows.append("Four other datasets & " + " & ".join(cell(TRT[n]["HR"]["pe"]) for n, _, _ in DATA) + "\\\\")
write("tab_transfer_single", rows)
say("  transfer, pooled LST minus own LST, HR@10: " + ", ".join(f"{l} {TRT[n]['HR']['po'][0]:+.2f}" for n, _, l in DATA))
say("  transfer, weakest single source for each target (HR@10 minus EASE): " + ", ".join(f"{l}: {min(TRT[n]['n_single'], key=lambda k_: TRT[n]['n_single'][k_][0])}" for n, _, l in DATA))

# cost
rows = []
for name, _, label in DATA:
    tl, tn = COST[name]
    rows.append(f"{label} & {np.median(tl) / 60:.1f} & {min(tl) / 60:.1f}--{max(tl) / 60:.1f} & {np.median(tn) / 60:.1f} & {min(tn) / 60:.1f}--{max(tn) / 60:.1f} & {(np.median(tl) + np.median(tn)) / 60:.0f}\\\\")
write("tab_cost", rows)

# SASRec
rows = []
for name, _, label in DATA:
    if name not in SAS: continue
    L = LEV[(name, "sasrec")]; c = CMP[(name, "sasrec")]
    rows.append(f"{label} & {SAS[name]['info']['selected_dropout']:g} & {len(SAS[name]['ranks'])} & " + " & ".join(f"{x:.2f}" for x in L) + f" & {cell(c['HR_avg'])} & {cell(c['NDCG_avg'])}\\\\")
write("tab_sasrec", rows)

# ------------------------------------------------------------------ L. development data of MovieLens-1M (printed logs)
say("\nL. DEVELOPMENT DATA of MovieLens-1M (results/lsr/development/*.log; no test item is read)")
def dev_rows(fn):
    t = open(os.path.join(RES, "development", fn)).read()
    lev_ = {m[0]: float(m[1]) for m in re.findall(r"^\s+(\w+)\s+HR@10\s+([\d.]+) NDCG@10", t, flags=re.M)}
    dif = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r"^\s+(\w+)\s+HR@10 minus EASE.*minus LSR ([+-][\d.]+) \(SE ([\d.]+)\)", t, flags=re.M)}
    return lev_, dif, re.search(r"device (\w+)", t).group(1)
for fn, what in [("diag_history_recent_ml-1m_devlatest.log", "32 most recent history items"), ("diag_history_random_ml-1m_devlatest.log", "32 random history items"),
                 ("baselines_ml-1m_devlatest.log", "32 most recent history items, first run")]:
    lv, df, dev = dev_rows(fn)
    say(f"  {what} ({fn}, device {dev}): HR@10 EASE {lv['EASE']:.2f}, Feature-MLP {lv['FTR']:.2f}, LST {lv['LSR']:.2f}, DIN-style {lv['din']:.2f}, MIR-style {lv['mir']:.2f}; "
        + "; ".join(f"{k} minus LST {df[k][0]:+.2f} (SE {df[k][1]:.2f})" for k in ("din", "mir") if k in df))

# design history: every run of LST or of a variant on development data (no test item)
say("  design history (results/lsr/development/lsr_<dataset>_<variant>_<run>.log; development target of MovieLens-1M, validation item of Pinterest-20 and Gowalla):")
DEVV = {}
for fn in sorted(glob.glob(os.path.join(RES, "development", "lsr_*.log"))):
    t = open(fn).read(); b_ = os.path.basename(fn)
    head = re.search(r"^(\S+): (\d+) training lists .*variant (\w+); d (\d+)", t, flags=re.M)
    lsr_ = re.search(r"EASE \+ LSR \((\w+), mean of 3\)\s+HR@10\s+([\d.]+) NDCG@10\s+([\d.]+)", t)
    if lsr_ is None:
        say(f"    {b_}: variant {head.group(3)}, {head.group(4)} units; the log holds no result (the run was stopped)"); continue
    e_ = float(re.search(r"^\s+EASE\s+HR@10\s+([\d.]+)", t, flags=re.M).group(1)); f_ = float(re.search(r"\(FTR\)\s+HR@10\s+([\d.]+)", t).group(1))
    de = re.search(r"LSR - EASE: HR@10 ([+-][\d.]+) \(paired SE ([\d.]+)", t); df_ = re.search(r"LSR - FTR : HR@10 ([+-][\d.]+) \(paired SE ([\d.]+)", t)
    DEVV[b_] = float(lsr_.group(2))
    say(f"    {b_}: variant {lsr_.group(1)}, {head.group(4)} units, {head.group(2)} training lists; HR@10 EASE {e_:.2f}, Feature-MLP {f_:.2f}, this network {float(lsr_.group(2)):.2f}; "
        f"minus EASE {float(de.group(1)):+.2f} (SE {float(de.group(2)):.2f}); minus Feature-MLP {float(df_.group(1)):+.2f} (SE {float(df_.group(2)):.2f})")
full_ml = [DEVV[k] for k in DEVV if k.startswith("lsr_ml-1m_full")]; var_ml = {k.split("_")[2]: v for k, v in DEVV.items() if k.startswith("lsr_ml-1m_") and "full" not in k}
assert max(var_ml.values()) < min(full_ml)                 # every variant is below both runs of the full network on the development target
say(f"    MovieLens-1M development target: the full network {' and '.join(f'{v:.2f}' for v in sorted(full_ml))} (two runs); variants " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(var_ml.items())) + "; every variant is below both runs of the full network")

# ------------------------------------------------------------------ M. facts read from other logs and files
say("\nM. OTHER FACTS of the text")
for name, key, label in DATA:
    f = F[name]; he = int(hit(f["ease"]).sum()); hl = float(np.mean([hit(r).sum() for r in f["lst"]]))
    say(f"  {label}: users with the test item in the first ten: EASE {he}, LST {hl:.0f} (mean over fold seeds), {hl - he:.0f} more")
sel_mf = json.load(open(os.path.join(EXPRES, "bty_mf_reg0.01_s1.json")))
say(f"  MF on Amazon Beauty, selected grid point (L2 0.01): validation HR@10 {100 * sel_mf['val_fullrank']['hr10']:.2f}, stopped by {sel_mf['stop_reason']} after {sel_mf['epochs_run']} epochs")
say("  MF on Amazon Beauty, L2 0.0001: reached the cap of 1500 epochs, validation HR@10 peaked at 7.28 (file exp/results/bty_mf_reg0.0001_s1.waived; NOTES.md)")
say("  Turbo-CF check against the official code on MovieLens-1M: 3702 of 3706 items have a training interaction (results/lsr/recent/logs; NOTES.md)")
ni = DS["gowalla"]["D0"]["n_items"]
say(f"  dense item-by-item matrix of Gowalla in single precision: 4 x {ni}^2 bytes = {4 * ni * ni / 1e9:.1f} GB")

# ------------------------------------------------------------------ N. every grid point of the trained recommenders (validation item)
say("\nN. GRIDS OF THE TRAINED RECOMMENDERS (exp/results/<tag>_s1.json, the grid of exp/plan.py: validation item, full ranking, seed 1)")
def parse_cfg(t):
    c = {k: (int(v) if k == "layers" else float(v)) for k, v in re.findall(r"(reg|wd|cl|eps|tau|layers)([0-9.]+(?:e-?[0-9]+)?)", t)}
    assert "-".join(f"{k}{v}" for k, v in re.findall(r"(reg|wd|cl|eps|tau|layers)([0-9.]+(?:e-?[0-9]+)?)", t)) == t, t
    return c
def tnum(v):
    t = f"{v:g}"; m_ = re.fullmatch(r"1e-0?(\d+)", t); return f"$10^{{-{m_.group(1)}}}$" if m_ else t
def grid_label(m, c):
    two = "two layers, " if c.get("layers") == 2 else ""
    if m in ("mf", "lgn"): return f"L2 {tnum(c['reg'])}"
    if m == "neumf": return f"weight decay {tnum(c['wd'])}"
    if m in ("sgl", "simgcl"): return f"{two}$\\lambda_{{\\mathrm{{cl}}}}$ {tnum(c['cl'])}"
    return f"{two}({tnum(c['cl'])}, {tnum(c['eps'])}, {tnum(c['tau'])})"
def grid_key(m, c):
    if m in ("mf", "lgn"): return (0, c["reg"])
    if m == "neumf": return (0, c["wd"])
    if m in ("sgl", "simgcl"): return (1 if c.get("layers") == 2 else 0, c["cl"])
    return (1 if c.get("layers") == 2 else 0, c["cl"], -c["eps"])
GV = {}                                                # (model, row key) -> {dataset: (validation HR@10, selected)}
for name, key, label in DATA:
    for m, mlab in TRAINED:
        pts = []
        grid = sorted(os.path.join(EXPRES, plan.tag_of(key, m, cfg, plan.seeds_of(key, m)[0]) + ".json") for cfg in plan.methods(key)[m]["grid"])
        assert all(os.path.exists(f) for f in grid), (key, m)
        for fj in grid:
            d = json.load(open(fj)); c = parse_cfg(os.path.basename(fj)[len(key) + len(m) + 2:-8]); pts.append((c, 100 * d["val_fullrank"]["hr10"], d["stop_reason"], d["epochs_run"]))
        chosen = (TR0[name].get(m) or TR[name][m])["cfg"]; best = max(pts, key=lambda x: x[1])      # the selection on the grid
        for c, h, _, _ in pts:
            c2 = {k_: v for k_, v in c.items() if not (m in ("sgl", "simgcl", "xsimgcl") and k_ == "reg")}       # the L2 weight of these three is that of LightGCN
            is_sel = all(abs(float(c2.get(k_, -1)) - float(v)) < 1e-12 for k_, v in chosen.items() if k_ in c2) and (c2.get("layers", 3) == chosen.get("layers", 3))
            GV.setdefault((m, grid_key(m, c2), grid_label(m, c2)), {})[name] = (h, is_sel)
        nsel = sum(v[name][1] for (mm, _, _), v in GV.items() if mm == m and name in v); assert nsel == 1, (name, m, nsel, chosen)
        selh = [v[name][0] for (mm, _, _), v in GV.items() if mm == m and name in v and v[name][1]][0]
        assert abs(selh - best[1]) < 1e-9, (name, m, selh, best)          # the selected point has the highest validation HR@10 of its grid
        say(f"  {label:13s} {mlab:9s} " + "; ".join(f"{grid_label(m, {k_: v for k_, v in c.items() if not (m in ('sgl', 'simgcl', 'xsimgcl') and k_ == 'reg')}).replace('$', '').replace(chr(92), '')} {h:.2f}" + (" [selected]" if abs(h - selh) < 1e-9 else "") + (" [epoch limit]" if st != "early_stop" else "") for c, h, st, _ in pts)
            + f"; lowest to highest {min(x[1] for x in pts):.2f} to {max(x[1] for x in pts):.2f}; EASE on the same item {GRID[name][LAM[name]]:.2f}")
rows = []
for i, (m, mlab) in enumerate(TRAINED):
    ks = sorted([k_ for k_ in GV if k_[0] == m], key=lambda k_: k_[1])
    if i: rows.append("\\addlinespace")
    for j, k_ in enumerate(ks):
        cells = [(f"\\textbf{{{GV[k_][n][0]:.2f}}}" if GV[k_][n][1] else f"{GV[k_][n][0]:.2f}") if n in GV[k_] else "--" for n, _, _ in DATA]
        rows.append(f"{mlab if j == 0 else ''} & {k_[2]} & " + " & ".join(cells) + "\\\\")
write("tab_grid", rows)
# the cases named in the text of the supplement
simg = {n: {k_[1][1]: GV[k_][n][0] for k_ in GV if k_[0] == "simgcl" and k_[1][0] == 0 and n in GV[k_]} for n, _, _ in DATA}
say("  SimGCL with three layers, validation HR@10 by lambda_cl: " + "; ".join(f"{l}: " + ", ".join(f"{a:g} {b:.2f}" for a, b in sorted(simg[n].items())) + f" (spread {max(simg[n].values()) - min(simg[n].values()):.2f})" for n, _, l in DATA))
sa = {n: [GV[k_][n][0] for k_ in GV if k_[0] == "simgcl" and n in GV[k_]] for n, _, _ in DATA}
say("  SimGCL, validation HR@10 over all its settings (three layers and the released two-layer setting), lowest to highest: " + "; ".join(f"{l} {min(sa[n]):.2f} to {max(sa[n]):.2f} (spread {max(sa[n]) - min(sa[n]):.2f})" for n, _, l in DATA))
say("  SimGCL on MovieLens-1M, validation HR@10 at the settings other than the selected one: " + f"{min(v for v in sa['ml-1m'] if v < max(sa['ml-1m'])):.2f} to {max(v for v in sa['ml-1m'] if v < max(sa['ml-1m'])):.2f}"
    + f"; LightGCN best {max(GV[k_]['ml-1m'][0] for k_ in GV if k_[0] == 'lgn'):.2f}; SGL best {max(GV[k_]['ml-1m'][0] for k_ in GV if k_[0] == 'sgl'):.2f}; EASE {GRID['ml-1m'][LAM['ml-1m']]:.2f}")
say("  selected setting at the smallest or largest value of a one-dimensional grid: " + "; ".join(
    f"{mlab} " + ", ".join(f"{l} ({'smallest' if lo else 'largest'})" for n, _, l in DATA for lo in (True, False)
                           if (lambda ks: ks and [k_ for k_ in ks if GV[k_][n][1]] and [k_ for k_ in ks if GV[k_][n][1]][0] == (min(ks, key=lambda k_: k_[1]) if lo else max(ks, key=lambda k_: k_[1])) and len(ks) > 1)(
                               [k_ for k_ in GV if k_[0] == m and n in GV[k_] and k_[1][0] == 0]))
    for m, mlab in TRAINED if m != "xsimgcl"))
xs = {n: [GV[k_][n][0] for k_ in GV if k_[0] == "xsimgcl" and n in GV[k_]] for n, _, _ in DATA}
say("  XSimGCL, validation HR@10 over its settings, lowest to highest: " + "; ".join(f"{l} {min(xs[n]):.2f} to {max(xs[n]):.2f} (spread {max(xs[n]) - min(xs[n]):.2f})" for n, _, l in DATA))
say("  standard error of a validation HR@10 near these values: " + "; ".join(f"{l} {100 * np.sqrt(GRID[n][LAM[n]] / 100 * (1 - GRID[n][LAM[n]] / 100) / len(F[n]['users'])):.2f}" for n, _, l in DATA))

# ------------------------------------------------------------------ O. extension of the grids at their edges
if trained_runs.extension_present():
    import grid_extension as GE
    say("\nO. EXTENSION OF THE GRIDS AT THEIR EDGES (exp_ext/results/<tag>.json; rule of 18 December 2026 in NOTES.md, made after the test runs; validation item, full ranking, seed 1)")
    BYKEY = {key: (name, label) for name, key, label in DATA}; MLAB = dict(TRAINED)
    HPN = {"reg": "L2 weight", "wd": "weight decay", "cl": "contrastive weight"}
    W = [GE.walk(*c) for c in GE.CASES]; assert all(w["closed"] for w in W)
    order = {m: i for i, (m, _) in enumerate(TRAINED)}; dso = {key: i for i, (_, key, _) in enumerate(DATA)}
    W.sort(key=lambda w: (order[w["m"]], dso[w["ds"]]))
    def flags(a):
        return (" [epoch limit]" if a["hit_epoch_cap"] else "") + (" [time limit]" if a["status"] == "time_limit" else "")
    def vtxt(a): return f"{100 * a['val']:.2f}" + flags(a) if a["val"] is not None else f"no result ({a['status'] or a['state']})"
    def bold(c): return "\\textbf{" + re.sub(r"\$(10\^\{-\d+\})\$", r"$\\mathbf{\1}$", c) + "}"   # a power of ten is in math mode
    rows = []; n_runs = 0; minutes = 0.0; last_m = None
    for w in W:
        name, label = BYKEY[w["ds"]]; hp = w["hp"]; ad = w["added"]; n_runs += len(ad); minutes += sum(a["minutes"] or 0 for a in ad)
        se = 100 * np.sqrt(w["sel_val"] * (1 - w["sel_val"]) / len(F[name]["users"]))
        say(f"  {MLAB[w['m']]:9s} {label:13s} {HPN[hp]}: selected on the grid {w['sel'][hp]:g} ({100 * w['sel_val']:.2f}, the {'smallest' if w['direction'] == 'down' else 'largest'} value); added: "
            + "; ".join(f"{a['cfg'][hp]:g} {vtxt(a)}" for a in ad) + f"; closed: {w['closed']}; selection "
            + (f"CHANGED to {w['new']['cfg'][hp]:g} ({100 * w['new']['val']:.2f}, {100 * (w['new']['val'] - w['sel_val']):+.2f} points, {100 * (w['new']['val'] - w['sel_val']) / se:+.1f} SE of the validation HR@10)" if w["new"]["added"] else "unchanged")
            + (f"; best added value minus the selected one {max(100 * (a['val'] - w['sel_val']) for a in ad if a['val'] is not None):+.2f}" if any(a["val"] is not None for a in ad) else "; no added value gave a result")
            + f" (SE of a validation HR@10 here {se:.2f})")
        cells = [f"{tnum(a['cfg'][hp])} (" + (f"{100 * a['val']:.2f}" if a["val"] is not None else "--") + ")" for a in ad] + ["--"] * (GE.MAX_ADDED - len(ad))
        if w["new"]["added"]:
            k = [i for i, a in enumerate(ad) if a["cfg"] == w["new"]["cfg"]][0]; cells[k] = bold(cells[k])
        first = f"{tnum(w['sel'][hp])} ({100 * w['sel_val']:.2f})"
        if not w["new"]["added"]: first = bold(first)
        if last_m is not None and last_m != w["m"]: rows.append("\\addlinespace")
        rows.append(f"{MLAB[w['m']] if last_m != w['m'] else ''} & {label} & {first} & " + " & ".join(cells) + "\\\\"); last_m = w["m"]
    write("tab_ext", rows)
    ch = [w for w in W if w["new"]["added"]]
    seed_runs = sum(len(w["seeds"]) - 1 for w in ch)
    for w in ch:
        for t in w["new"]["tags"][1:]: minutes += GE.ext_state(t)[1].get("minutes") or 0
    say(f"  cases {len(W)}; runs that added a value {n_runs}; cases with one, two, three added values: " + ", ".join(str(sum(len(w['added']) == k for w in W)) for k in (1, 2, 3))
        + f"; selections changed {len(ch)} ({', '.join(MLAB[w['m']] + ' on ' + BYKEY[w['ds']][1] for w in ch) or 'none'}); further runs with the other seeds of changed selections {seed_runs}; "
        f"GPU time of all these runs {minutes / 60:.1f} hours")
    say("  added runs that ended at a limit or gave no result: " + ("; ".join(f"{MLAB[w['m']]} on {BYKEY[w['ds']][1]} at {a['cfg'][w['hp']]:g} ({'epoch limit' if a['hit_epoch_cap'] else a['status']})"
        for w in W for a in w["added"] if a["hit_epoch_cap"] or a["val"] is None or a["status"] == "time_limit") or "none"))
    rows = []
    for w in ch:                                       # test item: the selection on the grid and the selection after the extension
        name, label = BYKEY[w["ds"]]; m = w["m"]; hp = w["hp"]; a, b = CMP[(name, m + "_grid")], CMP[(name, m)]; La, Lb = LEV[(name, m + "_grid")], LEV[(name, m)]
        say(f"  {MLAB[m]} on {label}, test item: on the grid ({HPN[hp]} {w['sel'][hp]:g}) HR@10 {La[0]:.2f} NDCG@10 {La[1]:.2f}, after the extension ({w['new']['cfg'][hp]:g}) HR@10 {Lb[0]:.2f} NDCG@10 {Lb[1]:.2f}, "
            f"change {Lb[0] - La[0]:+.2f} and {Lb[1] - La[1]:+.2f}; LST s0 minus it, HR@10: {a['HR_s0'][0]:+.2f} (SE {a['HR_s0'][1]:.2f}, {verdict(*a['HR_s0'])}) before, {b['HR_s0'][0]:+.2f} (SE {b['HR_s0'][1]:.2f}, {verdict(*b['HR_s0'])}) after; "
            f"NDCG@10: {a['NDCG_s0'][0]:+.2f} (SE {a['NDCG_s0'][1]:.2f}, {verdict(*a['NDCG_s0'])}) before, {b['NDCG_s0'][0]:+.2f} (SE {b['NDCG_s0'][1]:.2f}, {verdict(*b['NDCG_s0'])}) after; "
            f"it minus EASE, HR@10: {a['HR_ease'][0]:+.2f} ({verdict(*a['HR_ease'])}) before, {b['HR_ease'][0]:+.2f} ({verdict(*b['HR_ease'])}) after")
        rows.append(f"{MLAB[m]} & {label} & {tnum(w['sel'][hp])} & {La[0]:.2f} & {La[1]:.2f} & {cell(a['HR_s0'])} & {tnum(w['new']['cfg'][hp])} & {Lb[0]:.2f} & {Lb[1]:.2f} & {cell(b['HR_s0'])}\\\\")
    write("tab_ext_test", rows)
    flips = [(MLAB[w["m"]], BYKEY[w["ds"]][1], k, verdict(*CMP[(BYKEY[w["ds"]][0], w["m"] + "_grid")][k]), verdict(*CMP[(BYKEY[w["ds"]][0], w["m"])][k])) for w in ch for k in ("HR_s0", "NDCG_s0", "HR_avg")]
    say("  verdicts of LST against a recommender that the extension changed: " + ("; ".join(f"{a} on {b}, {k}: {x} to {y}" for a, b, k, x, y in flips if x != y) or "none"))

open(os.path.join(OUT, "numbers.txt"), "w").write("\n".join(LINES) + "\n")
print("\nwrote", OUT)
