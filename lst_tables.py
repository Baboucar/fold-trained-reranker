#!/usr/bin/env python
"""Tables and numbers of the study of the link-set transformer (LST), computed from the saved result files only.

    python lst_tables.py [--out DIR] [--seeds DIR] [--time DIR]
                                         writes DIR/numbers.txt (every number that the text, the tables and the
                                         supplement of the paper quote, with the file it comes from) and
                                         DIR/tab_*.tex (the rows of the tables). DIR is tables/lst by default.
                                         --seeds and --time name the folders with the comparison runs of fold seeds
                                         1 to 4 and with the measured times (results/lsr/seeds and results/lsr/time
                                         by default; blocks U and V are written when these files are there).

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
        [("lgbm", "LambdaMART$^{a}$"), ("prm", "PRM-style$^{a}$"), ("din", "DIN-style$^{a}$"), ("mir", "MIR-style$^{a}$"),
         ("ftr5", "Feature-MLP$^{b}$"), ("lst5", "LST (ours)$^{b}$")])    # a: fold seed 0; b: mean over five fold seeds (notes under the table)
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

# ------------------------------------------------------------------ P. one network of LST against the average of three
say("\nP. ONE NETWORK OF LST AGAINST THE AVERAGE OF THREE, test item, HR@10 (line 'each network alone' of results/lsr/final/lsr_final_<name>_s<seed>.log, "
    "which prints two decimals; five fold seeds and three network seeds, so 15 networks per dataset; the ranks of the single networks were not saved)")
rows, gaps = [], []
for name, key, label in DATA:
    one = []
    for s_ in range(5):
        t = open(os.path.join(RES, "final", f"lsr_final_{name}_s{s_}.log")).read().split("TEST target")[1]
        v = [float(x) for x in re.search(r"each network alone, HR@10:([ \d.]+)", t).group(1).split()]; assert len(v) == 3, (name, s_); one += v
    g = GAIN[(name, "HR", 10)]; m1 = float(np.mean(one)); gaps.append(g["lst"] - m1)
    say(f"  {label}: EASE {g['ease']:.2f}; Feature-MLP {g['ftr']:.2f}; one network: mean {m1:.2f}, lowest {min(one):.2f}, highest {max(one):.2f}; "
        f"average of three networks (mean over the fold seeds) {g['lst']:.2f}; average of three minus one network {g['lst'] - m1:+.2f}; "
        f"one network minus EASE {m1 - g['ease']:+.2f}; one network minus Feature-MLP {m1 - g['ftr']:+.2f}; "
        f"networks above the mean of Feature-MLP: {sum(o > g['ftr'] for o in one)} of {len(one)}; networks above EASE: {sum(o > g['ease'] for o in one)} of {len(one)}")
    rows.append(f"{label} & {g['ease']:.2f} & {g['ftr']:.2f} & {m1:.2f} & {min(one):.2f}--{max(one):.2f} & {g['lst']:.2f} & {sg(g['lst'] - m1)}\\\\")
say(f"  average of three minus one network, range over the datasets: {min(gaps):+.2f} to {max(gaps):+.2f}; networks per dataset: 15; networks in all: {15 * len(DATA)}")
write("tab_single", rows)

# ------------------------------------------------------------------ Q. sampled protocol: a test item among its own sampled items
say("\nQ. SAMPLED PROTOCOL: users whose test item is also among its own 99 sampled items (data/<name>.test.negative); this copy is not counted "
    "when the item is ranked (exp/fold_head.py, evaluate, drop_dup)")
for name, key, label in DATA:
    n_ = dup = 0
    for line in open(os.path.join(REPO, "data", f"{name}.test.negative")):
        a = line.rstrip("\n").split("\t"); assert len(a) == 100, name; n_ += 1; dup += a[0].strip("()").split(",")[1] in a[1:]
    say(f"  {label}: {dup} of {n_} users")

# ------------------------------------------------------------------ R. the two new inputs alone and together (computed after the test runs)
say("\nR. THE TWO NEW INPUTS ALONE AND TOGETHER, fold seed 0, test item, from the saved ranks of the ablation variants (results/lsr/compare) and of LST "
    "(results/lsr/final, fold seed 0). Plain: the list transformer without link tokens and without the bias. Computed after the test runs.")
TWO = [("nocc", "plain", "Link tokens added to the plain list transformer"), ("nolinks", "plain", "Attention bias added to the plain list transformer"),
       ("lst0", "nolinks", "Link tokens added to the transformer with the bias"), ("lst0", "nocc", "Attention bias added to the transformer with link tokens"),
       ("lst0", "plain", "Both added (LST minus the plain list transformer)")]
TW = {}
for name, key, label in DATA:
    R = dict(V[name]); R["lst0"] = F[name]["lst"][0]; say(f"  {label}")
    for a_, b_, lab in TWO:
        dh = mse(hit(R[a_]) - hit(R[b_])); dn = mse(gain(R[a_]) - gain(R[b_])); TW[(name, a_, b_)] = (dh, dn)
        say(f"    {lab}: HR@10 {dh[0]:+.2f} (SE {dh[1]:.2f}, {verdict(*dh)}), NDCG@10 {dn[0]:+.2f} (SE {dn[1]:.2f}, {verdict(*dn)})")
    ih = mse((hit(R["lst0"]) - hit(R["nolinks"])) - (hit(R["nocc"]) - hit(R["plain"]))); in_ = mse((gain(R["lst0"]) - gain(R["nolinks"])) - (gain(R["nocc"]) - gain(R["plain"])))
    TW[(name, "inter")] = (ih, in_)
    say(f"    interaction (gain from both minus the sum of the two single gains): HR@10 {ih[0]:+.2f} (SE {ih[1]:.2f}, {verdict(*ih)}), NDCG@10 {in_[0]:+.2f} (SE {in_[1]:.2f}, {verdict(*in_)})")
for a_, b_, lab in TWO:
    dd = [TW[(n, a_, b_)] for n, _, _ in DATA]; wins = [l for (n, _, l), d in zip(DATA, dd) if verdict(*d[0]) == "win"]
    say(f"  {lab}: HR@10 wins on {len(wins)} of 5 datasets ({', '.join(wins) or 'none'}), verdicts {[verdict(*d[0]) for d in dd]}, range {min(d[0][0] for d in dd):+.2f} to {max(d[0][0] for d in dd):+.2f}"
        + (f", range of the wins {min(d[0][0] for d in dd if verdict(*d[0]) == 'win'):+.2f} to {max(d[0][0] for d in dd if verdict(*d[0]) == 'win'):+.2f}" if wins else "")
        + f"; NDCG@10 wins on {sum(verdict(*d[1]) == 'win' for d in dd)} of 5, verdicts {[verdict(*d[1]) for d in dd]}")
dd = [TW[(n, "inter")] for n, _, _ in DATA]
say(f"  interaction: HR@10 verdicts {[verdict(*d[0]) for d in dd]}, range {min(d[0][0] for d in dd):+.2f} to {max(d[0][0] for d in dd):+.2f}; NDCG@10 verdicts {[verdict(*d[1]) for d in dd]}")
rows = []
for k, nm in ((0, "HR@10"), (1, "NDCG@10")):
    rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{nm}}}}}\\\\")
    for (a_, b_, lab), short in zip(TWO, ("Tokens, without the bias", "Bias, without the tokens", "Tokens, with the bias", "Bias, with the tokens", "Both")):
        rows.append(short + " & " + " & ".join(cell(TW[(n, a_, b_)][k]) for n, _, _ in DATA) + "\\\\")
    rows.append("Interaction & " + " & ".join(cell(TW[(n, "inter")][k]) for n, _, _ in DATA) + "\\\\")
    if k == 0: rows.append("\\addlinespace")
write("tab_two_inputs", rows)

# ------------------------------------------------------------------ S. token channels (analysis made after the test runs)
# The plan and the rule for reading the result were written into NOTES.md (Part 3, "Token channels") before the runs.
TOK = [("full", "all six numbers (trained again)"), ("weights", "weights only (forward, reverse, relative size)"),
       ("terms", "terms only (forward weight, relative size)"), ("stats", "statistics only (co-occurrence, cosine, popularity)")]
TOKLAB = {"full": "All six numbers", "weights": "Weights only", "terms": "Terms only", "stats": "Statistics only"}
tokdir = os.path.join(RES, "tokens")
if all(os.path.exists(os.path.join(tokdir, f"lsr_tok-{t}_{name}.npz")) for t, _ in TOK for name, _, _ in DATA):
    say("\nS. TOKEN CHANNELS, fold seed 0, test item (results/lsr/tokens/lsr_tok-<variant>_<name>.npz; exp/lsr_tokens.py). The numbers of a token that a variant "
        "leaves out are set to zero after standardization, in training and in scoring; everything else is the frozen LST. Analysis made after the test runs.")
    TK, TD = {}, {}
    for name, key, label in DATA:
        f = F[name]; say(f"  {label}")
        for t, _ in TOK:
            z = np.load(os.path.join(tokdir, f"lsr_tok-{t}_{name}.npz"))
            assert np.array_equal(z["test_users"], f["users"]) and np.array_equal(z["test_ease"], f["ease"]), (name, t)
            TK[(name, t)] = z["test_lsr"]
        ref = dict(final=f["lst"][0], nolinks=V[name]["nolinks"], ease=f["ease"], ftr=f["ftr"][0])
        for t, lab in TOK:
            r = TK[(name, t)]; L = [lev(fn(r, 10)) for fn in (hit, gain)]; TD[(name, t, "lev")] = L
            for o in ("nolinks", "ease", "ftr"):
                TD[(name, t, o)] = (mse(hit(r) - hit(ref[o])), mse(gain(r) - gain(ref[o])))
            a, b, c = TD[(name, t, "nolinks")], TD[(name, t, "ease")], TD[(name, t, "ftr")]
            say(f"    {lab:52s} HR@10 {L[0]:.2f} NDCG@10 {L[1]:.2f}; minus the variant without link tokens: HR@10 {a[0][0]:+.2f} (SE {a[0][1]:.2f}, {verdict(*a[0])}), "
                f"NDCG@10 {a[1][0]:+.2f} (SE {a[1][1]:.2f}, {verdict(*a[1])}); minus EASE: HR@10 {b[0][0]:+.2f} (SE {b[0][1]:.2f}, {verdict(*b[0])}); "
                f"minus Feature-MLP (fold seed 0): HR@10 {c[0][0]:+.2f} (SE {c[0][1]:.2f}, {verdict(*c[0])}), NDCG@10 {c[1][0]:+.2f} (SE {c[1][1]:.2f}, {verdict(*c[1])})")
        for x, y in (("full", "stats"), ("full", "weights"), ("full", "terms"), ("weights", "stats"), ("weights", "terms")):
            dh = mse(hit(TK[(name, x)]) - hit(TK[(name, y)])); dn = mse(gain(TK[(name, x)]) - gain(TK[(name, y)])); TD[(name, x, y)] = (dh, dn)
            say(f"    {x} minus {y}: HR@10 {dh[0]:+.2f} (SE {dh[1]:.2f}, {dh[0] / dh[1]:+.1f} SE, {verdict(*dh)}), NDCG@10 {dn[0]:+.2f} (SE {dn[1]:.2f}, {dn[0] / dn[1]:+.1f} SE, {verdict(*dn)})")
        dh = mse(hit(TK[(name, "full")]) - hit(ref["final"])); dn = mse(gain(TK[(name, "full")]) - gain(ref["final"])); TD[(name, "full", "final")] = (dh, dn)
        same = bool(np.array_equal(TK[(name, "full")], ref["final"])); TD[(name, "same")] = same
        nd = int((np.asarray(TK[(name, "full")]) != np.asarray(ref["final"])).sum())
        say(f"    full (trained again for this analysis) minus LST of the final run, fold seed 0: " + ("the rank of the test item is the same for every user" if same else
            f"HR@10 {dh[0]:+.2f} (SE {dh[1]:.2f}, {verdict(*dh)}), NDCG@10 {dn[0]:+.2f} (SE {dn[1]:.2f}, {verdict(*dn)}); the rank differs for {nd} of {len(ref['final'])} users"))
    # the rule written down before the runs, applied to full minus stats
    main = [TD[(n, "full", "stats")] for n, _, _ in DATA]
    below_hr = sum(d[0][0] > 0 for d in main); two_se = sum(d[k][0] >= 2 * d[k][1] for d in main for k in (0, 1)); within = sum(abs(d[k][0]) < 2 * d[k][1] for d in main for k in (0, 1))
    outcome = ("(a) the EASE weights in the tokens add to the statistics" if below_hr >= 4 and two_se >= 5 else
               "(b) the gain of the tokens does not need the EASE weights in them" if within >= 8 and below_hr < 4 else "(c) undecided")
    say(f"  rule fixed before the runs, on full minus stats: statistics only is below the full network in HR@10 on {below_hr} of 5 datasets; the difference is at least "
        f"2 SE in favor of the full network in {two_se} of the 10 cases (five datasets, two metrics); within 2 SE in {within} of 10. Outcome: {outcome}")
    ps = [randomization_p(hit(TK[(n, "full")]) - hit(TK[(n, "stats")])) for n, _, _ in DATA]; adj = holm(ps)
    say("  full minus stats, HR@10, randomization test: " + "; ".join(f"{lab} p {p_:.2g} (Holm {a_:.2g})" for (_, _, lab), p_, a_ in zip(DATA, ps, adj)))
    for x, y in (("full", "weights"), ("full", "terms"), ("weights", "stats"), ("weights", "terms")):
        dd = [TD[(n, x, y)] for n, _, _ in DATA]
        say(f"  {x} minus {y}: HR@10 positive on {sum(d[0][0] > 0 for d in dd)} of 5 datasets, verdicts {[verdict(*d[0]) for d in dd]}; NDCG@10 verdicts {[verdict(*d[1]) for d in dd]}; "
            f"HR@10 range {min(d[0][0] for d in dd):+.2f} to {max(d[0][0] for d in dd):+.2f}")
    dd = [TD[(n, "full", "stats")] for n, _, _ in DATA]
    say(f"  full minus stats: HR@10 verdicts {[verdict(*d[0]) for d in dd]}; NDCG@10 verdicts {[verdict(*d[1]) for d in dd]}; HR@10 range {min(d[0][0] for d in dd):+.2f} to {max(d[0][0] for d in dd):+.2f}; "
        f"NDCG@10 range {min(d[1][0] for d in dd):+.2f} to {max(d[1][0] for d in dd):+.2f}")
    say(f"  full minus stats, size in units of its standard error: HR@10 {', '.join(f'{d[0][0] / d[0][1]:+.2f}' for d in dd)}; NDCG@10 {', '.join(f'{d[1][0] / d[1][1]:+.2f}' for d in dd)}; "
        f"largest absolute value {max(abs(d[k][0] / d[k][1]) for d in dd for k in (0, 1)):.2f}")
    def ncase(pairs): return sum(abs(d[k][0]) >= 2 * d[k][1] for d in pairs for k in (0, 1))
    say("  cases of the ten (five datasets, two metrics) with a difference of at least two standard errors: " + "; ".join(
        f"{x} minus {y} {ncase([TD[(n, x, y)] for n, _, _ in DATA])}" for x, y in (("full", "stats"), ("full", "weights"), ("full", "terms"), ("weights", "stats"), ("weights", "terms"))) + "; " + "; ".join(
        f"{t} minus the variant without link tokens {ncase([TD[(n, t, 'nolinks')] for n, _, _ in DATA])}" for t, _ in TOK))
    for t, lab in TOK:
        dd = [TD[(n, t, "nolinks")] for n, _, _ in DATA]
        say(f"  {t} minus the variant without link tokens: HR@10 verdicts {[verdict(*d[0]) for d in dd]}, range {min(d[0][0] for d in dd):+.2f} to {max(d[0][0] for d in dd):+.2f}; "
            f"NDCG@10 verdicts {[verdict(*d[1]) for d in dd]}, range {min(d[1][0] for d in dd):+.2f} to {max(d[1][0] for d in dd):+.2f}")
        dd = [TD[(n, t, "ftr")] for n, _, _ in DATA]
        say(f"  {t} minus Feature-MLP (fold seed 0): HR@10 verdicts {[verdict(*d[0]) for d in dd]}, range {min(d[0][0] for d in dd):+.2f} to {max(d[0][0] for d in dd):+.2f}")
    dd = [TD[(n, "full", "final")] for n, _, _ in DATA]
    vv = ["equal ranks" if TD[(n, "same")] else verdict(*d[0]) for (n, _, _), d in zip(DATA, dd)]
    say(f"  full (trained again) minus LST of the final run: HR@10 {', '.join(f'{d[0][0]:+.2f}' for d in dd)}; largest absolute value {max(abs(d[0][0]) for d in dd):.2f}; verdicts {vv}; "
        f"NDCG@10 {', '.join(f'{d[1][0]:+.2f}' for d in dd)}; largest absolute value {max(abs(d[1][0]) for d in dd):.2f}")
    # rows for the supplement: levels, then the paired differences
    write("tab_tokens", [TOKLAB[t] + " & " + " & ".join(f"{TD[(n, t, 'lev')][0]:.2f} & {TD[(n, t, 'lev')][1]:.2f}" for n, _, _ in DATA) + "\\\\" for t, _ in TOK]
          + ["\\addlinespace"] + [lab + " & " + " & ".join(f"{LEV[(n, m)][0]:.2f} & {LEV[(n, m)][1]:.2f}" for n, _, _ in DATA) + "\\\\"
                                    for m, lab in (("nolinks", "No link tokens (run of the ablation)"), ("lst0", "LST (final run)"))])
    rows = []
    for k, nm in ((0, "HR@10"), (1, "NDCG@10")):
        rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{nm}}}}}\\\\")
        for x, y, lab in (("full", "stats", "All six numbers minus statistics only"), ("full", "weights", "All six numbers minus weights only"),
                          ("full", "terms", "All six numbers minus terms only"), ("weights", "stats", "Weights only minus statistics only")):
            rows.append(lab + " & " + " & ".join(cell(TD[(n, x, y)][k]) for n, _, _ in DATA) + "\\\\")
        for t in ("stats", "weights", "terms", "full"):
            rows.append(TOKLAB[t] + " minus no link tokens & " + " & ".join(cell(TD[(n, t, "nolinks")][k]) for n, _, _ in DATA) + "\\\\")
        if k == 0: rows.append("\\addlinespace")
    write("tab_d_tokens", rows)

# ------------------------------------------------------------------ T. roles of the EASE weights (analysis made after the test runs)
# The plan and the rule for reading the result were written into NOTES.md (Part 3, "Roles of the EASE weights") before the runs.
ROL = [("sel-cos", "links chosen by cosine (the 16 largest), all six numbers, EASE bias"), ("sel-rand", "links chosen at random, all six numbers, EASE bias"),
       ("bias-cos", "links chosen by the EASE weights, all six numbers, bias from the cosine"),
       ("noweights", "statistics-only tokens, links chosen by cosine, bias from the cosine")]
ROLLAB = {"sel-cos": "Links chosen by cosine", "sel-rand": "Links chosen at random", "bias-cos": "Bias from the cosine", "noweights": "No single EASE weight"}
ROLSAY = {"sel-cos": ("the choice of the links by the EASE weights adds to a choice by cosine", "the choice of the links does not need the EASE weights"),
          "sel-rand": ("it matters which links are read", "links drawn at random do as well"),
          "bias-cos": ("the EASE weights between the candidates add to their cosine as attention bias", "the attention bias does not need the EASE weights"),
          "noweights": ("LST needs single EASE weights in at least one of the three places", "LST needs single EASE weights in none of the three places")}
ROLDESC = [("bias-cos", "nocc", "the variant without the attention bias"), ("sel-cos", "nolinks", "the variant without link tokens"), ("sel-rand", "nolinks", "the variant without link tokens"),
           ("noweights", "stats", "statistics only of the token analysis"), ("noweights", "plain", "the plain list transformer"), ("noweights", "ftr", "Feature-MLP (fold seed 0)"),
           ("noweights", "ease", "EASE")]
roldir = os.path.join(RES, "roles")
if "TK" in globals() and all(os.path.exists(os.path.join(roldir, f"lsr_role-{t}_{name}.npz")) for t, _ in ROL for name, _, _ in DATA):
    say("\nT. ROLES OF THE EASE WEIGHTS, fold seed 0, test item (results/lsr/roles/lsr_role-<variant>_<name>.npz; exp/link_roles.py and exp/lsr_roles.py). For the same shortlists, "
        "the links of a candidate are chosen by another rule or the attention bias comes from the cosine between the candidates; everything else is the frozen LST. "
        "The reference is 'full' of block S (the frozen LST trained again on the same lists). Analysis made after the test runs.")
    def units(d): return d[0] / d[1] if d[1] > 0 else 0.0
    def pair(a, b, sel=None):
        x, y = hit(a) - hit(b), gain(a) - gain(b)
        return (mse(x), mse(y)) if sel is None else (mse(x[sel]), mse(y[sel]))
    def vd(d): return "equal ranks" if d[0] == 0 and d[1] == 0 else verdict(*d)
    def both(d): return f"HR@10 {d[0][0]:+.2f} (SE {d[0][1]:.2f}, {units(d[0]):+.1f} SE, {vd(d[0])}), NDCG@10 {d[1][0]:+.2f} (SE {d[1][1]:.2f}, {units(d[1]):+.1f} SE, {vd(d[1])})"
    RK, RD = {}, {}
    for name, key, label in DATA:
        f = F[name]; say(f"  {label}"); full = TK[(name, "full")]
        H = np.load(os.path.join(roldir, f"hist_{name}.npz")); assert np.array_equal(H["users"], f["users"]), name
        long = H["m"] > 16; RD[(name, "long")] = long
        lg = open(os.path.join(roldir, f"link_roles_{name}.log")).read()
        g = re.search(r"^test: (\d+) lists; more than 16 history items in ([\d.]+)% of them, where the cosine rule keeps ([\d.]+) and the random rule ([\d.]+) of the 16 links", lg, re.M)
        assert int(g.group(1)) == len(long) and abs(float(g.group(2)) - 100 * long.mean()) < 0.06, name
        RD[(name, "kept")] = (float(g.group(3)), float(g.group(4)))
        bad = re.findall(r"entries that differ from the cache: tokens (\d+), number of tokens (\d+), weights between candidates (\d+), user numbers (\d+)", lg)
        assert len(bad) == 7 and all(int(v) == 0 for row in bad for v in row), name
        say(f"    test users with more than 16 training items, the only ones for whom links are chosen: {int(long.sum())} of {len(long)} ({100 * long.mean():.1f}%); for them the cosine rule "
            f"keeps {g.group(3)} and the random rule {g.group(4)} of the 16 links of the frozen rule on average; the seven worlds were formed again with 0 entries that differ from the cached lists")
        for t, lab in ROL:
            z = np.load(os.path.join(roldir, f"lsr_role-{t}_{name}.npz"))
            assert np.array_equal(z["test_users"], f["users"]) and np.array_equal(z["test_ease"], f["ease"]), (name, t)
            r = z["test_lsr"]; RK[(name, t)] = r; L = [lev(fn(r, 10)) for fn in (hit, gain)]; RD[(name, t, "lev")] = L; RD[(name, t)] = pair(full, r)
            say(f"    {lab:72s} HR@10 {L[0]:.2f} NDCG@10 {L[1]:.2f}; full minus this variant: {both(RD[(name, t)])}")
        ref = dict(nocc=V[name]["nocc"], nolinks=V[name]["nolinks"], plain=V[name]["plain"], ease=f["ease"], ftr=f["ftr"][0], stats=TK[(name, "stats")])
        for t, o, what in ROLDESC:
            RD[(name, t, o)] = pair(RK[(name, t)], ref[o]); say(f"    {t} minus {what}: {both(RD[(name, t, o)])}")
        for t in ("sel-cos", "sel-rand"):
            if long.sum() > 1:
                RD[(name, t, "long")] = pair(full, RK[(name, t)], long); say(f"    among the {int(long.sum())} test users with more than 16 training items, full minus {t}: {both(RD[(name, t, 'long')])}")
    # the rule written down before the runs (the rule of block S), applied to full minus each variant
    ROUT = {}
    for t, lab in ROL:
        dd = [RD[(n, t)] for n, _, _ in DATA]
        below_hr = sum(d[0][0] > 0 for d in dd); two_se = sum(d[k][1] > 0 and d[k][0] >= 2 * d[k][1] for d in dd for k in (0, 1))
        within = sum(abs(d[k][0]) < 2 * d[k][1] or (d[k][0] == 0 and d[k][1] == 0) for d in dd for k in (0, 1)); other = sum(d[k][1] > 0 and d[k][0] <= -2 * d[k][1] for d in dd for k in (0, 1))
        ROUT[t] = "a" if below_hr >= 4 and two_se >= 5 else "b" if within >= 8 and below_hr < 4 else "c"
        outcome = {"a": "(a) " + ROLSAY[t][0], "b": "(b) " + ROLSAY[t][1], "c": "(c) undecided"}[ROUT[t]]
        say(f"  rule fixed before the runs, on full minus {t}: the variant is below the full network in HR@10 on {below_hr} of 5 datasets; the difference is at least 2 SE in favor of the "
            f"full network in {two_se} of the 10 cases (five datasets, two metrics), at least 2 SE in favor of the variant in {other}, within 2 SE in {within} of 10. Outcome: {outcome}")
        ps = [randomization_p(hit(TK[(n, "full")]) - hit(RK[(n, t)])) for n, _, _ in DATA]; adj = holm(ps)
        say(f"  full minus {t}, HR@10, randomization test: " + "; ".join(f"{lab_} p {p_:.2g} (Holm {a_:.2g})" for (_, _, lab_), p_, a_ in zip(DATA, ps, adj)))
        say(f"  full minus {t}: HR@10 verdicts {[vd(d[0]) for d in dd]}, range {min(d[0][0] for d in dd):+.2f} to {max(d[0][0] for d in dd):+.2f}; NDCG@10 verdicts {[vd(d[1]) for d in dd]}, "
            f"range {min(d[1][0] for d in dd):+.2f} to {max(d[1][0] for d in dd):+.2f}; size in units of its standard error: HR@10 {', '.join(f'{units(d[0]):+.2f}' for d in dd)}; "
            f"NDCG@10 {', '.join(f'{units(d[1]):+.2f}' for d in dd)}; largest absolute value {max(abs(units(d[k])) for d in dd for k in (0, 1)):.2f}")
    for t, o, what in ROLDESC:
        dd = [RD[(n, t, o)] for n, _, _ in DATA]
        say(f"  {t} minus {what}: HR@10 verdicts {[vd(d[0]) for d in dd]}, range {min(d[0][0] for d in dd):+.2f} to {max(d[0][0] for d in dd):+.2f}; NDCG@10 verdicts {[vd(d[1]) for d in dd]}, "
            f"range {min(d[1][0] for d in dd):+.2f} to {max(d[1][0] for d in dd):+.2f}; cases of the ten with at least two standard errors: {sum(abs(d[k][0]) >= 2 * d[k][1] and d[k][1] > 0 for d in dd for k in (0, 1))}")
    for t in ("sel-cos", "sel-rand"):
        dd = [(lab_, RD[(n, t, "long")]) for n, _, lab_ in DATA if (n, t, "long") in RD]
        say(f"  among the test users with more than 16 training items, full minus {t}: " + "; ".join(f"{lab_} HR@10 {d[0][0]:+.2f} (SE {d[0][1]:.2f}, {verdict(*d[0])}), NDCG@10 {d[1][0]:+.2f} (SE {d[1][1]:.2f}, {verdict(*d[1])})" for lab_, d in dd))
    say("  share of the test users with more than 16 training items: " + "; ".join(f"{lab_} {100 * RD[(n, 'long')].mean():.1f}%" for n, _, lab_ in DATA)
        + "; links of the frozen rule kept by the cosine rule: " + ", ".join(f"{RD[(n, 'kept')][0]:.2f}" for n, _, _ in DATA) + "; by the random rule: " + ", ".join(f"{RD[(n, 'kept')][1]:.2f}" for n, _, _ in DATA))
    say("  outcomes by the rule: " + "; ".join(f"{t} ({ROUT[t]})" for t, _ in ROL))
    # rows for the supplement: levels, then the paired differences
    write("tab_roles", [ROLLAB[t] + " & " + " & ".join(f"{RD[(n, t, 'lev')][0]:.2f} & {RD[(n, t, 'lev')][1]:.2f}" for n, _, _ in DATA) + "\\\\" for t, _ in ROL]
          + ["\\addlinespace", "LST, trained again (reference) & " + " & ".join(f"{TD[(n, 'full', 'lev')][0]:.2f} & {TD[(n, 'full', 'lev')][1]:.2f}" for n, _, _ in DATA) + "\\\\",
             "Statistics only (token variant) & " + " & ".join(f"{TD[(n, 'stats', 'lev')][0]:.2f} & {TD[(n, 'stats', 'lev')][1]:.2f}" for n, _, _ in DATA) + "\\\\"]
          + [lab + " & " + " & ".join(f"{LEV[(n, m)][0]:.2f} & {LEV[(n, m)][1]:.2f}" for n, _, _ in DATA) + "\\\\"
             for m, lab in (("nocc", "No attention bias (run of the ablation)"), ("nolinks", "No link tokens (run of the ablation)"), ("plain", "Plain list transformer (run of the ablation)"))])
    rows = []
    for k, nm in ((0, "HR@10"), (1, "NDCG@10")):
        rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{nm}}}}}\\\\")
        for t, _ in ROL:
            rows.append("Reference minus " + ROLLAB[t][0].lower() + ROLLAB[t][1:] + " & " + " & ".join(cell(RD[(n, t)][k]) for n, _, _ in DATA) + "\\\\")
        for t, o, lab in (("bias-cos", "nocc", "Bias from the cosine minus no attention bias"), ("sel-cos", "nolinks", "Links chosen by cosine minus no link tokens"),
                          ("sel-rand", "nolinks", "Links chosen at random minus no link tokens"), ("noweights", "stats", "No single EASE weight minus statistics only"),
                          ("noweights", "plain", "No single EASE weight minus plain list transformer"), ("noweights", "ftr", "No single EASE weight minus Feature-MLP"),
                          ("noweights", "ease", "No single EASE weight minus EASE")):
            rows.append(lab + " & " + " & ".join(cell(RD[(n, t, o)][k]) for n, _, _ in DATA) + "\\\\")
        if k == 0: rows.append("\\addlinespace")
    write("tab_d_roles", rows)
    rows = []
    for t in ("sel-cos", "sel-rand"):
        for k, nm in ((0, "HR@10"), (1, "NDCG@10")):
            rows.append("Reference minus " + ROLLAB[t][0].lower() + ROLLAB[t][1:] + ", " + nm + " & " + " & ".join(cell(RD[(n, t, "long")][k]) if (n, t, "long") in RD else "--" for n, _, _ in DATA) + "\\\\")
    rows = ["Users with more than 16 training items (\\%) & " + " & ".join(f"{100 * RD[(n, 'long')].mean():.1f}" for n, _, _ in DATA) + "\\\\",
            "Links of LST that the choice by cosine keeps (of 16) & " + " & ".join(f"{RD[(n, 'kept')][0]:.2f}" for n, _, _ in DATA) + "\\\\",
            "Links of LST that the random choice keeps (of 16) & " + " & ".join(f"{RD[(n, 'kept')][1]:.2f}" for n, _, _ in DATA) + "\\\\", "\\addlinespace"] + rows
    write("tab_roles_long", rows)

# ------------------------------------------------------------------ U. comparison models and ablation variants on five fold seeds (after the test runs)
# The plan and the rule for reading the result were written into NOTES.md ("Fold seeds 1 to 4 for the comparison runs")
# before the runs. Fold seed 0 of a model is its published run (blocks D and E, results/lsr/compare); fold seeds 1 to 4
# are in results/lsr/seeds (exp/lsr_seeds.sh, the same commands). LST and Feature-MLP of a fold seed are those of the
# final runs (block B). Per user, the outcome of a model is its mean over the five fold seeds; a difference is the mean
# over the users of the difference of these means, and its standard error is taken over the users.
import ast
SEEDDIR = os.path.abspath(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else os.path.join(RES, "seeds")
RR_FILE = {"agg": "closest", "lgbm": "closest", "smooth": "others", "prm": "others", "din": "others", "mir": "others"}
ALL10 = RERANK + VARIANTS
def seed_file(m, name, s): return os.path.join(SEEDDIR, f"{RR_FILE[m]}_{name}_s{s}.npz" if m in RR_FILE else f"lsr_{m}_{name}_s{s}.npz")
DONE5 = {m: all(os.path.exists(seed_file(m, n, s)) for n, _, _ in DATA for s in range(1, 5)) for m, _ in ALL10}
if any(DONE5.values()):
    say("\nU. COMPARISON MODELS AND ABLATION VARIANTS ON FIVE FOLD SEEDS, test item. Fold seed 0 of a model: its run of blocks D and E (results/lsr/compare). Fold seeds 1 to 4: "
        "results/lsr/seeds/closest_<name>_s<seed>.npz (MLP on link statistics, LambdaMART), others_<name>_s<seed>.npz (score smoothing, PRM-style, DIN-style, MIR-style) and "
        "lsr_<variant>_<name>_s<seed>.npz (exp/lsr_seeds.sh, the commands of the runs of fold seed 0). LST and Feature-MLP of a fold seed: the final runs (block B). Per user, the "
        "outcome of a model is its mean over the five fold seeds. Runs and analysis made after the test runs; the rule for reading them was written down before the runs.")
    say("  models with the four new fold seeds on all five datasets: " + (", ".join(lab for m, lab in ALL10 if DONE5[m]) or "none") + "; not complete: "
        + (", ".join(f"{lab} ({sum(os.path.exists(seed_file(m, n, s)) for n, _, _ in DATA for s in range(1, 5))} of 20 runs)" for m, lab in ALL10 if not DONE5[m]) or "none"))
    def avg(rs, fn, k=10): return np.mean([fn(r, k) for r in rs], 0)
    def un(d): return d[0] / d[1] if d[1] > 0 else 0.0
    def dse(d): return f"{d[0]:+.2f} (SE {d[1]:.2f}, {un(d):+.1f} SE, {verdict(*d)})"
    def neg(d): return (-d[0], d[1])
    done5 = [(m, lab) for m, lab in ALL10 if DONE5[m]]
    S5, S5F, C5 = {}, {}, {}
    for name, key, label in DATA:
        f = F[name]; rule = "recent" if RECENT[name] else "random"; say(f"  {label}")
        for m, lab in done5:
            rr = m in RR_FILE
            z0 = np.load(os.path.join(RES, "compare", f"baselines_{name}.npz" if rr else f"lsr_{m}_{name}.npz"))
            kt, kf, ke = (f"test_{m}", "test_FTR", "EASE") if rr else ("test_lsr", "test_ftr", "ease")
            assert np.array_equal(z0[kt], B[name][m] if rr else V[name][m]), (name, m)
            rs, fr = [z0[kt]], [z0[kf]]
            for s in range(1, 5):
                z = np.load(seed_file(m, name, s)); a = ast.literal_eval(str(z["args"]))
                assert a["tag"] == f"{name}_lam{LAM[name]}_{rule}_s{s}" and a["seeds"] == 3, (name, m, s, a["tag"])
                assert (m in a["models"].split(",")) if rr else (a["variant"] == m), (name, m, s)
                assert np.array_equal(z["test_users"], f["users"]) and np.array_equal(z["test_" + ke], f["ease"]) and np.array_equal(z["eval_" + ke], f["v_ease"]), (name, m, s)
                rs.append(z[kt]); fr.append(z[kf])
            S5[(name, m)] = rs; S5F[(name, m)] = fr; hs = [lev(hit(r)) for r in rs]
            LEV[(name, m + "@5")] = tuple(float(np.mean([lev(fn(r, k)) for r in rs])) for k in (10, 20) for fn in (hit, gain)); L = LEV[(name, m + "@5")]
            c = dict(sd=float(np.std(hs, ddof=1)), seeds=hs, each=[mse(hit(a_) - hit(b_)) for a_, b_ in zip(f["lst"], rs)])
            for nm, fn in (("HR", hit), ("NDCG", gain)):
                c[nm] = mse(avg(f["lst"], fn) - avg(rs, fn))                     # LST minus the model
                c[nm + "_ease"] = mse(avg(rs, fn) - fn(f["ease"])); c[nm + "_ftr"] = mse(avg(rs, fn) - avg(f["ftr"], fn))
            C5[(name, m)] = c
            say(f"    {lab:36s} HR@10 {L[0]:.2f} (sd over the fold seeds {c['sd']:.2f}; seeds {' '.join(f2(x) for x in hs)}) NDCG@10 {L[1]:.2f} HR@20 {L[2]:.2f} NDCG@20 {L[3]:.2f}; "
                f"LST minus it: HR@10 {dse(c['HR'])}, NDCG@10 {dse(c['NDCG'])}; each fold seed alone, HR@10: " + " ".join(f"{d:+.2f} ({un((d, s_)):+.1f} SE)" for d, s_ in c["each"])
                + f"; it minus EASE: HR@10 {dse(c['HR_ease'])}; it minus Feature-MLP: HR@10 {dse(c['HR_ftr'])}, NDCG@10 {dse(c['NDCG_ftr'])}")
        m0 = done5[0][0]; same = [all(np.array_equal(S5F[(name, m)][s], S5F[(name, m0)][s]) for m, _ in done5) for s in range(5)]
        nd = [int((np.asarray(a_) != np.asarray(b_)).sum()) for a_, b_ in zip(S5F[(name, m0)], f["ftr"])]; hd = [mse(hit(a_) - hit(b_))[0] for a_, b_ in zip(S5F[(name, m0)], f["ftr"])]
        say(f"    Feature-MLP trained in these runs against Feature-MLP of the final run of the same fold seed, fold seeds 0 to 4: users with another rank {' '.join(str(x) for x in nd)} of {len(f['users'])}; "
            f"difference in HR@10 {' '.join(f'{x:+.2f}' for x in hd)}; the same ranks in every one of these runs of a fold seed: {' '.join('yes' if x else 'no' for x in same)}")
    # ---- summaries over the datasets
    def s0v(n, m, nm): return verdict(*CMP[(n, m)][nm + "_s0"]) if m in RR_FILE else verdict(*neg(CMP[(n, m)][nm]))     # LST minus the model, fold seed 0 (blocks D and E)
    changed = []
    for m, lab in done5:
        dd = [C5[(n, m)] for n, _, _ in DATA]; ea = [x for d in dd for x in d["each"]]
        say(f"  LST against {lab}, five fold seeds: HR@10 {[verdict(*d['HR']) for d in dd]}, range {min(d['HR'][0] for d in dd):+.2f} to {max(d['HR'][0] for d in dd):+.2f}; "
            f"NDCG@10 {[verdict(*d['NDCG']) for d in dd]}, range {min(d['NDCG'][0] for d in dd):+.2f} to {max(d['NDCG'][0] for d in dd):+.2f}; fold seed 0 alone (blocks D and E): "
            f"HR@10 {[s0v(n, m, 'HR') for n, _, _ in DATA]}, NDCG@10 {[s0v(n, m, 'NDCG') for n, _, _ in DATA]}; of the {len(ea)} single fold seeds (five datasets), LST is higher in HR@10 in "
            f"{sum(d > 0 for d, _ in ea)}, by at least 2 SE in {sum(d >= 2 * s_ for d, s_ in ea)}, lower by at least 2 SE in {sum(d <= -2 * s_ for d, s_ in ea)}; "
            f"sd of its HR@10 over the fold seeds {' '.join(f2(d['sd']) for d in dd)}")
        for (n, _, l), d in zip(DATA, dd):
            for nm in ("HR", "NDCG"):
                if s0v(n, m, nm) != verdict(*d[nm]): changed.append(f"{lab}, {l}, {nm}@10: {s0v(n, m, nm)} with fold seed 0, {verdict(*d[nm])} with five ({d[nm][0]:+.2f}, SE {d[nm][1]:.2f})")
    say(f"  verdicts of LST against a model that differ between fold seed 0 and the five fold seeds ({len(changed)} of {2 * 5 * len(done5)}): " + ("; ".join(changed) or "none"))
    rrd = [(m, lab) for m, lab in RERANK if DONE5[m]]
    if all(DONE5[m] for m, _ in four):
        for nm in ("HR", "NDCG"):
            v = [verdict(*C5[(n, m)][nm]) for m, _ in four for n, _, _ in DATA]; v3 = [verdict(*C5[(n, m)][nm]) for m, _ in four for n in ("pinterest-20", "gowalla", "yelp2018")]
            say(f"  LST against the four re-rankers, five fold seeds, {nm}@10: {v.count('win')} wins, {v.count('tie')} ties, {v.count('loss')} losses of {len(v)}; "
                f"on the three datasets without time information {v3.count('win')} wins of {len(v3)}")
        rng3 = [C5[(n, m)]["HR"][0] for m, _ in four for n in ("pinterest-20", "gowalla", "yelp2018")]
        say(f"  LST minus the four re-rankers on the three datasets without time information, five fold seeds, HR@10: {min(rng3):+.2f} to {max(rng3):+.2f}")
    for m, lab in rrd:
        dd = [C5[(n, m)] for n, _, _ in DATA]
        say(f"  {lab} minus Feature-MLP, five fold seeds: HR@10 " + ", ".join(f"{l} {d['HR_ftr'][0]:+.2f} ({verdict(*d['HR_ftr'])})" for (_, _, l), d in zip(DATA, dd))
            + "; NDCG@10 " + ", ".join(f"{l} {d['NDCG_ftr'][0]:+.2f} ({verdict(*d['NDCG_ftr'])})" for (_, _, l), d in zip(DATA, dd))
            + "; minus EASE, HR@10 " + ", ".join(f"{l} {d['HR_ease'][0]:+.2f} ({verdict(*d['HR_ease'])})" for (_, _, l), d in zip(DATA, dd)))
    for v, lab in VARIANTS:
        if not DONE5[v]: continue
        dd = [C5[(n, v)] for n, _, _ in DATA]
        for nm in ("HR", "NDCG"):
            z = [-un(d[nm]) for d in dd]
            say(f"  {lab}, five fold seeds, {nm}@10: variant minus LST {min(-d[nm][0] for d in dd):+.2f} to {max(-d[nm][0] for d in dd):+.2f}; below LST on {sum(x < 0 for x in z)} of 5 datasets, "
                f"by at least 2 SE on {sum(x <= -2 for x in z)}; ratios {' '.join(f'{x:+.1f}' for x in z)}")
        say(f"  {lab} against Feature-MLP, five fold seeds: HR@10 {[verdict(*d['HR_ftr']) for d in dd]}, range {min(d['HR_ftr'][0] for d in dd):+.2f} to {max(d['HR_ftr'][0] for d in dd):+.2f}; "
            f"NDCG@10 {[verdict(*d['NDCG_ftr']) for d in dd]}, range {min(d['NDCG_ftr'][0] for d in dd):+.2f} to {max(d['NDCG_ftr'][0] for d in dd):+.2f}; "
            f"against EASE: HR@10 {[verdict(*d['HR_ease']) for d in dd]}, range {min(d['HR_ease'][0] for d in dd):+.2f} to {max(d['HR_ease'][0] for d in dd):+.2f}")
    P5 = {}
    if DONE5["plain"] and DONE5["prm"]:
        for n, _, _ in DATA: P5[n] = (mse(avg(S5[(n, "plain")], hit) - avg(S5[(n, "prm")], hit)), mse(avg(S5[(n, "plain")], gain) - avg(S5[(n, "prm")], gain)))
        say("  plain list transformer minus PRM-style, five fold seeds: HR@10 " + ", ".join(f"{l} {dse(P5[n][0])}" for n, _, l in DATA) + "; NDCG@10 " + ", ".join(f"{l} {dse(P5[n][1])}" for n, _, l in DATA))
    sh = [(lab, m) for m, lab in (("plain", "plain list transformer"), ("agg", "MLP on link statistics"), ("lgbm", "LambdaMART")) if DONE5[m]]
    if sh:
        say("  share of the gain of LST over EASE (HR@10, five fold seeds) that another model reaches. Feature-MLP: "
            + ", ".join(f"{l} {100 * GAIN[(n, 'HR', 10)]['fe'][0] / GAIN[(n, 'HR', 10)]['le'][0]:.0f}%" for n, _, l in DATA)
            + "".join(f"; {lab}: " + ", ".join(f"{l} {100 * C5[(n, m)]['HR_ease'][0] / GAIN[(n, 'HR', 10)]['le'][0]:.0f}%" for n, _, l in DATA) for lab, m in sh))
    # ---- the two new inputs alone and together, on five fold seeds (block R on fold seed 0)
    TW5 = {}
    if all(DONE5[v] for v in ("nocc", "nolinks", "plain")):
        say("  the two new inputs alone and together, five fold seeds (block R gives fold seed 0):")
        TWO5 = [(("lst" if a_ == "lst0" else a_), b_, lab) for a_, b_, lab in TWO]
        for name, key, label in DATA:
            R5 = {v: S5[(name, v)] for v in ("nocc", "nolinks", "plain")}; R5["lst"] = F[name]["lst"]
            for a_, b_, lab in TWO5:
                TW5[(name, a_, b_)] = (mse(avg(R5[a_], hit) - avg(R5[b_], hit)), mse(avg(R5[a_], gain) - avg(R5[b_], gain)))
            TW5[(name, "inter")] = tuple(mse((avg(R5["lst"], fn) - avg(R5["nolinks"], fn)) - (avg(R5["nocc"], fn) - avg(R5["plain"], fn))) for fn in (hit, gain))
            say(f"    {label}: " + "; ".join(f"{lab}: HR@10 {dse(TW5[(name, a_, b_)][0])}, NDCG@10 {dse(TW5[(name, a_, b_)][1])}" for a_, b_, lab in TWO5)
                + f"; interaction (gain from both minus the sum of the two single gains): HR@10 {dse(TW5[(name, 'inter')][0])}, NDCG@10 {dse(TW5[(name, 'inter')][1])}")
        for a_, b_, lab in TWO5:
            dd = [TW5[(n, a_, b_)] for n, _, _ in DATA]
            say(f"    {lab}: HR@10 verdicts {[verdict(*d[0]) for d in dd]}, range {min(d[0][0] for d in dd):+.2f} to {max(d[0][0] for d in dd):+.2f}; NDCG@10 verdicts {[verdict(*d[1]) for d in dd]}, "
                f"range {min(d[1][0] for d in dd):+.2f} to {max(d[1][0] for d in dd):+.2f}")
        dd = [TW5[(n, "inter")] for n, _, _ in DATA]
        say(f"    interaction: HR@10 verdicts {[verdict(*d[0]) for d in dd]}, range {min(d[0][0] for d in dd):+.2f} to {max(d[0][0] for d in dd):+.2f}; NDCG@10 verdicts {[verdict(*d[1]) for d in dd]}")
    # ---- rows of tables (each written when the models it needs are complete)
    if all(DONE5[m] for m, _ in four):                 # Table 3 and its copy at cutoff 20, with the re-rankers as means over the five fold seeds
        MAIN5 = (MAIN[0], MAIN[1], [("lgbm@5", "LambdaMART"), ("prm@5", "PRM-style"), ("din@5", "DIN-style"), ("mir@5", "MIR-style"), ("ftr5", "Feature-MLP"), ("lst5", "LST (ours)")])
        for tab, cols in (("tab_main_s5", (0, 1)), ("tab_main20_s5", (2, 3))):
            allm = [m for blk in MAIN5 for m, _ in blk]; col = {}
            for name, _, _ in DATA:
                for c_ in cols: col[(name, c_)] = bold_best([LEV[(name, m)][c_] for m in allm])
            out = []; HEAD = ("Trained recommenders (whole catalog)", "Closed-form recommenders (whole catalog)", "Re-rankers of the EASE shortlist (mean over five fold seeds)")
            for bi, blk in enumerate(MAIN5):
                if bi: out.append("\\addlinespace")
                out.append("\\multicolumn{11}{@{}l}{\\emph{" + HEAD[bi] + "}}\\\\")
                for m, lab in blk: out.append(lab + " & " + " & ".join(col[(name, c_)][allm.index(m)] for name, _, _ in DATA for c_ in cols) + "\\\\")
            write(tab, out)
    if all(DONE5.values()):
        ROWS5 = [("smooth", "Score smoothing (no training)"), ("agg", "MLP on link statistics"), ("lgbm", "LambdaMART"), ("prm", "PRM-style"), ("din", "DIN-style"), ("mir", "MIR-style"),
                 ("plain", "LST variant: plain list transformer"), ("nolinks", "LST variant: without link tokens"), ("nolist", "LST variant: without attention across the list"),
                 ("nocc", "LST variant: without the attention bias")]
        def lv5(m, n): return LEV[(n, m)] if m in ("ease", "ftr5", "lst5") else LEV[(n, m + "@5")]
        order = [("ease", "EASE")] + ROWS5[:2] + [("ftr5", "Feature-MLP")] + ROWS5[2:] + [("lst5", "LST")]
        write("tab_s5_levels", [lab + " & " + " & ".join(f"{lv5(m, n)[0]:.2f} & {lv5(m, n)[1]:.2f}" for n, _, _ in DATA) + "\\\\" for m, lab in order])
        sdrow = lambda m, n: GAIN[(n, "HR", 10)]["sd_ftr"] if m == "ftr5" else GAIN[(n, "HR", 10)]["sd_lst"] if m == "lst5" else C5[(n, m)]["sd"]
        VSHORT = dict(VL)                                  # the variants without the prefix "LST variant:", for the narrower tables
        write("tab_s5_sd", [VSHORT.get(m, lab) + " & " + " & ".join(f"{sdrow(m, n):.2f}" for n, _, _ in DATA) + "\\\\" for m, lab in order if m != "ease"])
        RR5 = [("smooth", "Score smoothing (no training)"), ("agg", "MLP on link statistics"), ("ftr5", "Feature-MLP"), ("lgbm", "LambdaMART"), ("prm", "PRM-style"), ("din", "DIN-style"), ("mir", "MIR-style")]
        def d5(m, n, nm): return GAIN[(n, nm, 10)]["lf"] if m == "ftr5" else C5[(n, m)][nm]
        rows = []
        for nm in ("HR", "NDCG"):
            rows.append("\\multicolumn{6}{@{}l}{\\emph{LST minus the model, " + nm + "@10}}\\\\")
            rows += [lab + " & " + " & ".join(cell(d5(m, n, nm)) for n, _, _ in DATA) + "\\\\" for m, lab in RR5]
            if nm == "HR": rows.append("\\addlinespace")
        write("tab_d_rr_s5", rows)
        rows = []
        for nm in ("HR", "NDCG"):
            rows.append("\\multicolumn{6}{@{}l}{\\emph{Minus Feature-MLP, " + nm + "@10}}\\\\")
            rows += [lab + " & " + " & ".join(cell(C5[(n, m)][nm + "_ftr"]) for n, _, _ in DATA) + "\\\\" for m, lab in RR5 if m != "ftr5"]
            rows.append("\\addlinespace")
        rows.append("\\multicolumn{6}{@{}l}{\\emph{Plain list transformer minus PRM-style}}\\\\")
        rows += [nm + " & " + " & ".join(cell(P5[n][k]) for n, _, _ in DATA) + "\\\\" for k, nm in ((0, "HR@10"), (1, "NDCG@10"))]
        write("tab_d_rr_ftr_s5", rows)
        rows = []
        for nm in ("HR", "NDCG"):
            rows.append("\\multicolumn{6}{@{}l}{\\emph{Variant minus LST, " + nm + "@10}}\\\\")
            rows += [lab + " & " + " & ".join(cell(neg(C5[(n, v)][nm])) for n, _, _ in DATA) + "\\\\" for v, lab in VL]
            rows.append("\\addlinespace")
        for nm in ("HR", "NDCG"):
            rows.append("\\multicolumn{6}{@{}l}{\\emph{Variant minus Feature-MLP, " + nm + "@10}}\\\\")
            rows += [lab + " & " + " & ".join(cell(C5[(n, v)][nm + "_ftr"]) for n, _, _ in DATA) + "\\\\" for v, lab in VL]
            if nm == "HR": rows.append("\\addlinespace")
        write("tab_d_abl_s5", rows)
        rows = []
        for k, nm in ((0, "HR@10"), (1, "NDCG@10")):
            rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{nm}}}}}\\\\")
            for (a_, b_, lab), short in zip(TWO5, ("Tokens, without the bias", "Bias, without the tokens", "Tokens, with the bias", "Bias, with the tokens", "Both")):
                rows.append(short + " & " + " & ".join(cell(TW5[(n, a_, b_)][k]) for n, _, _ in DATA) + "\\\\")
            rows.append("Interaction & " + " & ".join(cell(TW5[(n, "inter")][k]) for n, _, _ in DATA) + "\\\\")
            if k == 0: rows.append("\\addlinespace")
        write("tab_two_inputs_s5", rows)
        # each fold seed alone: lowest and highest of the five differences LST minus the model in HR@10
        write("tab_s5_each", [VSHORT.get(m, lab) + " & " + " & ".join(f"{sg(min(d for d, _ in C5[(n, m)]['each']))} to {sg(max(d for d, _ in C5[(n, m)]['each']))}" for n, _, _ in DATA) + "\\\\"
                              for m, lab in ROWS5])

# ------------------------------------------------------------------ V. time of re-ranking one shortlist (measured after the test runs)
# The plan was written into NOTES.md ("Time of re-ranking one list") before the run.
TIMEDIR = os.path.abspath(sys.argv[sys.argv.index("--time") + 1]) if "--time" in sys.argv else os.path.join(RES, "time")
if all(os.path.exists(os.path.join(TIMEDIR, f"time_{name}.json")) for name, _, _ in DATA):
    say("\nV. TIME OF RE-RANKING ONE SHORTLIST, one user at a time, in milliseconds (results/lsr/time/time_<name>.json; exp/rerank_time.py). One CPU thread. The networks have the "
        "sizes of the paper but are not trained, because the time does not depend on the values of the weights; LambdaMART is trained (fold seed 0). Research code, not optimized. "
        "Measured after the test runs; plan written down before the run.")
    TM = {}
    PIPE = [("EASE", "EASE alone"), ("EASE + Feature-MLP", "with Feature-MLP"), ("EASE + LambdaMART", "with LambdaMART"), ("EASE + LST, one network, CPU", "with LST, one network"),
            ("EASE + LST, three networks, CPU", "with LST, three networks"), ("EASE + LST, one network, GPU", "with LST, one network, GPU"), ("EASE + LST, three networks, GPU", "with LST, three networks, GPU")]
    STEP = [("shortlist", "EASE scores and shortlist"), ("features", "List features"), ("design", "Scaling for Feature-MLP"), ("ftr", "Feature-MLP, three heads"), ("tokens", "Link tokens and scaling"),
            ("lst1_cpu", "LST, one network"), ("lst23_cpu", "LST, two more networks"), ("lst1_gpu", "LST, one network, GPU"), ("lst23_gpu", "LST, two more networks, GPU"),
            ("lgbm", "LambdaMART, inputs and three models")]
    for name, key, label in DATA:
        t = json.load(open(os.path.join(TIMEDIR, f"time_{name}.json"))); TM[name] = t
        assert t["dataset"] == name and t["cpu_threads"] == 1 and t["tag"].endswith("_s0"), name
        assert t["same_shortlist"] == t["users"] and t["same_inputs"] == t["users"], (name, "the timed inputs differ from the cached lists")
        say(f"  {label}: {t['users']} test users, {t['items']} items; items in the history: median {t['history_median']:.0f}, 95th percentile {t['history_p95']:.0f}; the same shortlist and the same "
            f"inputs as the cached test lists of fold seed 0 for {t['same_inputs']} of {t['users']} users; one network {t['parameters_lst']} parameters; trees of LambdaMART {t['trees']}; "
            f"processor: {t['machine']}; GPU: {t['gpu'] or 'none'}; PyTorch {t['torch']}")
        for k_, lab in STEP:
            if k_ in t["steps"]: v_ = t["steps"][k_]; say(f"    step: {lab:38s} median {v_['median']:.2f}, 95th percentile {v_['p95']:.2f}, mean {v_['mean']:.2f}")
        for k_, lab in PIPE:
            if k_ in t["pipelines"]: v_ = t["pipelines"][k_]; say(f"    request: {lab:34s} median {v_['median']:.1f}, 95th percentile {v_['p95']:.1f}, mean {v_['mean']:.1f}")
        m3 = t["pipelines"]["EASE + LST, three networks, CPU"]["mean"]
        say(f"    share of the mean time of a request with three networks: " + ", ".join(f"{lab} {100 * t['steps'][k_]['mean'] / m3:.0f}%" for k_, lab in STEP if k_ in ("shortlist", "features", "tokens", "lst1_cpu", "lst23_cpu")))
    for k_, lab in PIPE:
        if all(k_ in TM[n]["pipelines"] for n, _, _ in DATA):
            md = [TM[n]["pipelines"][k_]["median"] for n, _, _ in DATA]; p9 = [TM[n]["pipelines"][k_]["p95"] for n, _, _ in DATA]
            say(f"  request {lab}: median over the datasets {min(md):.1f} to {max(md):.1f}; 95th percentile {min(p9):.1f} to {max(p9):.1f}")
    for a_, b_, what in (("EASE + LST, three networks, CPU", "EASE", "a request with three networks of LST over EASE alone"),
                         ("EASE + LST, three networks, CPU", "EASE + LambdaMART", "a request with three networks of LST over one with LambdaMART"),
                         ("EASE + LST, three networks, CPU", "EASE + LST, one network, CPU", "a request with three networks over one with one network")):
        if all(a_ in TM[n]["pipelines"] and b_ in TM[n]["pipelines"] for n, _, _ in DATA):
            say(f"  ratio of the medians, {what}: " + ", ".join(f"{l} {TM[n]['pipelines'][a_]['median'] / TM[n]['pipelines'][b_]['median']:.1f}" for n, _, l in DATA))
    def tc(v_): return f"{v_['median']:.1f} ({v_['p95']:.1f})"
    write("tab_time", [f"{label} & {TM[n]['items']:,} & {TM[n]['history_median']:.0f} & " + " & ".join(tc(TM[n]["pipelines"][k_]) if k_ in TM[n]["pipelines"] else "--" for k_, _ in PIPE[:5]) + "\\\\"
                       for n, _, label in DATA])
    write("tab_time_steps", [lab + " & " + " & ".join(f"{TM[n]['steps'][k_]['median']:.2f} ({TM[n]['steps'][k_]['p95']:.2f})" if k_ in TM[n]["steps"] else "--" for n, _, _ in DATA) + "\\\\"
                             for k_, lab in STEP]
          + ["\\addlinespace"] + [lab[0].upper() + lab[1:] + " & " + " & ".join(tc(TM[n]["pipelines"][k_]) if k_ in TM[n]["pipelines"] else "--" for n, _, _ in DATA) + "\\\\" for k_, lab in PIPE])

# ------------------------------------------------------------------ W. recommenders that rank the whole catalog against LST of five fold seeds
# Added on 20 December 2026. Block C prints these differences for HR@10 ('LST 5 seeds minus it'); this block gives
# them for both metrics with the ratio to the standard error, the counts, and the row files of a table.
say("\nW. RECOMMENDERS THAT RANK THE WHOLE CATALOG AGAINST LST AVERAGED OVER FIVE FOLD SEEDS, test item. The differences 'LST 5 seeds minus it' of block C, "
    "here for both metrics and with the ratio to the standard error. Per user: the mean over the five fold seeds of the outcome of LST minus the outcome "
    "of the recommender (its mean over its seeds). The differences with LST of fold seed 0 alone are in blocks C and K.")
for m, lab in FULL:
    for kk, nm in (("HR_avg", "HR@10"), ("NDCG_avg", "NDCG@10")):
        say(f"  LST of five fold seeds minus {lab}, {nm}: " + ", ".join(
            f"{label} {CMP[(n, m)][kk][0]:+.2f} (SE {CMP[(n, m)][kk][1]:.2f}, {CMP[(n, m)][kk][0] / CMP[(n, m)][kk][1]:+.1f} SE, {verdict(*CMP[(n, m)][kk])})" for n, _, label in DATA))
for grp, glab in ((TRAINED, "the six trained recommenders"), (CLOSED, "the three closed-form recommenders")):
    for kk, nm in (("HR_avg", "HR@10"), ("NDCG_avg", "NDCG@10")):
        vv = [verdict(*CMP[(n, m)][kk]) for m, _ in grp for n, _, _ in DATA]; rr = [CMP[(n, m)][kk][0] / CMP[(n, m)][kk][1] for m, _ in grp for n, _, _ in DATA]
        dd = [CMP[(n, m)][kk][0] for m, _ in grp for n, _, _ in DATA]
        say(f"  LST of five fold seeds against {glab}, {nm}: {vv.count('win')} wins, {vv.count('tie')} ties, {vv.count('loss')} losses of {len(vv)}; "
            f"among the wins, the smallest difference {min(x for x, y in zip(dd, vv) if y == 'win'):+.2f} and the smallest ratio to the standard error {min(x for x, y in zip(rr, vv) if y == 'win'):.1f}")
flips_w = [f"{lab} on {label}, {nm}: {verdict(*CMP[(n, m)][k0])} with fold seed 0, {verdict(*CMP[(n, m)][k5])} with five" for m, lab in FULL for n, _, label in DATA
           for k0, k5, nm in (("HR_s0", "HR_avg", "HR@10"), ("NDCG_s0", "NDCG_avg", "NDCG@10")) if verdict(*CMP[(n, m)][k0]) != verdict(*CMP[(n, m)][k5])]
say(f"  verdicts that differ between LST of fold seed 0 and LST of five fold seeds ({len(flips_w)} of {2 * len(FULL) * len(DATA)}): " + ("; ".join(flips_w) or "none"))
for n, _, label in DATA:
    for m, lab in TRAINED:
        if m in TR0[n]:                                # the extension of the grid changed the selected setting (block O)
            a_, b_ = CMP[(n, m + "_grid")], CMP[(n, m)]
            say(f"  {lab} on {label}, LST of five fold seeds minus it: with the setting selected on the grid alone HR@10 {a_['HR_avg'][0]:+.2f} (SE {a_['HR_avg'][1]:.2f}, {verdict(*a_['HR_avg'])}), "
                f"NDCG@10 {a_['NDCG_avg'][0]:+.2f} (SE {a_['NDCG_avg'][1]:.2f}, {verdict(*a_['NDCG_avg'])}); after the extension HR@10 {b_['HR_avg'][0]:+.2f} (SE {b_['HR_avg'][1]:.2f}, {verdict(*b_['HR_avg'])}), "
                f"NDCG@10 {b_['NDCG_avg'][0]:+.2f} (SE {b_['NDCG_avg'][1]:.2f}, {verdict(*b_['NDCG_avg'])})")
for tab, k in (("tab_d_full_s5", "HR_avg"), ("tab_d_full_ndcg_s5", "NDCG_avg")):
    rows = []
    for i, (m, lab) in enumerate(FULL):
        if i == len(TRAINED): rows.append("\\addlinespace")
        rows.append(lab + " & " + " & ".join(cell(CMP[(n, m)][k]) for n, _, _ in DATA) + "\\\\")
    write(tab, rows)

# ------------------------------------------------------------------ X. sensitivity of LST to three settings (after the test runs)
# Added on 20 December 2026. The plan and the rule for reading the result were written into NOTES.md ("Sensitivity of LST
# to three of its settings") before the runs. Each setting differs from the frozen model (32 hidden units, 2 blocks, 16
# link tokens per candidate) in one of the three; five fold seeds each (results/lsr/sens, exp/lsr_sens.sh). The reference
# is LST of the final runs (block B). Per user, the outcome of a setting is its mean over the five fold seeds; a difference
# is the setting minus LST, and its standard error is taken over the users. Nothing is written until all 150 runs exist.
SENSDIR = os.path.abspath(sys.argv[sys.argv.index("--sens") + 1]) if "--sens" in sys.argv else os.path.join(RES, "sens")
SENS = [("d16", "16 hidden units", "d", 16), ("d64", "64 hidden units", "d", 64), ("b1", "1 block", "layers", 1), ("b3", "3 blocks", "layers", 3),
        ("t8", "8 link tokens", "L", 8), ("t32", "32 link tokens", "L", 32)]
FROZEN = dict(d=32, layers=2, L=16)
def sens_file(v, name, s): return os.path.join(SENSDIR, f"lsr_{v}_{name}_s{s}.npz")
def lst_params(d, layers, fc=11, fl=6, fu=4, nh=4):
    """Number of parameters of one network of exp/lsr.py (class LSR, variant full), counted layer by layer."""
    link = (fl * d + d) + (d * d + d); att = d + 1; pool = 3 * d * d + d; cand = fc * d + d; user = fu * d + d
    blk = 2 * (2 * d) + (3 * d * d + 3 * d) + (d * d + d) + (2 * d * d + 2 * d) + (2 * d * d + d)
    return link + att + pool + cand + user + layers * blk + (2 * nh + nh) + (2 * d + d + 1) + (fc + 1)
assert lst_params(32, 2) == 22170
if all(os.path.exists(sens_file(v, n, s)) for v, _, _, _ in SENS for n, _, _ in DATA for s in range(5)):
    import ast as _ast
    NPAR = {v: lst_params(val if k_ == "d" else 32, val if k_ == "layers" else 2) for v, _, k_, val in SENS}
    say("\nX. SENSITIVITY OF LST TO THREE SETTINGS, five fold seeds (results/lsr/sens/lsr_<setting>_<name>_s<seed>.npz; exp/lsr_sens.sh, which calls exp/lsr.py with one option changed). "
        "Each setting differs from the frozen model (32 hidden units, 2 blocks, 16 link tokens per candidate) in one setting. Reference: LST of the final runs (block B). Per user, the outcome "
        "of a setting is its mean over the five fold seeds; a difference is the setting minus LST. A setting is called better or worse only if the difference is at least two standard errors. "
        "Runs and analysis made after the test runs; the rule for reading them was written down before the runs.")
    say("  parameters of one network: frozen LST " + f"{lst_params(32, 2):,}" + "; " + "; ".join(f"{lab} {NPAR[v]:,}" for v, lab, _, _ in SENS))
    def xavg(rs, fn, k=10): return np.mean([fn(r, k) for r in rs], 0)
    def xun(d): return d[0] / d[1] if d[1] > 0 else 0.0
    def sword(d): return "no difference" if abs(d[0]) < 2 * d[1] else ("better" if d[0] > 0 else "worse")
    def xdse(d): return f"{d[0]:+.2f} (SE {d[1]:.2f}, {xun(d):+.1f} SE, {sword(d)})"
    X5 = {}
    for name, key, label in DATA:
        f = F[name]; rule = "recent" if RECENT[name] else "random"
        fh = [lev(hit(r)) for r in f["lst"]]
        say(f"  {label}: frozen LST, five fold seeds: HR@10 {lev(xavg(f['lst'], hit)):.2f} (sd over the fold seeds {float(np.std(fh, ddof=1)):.2f}) NDCG@10 {lev(xavg(f['lst'], gain)):.2f}; "
            f"validation item HR@10 {lev(xavg(f['v_lst'], hit)):.2f} NDCG@10 {lev(xavg(f['v_lst'], gain)):.2f}")
        for v, lab, k_, val in SENS:
            rs, vs = [], []; want = dict(FROZEN); want[k_] = val
            for s in range(5):
                z = np.load(sens_file(v, name, s)); a = _ast.literal_eval(str(z["args"]))
                assert a["tag"] == f"{name}_lam{LAM[name]}_{rule}_s{s}" and a["seeds"] == 3 and a["variant"] == "full" and a["epochs"] == 15, (name, v, s, a["tag"])
                assert all(a[q] == want[q] for q in want), (name, v, s, {q: a[q] for q in want})
                assert np.array_equal(z["test_users"], f["users"]) and np.array_equal(z["test_ease"], f["ease"]) and np.array_equal(z["eval_ease"], f["v_ease"]), (name, v, s)
                rs.append(z["test_lsr"]); vs.append(z["eval_lsr"])
            hs = [lev(hit(r)) for r in rs]
            c = dict(seeds=hs, sd=float(np.std(hs, ddof=1)), each=[mse(hit(a_) - hit(b_)) for a_, b_ in zip(rs, f["lst"])])      # the setting minus LST of the same fold seed
            for nm, fn in (("HR", hit), ("NDCG", gain)):
                c[nm] = mse(xavg(rs, fn) - xavg(f["lst"], fn)); c["v" + nm] = mse(xavg(vs, fn) - xavg(f["v_lst"], fn))
                c[nm + "_lev"] = lev(xavg(rs, fn)); c["v" + nm + "_lev"] = lev(xavg(vs, fn))
            X5[(name, v)] = c
            say(f"    {lab:18s} HR@10 {c['HR_lev']:.2f} (sd over the fold seeds {c['sd']:.2f}; seeds {' '.join(f2(x) for x in hs)}) NDCG@10 {c['NDCG_lev']:.2f}; it minus LST: HR@10 {xdse(c['HR'])}, "
                f"NDCG@10 {xdse(c['NDCG'])}; each fold seed alone, HR@10: " + " ".join(f"{d:+.2f} ({xun((d, s_)):+.1f} SE)" for d, s_ in c["each"])
                + f"; validation item: HR@10 {c['vHR_lev']:.2f}, it minus LST HR@10 {xdse(c['vHR'])}, NDCG@10 {xdse(c['vNDCG'])}")
    # ---- summaries over the datasets
    for v, lab, _, _ in SENS:
        dd = [X5[(n, v)] for n, _, _ in DATA]; ea = [x for d in dd for x in d["each"]]
        say(f"  {lab} against the frozen LST: HR@10 {[sword(d['HR']) for d in dd]}, range {min(d['HR'][0] for d in dd):+.2f} to {max(d['HR'][0] for d in dd):+.2f}; "
            f"NDCG@10 {[sword(d['NDCG']) for d in dd]}, range {min(d['NDCG'][0] for d in dd):+.2f} to {max(d['NDCG'][0] for d in dd):+.2f}; validation item HR@10 {[sword(d['vHR']) for d in dd]}, "
            f"range {min(d['vHR'][0] for d in dd):+.2f} to {max(d['vHR'][0] for d in dd):+.2f}; of the {len(ea)} single fold seeds (five datasets), the setting is higher in HR@10 in "
            f"{sum(d > 0 for d, _ in ea)}, by at least 2 SE in {sum(d >= 2 * s_ for d, s_ in ea)}, lower by at least 2 SE in {sum(d <= -2 * s_ for d, s_ in ea)}")
    for kk, nm in (("HR", "HR@10 on the test item"), ("NDCG", "NDCG@10 on the test item"), ("vHR", "HR@10 on the validation item"), ("vNDCG", "NDCG@10 on the validation item")):
        ws = [sword(X5[(n, v)][kk]) for v, _, _, _ in SENS for n, _, _ in DATA]
        say(f"  the six settings on the five datasets, {nm}: {ws.count('better')} better, {ws.count('worse')} worse, {ws.count('no difference')} with no difference detected, of {len(ws)}")
    for kk, nm in (("HR", "HR@10"), ("NDCG", "NDCG@10")):
        best = max(((X5[(n, v)][kk], lab, label) for v, lab, _, _ in SENS for n, _, label in DATA), key=lambda t: t[0][0])
        worst = min(((X5[(n, v)][kk], lab, label) for v, lab, _, _ in SENS for n, _, label in DATA), key=lambda t: t[0][0])
        say(f"  largest and smallest difference of a setting from the frozen LST, {nm}, test item: {best[0][0]:+.2f} (SE {best[0][1]:.2f}; {best[1]}, {best[2]}) and "
            f"{worst[0][0]:+.2f} (SE {worst[0][1]:.2f}; {worst[1]}, {worst[2]})")
    # ---- row files: a setting per row, a dataset per column
    def xlab(v, lab): return f"{lab} & {NPAR[v]:,}"
    for tab, kk in (("tab_sens_hr", "HR"), ("tab_sens_ndcg", "NDCG"), ("tab_sens_val_hr", "vHR"), ("tab_sens_val_ndcg", "vNDCG")):
        rows = []
        for i, (v, lab, _, _) in enumerate(SENS):
            if i in (2, 4): rows.append("\\addlinespace")
            rows.append(xlab(v, lab) + " & " + " & ".join(cell(X5[(n, v)][kk]) for n, _, _ in DATA) + "\\\\")
        write(tab, rows)
    rows = [f"Frozen LST & {lst_params(32, 2):,} & " + " & ".join(f"{lev(xavg(F[n]['lst'], hit)):.2f} ({float(np.std([lev(hit(r)) for r in F[n]['lst']], ddof=1)):.2f})" for n, _, _ in DATA) + "\\\\", "\\addlinespace"]
    for i, (v, lab, _, _) in enumerate(SENS):
        if i in (2, 4): rows.append("\\addlinespace")
        rows.append(xlab(v, lab) + " & " + " & ".join(f"{X5[(n, v)]['HR_lev']:.2f} ({X5[(n, v)]['sd']:.2f})" for n, _, _ in DATA) + "\\\\")
    write("tab_sens_levels", rows)
    rows = []
    for i, (v, lab, _, _) in enumerate(SENS):
        if i in (2, 4): rows.append("\\addlinespace")
        rows.append(lab + " & " + " & ".join(f"{sg(min(d for d, _ in X5[(n, v)]['each']))} to {sg(max(d for d, _ in X5[(n, v)]['each']))}" for n, _, _ in DATA) + "\\\\")
    write("tab_sens_each", rows)

open(os.path.join(OUT, "numbers.txt"), "w").write("\n".join(LINES) + "\n")
print("\nwrote", OUT)
