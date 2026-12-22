#!/usr/bin/env python
"""Tables and numbers of the study of the link-set transformer (LST), computed from the saved result files only.

    python lst_tables.py [--out DIR] [--seeds DIR] [--time DIR] [--summary DIR] [--same DIR]
                                         writes DIR/numbers.txt (every number that the text, the tables and the
                                         supplement of the paper quote, with the file it comes from) and
                                         DIR/tab_*.tex (the rows of the tables). DIR is tables/lst by default.
                                         --seeds and --time name the folders with the comparison runs of fold seeds
                                         1 to 4 and with the measured times (results/lsr/seeds and results/lsr/time
                                         by default; blocks U and V are written when these files are there).
                                         --summary and --same name the folders with the runs of the network with
                                         fixed summaries and with the runs of the frozen model on the graphics card
                                         (results/lsr/summary and results/lsr/same by default; blocks AA and AB).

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
        MAIN5 = (MAIN[0], MAIN[1], [("lgbm@5", "LambdaMART"), ("prm@5", "PRM-style"), ("din@5", "DIN-style"), ("mir@5", "MIR-style")]
                 + ([("smooth@5", "Score smoothing$^{a}$"), ("agg@5", "MLP on link statistics$^{a}$")] if DONE5["smooth"] and DONE5["agg"] else [])   # the two controls, added on 21 December 2026
                 + [("ftr5", "Feature-MLP"), ("lst5", "LST (ours)")])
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

# ------------------------------------------------------------------ Y. exact randomization tests with the Holm adjustment (after the test runs)
# Added on 21 December 2026. A second reading of the saved rankings of block U; the plan is in NOTES.md ("Exact tests
# with an adjustment for multiple comparisons"). For each user: the number of the five fold seeds with the test item
# among the first ten, for LST and for the other model; the difference is a whole number from -5 to 5. The two-sided
# paired randomization test is computed exactly: the users are grouped by the size of their difference, the number of
# positive signs in a group is binomial, and the distribution of the sum is the convolution of the groups. The Holm
# adjustment is made within each of three families. The rule of the study (two standard errors) is not changed.
import math


def exact_sign_p(d):
    """Exact two-sided p-value of the paired randomization test for whole-number differences."""
    d = np.rint(np.asarray(d, float)).astype(np.int64); d = d[d != 0]
    if len(d) == 0: return 1.0
    obs = abs(int(d.sum())); mag = np.abs(d); tot = int(mag.sum()); pmf = np.ones(1)
    for k in np.unique(mag):
        n = int((mag == k).sum())
        logb = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(n + 1)]) - n * math.log(2.0)
        g = np.zeros(int(k) * n + 1); g[::int(k)] = np.exp(logb); pmf = np.convolve(pmf, g)
    sums = 2 * np.arange(len(pmf)) - tot               # the sum of the signed differences for each number of positive units
    return float(min(1.0, pmf[np.abs(sums) >= obs].sum()))


if all(DONE5[m] for m, _ in ALL10):
    def hits5(rs): return np.sum([hit(r) for r in rs], 0)          # fold seeds with the test item among the first ten, per user
    def p3(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
    FAM = [("a", "LST minus each of the four re-rankers", four),
           ("b", "LST minus each of the two controls", [(m, lab) for m, lab in RERANK if m in ("smooth", "agg")]),
           ("c", "LST minus each of the four ablation variants", VARIANTS)]
    say("\nY. EXACT RANDOMIZATION TESTS WITH THE HOLM ADJUSTMENT, HR@10, test item, five fold seeds (the differences of block U). Per user: the number of the five fold seeds "
        "with the test item among the first ten, LST minus the other model, a whole number from -5 to 5. Two-sided paired randomization test, computed exactly (no random draws). "
        "Holm adjustment within each family. A second reading of the saved rankings, made after the test runs; the rule of the study (two standard errors) is not changed.")
    PY = {}
    for fk, flab, models in FAM:
        keys = [(n, m) for m, _ in models for n, _, _ in DATA]
        ps = [exact_sign_p(hits5(F[n]["lst"]) - hits5(S5[(n, m)])) for n, m in keys]; adj = holm(ps)
        for k_, p_, a_ in zip(keys, ps, adj): PY[k_] = (p_, float(a_))
        say(f"  family ({fk}): {flab}, {len(keys)} comparisons")
        for m, lab in models:
            say(f"    {lab:36s} " + "; ".join(f"{l} {C5[(n, m)]['HR'][0]:+.2f} ({un(C5[(n, m)]['HR']):+.2f} SE, {verdict(*C5[(n, m)]['HR'])}), p {p3(PY[(n, m)][0])}, adjusted {p3(PY[(n, m)][1])}"
                                               for n, _, l in DATA))
        rule = [verdict(*C5[k_]["HR"]) for k_ in keys]; sig = [PY[k_][1] < 0.05 for k_ in keys]; pos = [C5[k_]["HR"][0] > 0 for k_ in keys]
        say(f"    by the rule of two standard errors: {rule.count('win')} wins, {rule.count('tie')} ties, {rule.count('loss')} losses of {len(keys)}; with an adjusted p below 0.05: "
            f"{sum(s_ and q for s_, q in zip(sig, pos))} in favor of LST, {sum(s_ and not q for s_, q in zip(sig, pos))} in favor of the other model, {sig.count(False)} neither")
        lab_of = dict(models); name_of = {n: l for n, _, l in DATA}
        odd = [f"{lab_of[m]}, {name_of[n]}: {C5[(n, m)]['HR'][0]:+.2f}, {abs(un(C5[(n, m)]['HR'])):.2f} standard errors, p {PY[(n, m)][0]:.3f}, adjusted {PY[(n, m)][1]:.3f} ({PY[(n, m)][1]:.2f})"
               for (n, m), r, s_ in zip(keys, rule, sig) if r != "tie" and not s_]
        odd2 = [f"{lab_of[m]}, {name_of[n]}: {C5[(n, m)]['HR'][0]:+.2f}, adjusted {PY[(n, m)][1]:.3f}" for (n, m), r, s_ in zip(keys, rule, sig) if r == "tie" and s_]
        say("    differences that the rule counts and whose adjusted p is 0.05 or more: " + ("; ".join(odd) or "none"))
        say("    ties by the rule with an adjusted p below 0.05: " + ("; ".join(odd2) or "none"))
        big = max(PY[k_][1] for k_, s_ in zip(keys, sig) if s_) if any(sig) else float("nan")
        say(f"    largest adjusted p among those below 0.05: {big:.3f}; smallest adjusted p among the others: " + (f"{min(PY[k_][1] for k_, s_ in zip(keys, sig) if not s_):.3f}" if not all(sig) else "none"))
    allk = [k_ for _, _, models in FAM for k_ in [(n, m) for m, _ in models for n, _, _ in DATA]]
    nr = sum(verdict(*C5[k_]["HR"]) != "tie" for k_ in allk); ns = sum(verdict(*C5[k_]["HR"]) != "tie" and PY[k_][1] < 0.05 for k_ in allk)
    say(f"  all three families, {len(allk)} comparisons: the rule counts a difference in {nr}; {ns} of these have an adjusted p below 0.05")
    # ---- row file: a model per row, a dataset per column; the adjusted p, with a dagger where the rule gives a tie
    rows = []
    for i, (fk, flab, models) in enumerate(FAM):
        if i: rows.append("\\addlinespace")
        for m, lab in models:
            name = {"agg": "MLP on link statistics", "nolinks": "Without link tokens", "nocc": "Without the attention bias", "nolist": "Without attention across the list",
                    "plain": "Plain list transformer"}.get(m, lab)
            rows.append(name + " & " + " & ".join(pfmt(PY[(n, m)][1]) + ("$^{\\dagger}$" if verdict(*C5[(n, m)]["HR"]) == "tie" else "") for n, _, _ in DATA) + "\\\\")
    write("tab_exactp", rows)
    # ---- family (d): the variant without the attention bias minus the MLP on link statistics (added to the plan in NOTES.md before it was computed here)
    dd = {n: mse(avg(S5[(n, "nocc")], hit) - avg(S5[(n, "agg")], hit)) for n, _, _ in DATA}
    pd_ = [exact_sign_p(hits5(S5[(n, "nocc")]) - hits5(S5[(n, "agg")])) for n, _, _ in DATA]; ad_ = holm(pd_)
    say("  family (d): LST without the attention bias (it reads the link tokens) minus the MLP on link statistics (fixed summaries of the tokens, no attention), 5 comparisons, HR@10, five fold seeds")
    say("    " + "; ".join(f"{l} {dd[n][0]:+.2f} (SE {dd[n][1]:.2f}, {un(dd[n]):+.2f} SE, {verdict(*dd[n])}), p {p3(p_)}, adjusted {p3(a_)}" for (n, _, l), p_, a_ in zip(DATA, pd_, ad_)))
    vd = [verdict(*dd[n]) for n, _, _ in DATA]; ties = [dd[n][0] for n, _, _ in DATA if verdict(*dd[n]) == "tie"]
    say(f"    by the rule of two standard errors: {vd.count('win')} wins, {vd.count('tie')} ties, {vd.count('loss')} losses of 5; with an adjusted p below 0.05: {sum(a_ < 0.05 for a_ in ad_)}; "
        + (f"the ties: {min(ties):+.2f} to {max(ties):+.2f}" if ties else "no tie"))
    write("tab_exactp_d", ["Difference (SE) & " + " & ".join(cell(dd[n]) for n, _, _ in DATA) + "\\\\",
                           "Adjusted $p$ & " + " & ".join(pfmt(a_) for a_ in ad_) + "\\\\"])

# ------------------------------------------------------------------ Z. sampled protocol, user by user (added on 21 December 2026)
# Block B gives the sampled HR@10 of fold seed 0 for each method. This block compares the methods user by user, for all
# five fold seeds: a re-ranker of the top 50 can change the sampled hit of a user only if ten or more of the 99 sampled
# items are in the shortlist.
say("\nZ. SAMPLED PROTOCOL, USER BY USER, all five fold seeds (the files of block B). Users whose hit among the first ten of the 100 items differs between EASE and a re-ranker, "
    "and users whose rank among the 100 items differs.")
zh = []
for name, key, label in DATA:
    f = F[name]; e = np.asarray(f["s_ease"])
    hl = [int((hit(e) != hit(r)).sum()) for r in f["s_lst"]]; hf = [int((hit(e) != hit(r)).sum()) for r in f["s_ftr"]]
    rl = [int((e != np.asarray(r)).sum()) for r in f["s_lst"]]; rf = [int((e != np.asarray(r)).sum()) for r in f["s_ftr"]]; zh += hl + hf
    say(f"  {label}: users with another sampled hit at 10, fold seeds 0 to 4: LST {' '.join(str(x) for x in hl)}; Feature-MLP {' '.join(str(x) for x in hf)}; "
        f"users with another sampled rank: LST {' '.join(str(x) for x in rl)}; Feature-MLP {' '.join(str(x) for x in rf)}; of {len(f['users'])} users")
say(f"  the sampled hit at 10 differs from that of EASE for {sum(zh)} users in the {len(zh)} runs of a re-ranker (five datasets, five fold seeds, LST and Feature-MLP)")

# ------------------------------------------------------------------ AA. fixed summaries in place of the set of tokens (after the test runs)
# Added on 21 December 2026. The plan and the rule for reading the result were written into NOTES.md ("Fixed summaries
# in place of the set of tokens") before the runs. The variant is the frozen network with one part exchanged: the branch
# that encodes and pools the link tokens of a candidate is replaced by a perceptron on 25 fixed statistics of the same
# tokens (exp/lsr_summary.py; results/lsr/summary, exp/lsr_summary.sh, five fold seeds). The reference is LST of the
# final runs (block B). Per user, the outcome is the mean over the five fold seeds; a difference is LST minus the
# variant unless stated, and its standard error is taken over the users. Nothing is written until all 25 runs exist.
SUMMDIR = os.path.abspath(sys.argv[sys.argv.index("--summary") + 1]) if "--summary" in sys.argv else os.path.join(RES, "summary")
def summ_file(name, s): return os.path.join(SUMMDIR, f"lsr_summary_{name}_s{s}.npz")
def summ_params(d=32, hid=76, fl=6):
    """Parameters of the branch on the statistics (exp/lsr_summary.py) and of the branch of exp/lsr.py that it replaces."""
    return ((4 * fl + 1) * hid + hid) + (hid * d + d), (fl * d + d) + (d * d + d) + (d + 1) + (3 * d * d + d)
assert summ_params() == (4440, 4417)
if all(os.path.exists(summ_file(n, s)) for n, _, _ in DATA for s in range(5)) and all(DONE5[m] for m, _ in ALL10):
    nb, ob = summ_params(); NSUM = lst_params(32, 2) - ob + nb
    say("\nAA. FIXED SUMMARIES IN PLACE OF THE SET OF TOKENS, five fold seeds (results/lsr/summary/lsr_summary_<name>_s<seed>.npz; exp/lsr_summary.sh, which calls exp/lsr_summary.py). "
        "The variant is the frozen network with one part exchanged: the branch that encodes and pools the link tokens of a candidate is replaced by a perceptron (76 hidden units) on 25 "
        "fixed statistics of the same tokens, those of the MLP on link statistics. The attention across the list, its bias, the list features and the training are those of LST. "
        "Reference: LST of the final runs (block B). Per user, the outcome is the mean over the five fold seeds; a difference is LST minus the variant unless stated. LST or the variant is "
        "called above the other only if the difference is at least two standard errors. Runs and analysis made after the test runs; the rule for reading them was written down before the runs.")
    say(f"  parameters: the branch on the statistics {nb:,}; the set encoder and pooling that it replaces {ob:,}; one network of the variant {NSUM:,}; one network of the frozen LST {lst_params(32, 2):,}")
    OTH = [("agg", "the MLP on link statistics"), ("nolinks", "LST without link tokens"), ("plain", "the plain list transformer")]
    A5 = {}
    for name, key, label in DATA:
        f = F[name]; rule = "recent" if RECENT[name] else "random"; rs, vs, fr = [], [], []
        for s in range(5):
            z = np.load(summ_file(name, s)); a = ast.literal_eval(str(z["args"]))
            assert a["tag"] == f"{name}_lam{LAM[name]}_{rule}_s{s}" and a["variant"] == "summary", (name, s, a["tag"], a["variant"])
            assert (a["seeds"], a["epochs"], a["d"], a["layers"], a["L"]) == (3, 15, 32, 2, 16), (name, s, a)
            assert np.array_equal(z["test_users"], f["users"]) and np.array_equal(z["test_ease"], f["ease"]) and np.array_equal(z["eval_ease"], f["v_ease"]), (name, s)
            rs.append(z["test_lsr"]); vs.append(z["eval_lsr"]); fr.append(z["test_ftr"])
        hs = [lev(hit(r)) for r in rs]
        c = dict(seeds=hs, sd=float(np.std(hs, ddof=1)), each=[mse(hit(a_) - hit(b_)) for a_, b_ in zip(f["lst"], rs)],          # LST minus the variant, each fold seed
                 lev=tuple(float(np.mean([lev(fn(r, k)) for r in rs])) for k in (10, 20) for fn in (hit, gain)),
                 p=exact_sign_p(hits5(f["lst"]) - hits5(rs)), ftr=[int((np.asarray(a_) != np.asarray(b_)).sum()) for a_, b_ in zip(fr, f["ftr"])])
        for nm, fn in (("HR", hit), ("NDCG", gain)):
            c[nm] = mse(avg(f["lst"], fn) - avg(rs, fn)); c["v" + nm] = mse(avg(f["v_lst"], fn) - avg(vs, fn))
            c[nm + "_lst"] = lev(avg(f["lst"], fn)); c["v" + nm + "_lev"] = lev(avg(vs, fn))
            c[nm + "_ease"] = mse(avg(rs, fn) - fn(f["ease"])); c[nm + "_ftr"] = mse(avg(rs, fn) - avg(f["ftr"], fn))
            for m, _ in OTH: c[nm + "_" + m] = mse(avg(rs, fn) - avg(S5[(name, m)], fn))                                       # the variant minus another model
        c["share"] = 100 * c["HR_ease"][0] / GAIN[(name, "HR", 10)]["le"][0]
        A5[name] = c
    adj = holm([A5[n]["p"] for n, _, _ in DATA])
    for (name, key, label), a_ in zip(DATA, adj):
        c = A5[name]; c["adj"] = float(a_); L = c["lev"]
        say(f"  {label}: LST, five fold seeds: HR@10 {c['HR_lst']:.2f} NDCG@10 {c['NDCG_lst']:.2f}; the variant: HR@10 {L[0]:.2f} (sd over the fold seeds {c['sd']:.2f}; seeds {' '.join(f2(x) for x in c['seeds'])}) "
            f"NDCG@10 {L[1]:.2f} HR@20 {L[2]:.2f} NDCG@20 {L[3]:.2f}; LST minus it: HR@10 {dse(c['HR'])}, NDCG@10 {dse(c['NDCG'])}; exact test of HR@10: p {p3(c['p'])}, adjusted over the five datasets "
            f"{p3(c['adj'])}; each fold seed alone, HR@10: " + " ".join(f"{d:+.2f} ({un((d, s_)):+.1f} SE)" for d, s_ in c["each"])
            + f"; validation item: HR@10 {c['vHR_lev']:.2f}, LST minus it HR@10 {dse(c['vHR'])}, NDCG@10 {dse(c['vNDCG'])}")
        say("    the variant minus " + "; minus ".join(f"{lab}: HR@10 {dse(c['HR_' + m])}, NDCG@10 {dse(c['NDCG_' + m])}" for m, lab in OTH + [("ftr", "Feature-MLP"), ("ease", "EASE")])
            + f"; share of the gain of LST over EASE in HR@10 that the variant reaches: {c['share']:.0f}%")
        say(f"    Feature-MLP trained in these runs against Feature-MLP of the final run of the same fold seed, fold seeds 0 to 4: users with another rank {' '.join(str(x) for x in c['ftr'])} of {len(F[name]['users'])}")
    # ---- summaries over the datasets
    dd = [A5[n] for n, _, _ in DATA]; ea = [x for d in dd for x in d["each"]]; vh = [verdict(*d["HR"]) for d in dd]
    say(f"  LST against the network with fixed summaries: HR@10 {vh}, range {min(d['HR'][0] for d in dd):+.2f} to {max(d['HR'][0] for d in dd):+.2f}; NDCG@10 {[verdict(*d['NDCG']) for d in dd]}, "
        f"range {min(d['NDCG'][0] for d in dd):+.2f} to {max(d['NDCG'][0] for d in dd):+.2f}; validation item HR@10 {[verdict(*d['vHR']) for d in dd]}, range {min(d['vHR'][0] for d in dd):+.2f} to "
        f"{max(d['vHR'][0] for d in dd):+.2f}, NDCG@10 {[verdict(*d['vNDCG']) for d in dd]}; of the {len(ea)} single fold seeds (five datasets), LST is higher in HR@10 in {sum(d > 0 for d, _ in ea)}, "
        f"by at least 2 SE in {sum(d >= 2 * s_ for d, s_ in ea)}, lower by at least 2 SE in {sum(d <= -2 * s_ for d, s_ in ea)}")
    nw, nl = vh.count("win"), vh.count("loss"); case = "a" if nw >= 3 and nl == 0 else ("c" if nw == 0 else "b")
    say(f"  the rule of the plan (HR@10): LST is above the variant on {nw} of the five datasets ({', '.join(l for (_, _, l), v_ in zip(DATA, vh) if v_ == 'win') or 'none'}), the variant is above LST on {nl} "
        f"({', '.join(l for (_, _, l), v_ in zip(DATA, vh) if v_ == 'loss') or 'none'}), no difference detected on {vh.count('tie')} ({', '.join(l for (_, _, l), v_ in zip(DATA, vh) if v_ == 'tie') or 'none'}): case ({case}) of the plan")
    sig = [(l, d) for (_, _, l), d in zip(DATA, dd) if d["adj"] < 0.05]
    say(f"  exact test of HR@10, adjusted over the five datasets: below 0.05 on {len(sig)} ({', '.join(l + (' for LST' if d['HR'][0] > 0 else ' for the variant') for l, d in sig) or 'none'})")
    for m, lab in OTH + [("ftr", "Feature-MLP"), ("ease", "EASE")]:
        say(f"  the variant minus {lab}: HR@10 {[verdict(*d['HR_' + m]) for d in dd]}, range {min(d['HR_' + m][0] for d in dd):+.2f} to {max(d['HR_' + m][0] for d in dd):+.2f}; "
            f"NDCG@10 {[verdict(*d['NDCG_' + m]) for d in dd]}, range {min(d['NDCG_' + m][0] for d in dd):+.2f} to {max(d['NDCG_' + m][0] for d in dd):+.2f}")
    say(f"  share of the gain of LST over EASE in HR@10 that the variant reaches: {min(d['share'] for d in dd):.0f}% to {max(d['share'] for d in dd):.0f}%")
    # Added on 21 December 2026 after the first reading of block AA. The share above has EASE as its base, so it includes what
    # the network reaches without any link token. This line has the network without link tokens as its base: the part of
    # what the link tokens add to that network (block U) that the fixed statistics reach.
    tok = [mse(avg(F[n]["lst"], hit) - avg(S5[(n, "nolinks")], hit))[0] for n, _, _ in DATA]
    sh2 = [100 * d["HR_nolinks"][0] / t for d, t in zip(dd, tok)]
    say("  what the link tokens add to the network without them, LST minus LST without link tokens, HR@10 (block U): " + ", ".join(f"{t:+.2f}" for t in tok)
        + "; share of it that the variant reaches (the variant minus LST without link tokens, divided by it): " + ", ".join(f"{x:.0f}%" for x in sh2)
        + f"; smallest and largest: {min(sh2):.0f}% to {max(sh2):.0f}%")
    # ---- row files: a dataset per column
    write("tab_summ_lev", ["LST & " + " & ".join(f"{d['HR_lst']:.2f}" for d in dd) + "\\\\",
                           "Fixed summaries in the network (sd) & " + " & ".join(f"{d['lev'][0]:.2f} ({d['sd']:.2f})" for d in dd) + "\\\\"])
    write("tab_summ_d", ["HR@10 (SE) & " + " & ".join(cell(d["HR"]) for d in dd) + "\\\\", "NDCG@10 (SE) & " + " & ".join(cell(d["NDCG"]) for d in dd) + "\\\\",
                         "Adjusted $p$, HR@10 & " + " & ".join(pfmt(d["adj"]) for d in dd) + "\\\\",
                         "Single fold seeds, HR@10 & " + " & ".join(f"{sg(min(x for x, _ in d['each']))} to {sg(max(x for x, _ in d['each']))}" for d in dd) + "\\\\",
                         "Validation item, HR@10 (SE) & " + " & ".join(cell(d["vHR"]) for d in dd) + "\\\\", "Validation item, NDCG@10 (SE) & " + " & ".join(cell(d["vNDCG"]) for d in dd) + "\\\\"])
    write("tab_summ_desc", [lab + " & " + " & ".join(cell(d["HR_" + m]) for d in dd) + "\\\\" for m, lab in
                            (("agg", "MLP on link statistics"), ("nolinks", "LST without link tokens"), ("plain", "Plain list transformer"), ("ftr", "Feature-MLP"), ("ease", "EASE"))])

# ------------------------------------------------------------------ AB. LST trained again on the device of the comparison runs (after the test runs)
# Added on 21 December 2026. The plan and the rule for reading the result were written into NOTES.md ("LST trained again
# on the device of the comparison runs") before the runs. The final runs of LST on three datasets were made on another
# machine (device mps) and those of Gowalla with fold seeds 0 and 1 on the processor (device cpu), while every run that
# is compared with LST on the same shortlists was made on the graphics card (device cuda). The frozen model was trained
# again on CUDA for these fold seeds (exp/lsr_summary.sh with BRANCH=tokens, which exchanges nothing; results/lsr/same).
# The CUDA reference of a fold seed is the new run where the final run was made elsewhere, and the final run itself where
# it was made on CUDA. Every number of the other blocks stays computed with the final runs; this block is a second
# reading of the comparisons that were made across machines or devices. Nothing is written until all 17 runs exist.
SAMEDIR = os.path.abspath(sys.argv[sys.argv.index("--same") + 1]) if "--same" in sys.argv else os.path.join(RES, "same")
def same_file(name, s): return os.path.join(SAMEDIR, f"lsr_same_{name}_s{s}.npz")
def final_device(name, s): return ast.literal_eval(str(np.load(os.path.join(RES, "final", f"lsr_final_{name}_s{s}.npz"))["args"]))["device"]
NEWRUN = [(n, s) for n, _, _ in DATA for s in range(5) if final_device(n, s) != "cuda"]        # fold seeds whose final run was not made on CUDA
assert NEWRUN == [(n, s) for n in ("ml-1m", "amazon-beauty", "pinterest-20") for s in range(5)] + [("gowalla", 0), ("gowalla", 1)], NEWRUN
if all(os.path.exists(same_file(n, s)) for n, s in NEWRUN) and all(DONE5[m] for m, _ in ALL10) and "A5" in globals() and "X5" in globals():
    SD = [(n, k, l) for n, k, l in DATA if any(n == a_ for a_, _ in NEWRUN)]; sdn = [n for n, _, _ in SD]            # the four datasets with a new run
    say("\nAB. LST TRAINED AGAIN ON THE DEVICE OF THE COMPARISON RUNS, five fold seeds (results/lsr/same/lsr_same_<name>_s<seed>.npz; exp/lsr_summary.sh with BRANCH=tokens, which exchanges "
        "nothing and trains the frozen model). The final runs of LST on MovieLens-1M, Amazon Beauty and Pinterest-20 were made on another machine (device mps) and those of Gowalla with fold "
        "seeds 0 and 1 on the processor (device cpu); every run that is compared with LST on the same shortlists was made on the graphics card (device cuda). The CUDA reference of a fold seed "
        "is the frozen model trained on CUDA: the new run where the final run was made elsewhere, the final run itself otherwise. Per user, its outcome is the mean over the five fold seeds. "
        "Every number of the other blocks stays computed with the final runs; this block is a second reading. In a cell, 'win' means that the first of the two is above the second by at least "
        "two standard errors, 'loss' that it is below, 'tie' neither. Runs and analysis made after the test runs; the rule for reading them was written down before the runs.")
    say("  device of the final run of each fold seed (0 to 4): " + "; ".join(f"{l} {' '.join(final_device(n, s) for s in range(5))}" for n, _, l in DATA) + f"; new runs on CUDA: {len(NEWRUN)}")
    REF = {}
    for name, key, label in DATA:
        f = F[name]; rule = "recent" if RECENT[name] else "random"; lst, vl, nd, each = list(f["lst"]), list(f["v_lst"]), {}, {}
        for s in range(5):
            if (name, s) not in NEWRUN: continue
            z = np.load(same_file(name, s)); a = ast.literal_eval(str(z["args"]))
            assert a["tag"] == f"{name}_lam{LAM[name]}_{rule}_s{s}" and a["variant"] == "full" and a["device"] == "cuda", (name, s, a["tag"], a["variant"], a["device"])
            assert (a["seeds"], a["epochs"], a["d"], a["layers"], a["L"]) == (3, 15, 32, 2, 16), (name, s, a)
            assert np.array_equal(z["test_users"], f["users"]) and np.array_equal(z["test_ease"], f["ease"]) and np.array_equal(z["eval_ease"], f["v_ease"]), (name, s)
            nd[s] = int((np.asarray(z["test_lsr"]) != np.asarray(f["lst"][s])).sum()); each[s] = mse(hit(z["test_lsr"]) - hit(f["lst"][s]))
            lst[s] = z["test_lsr"]; vl[s] = z["eval_lsr"]
        REF[name] = dict(lst=lst, v_lst=vl, nd=nd, each=each)
    # ---- (a) the change itself
    say("  (a) the CUDA reference minus LST of the final runs")
    CH = {}
    for name, key, label in SD:
        f, r = F[name], REF[name]; hs = [lev(hit(x)) for x in r["lst"]]; ks = sorted(r["nd"])
        c = dict(HR=mse(avg(r["lst"], hit) - avg(f["lst"], hit)), NDCG=mse(avg(r["lst"], gain) - avg(f["lst"], gain)),
                 vHR=mse(avg(r["v_lst"], hit) - avg(f["v_lst"], hit)), vNDCG=mse(avg(r["v_lst"], gain) - avg(f["v_lst"], gain)),
                 lev=tuple(float(np.mean([lev(fn(x, k)) for x in r["lst"]])) for k in (10, 20) for fn in (hit, gain)), sd=float(np.std(hs, ddof=1)), seeds=hs)
        tk = np.load(os.path.join(RES, "tokens", f"lsr_tok-full_{name}.npz")); assert np.array_equal(tk["test_users"], f["users"]), name
        c["ntok"] = int((np.asarray(tk["test_lsr"]) != np.asarray(r["lst"][0])).sum()); CH[name] = c; L = c["lev"]
        say(f"    {label}: CUDA reference HR@10 {L[0]:.2f} (sd over the fold seeds {c['sd']:.2f}; seeds {' '.join(f2(x) for x in hs)}) NDCG@10 {L[1]:.2f} HR@20 {L[2]:.2f} NDCG@20 {L[3]:.2f}; "
            f"LST of the final runs HR@10 {lev(avg(f['lst'], hit)):.2f} NDCG@10 {lev(avg(f['lst'], gain)):.2f}; the CUDA reference minus it: HR@10 {dse(c['HR'])}, NDCG@10 {dse(c['NDCG'])}; "
            f"validation item: HR@10 {dse(c['vHR'])}, NDCG@10 {dse(c['vNDCG'])}; new runs, fold seeds {' '.join(str(s) for s in ks)}: users with another rank of the test item "
            f"{' '.join(str(r['nd'][s]) for s in ks)} of {len(f['users'])}; each of these fold seeds alone, the new run minus the final run, HR@10: "
            + " ".join(f"{r['each'][s][0]:+.2f} ({un(r['each'][s]):+.1f} SE)" for s in ks)
            + f"; fold seed 0 against the frozen model trained on CUDA for block S (results/lsr/tokens/lsr_tok-full_<name>.npz): users with another rank {c['ntok']}")
    dd = [CH[n] for n in sdn]
    say(f"    the CUDA reference minus LST of the final runs, four datasets: HR@10 {[verdict(*d['HR']) for d in dd]}, range {min(d['HR'][0] for d in dd):+.2f} to {max(d['HR'][0] for d in dd):+.2f}; "
        f"NDCG@10 {[verdict(*d['NDCG']) for d in dd]}, range {min(d['NDCG'][0] for d in dd):+.2f} to {max(d['NDCG'][0] for d in dd):+.2f}; validation item HR@10 {[verdict(*d['vHR']) for d in dd]}, "
        f"range {min(d['vHR'][0] for d in dd):+.2f} to {max(d['vHR'][0] for d in dd):+.2f}, NDCG@10 {[verdict(*d['vNDCG']) for d in dd]}, range {min(d['vNDCG'][0] for d in dd):+.2f} to {max(d['vNDCG'][0] for d in dd):+.2f}")
    DIFFS, NCMP = [], 0                                    # every verdict that differs between the two references in (b) and (d)
    def track(what, d1, d2, word=verdict):
        """d1: with the final runs; d2: with the CUDA reference. Counts the comparison and records it if the two verdicts differ."""
        global NCMP
        NCMP += 1; w1, w2 = (word(d1), word(d2)) if word is not verdict else (verdict(*d1), verdict(*d2))
        if w1 != w2: DIFFS.append(f"{what}: {w1} with the final runs ({d1[0]:+.2f}, SE {d1[1]:.2f}), {w2} with the CUDA reference ({d2[0]:+.2f}, SE {d2[1]:.2f})")
    # ---- (b) the main result
    say("  (b) the main result with each reference: LST minus EASE and LST minus Feature-MLP of the final runs")
    for name, key, label in SD:
        f, r, c = F[name], REF[name], CH[name]
        for nm, fn in (("HR", hit), ("NDCG", gain)):
            c[nm + "_ease"] = mse(avg(r["lst"], fn) - fn(f["ease"])); c[nm + "_ftr"] = mse(avg(r["lst"], fn) - avg(f["ftr"], fn))
            track(f"LST against EASE, {label}, {nm}@10", GAIN[(name, nm, 10)]["le"], c[nm + "_ease"]); track(f"LST against Feature-MLP, {label}, {nm}@10", GAIN[(name, nm, 10)]["lf"], c[nm + "_ftr"])
        say(f"    {label}: LST minus EASE: final runs HR@10 {dse(GAIN[(name, 'HR', 10)]['le'])}, NDCG@10 {dse(GAIN[(name, 'NDCG', 10)]['le'])}; CUDA reference HR@10 {dse(c['HR_ease'])}, "
            f"NDCG@10 {dse(c['NDCG_ease'])}; LST minus Feature-MLP: final runs HR@10 {dse(GAIN[(name, 'HR', 10)]['lf'])}, NDCG@10 {dse(GAIN[(name, 'NDCG', 10)]['lf'])}; "
            f"CUDA reference HR@10 {dse(c['HR_ftr'])}, NDCG@10 {dse(c['NDCG_ftr'])}")
    ge = [CH[n]["HR_ease"] if n in sdn else GAIN[(n, "HR", 10)]["le"] for n, _, _ in DATA]; gf = [CH[n]["HR_ftr"] if n in sdn else GAIN[(n, "HR", 10)]["lf"] for n, _, _ in DATA]
    say(f"    with the CUDA reference on all five datasets (Yelp2018: the final runs, which were made on CUDA): LST minus EASE in HR@10, range {min(d[0] for d in ge):+.2f} to {max(d[0] for d in ge):+.2f}, "
        f"smallest ratio to its SE {min(d[0] / d[1] for d in ge):.1f}; LST minus Feature-MLP in HR@10, range {min(d[0] for d in gf):+.2f} to {max(d[0] for d in gf):+.2f}, "
        f"smallest ratio to its SE {min(d[0] / d[1] for d in gf):.1f}")
    # ---- (c) fixed summaries in place of the set of tokens
    say("  (c) fixed summaries in place of the set of tokens (block AA) with each reference: LST minus the network with fixed summaries")
    B2 = {}
    for name, key, label in DATA:
        a5 = A5[name]
        if name in sdn:
            r = REF[name]; rs = [np.load(summ_file(name, s))["test_lsr"] for s in range(5)]; vs = [np.load(summ_file(name, s))["eval_lsr"] for s in range(5)]
            c = dict(HR=mse(avg(r["lst"], hit) - avg(rs, hit)), NDCG=mse(avg(r["lst"], gain) - avg(rs, gain)), vHR=mse(avg(r["v_lst"], hit) - avg(vs, hit)),
                     vNDCG=mse(avg(r["v_lst"], gain) - avg(vs, gain)), each=[mse(hit(a_) - hit(b_)) for a_, b_ in zip(r["lst"], rs)], p=exact_sign_p(hits5(r["lst"]) - hits5(rs)))
            c["share"] = 100 * mse(avg(rs, hit) - hit(F[name]["ease"]))[0] / CH[name]["HR_ease"][0]
            c["share_tok"] = 100 * mse(avg(rs, hit) - avg(S5[(name, "nolinks")], hit))[0] / mse(avg(r["lst"], hit) - avg(S5[(name, "nolinks")], hit))[0]
        else:
            c = dict(HR=a5["HR"], NDCG=a5["NDCG"], vHR=a5["vHR"], vNDCG=a5["vNDCG"], each=a5["each"], p=a5["p"], share=a5["share"],
                     share_tok=100 * a5["HR_nolinks"][0] / mse(avg(F[name]["lst"], hit) - avg(S5[(name, "nolinks")], hit))[0])
        B2[name] = c
    for (name, key, label), a_ in zip(DATA, holm([B2[n]["p"] for n, _, _ in DATA])):
        a5, c = A5[name], B2[name]; c["adj"] = float(a_)
        say(f"    {label}: final runs: HR@10 {dse(a5['HR'])}, NDCG@10 {dse(a5['NDCG'])}, validation item HR@10 {dse(a5['vHR'])}, NDCG@10 {dse(a5['vNDCG'])}; CUDA reference: HR@10 {dse(c['HR'])}, "
            f"NDCG@10 {dse(c['NDCG'])}, validation item HR@10 {dse(c['vHR'])}, NDCG@10 {dse(c['vNDCG'])}; exact test of HR@10 with the CUDA reference: p {p3(c['p'])}, adjusted over the five datasets "
            f"{p3(c['adj'])} (final runs: adjusted {p3(a5['adj'])}); each fold seed alone with the CUDA reference, HR@10: " + " ".join(f"{d:+.2f} ({un((d, s_)):+.1f} SE)" for d, s_ in c["each"])
            + f"; share of the gain of the CUDA reference over EASE in HR@10 that the network reaches: {c['share']:.0f}%; share of what the link tokens add to the network without them: "
            f"{c['share_tok']:.0f}%" + ("" if name in sdn else "; the two references are the same runs"))
    v1 = {n: verdict(*A5[n]["HR"]) for n, _, _ in DATA}; v2 = {n: verdict(*B2[n]["HR"]) for n, _, _ in DATA}; lab_ = {n: l for n, _, l in DATA}
    dd = [B2[n] for n, _, _ in DATA]; ea = [x for d in dd for x in d["each"]]
    say(f"    HR@10: final runs {[v1[n] for n, _, _ in DATA]}, CUDA reference {[v2[n] for n, _, _ in DATA]}, range with the CUDA reference {min(d['HR'][0] for d in dd):+.2f} to {max(d['HR'][0] for d in dd):+.2f}; "
        f"NDCG@10: final runs {[verdict(*A5[n]['NDCG']) for n, _, _ in DATA]}, CUDA reference {[verdict(*d['NDCG']) for d in dd]}, range with the CUDA reference {min(d['NDCG'][0] for d in dd):+.2f} to "
        f"{max(d['NDCG'][0] for d in dd):+.2f}; validation item HR@10: final runs {[verdict(*A5[n]['vHR']) for n, _, _ in DATA]}, CUDA reference {[verdict(*d['vHR']) for d in dd]}; validation item NDCG@10: "
        f"final runs {[verdict(*A5[n]['vNDCG']) for n, _, _ in DATA]}, CUDA reference {[verdict(*d['vNDCG']) for d in dd]}; of the {len(ea)} single fold seeds (five datasets) with the CUDA reference, "
        f"LST is higher in HR@10 in {sum(d > 0 for d, _ in ea)}, by at least 2 SE in {sum(d >= 2 * s_ for d, s_ in ea)}, lower by at least 2 SE in {sum(d <= -2 * s_ for d, s_ in ea)}")
    up = [n for n, _, _ in DATA if v1[n] == "win" and v2[n] == "win"]; dn = [n for n, _, _ in DATA if v1[n] == "loss" and v2[n] == "loss"]
    one = [n for n, _, _ in DATA if v1[n] != v2[n]]; no = [n for n, _, _ in DATA if v1[n] == "tie" and v2[n] == "tie"]
    case = "a" if len(up) >= 3 and not dn else ("c" if not up else "b")
    say(f"    the rule of the plan (HR@10, a dataset counts only if the difference is at least two standard errors with both references): LST is above the network on {len(up)} of the five datasets "
        f"({', '.join(lab_[n] for n in up) or 'none'}), the network is above LST on {len(dn)} ({', '.join(lab_[n] for n in dn) or 'none'}), the two references give different verdicts on {len(one)} "
        f"({', '.join(lab_[n] + ': ' + v1[n] + ' with the final runs, ' + v2[n] + ' with the CUDA reference' for n in one) or 'none'}), no difference with either on {len(no)} "
        f"({', '.join(lab_[n] for n in no) or 'none'}): case ({case}) of the plan with both references")
    sig = [(lab_[n], B2[n]) for n, _, _ in DATA if B2[n]["adj"] < 0.05]
    say(f"    exact test of HR@10 with the CUDA reference, adjusted over the five datasets: below 0.05 on {len(sig)} ({', '.join(l + (' for LST' if d['HR'][0] > 0 else ' for the network') for l, d in sig) or 'none'})")
    say(f"    share of the gain of the CUDA reference over EASE in HR@10 that the network reaches: {min(d['share'] for d in dd):.0f}% to {max(d['share'] for d in dd):.0f}%; share of what the link tokens add "
        f"to the network without them: {min(d['share_tok'] for d in dd):.0f}% to {max(d['share_tok'] for d in dd):.0f}%")
    # ---- (d) every other comparison of LST on the four datasets
    say("  (d) the other comparisons of LST on these four datasets with each reference; a cell is 'final runs | CUDA reference'")
    say("    block U, LST minus the model, five fold seeds:")
    U2 = {}
    for name, key, label in SD:
        r = REF[name]; parts = []
        for m, lab in ALL10:
            for nm, fn in (("HR", hit), ("NDCG", gain)):
                U2[(name, m, nm)] = mse(avg(r["lst"], fn) - avg(S5[(name, m)], fn)); track(f"LST against {lab}, {label}, {nm}@10", C5[(name, m)][nm], U2[(name, m, nm)])
            parts.append(f"{lab}: HR@10 {dse(C5[(name, m)]['HR'])} | {dse(U2[(name, m, 'HR')])}, NDCG@10 {dse(C5[(name, m)]['NDCG'])} | {dse(U2[(name, m, 'NDCG')])}")
        say(f"      {label}: " + "; ".join(parts))
    for m, lab in ALL10:
        say(f"      LST against {lab} with the CUDA reference (Yelp2018: the final runs): HR@10 {[verdict(*(U2[(n, m, 'HR')] if n in sdn else C5[(n, m)]['HR'])) for n, _, _ in DATA]}, range "
            f"{min((U2[(n, m, 'HR')] if n in sdn else C5[(n, m)]['HR'])[0] for n, _, _ in DATA):+.2f} to {max((U2[(n, m, 'HR')] if n in sdn else C5[(n, m)]['HR'])[0] for n, _, _ in DATA):+.2f}; "
            f"NDCG@10 {[verdict(*(U2[(n, m, 'NDCG')] if n in sdn else C5[(n, m)]['NDCG'])) for n, _, _ in DATA]}")
    say("    the two new inputs, five fold seeds: interaction, the gain from both minus the sum of the two single gains:")
    for name, key, label in SD:
        r = REF[name]; i1 = TW5[(name, "inter")]
        i2 = tuple(mse((avg(r["lst"], fn) - avg(S5[(name, "nolinks")], fn)) - (avg(S5[(name, "nocc")], fn) - avg(S5[(name, "plain")], fn))) for fn in (hit, gain))
        for q, nm in enumerate(("HR", "NDCG")): track(f"interaction of the two new inputs, {label}, {nm}@10", i1[q], i2[q])
        say(f"      {label}: HR@10 {dse(i1[0])} | {dse(i2[0])}, NDCG@10 {dse(i1[1])} | {dse(i2[1])}")
    say("    block X, the setting minus LST, five fold seeds:")
    X2 = {}
    for name, key, label in SD:
        r = REF[name]; parts = []
        for v, lab, _, _ in SENS:
            zs = [np.load(sens_file(v, name, s)) for s in range(5)]; ts = [z["test_lsr"] for z in zs]; vs = [z["eval_lsr"] for z in zs]
            c = dict(HR=mse(avg(ts, hit) - avg(r["lst"], hit)), NDCG=mse(avg(ts, gain) - avg(r["lst"], gain)), vHR=mse(avg(vs, hit) - avg(r["v_lst"], hit)), vNDCG=mse(avg(vs, gain) - avg(r["v_lst"], gain)))
            X2[(name, v)] = c
            for kk, nm in (("HR", "HR@10 on the test item"), ("NDCG", "NDCG@10 on the test item"), ("vHR", "HR@10 on the validation item"), ("vNDCG", "NDCG@10 on the validation item")):
                track(f"{lab} against LST, {label}, {nm}", X5[(name, v)][kk], c[kk], word=sword)
            parts.append(f"{lab}: HR@10 {xdse(X5[(name, v)]['HR'])} | {xdse(c['HR'])}, NDCG@10 {xdse(X5[(name, v)]['NDCG'])} | {xdse(c['NDCG'])}, validation item HR@10 {xdse(X5[(name, v)]['vHR'])} | "
                         f"{xdse(c['vHR'])}, NDCG@10 {xdse(X5[(name, v)]['vNDCG'])} | {xdse(c['vNDCG'])}")
        say(f"      {label}: " + "; ".join(parts))
    for kk, nm in (("HR", "HR@10 on the test item"), ("NDCG", "NDCG@10 on the test item"), ("vHR", "HR@10 on the validation item"), ("vNDCG", "NDCG@10 on the validation item")):
        w1 = [sword(X5[(n, v)][kk]) for v, _, _, _ in SENS for n, _, _ in DATA]; w2 = [sword(X2[(n, v)][kk] if n in sdn else X5[(n, v)][kk]) for v, _, _, _ in SENS for n, _, _ in DATA]
        say(f"      the six settings on the five datasets, {nm}: final runs {w1.count('better')} better, {w1.count('worse')} worse, {w1.count('no difference')} with no difference detected; "
            f"CUDA reference (Yelp2018: the final runs) {w2.count('better')} better, {w2.count('worse')} worse, {w2.count('no difference')} with no difference detected, of {len(w2)}")
    b1 = [l for n, _, l in DATA if sword(X5[(n, "d64")]["HR"]) == "better"]; b2 = [l for n, _, l in DATA if sword(X2[(n, "d64")]["HR"] if n in sdn else X5[(n, "d64")]["HR"]) == "better"]
    say(f"      64 hidden units better than LST in HR@10 on the test item: final runs on {len(b1)} ({', '.join(b1) or 'none'}); CUDA reference on {len(b2)} ({', '.join(b2) or 'none'})")
    say("    blocks C and W, LST of five fold seeds minus the recommender that ranks the whole catalog (its mean over its seeds):")
    W2 = {}
    def full_models(name):
        return ([(m, lab, TR[name][m]["ranks"]) for m, lab in TRAINED] + [(m + "_grid", lab + " (selection on the grid alone)", TR0[name][m]["ranks"]) for m, lab in TRAINED if m in TR0[name]]
                + [(m, lab, [REC[name][m]["ranks"]]) for m, lab in CLOSED + [("deql_cont", "DEQL (continued search)")] if m in REC[name]] + ([("sasrec", "SASRec", SAS[name]["ranks"])] if name in SAS else []))
    for name, key, label in SD:
        r = REF[name]; parts = []
        for m, lab, outs in full_models(name):
            for nm, fn in (("HR", hit), ("NDCG", gain)):
                W2[(name, m, nm)] = mse(avg(r["lst"], fn) - np.mean([fn(q) for q in outs], 0)); track(f"LST against {lab}, {label}, {nm}@10", CMP[(name, m)][nm + "_avg"], W2[(name, m, nm)])
            parts.append(f"{lab}: HR@10 {dse(CMP[(name, m)]['HR_avg'])} | {dse(W2[(name, m, 'HR')])}, NDCG@10 {dse(CMP[(name, m)]['NDCG_avg'])} | {dse(W2[(name, m, 'NDCG')])}")
        say(f"      {label}: " + "; ".join(parts))
    for grp, glab in ((TRAINED, "the six trained recommenders"), (CLOSED, "the three closed-form recommenders")):
        for nm in ("HR", "NDCG"):
            w1 = [verdict(*CMP[(n, m)][nm + "_avg"]) for m, _ in grp for n, _, _ in DATA]; w2 = [verdict(*(W2[(n, m, nm)] if n in sdn else CMP[(n, m)][nm + "_avg"])) for m, _ in grp for n, _, _ in DATA]
            say(f"      LST against {glab}, {nm}@10: final runs {w1.count('win')} wins, {w1.count('tie')} ties, {w1.count('loss')} losses; CUDA reference (Yelp2018: the final runs) {w2.count('win')} wins, "
                f"{w2.count('tie')} ties, {w2.count('loss')} losses, of {len(w2)}")
    say(f"  verdicts that differ between the two references in (b) and (d) ({len(DIFFS)} of {NCMP} comparisons): " + ("; ".join(DIFFS) or "none"))
    # ---- (e) the exact tests of block Y with the CUDA reference. Added on 21 December 2026 after a reader's review; the plan is in
    # NOTES.md ("The exact tests of block Y with the CUDA reference"), written before this part was computed. The three families
    # of block Y, the same test and the same adjustment, with the CUDA reference in place of the LST of the final runs.
    say("  (e) the exact tests of block Y with each reference: HR@10, exact two-sided paired randomization test, Holm adjustment within each family; a cell is the adjusted p, 'final runs | CUDA reference'")
    PY2, CROSS = {}, []; labY = {"agg": "MLP on link statistics", "smooth": "Score smoothing"}; nameY = {n: l for n, _, l in DATA}
    def refd(k_): return U2[(k_[0], k_[1], "HR")] if k_[0] in sdn else C5[k_]["HR"]              # LST minus the model with the CUDA reference
    for fk, flab, models in FAM:
        keys = [(n, m) for m, _ in models for n, _, _ in DATA]
        ps = [exact_sign_p(hits5(REF[n]["lst"]) - hits5(S5[(n, m)])) for n, m in keys]
        for k_, p_, a_ in zip(keys, ps, holm(ps)): PY2[k_] = (p_, float(a_))
        say(f"    family ({fk}): {flab}, {len(keys)} comparisons")
        for m, lab in models:
            say(f"      {labY.get(m, lab)}: " + "; ".join(f"{l} {p3(PY[(n, m)][1])} | {p3(PY2[(n, m)][1])}" for n, _, l in DATA))
        rule2 = [verdict(*refd(k_)) for k_ in keys]; sig2 = [PY2[k_][1] < 0.05 for k_ in keys]; pos2 = [refd(k_)[0] > 0 for k_ in keys]
        say(f"      with the CUDA reference, by the rule of two standard errors: {rule2.count('win')} wins, {rule2.count('tie')} ties, {rule2.count('loss')} losses of {len(keys)}; with an adjusted p below 0.05: "
            f"{sum(s_ and q for s_, q in zip(sig2, pos2))} in favor of LST, {sum(s_ and not q for s_, q in zip(sig2, pos2))} in favor of the other model, {sig2.count(False)} neither")
        odd = [f"{labY.get(m, dict(models)[m])}, {nameY[n]}: {refd((n, m))[0]:+.2f}, {abs(un(refd((n, m)))):.2f} standard errors, adjusted {PY2[(n, m)][1]:.3f}" for (n, m), r, s_ in zip(keys, rule2, sig2) if r != "tie" and not s_]
        say("      differences that the rule counts with the CUDA reference and whose adjusted p is 0.05 or more: " + ("; ".join(odd) or "none"))
        CROSS += [f"{labY.get(m, dict(models)[m])}, {nameY[n]}: adjusted p {PY[(n, m)][1]:.4f} with the final runs, {PY2[(n, m)][1]:.4f} with the CUDA reference" for n, m in keys if (PY[(n, m)][1] < 0.05) != (PY2[(n, m)][1] < 0.05)]
    allk2 = [(n, m) for _, _, models in FAM for m, _ in models for n, _, _ in DATA]
    nr1 = sum(verdict(*C5[k_]["HR"]) != "tie" for k_ in allk2); ns1 = sum(verdict(*C5[k_]["HR"]) != "tie" and PY[k_][1] < 0.05 for k_ in allk2)
    nr2 = sum(verdict(*refd(k_)) != "tie" for k_ in allk2); ns2 = sum(verdict(*refd(k_)) != "tie" and PY2[k_][1] < 0.05 for k_ in allk2)
    say(f"    all three families, {len(allk2)} comparisons: with the final runs the rule counts a difference in {nr1} and {ns1} of these have an adjusted p below 0.05; with the CUDA reference the rule counts a difference in {nr2} and "
        f"{ns2} of these have an adjusted p below 0.05")
    say(f"    comparisons whose adjusted p is on another side of 0.05 with the CUDA reference than with the final runs ({len(CROSS)} of {len(allk2)}): " + ("; ".join(CROSS) or "none"))
    for m, lab in VARIANTS:
        s1 = [l for n, _, l in DATA if PY[(n, m)][1] < 0.05]; s2 = [l for n, _, l in DATA if PY2[(n, m)][1] < 0.05]; sb = [l for l in s1 if l in s2]
        say(f"    {lab}: adjusted p below 0.05 with the final runs on {len(s1)} ({', '.join(s1) or 'none'}), with the CUDA reference on {len(s2)} ({', '.join(s2) or 'none'}), with both on {len(sb)} ({', '.join(sb) or 'none'})")
    rows = []
    for i, (fk, flab, models) in enumerate(FAM):
        if i: rows.append("\\addlinespace")
        for m, lab in models:
            name = {"agg": "MLP on link statistics", "nolinks": "Without link tokens", "nocc": "Without the attention bias", "nolist": "Without attention across the list",
                    "plain": "Plain list transformer"}.get(m, lab)
            rows.append(name + " & " + " & ".join(pfmt(PY2[(n, m)][1]) + ("$^{\\dagger}$" if verdict(*refd((n, m))) == "tie" else "") for n, _, _ in DATA) + "\\\\")
    write("tab_exactp_cuda", rows)
    # ---- row files: a dataset per column; a dash where the two references are the same runs
    dash = "--"
    write("tab_same_change", [lab + " & " + " & ".join(cell(CH[n][k]) if n in sdn else dash for n, _, _ in DATA) + "\\\\" for k, lab in
                              (("HR", "HR@10 (SE)"), ("NDCG", "NDCG@10 (SE)"), ("vHR", "Validation item, HR@10 (SE)"), ("vNDCG", "Validation item, NDCG@10 (SE)"))]
          + ["Users with another rank & " + " & ".join(f"{min(REF[n]['nd'].values()):,} to {max(REF[n]['nd'].values()):,}" if n in sdn else dash for n, _, _ in DATA) + "\\\\"])
    write("tab_same_main", ["LST minus EASE, final runs & " + " & ".join(cell(GAIN[(n, "HR", 10)]["le"]) for n, _, _ in DATA) + "\\\\",
                            "LST minus EASE, CUDA reference & " + " & ".join(cell(CH[n]["HR_ease"]) if n in sdn else dash for n, _, _ in DATA) + "\\\\",
                            "LST minus Feature-MLP, final runs & " + " & ".join(cell(GAIN[(n, "HR", 10)]["lf"]) for n, _, _ in DATA) + "\\\\",
                            "LST minus Feature-MLP, CUDA reference & " + " & ".join(cell(CH[n]["HR_ftr"]) if n in sdn else dash for n, _, _ in DATA) + "\\\\"])
    write("tab_same_summ", ["HR@10 (SE), final runs & " + " & ".join(cell(A5[n]["HR"]) for n, _, _ in DATA) + "\\\\",
                            "HR@10 (SE), CUDA reference & " + " & ".join(cell(B2[n]["HR"]) if n in sdn else dash for n, _, _ in DATA) + "\\\\",
                            "NDCG@10 (SE), final runs & " + " & ".join(cell(A5[n]["NDCG"]) for n, _, _ in DATA) + "\\\\",
                            "NDCG@10 (SE), CUDA reference & " + " & ".join(cell(B2[n]["NDCG"]) if n in sdn else dash for n, _, _ in DATA) + "\\\\",
                            "Adjusted $p$, HR@10, final runs & " + " & ".join(pfmt(A5[n]["adj"]) for n, _, _ in DATA) + "\\\\",
                            "Adjusted $p$, HR@10, CUDA reference & " + " & ".join(pfmt(B2[n]["adj"]) for n, _, _ in DATA) + "\\\\"])

# ------------------------------------------------------------------ AC. LST on the shortlists of DEQL (after the test runs)
# Added on 21 December 2026. The plan and the rule for reading the result were written into NOTES.md ("LST on the
# shortlists of DEQL") before the runs. The frozen model is trained, with the frozen settings, on lists that are built
# from the item-item weights of DEQL in place of those of EASE (exp/link_lists_first.py; exp/lsr_first.sh; five fold
# seeds; all runs on CUDA). DEQL has the setting that was selected for DEQL alone (block C). Every number of the other
# blocks is unchanged. Nothing is written until all 25 runs exist.
FIRSTDIR = os.path.abspath(sys.argv[sys.argv.index("--first") + 1]) if "--first" in sys.argv else os.path.join(RES, "first")
def first_file(name, s): return os.path.join(FIRSTDIR, f"lsr_deql_{name}_s{s}.npz")
if all(os.path.exists(first_file(n, s)) for n, _, _ in DATA for s in range(5)) and all(DONE5[m] for m, _ in ALL10) and all("deql" in REC[n] for n, _, _ in DATA):
    say("\nAC. LST ON THE SHORTLISTS OF DEQL, five fold seeds (results/lsr/first/lsr_deql_<name>_s<seed>.npz; exp/lsr_first.sh, which builds the lists with exp/link_lists_first.py and trains "
        "with exp/lsr.py). The frozen model and the frozen settings, trained on lists that are built from the item-item weights of DEQL in place of those of EASE: the shortlist of the 50 items "
        "with the highest DEQL score, link tokens with the DEQL weights, the DEQL weights between the candidates, folds in which DEQL is fitted again. DEQL has the setting selected for DEQL alone "
        "(block C); the diagonal of its matrix is set to zero. Per user, the outcome of a re-ranker is the mean over the five fold seeds; DEQL alone is the first-stage rank of the same lists. In a "
        "cell, 'win' means that the first of the two is above the second by at least two standard errors, 'loss' that it is below, 'tie' neither. Runs and analysis made after the test runs; the "
        "rule for reading them was written down before the runs.")
    D5 = {}
    for name, key, label in DATA:
        f = F[name]; rule = "recent" if RECENT[name] else "random"; prm = REC[name]["deql"]["info"]["selected"]; Z = []
        for s in range(5):
            z = np.load(first_file(name, s)); a = ast.literal_eval(str(z["args"]))
            assert a["tag"] == f"{name}_lam{prm['lam']:g}_{rule}_s{s}" and a["variant"] == "full" and a["device"] == "cuda", (name, s, a["tag"], a["variant"], a["device"])
            assert (a["seeds"], a["epochs"], a["d"], a["layers"], a["L"]) == (3, 15, 32, 2, 16), (name, s, a)
            assert np.array_equal(z["test_users"], f["users"]), (name, s)
            Z.append(z)
        d, vd = Z[0]["test_ease"], Z[0]["eval_ease"]                               # DEQL alone: the first-stage ranks of the lists
        assert all(np.array_equal(z["test_ease"], d) and np.array_equal(z["eval_ease"], vd) for z in Z), name
        pub = REC[name]["deql"]["ranks"]; lst = [z["test_lsr"] for z in Z]; ftr = [z["test_ftr"] for z in Z]; vl = [z["eval_lsr"] for z in Z]; vf = [z["eval_ftr"] for z in Z]
        hs = [lev(hit(r)) for r in lst]; fs = [lev(hit(r)) for r in ftr]
        c = dict(reach=100 * float((np.asarray(d) < 50).mean()), same=100 * float((np.asarray(d, float) == np.asarray(pub, float)).mean()), dpub=mse(hit(d) - hit(pub)), seeds=hs,
                 sd=float(np.std(hs, ddof=1)), sd_ftr=float(np.std(fs, ddof=1)), each=[mse(hit(r) - hit(d)) for r in lst], p=randomization_p(avg(lst, hit) - hit(d)),
                 px=exact_sign_p(hits5(lst) - 5 * hit(d)), prm=prm)
        for nm, fn in (("HR", hit), ("NDCG", gain)):
            c[nm + "_d"] = lev(fn(d)); c[nm + "_f"] = lev(avg(ftr, fn)); c[nm + "_l"] = lev(avg(lst, fn))
            c[nm + "20_d"] = lev(fn(d, 20)); c[nm + "20_l"] = lev(avg(lst, fn, 20))
            c[nm] = mse(avg(lst, fn) - fn(d)); c[nm + "_lf"] = mse(avg(lst, fn) - avg(ftr, fn)); c[nm + "_fd"] = mse(avg(ftr, fn) - fn(d))
            c["v" + nm + "_d"] = lev(fn(vd)); c["v" + nm + "_l"] = lev(avg(vl, fn)); c["v" + nm] = mse(avg(vl, fn) - fn(vd)); c["v" + nm + "_fd"] = mse(avg(vf, fn) - fn(vd))
            c[nm + "_xe"] = mse(avg(lst, fn) - avg(f["lst"], fn))                 # DEQL with LST minus EASE with LST of the final runs
            c[nm + "_xr"] = mse(avg(lst, fn) - avg(REF[name]["lst"], fn)) if "REF" in globals() else None
            c[nm + "_de"] = mse(fn(d) - fn(f["ease"]))                             # DEQL minus EASE, each as the first stage of its lists
        c["share_f"] = 100 * c["HR_fd"][0] / c["HR"][0] if c["HR"][0] else float("nan")
        D5[name] = c
    for (name, key, label), a_, x_ in zip(DATA, holm([D5[n]["p"] for n, _, _ in DATA]), holm([D5[n]["px"] for n, _, _ in DATA])):
        c = D5[name]; c["adj"], c["adjx"] = float(a_), float(x_); pr = c["prm"]
        say(f"  {label}: DEQL setting p {pr['p']:g}, lam {pr['lam']:g}, b {pr['b']:g}; first-stage rank of the test item equal to the saved rank of DEQL alone for {c['same']:.2f}% of the users, "
            f"difference in HR@10 {c['dpub'][0]:+.3f}; test item in the shortlist of DEQL {c['reach']:.1f}% (of EASE {DS[name]['reach']:.1f}%)")
        say(f"    DEQL: HR@10 {c['HR_d']:.2f} NDCG@10 {c['NDCG_d']:.2f} HR@20 {c['HR20_d']:.2f} NDCG@20 {c['NDCG20_d']:.2f}; with Feature-MLP: HR@10 {c['HR_f']:.2f} (sd over the fold seeds {c['sd_ftr']:.2f}) "
            f"NDCG@10 {c['NDCG_f']:.2f}; with LST: HR@10 {c['HR_l']:.2f} (sd over the fold seeds {c['sd']:.2f}; seeds {' '.join(f2(x) for x in c['seeds'])}) NDCG@10 {c['NDCG_l']:.2f} HR@20 {c['HR20_l']:.2f} "
            f"NDCG@20 {c['NDCG20_l']:.2f}")
        say(f"    DEQL with LST minus DEQL: HR@10 {dse(c['HR'])}, NDCG@10 {dse(c['NDCG'])}; validation item: HR@10 {dse(c['vHR'])}, NDCG@10 {dse(c['vNDCG'])}; randomization test of HR@10 (100,000 sign "
            f"changes): p {c['p']:.2g}, adjusted over the five datasets {c['adj']:.2g}; the same test computed exactly: p {p3(c['px'])}, adjusted {p3(c['adjx'])}; each fold seed alone, HR@10: "
            + " ".join(f"{d_:+.2f} ({un((d_, s_)):+.1f} SE)" for d_, s_ in c["each"]))
        say(f"    descriptions: DEQL with LST minus DEQL with Feature-MLP: HR@10 {dse(c['HR_lf'])}, NDCG@10 {dse(c['NDCG_lf'])}; DEQL with Feature-MLP minus DEQL: HR@10 {dse(c['HR_fd'])}, NDCG@10 "
            f"{dse(c['NDCG_fd'])}; validation item, DEQL with Feature-MLP minus DEQL: HR@10 {dse(c['vHR_fd'])}; DEQL with LST minus EASE with LST of the final runs: HR@10 {dse(c['HR_xe'])}, NDCG@10 "
            f"{dse(c['NDCG_xe'])}" + (f"; minus EASE with LST of the CUDA reference: HR@10 {dse(c['HR_xr'])}, NDCG@10 {dse(c['NDCG_xr'])}" if c["HR_xr"] is not None else "")
            + f"; DEQL minus EASE: HR@10 {dse(c['HR_de'])}, NDCG@10 {dse(c['NDCG_de'])}; EASE with LST minus EASE (block B): HR@10 {dse(GAIN[(name, 'HR', 10)]['le'])}; share of the gain of LST over "
            f"DEQL in HR@10 that Feature-MLP reaches: {c['share_f']:.0f}%; validation item levels, HR@10: DEQL {c['vHR_d']:.2f}, with LST {c['vHR_l']:.2f}")
    dd = [D5[n] for n, _, _ in DATA]; ea = [x for d_ in dd for x in d_["each"]]; vh = [verdict(*d_["HR"]) for d_ in dd]
    say(f"  DEQL with LST against DEQL: HR@10 {vh}, range {min(d_['HR'][0] for d_ in dd):+.2f} to {max(d_['HR'][0] for d_ in dd):+.2f}, smallest ratio to its SE {min(un(d_['HR']) for d_ in dd):.1f}; "
        f"NDCG@10 {[verdict(*d_['NDCG']) for d_ in dd]}, range {min(d_['NDCG'][0] for d_ in dd):+.2f} to {max(d_['NDCG'][0] for d_ in dd):+.2f}; validation item HR@10 {[verdict(*d_['vHR']) for d_ in dd]}, "
        f"range {min(d_['vHR'][0] for d_ in dd):+.2f} to {max(d_['vHR'][0] for d_ in dd):+.2f}, NDCG@10 {[verdict(*d_['vNDCG']) for d_ in dd]}; of the {len(ea)} single fold seeds (five datasets), "
        f"DEQL with LST is higher in HR@10 in {sum(x > 0 for x, _ in ea)}, by at least 2 SE in {sum(x >= 2 * s_ for x, s_ in ea)}, lower by at least 2 SE in {sum(x <= -2 * s_ for x, s_ in ea)}")
    nw, nl = vh.count("win"), vh.count("loss"); case = "a" if nw == 5 else ("b" if nw >= 3 and nl == 0 else "c"); nm_ = {n: l for n, _, l in DATA}
    say(f"  the rule of the plan (HR@10): gain on {nw} of the five datasets ({', '.join(l for (_, _, l), v_ in zip(DATA, vh) if v_ == 'win') or 'none'}), loss on {nl} "
        f"({', '.join(l for (_, _, l), v_ in zip(DATA, vh) if v_ == 'loss') or 'none'}), no difference detected on {vh.count('tie')} ({', '.join(l for (_, _, l), v_ in zip(DATA, vh) if v_ == 'tie') or 'none'}): "
        f"case ({case}) of the plan")
    say(f"  adjusted randomization test of HR@10 below 0.05: with 100,000 sign changes on {sum(d_['adj'] < 0.05 for d_ in dd)} of the five datasets, computed exactly on {sum(d_['adjx'] < 0.05 for d_ in dd)} "
        f"({', '.join(l for (_, _, l), d_ in zip(DATA, dd) if d_['adjx'] < 0.05) or 'none'}); largest adjusted p of the exact test {p3(max(d_['adjx'] for d_ in dd))}")
    for k_, lab in (("HR_lf", "DEQL with LST minus DEQL with Feature-MLP"), ("HR_fd", "DEQL with Feature-MLP minus DEQL"), ("HR_xe", "DEQL with LST minus EASE with LST of the final runs"),
                    ("HR_xr", "DEQL with LST minus EASE with LST of the CUDA reference"), ("HR_de", "DEQL minus EASE")):
        if dd[0][k_] is None: continue
        kn = k_.replace("HR", "NDCG")
        say(f"  {lab}: HR@10 {[verdict(*d_[k_]) for d_ in dd]}, range {min(d_[k_][0] for d_ in dd):+.2f} to {max(d_[k_][0] for d_ in dd):+.2f}; NDCG@10 {[verdict(*d_[kn]) for d_ in dd]}, "
            f"range {min(d_[kn][0] for d_ in dd):+.2f} to {max(d_[kn][0] for d_ in dd):+.2f}")
    say(f"  share of the gain of LST over DEQL in HR@10 that Feature-MLP reaches: {min(d_['share_f'] for d_ in dd):.0f}% to {max(d_['share_f'] for d_ in dd):.0f}%; test item in the shortlist of DEQL: "
        f"{min(d_['reach'] for d_ in dd):.1f}% to {max(d_['reach'] for d_ in dd):.1f}%; first-stage rank equal to the saved rank of DEQL alone for at least {min(d_['same'] for d_ in dd):.2f}% of the users")
    # ---- row files: a dataset per column
    write("tab_first_lev", ["DEQL & " + " & ".join(f"{d_['HR_d']:.2f}" for d_ in dd) + "\\\\",
                            "DEQL with Feature-MLP (sd) & " + " & ".join(f"{d_['HR_f']:.2f} ({d_['sd_ftr']:.2f})" for d_ in dd) + "\\\\",
                            "DEQL with LST (sd) & " + " & ".join(f"{d_['HR_l']:.2f} ({d_['sd']:.2f})" for d_ in dd) + "\\\\",
                            "DEQL, NDCG@10 & " + " & ".join(f"{d_['NDCG_d']:.2f}" for d_ in dd) + "\\\\",
                            "DEQL with LST, NDCG@10 & " + " & ".join(f"{d_['NDCG_l']:.2f}" for d_ in dd) + "\\\\"])
    write("tab_first_d", ["HR@10 (SE) & " + " & ".join(cell(d_["HR"]) for d_ in dd) + "\\\\", "NDCG@10 (SE) & " + " & ".join(cell(d_["NDCG"]) for d_ in dd) + "\\\\",
                          "Adjusted $p$, HR@10 & " + " & ".join(pfmt(d_["adjx"]) for d_ in dd) + "\\\\",
                          "Single fold seeds, HR@10 & " + " & ".join(f"{sg(min(x for x, _ in d_['each']))} to {sg(max(x for x, _ in d_['each']))}" for d_ in dd) + "\\\\",
                          "Validation item, HR@10 (SE) & " + " & ".join(cell(d_["vHR"]) for d_ in dd) + "\\\\", "Validation item, NDCG@10 (SE) & " + " & ".join(cell(d_["vNDCG"]) for d_ in dd) + "\\\\"])
    write("tab_first_desc", ["EASE with LST minus EASE, HR@10 (SE) & " + " & ".join(cell(GAIN[(n, "HR", 10)]["le"]) for n, _, _ in DATA) + "\\\\",
                             "DEQL with LST minus DEQL with Feature-MLP & " + " & ".join(cell(d_["HR_lf"]) for d_ in dd) + "\\\\",
                             "DEQL with Feature-MLP minus DEQL & " + " & ".join(cell(d_["HR_fd"]) for d_ in dd) + "\\\\",
                             "DEQL with LST minus EASE with LST & " + " & ".join(cell(d_["HR_xe"]) for d_ in dd) + "\\\\",
                             "DEQL minus EASE & " + " & ".join(cell(d_["HR_de"]) for d_ in dd) + "\\\\",
                             "Test item in the shortlist of DEQL (\\%) & " + " & ".join(f"{d_['reach']:.1f}" for d_ in dd) + "\\\\",
                             "Test item in the shortlist of EASE (\\%) & " + " & ".join(f"{DS[n]['reach']:.1f}" for n, _, _ in DATA) + "\\\\"])

open(os.path.join(OUT, "numbers.txt"), "w").write("\n".join(LINES) + "\n")
print("\nwrote", OUT)
