#!/usr/bin/env python
"""Checks of the comparison runs with fold seeds 1 to 4 (results/lsr/seeds), as planned in NOTES.md before the runs.

    python exp/check_seed_runs.py [--seeds DIR] [--ledger FILE] [--runlog FILE ...] [--all]

1. Files: which of the expected result files are there (40 of part 1, 60 of part 2, 20 of part 3); the settings
   stored in each file name the lists of its dataset and fold seed and its model or variant; the users and the
   ranks of EASE equal those of the final run.
2. Lists: the log of every rebuilt set of lists equals the log of the lists of the final run of the same fold
   seed, line by line, apart from the times.
3. Training lists: every training log reports the numbers of training lists and of held-out lists of the final
   run of the same fold seed.
4. Feature-MLP: the Feature-MLP that a new run trains on its lists is compared with the Feature-MLP of the final
   run of the same fold seed (users with another rank, difference in HR@10). Where the final run was made on the
   machine of the new runs (CUDA), the ranks must be equal. All new runs of a fold seed must hold the same ranks.
5. Run logs (--runlog, any number of files): every step ended with exit code 0.
6. Ledger (--ledger, default tables/lst/numbers.txt): the numbers of block U are computed again here from the
   result files, in another way than lst_tables.py computes them, and compared.

--all makes a missing result file an error. The program ends with exit code 1 if a check fails. No model is
trained and nothing is written.
"""
import os, re, sys, ast, numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(REPO, "results", "lsr")
def opt(k, d): return os.path.abspath(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
SEEDS = opt("--seeds", os.path.join(RES, "seeds")); LEDGER = opt("--ledger", os.path.join(REPO, "tables", "lst", "numbers.txt"))
RUNLOGS = [os.path.abspath(sys.argv[i + 1]) for i, a in enumerate(sys.argv) if a == "--runlog"]
DATA = [("ml-1m", 1000, "recent", "MovieLens-1M"), ("amazon-beauty", 100, "recent", "Amazon Beauty"), ("pinterest-20", 300, "random", "Pinterest-20"),
        ("gowalla", 30, "random", "Gowalla"), ("yelp2018", 300, "random", "Yelp2018")]
GROUP = {"closest": ("agg", "lgbm"), "others": ("smooth", "prm", "din", "mir")}        # one result file holds these models
VARIANTS = ("plain", "nolinks", "nolist", "nocc")                                    # one result file per variant
PART = {"plain": 1, "closest": 1, "nolinks": 2, "nolist": 2, "nocc": 2, "others": 3}
LABEL = {"smooth": "Score smoothing", "agg": "Link-statistics MLP", "lgbm": "LambdaMART", "prm": "PRM-style", "din": "DIN-style", "mir": "MIR-style",
         "nolinks": "without link tokens", "nocc": "without the attention bias", "nolist": "without attention across the list", "plain": "plain list transformer"}
FAILED = []


def check(ok, msg):
    if not ok: FAILED.append(msg)
    print(("  ok    " if ok else "  FAIL  ") + msg)


def fname(kind, name, s): return os.path.join(SEEDS, (f"{kind}_{name}_s{s}" if kind in GROUP else f"lsr_{kind}_{name}_s{s}"))
def no_times(path): return [re.sub(r";?\s*\d+s$", "", ln.rstrip()) for ln in open(path).read().splitlines() if ln.strip()]
def lists_line(path):
    m = re.search(r"^(\S+): (\d+) training lists \((\d+) held out", open(path).read(), re.M); return m.groups() if m else None   # a warning may come first
def hr10(r): return 100.0 * float((np.asarray(r) < 10).mean())


# ------------------------------------------------------------------ 1 to 4
print(f"runs in {SEEDS}")
have = {k: 0 for k in PART}; FTR = {}
for name, lam, rule, label in DATA:
    for s in range(1, 5):
        tag = f"{name}_lam{lam}_{rule}_s{s}"; final = os.path.join(RES, "final", f"lsr_final_{name}_s{s}")
        Z = np.load(final + ".npz"); dev = ast.literal_eval(str(Z["args"]))["device"]; fin = lists_line(final + ".log")
        there = [k for k in PART if os.path.exists(fname(k, name, s) + ".npz")]
        if not there: continue
        notes = []
        # 2. the lists
        new_l, old_l = os.path.join(SEEDS, f"lists_{name}_s{s}.log"), os.path.join(RES, "final", f"lists_{name}_s{s}.log")
        if os.path.exists(new_l):
            a, b = no_times(new_l), no_times(old_l)
            ok = a == b and len(a) == 8; notes.append(f"list log equal to the final run's in {sum(x == y for x, y in zip(a, b))} of {len(b)} lines")
            if not ok: check(False, f"{tag}: the log of the rebuilt lists differs from the log of the final run")
        else: check(False, f"{tag}: no log of the lists")
        for k in there:
            have[k] += 1; z = np.load(fname(k, name, s) + ".npz"); a = ast.literal_eval(str(z["args"])); grp = k in GROUP
            # 1. settings, users, EASE
            ok = a["tag"] == tag and a["seeds"] == 3 and (set(a["models"].split(",")) == set(GROUP[k]) if grp else a["variant"] == k)
            if not ok: check(False, f"{tag} {k}: the stored settings do not name these lists and this model: {a}")
            e = "EASE" if grp else "ease"
            ok = np.array_equal(z["test_users"], Z["test_users"]) and np.array_equal(z["test_" + e], Z["test_ease"]) and np.array_equal(z["eval_" + e], Z["eval_ease"])
            if not ok: check(False, f"{tag} {k}: users or the ranks of EASE differ from the final run")
            for m in (GROUP[k] if grp else ("lsr",)):
                if z["test_" + m].shape != Z["test_ease"].shape or not np.isfinite(z["test_" + m]).all(): check(False, f"{tag} {k}: ranks of {m} are not complete")
            # 3. numbers of lists in the training log
            got = lists_line(fname(k, name, s) + ".log")
            if got != fin: check(False, f"{tag} {k}: training log reports {got}, the final run {fin}")
            FTR.setdefault((name, s), []).append((k, z["test_FTR" if grp else "test_ftr"]))
        # 4. Feature-MLP
        runs = FTR[(name, s)]; same = all(np.array_equal(r, runs[0][1]) for _, r in runs)
        nd = int((runs[0][1] != Z["test_ftr"]).sum()); dh = hr10(runs[0][1]) - hr10(Z["test_ftr"])
        if not same: check(False, f"{tag}: Feature-MLP has different ranks in the new runs of this fold seed ({[k for k, _ in runs]})")
        if dev == "cuda" and nd: check(False, f"{tag}: Feature-MLP differs from the final run for {nd} users although both ran on CUDA")
        if fin is None: check(False, f"{tag}: the log of the final run does not give its numbers of lists"); continue
        check(True, f"{tag}: {len(there)} result files ({' '.join(there)}); {notes[0] if notes else ''}; lists {fin[1]} + {fin[2]} held out as in the final run; "
                    f"Feature-MLP against the final run (made on {dev}): another rank for {nd} of {len(Z['test_users'])} users, HR@10 {dh:+.2f}")
n1 = have["plain"] + have["closest"]; n2 = have["nolinks"] + have["nolist"] + have["nocc"]; n3 = have["others"]
check(n1 == 40 or "--all" not in sys.argv, f"part 1 (plain list transformer; MLP on link statistics and LambdaMART): {n1} of 40 result files")
check(n2 == 60 or "--all" not in sys.argv, f"part 2 (the three other variants): {n2} of 60 result files")
check(n3 == 20 or "--all" not in sys.argv, f"part 3 (score smoothing, PRM-style, DIN-style, MIR-style): {n3} of 20 result files")

# ------------------------------------------------------------------ 5. run logs
for path in RUNLOGS:
    lines = [ln for ln in open(path).read().splitlines() if re.search(r": exit \d+ ", ln)]
    badl = [ln for ln in lines if not re.search(r": exit 0 ", ln)]
    check(not badl and bool(lines), f"{os.path.basename(path)}: {len(lines)} steps, {len(lines) - len(badl)} with exit code 0" + (f"; first other: {badl[0][:120]}" if badl else ""))

# ------------------------------------------------------------------ 6. the ledger, block U, computed again
def H(r, k=10): return (np.asarray(r, float) < k).astype(float)
def G(r, k=10):
    r = np.asarray(r, float); g = np.zeros(r.shape); m = r < k; g[m] = 1.0 / np.log2(r[m] + 2.0); return g
def paired(x):
    n = x.shape[0]; mu = x.sum() / n; return 100.0 * mu, 100.0 * float(np.sqrt(((x - mu) ** 2).sum() / (n - 1) / n))
def word(d, se): return "tie" if abs(d) < 2 * se else ("win" if d > 0 else "loss")
def close(a, b): return abs(float(a) - float(b)) <= 0.0051


def ranks(m, name):
    """The five fold seeds of a model on the test item, as a matrix (fold seeds by users), or None."""
    grp = [k for k, ms in GROUP.items() if m in ms]; rows = []
    z0 = np.load(os.path.join(RES, "compare", f"baselines_{name}.npz" if grp else f"lsr_{m}_{name}.npz")); rows.append(z0[f"test_{m}" if grp else "test_lsr"])
    for s in range(1, 5):
        p = fname(grp[0] if grp else m, name, s) + ".npz"
        if not os.path.exists(p): return None
        rows.append(np.load(p)[f"test_{m}" if grp else "test_lsr"])
    return np.vstack(rows)


if os.path.exists(LEDGER):
    text = open(LEDGER).read(); i = text.find("\nU. COMPARISON MODELS AND ABLATION VARIANTS ON FIVE FOLD SEEDS")
    if i < 0: print(f"the ledger {LEDGER} has no block U: nothing to compare")
    else:
        blk = text[i + 1:]; nxt = re.search(r"\n[A-Z]\. [A-Z]", blk[3:]); blk = blk[:nxt.start() + 3] if nxt else blk
        PAT = re.compile(r"^    (?P<lab>.+?)\s+HR@10 (?P<hr>[\d.]+) \(sd over the fold seeds (?P<sd>[\d.]+); seeds (?P<seeds>[\d. ]+)\) NDCG@10 (?P<nd>[\d.]+) HR@20 (?P<h20>[\d.]+) "
                         r"NDCG@20 (?P<n20>[\d.]+); LST minus it: HR@10 (?P<dh>[+-][\d.]+) \(SE (?P<sh>[\d.]+), [^)]*?(?P<vh>win|tie|loss)\), NDCG@10 (?P<dn>[+-][\d.]+) \(SE (?P<sn>[\d.]+), "
                         r"[^)]*?(?P<vn>win|tie|loss)\); each fold seed alone, HR@10: (?P<each>.*?); it minus EASE: HR@10 (?P<de>[+-][\d.]+) \(SE (?P<se>[\d.]+), [^)]*?\); "
                         r"it minus Feature-MLP: HR@10 (?P<df>[+-][\d.]+) \(SE (?P<sf>[\d.]+), [^)]*?\), NDCG@10 (?P<dfn>[+-][\d.]+) \(SE (?P<sfn>[\d.]+), [^)]*?\)$")
        compared = wrong = models = 0
        for name, lam, rule, label in DATA:
            a = blk.find(f"\n  {label}\n"); assert a >= 0, label
            b = min([x for x in [blk.find(f"\n  {l}\n", a + 1) for _, _, _, l in DATA] + [blk.find("\n  LST against ", a), len(blk)] if x > a])
            sec = blk[a:b]; lines = {m_.group("lab").strip(): m_ for m_ in (PAT.match(ln) for ln in sec.splitlines()) if m_}
            Zs = [np.load(os.path.join(RES, "final", f"lsr_final_{name}_s{s}.npz")) for s in range(5)]
            lst = np.vstack([z["test_lsr"] for z in Zs]); ftr = np.vstack([z["test_ftr"] for z in Zs]); ease = Zs[0]["test_ease"]
            for m, lab in LABEL.items():
                R = ranks(m, name)
                if R is None:
                    if lab in lines: check(False, f"{label}, {lab}: in the ledger although its runs are not complete")
                    continue
                if lab not in lines: check(False, f"{label}, {lab}: complete but not in block U of the ledger"); continue
                g = lines[lab]; models += 1; per = [hr10(r) for r in R]
                mine = dict(hr=np.mean(per), sd=np.std(per, ddof=1), nd=np.mean([100 * G(r).mean() for r in R]), h20=np.mean([100 * H(r, 20).mean() for r in R]),
                            n20=np.mean([100 * G(r, 20).mean() for r in R]))
                dh, sh = paired(H(lst).mean(0) - H(R).mean(0)); dn, sn = paired(G(lst).mean(0) - G(R).mean(0))
                de, se = paired(H(R).mean(0) - H(ease)); df, sf = paired(H(R).mean(0) - H(ftr).mean(0)); dfn, sfn = paired(G(R).mean(0) - G(ftr).mean(0))
                mine.update(dh=dh, sh=sh, dn=dn, sn=sn, de=de, se=se, df=df, sf=sf, dfn=dfn, sfn=sfn)
                pairs = [(g.group(k), v) for k, v in mine.items()] + list(zip(g.group("seeds").split(), per))
                each = re.findall(r"([+-][\d.]+) \(", g.group("each")); pairs += [(e_, paired(H(lst[s]) - H(R[s]))[0]) for s, e_ in enumerate(each)]
                off = [(a_, round(float(b_), 3)) for a_, b_ in pairs if not close(a_, b_)]
                if len(each) != 5: off.append(("fold seeds alone", len(each)))
                if g.group("vh") != word(dh, sh): off.append(("verdict HR@10", word(dh, sh)))
                if g.group("vn") != word(dn, sn): off.append(("verdict NDCG@10", word(dn, sn)))
                compared += len(pairs) + 2; wrong += len(off)
                if off: check(False, f"{label}, {lab}: the ledger and this program differ: {off}")
        check(wrong == 0 and models > 0, f"block U of the ledger: {models} rows (dataset and model), {compared} values and verdicts computed again, {wrong} differ")
else:
    print(f"no ledger at {LEDGER}: part 6 skipped")

print("\nALL CHECKS PASSED" if not FAILED else f"\n{len(FAILED)} CHECK(S) FAILED")
sys.exit(1 if FAILED else 0)
