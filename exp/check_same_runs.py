#!/usr/bin/env python
"""Checks of the runs of the frozen model on the graphics card (results/lsr/same), as planned in NOTES.md before
the runs ("LST trained again on the device of the comparison runs").

    python exp/check_same_runs.py [--same DIR] [--ledger FILE] [--runlog FILE] [--all]

1. Devices: the fold seeds whose final run was not made on CUDA, read from the result files of the final runs, are
   the 17 of the plan.
2. Files: which of the 17 result files are there; each stores the variant "full", the device "cuda" and the frozen
   settings; the users and the ranks of EASE equal those of the final run of the same fold seed.
3. Logs: every log reports the numbers of training lists and of held-out lists of the final run of the same fold
   seed, the variant, 32 hidden units and 2 blocks, three trained networks and the end of the run. The log of the
   frozen class does not print its number of parameters; it is counted on the class itself (22,170).
4. Feature-MLP: the Feature-MLP that a run trains on its lists has, for every user, the ranks of the Feature-MLP in
   the run of the network with fixed summaries of the same dataset and fold seed (same machine, same lists).
5. Run log (--runlog, once per file): the check with the frozen model passed before the runs, and every step ended
   with exit code 0.
6. Ledger (--ledger, default tables/lst/numbers.txt): the numbers of block AB are computed again here from the
   result files, in another way than lst_tables.py computes them, and compared.

--all makes a missing result file or log an error. The program ends with exit code 1 if a check fails. No model is
trained and nothing is written.
"""
import os, re, sys, ast, numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(REPO, "results", "lsr")
def opt(k, d): return os.path.abspath(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
SAME = opt("--same", os.path.join(RES, "same")); LEDGER = opt("--ledger", os.path.join(REPO, "tables", "lst", "numbers.txt"))
RUNLOGS = [os.path.abspath(sys.argv[i + 1]) for i, a in enumerate(sys.argv) if a == "--runlog"]; ALL = "--all" in sys.argv
DATA = [("ml-1m", 1000, "recent", "MovieLens-1M", "ml"), ("amazon-beauty", 100, "recent", "Amazon Beauty", "bty"), ("pinterest-20", 300, "random", "Pinterest-20", "pin"),
        ("gowalla", 30, "random", "Gowalla", "gow"), ("yelp2018", 300, "random", "Yelp2018", "yelp")]
FROZEN = dict(d=32, layers=2, L=16, seeds=3, epochs=15, lr=0.002, wd=0.01, drop=0.1, bs=256, variant="full", device="cuda", part="eval,test")
PLAN = [(n, s) for n in ("ml-1m", "amazon-beauty", "pinterest-20") for s in range(5)] + [("gowalla", 0), ("gowalla", 1)]
FAILED = []


def check(ok, msg):
    if not ok: FAILED.append(msg)
    print(("  ok    " if ok else "  FAIL  ") + msg)


CACHE = {}
def npz(path):
    if path not in CACHE: CACHE[path] = np.load(path)
    return CACHE[path]
def fz(name, s): return npz(os.path.join(RES, "final", f"lsr_final_{name}_s{s}.npz"))
def args_of(z): return ast.literal_eval(str(z["args"]))
def fname(name, s): return os.path.join(SAME, f"lsr_same_{name}_s{s}")
def lists_line(text):
    m = re.search(r"^(\S+): (\d+) training lists \((\d+) held out[^;]*; variant (\w+); d (\d+); layers (\d+)", text, re.M); return m.groups() if m else None


# ---------------------------------------------------------------- 1. devices of the final runs
print(f"runs in {SAME}")
NEW = [(n, s) for n, _, _, _, _ in DATA for s in range(5) if args_of(fz(n, s))["device"] != "cuda"]
check(NEW == PLAN, f"fold seeds whose final run was not made on CUDA: {len(NEW)}, the {len(PLAN)} of the plan" + ("" if NEW == PLAN else f" EXPECTED; found {NEW}"))

# ---------------------------------------------------------------- 2 to 4. files, logs, Feature-MLP
have = 0
for name, lam, rule, label, _ in DATA:
    for s in range(5):
        if (name, s) not in PLAN: continue
        f = fname(name, s); tag = f"{name}_lam{lam}_{rule}_s{s}"
        if not (os.path.exists(f + ".npz") and os.path.exists(f + ".log")):
            check(not ALL, f"{tag}: result file or log missing"); continue
        have += 1; z = npz(f + ".npz"); a = args_of(z); Z = fz(name, s); notes = []
        if a["tag"] != tag: notes.append(f"the stored tag is {a['tag']}")
        notes += [f"{k} is {a.get(k)!r}, not {v!r}" for k, v in FROZEN.items() if a.get(k) != v]
        for k in ("test_users", "eval_users", "test_ease", "eval_ease", "test_ease_samp", "eval_ease_samp"):
            if not (k in z.files and np.array_equal(z[k], Z[k])): notes.append(f"{k} differs from the final run")
        text = open(f + ".log").read(); ll = lists_line(text); fl = lists_line(open(os.path.join(RES, "final", f"lsr_final_{name}_s{s}.log")).read())
        if ll is None or fl is None: notes.append("the line with the training lists is missing in a log")
        else:
            if ll[0] != tag or ll[1:3] != fl[1:3]: notes.append(f"the log reports {ll[1]} training lists ({ll[2]} held out); the final run {fl[1]} ({fl[2]})")
            if ll[3:] != ("full", "32", "2"): notes.append(f"the log reports variant {ll[3]}, d {ll[4]}, layers {ll[5]}")
        if "branch tokens: nothing is exchanged" not in text: notes.append("the log does not say that the frozen model is trained")
        if len(re.findall(r"^  network seed \d: best epoch", text, re.M)) != 3: notes.append("the log does not report three trained networks")
        if not re.search(r"^done \d+s", text, re.M): notes.append("the log does not report the end of the run")
        q = os.path.join(RES, "summary", f"lsr_summary_{name}_s{s}.npz")
        if not os.path.exists(q): notes.append("no run of the network with fixed summaries to compare Feature-MLP with")
        else:
            nf = [int((z[k] != npz(q)[k]).sum()) for k in ("test_ftr", "eval_ftr")]
            if any(nf): notes.append(f"Feature-MLP differs from that of the run with fixed summaries for {nf[0]} users on the test item and {nf[1]} on the validation item")
        check(not notes, f"{tag}: result file and log; Feature-MLP equal to that of the run with fixed summaries" + ("" if not notes else ": " + "; ".join(notes)))
check(have == len(PLAN) or not ALL, f"result files: {have} of {len(PLAN)}")

# ---------------------------------------------------------------- 5. the log of the launcher
for f in RUNLOGS:
    text = open(f).read(); lines = [ln for ln in text.splitlines() if re.search(r": exit \d+ ", ln)]
    bad = [ln for ln in lines if not re.search(r": exit 0 ", ln)]; passed = "check with the frozen model passed: 14 arrays compared: ALL IDENTICAL" in text
    check(passed and not bad and len(lines) == len(PLAN), f"{os.path.basename(f)}: the check with the frozen model before the runs " + ("passed" if passed else "DID NOT PASS")
          + f"; {len(lines)} steps, {len(lines) - len(bad)} with exit code 0" + ("" if not bad else ": " + "; ".join(bad[:3])))

# ---------------------------------------------------------------- 6. block AB of the ledger, computed again
def H(r, k=10): return (np.asarray(r, float) < k).astype(float)
def G(r, k=10):
    r = np.asarray(r, float); g = np.zeros(r.shape); m = r < k; g[m] = 1.0 / np.log2(r[m] + 2.0); return g
def paired(x):
    n = x.shape[0]; mu = x.sum() / n; return 100.0 * mu, 100.0 * float(np.sqrt(((x - mu) ** 2).sum() / (n - 1) / n))
def word(d, se): return "tie" if abs(d) < 2 * se else ("win" if d > 0 else "loss")
def sword(d, se): return "no difference" if abs(d) < 2 * se else ("better" if d > 0 else "worse")
def close(a, b, tol=0.0051): return abs(float(a) - float(b)) <= tol
def p3(p): return "<0.001" if p < 0.001 else f"{p:.3f}"


def exact_p(d):
    """Exact two-sided paired randomization test for whole-number differences: the distribution of the sum under random
    signs, built by multiplying the polynomials of the users (one polynomial per size of difference, by repeated squaring)."""
    d = np.asarray(d).astype(int); obs = abs(int(d.sum())); a = np.abs(d[d != 0]); span = int(a.sum())
    if span == 0: return 1.0
    dist = np.ones(1)
    for size in np.unique(a):
        base = np.zeros(2 * size + 1); base[0] = base[-1] = 0.5; k = int((a == size).sum()); part = np.ones(1)
        while k:
            if k & 1: part = np.convolve(part, base)
            base = np.convolve(base, base); k >>= 1
        dist = np.convolve(dist, part)
    sums = np.arange(-span, span + 1); return float(min(1.0, dist[np.abs(sums) >= obs].sum()))


def holm(ps):
    order = np.argsort(ps); out = np.zeros(len(ps)); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j]); out[j] = min(1.0, run)
    return out


RR = {"agg": "closest", "lgbm": "closest", "smooth": "others", "prm": "others", "din": "others", "mir": "others"}
ALL10 = [("smooth", "Score smoothing"), ("agg", "Link-statistics MLP"), ("lgbm", "LambdaMART"), ("prm", "PRM-style"), ("din", "DIN-style"), ("mir", "MIR-style"),
         ("nolinks", "without link tokens"), ("nocc", "without the attention bias"), ("nolist", "without attention across the list"), ("plain", "plain list transformer")]
SENS = [("d16", "16 hidden units"), ("d64", "64 hidden units"), ("b1", "1 block"), ("b3", "3 blocks"), ("t8", "8 link tokens"), ("t32", "32 link tokens")]
def stack(name, key, ref):
    """Five fold seeds of the frozen model: the final runs, or the CUDA reference (the new run where the final run was made elsewhere)."""
    return np.vstack([(npz(fname(name, s) + ".npz") if ref and (name, s) in NEW else fz(name, s))[key] for s in range(5)])
def model5(name, m):
    """Ranks of the test item under a model of block U, fold seeds 0 to 4."""
    if m in RR: return np.vstack([npz(os.path.join(RES, "compare", f"baselines_{name}.npz"))[f"test_{m}"]] + [npz(os.path.join(RES, "seeds", f"{RR[m]}_{name}_s{s}.npz"))[f"test_{m}"] for s in range(1, 5)])
    return np.vstack([npz(os.path.join(RES, "compare", f"lsr_{m}_{name}.npz"))["test_lsr"]] + [npz(os.path.join(RES, "seeds", f"lsr_{m}_{name}_s{s}.npz"))["test_lsr"] for s in range(1, 5)])
def other5(folder, stem, name, key): return np.vstack([npz(os.path.join(RES, folder, f"{stem}_{name}_s{s}.npz"))[key] for s in range(5)])
def full_models(name, key):
    """The recommenders that rank the whole catalog, in the order of the ledger: (label, ranks of its seeds)."""
    sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "exp"))
    import trained_runs
    sel = trained_runs.selected()[key]; out = []; grid = []
    for m, lab in (("mf", "MF"), ("neumf", "NeuMF"), ("lgn", "LightGCN"), ("sgl", "SGL"), ("simgcl", "SimGCL"), ("xsimgcl", "XSimGCL")):
        out.append((lab, np.vstack([np.load(f)["rank_full"] for f in sel[m]["files"]])))
        if sel[m]["changed"]: grid.append((lab + " (selection on the grid alone)", np.vstack([np.load(f)["rank_full"] for f in sel[m]["original"]["files"]])))
    out += grid
    for m, lab in (("turbocf", "Turbo-CF"), ("edlae", "EDLAE"), ("deql", "DEQL"), ("deql_cont", "DEQL (continued search)")):
        f = os.path.join(RES, "recent", f"{m}_{name}.npz")
        if os.path.exists(f) and os.path.exists(f[:-4] + ".json"): out.append((lab, np.load(f)["test_ranks"][None, :]))
    f = os.path.join(RES, "sasrec", f"sasrec_{name}.npz")
    if os.path.exists(f):
        z = np.load(f); out.append(("SASRec", np.vstack([z[k] for k in sorted(z.files) if k.startswith("test_s")])))
    return out


D = r"([+-]\d+\.\d+) \(SE (\d+\.\d+), ([+-]\d+\.\d+) SE, (win|tie|loss|better|worse|no difference)\)"
E = r"([+-]\d+\.\d+) \(([+-]\d+\.\d+) SE\)"
if os.path.exists(LEDGER) and have == len(PLAN) and NEW == PLAN:
    text = open(LEDGER).read(); i = text.find("\nAB. LST TRAINED AGAIN ON THE DEVICE OF THE COMPARISON RUNS")
    if i < 0: check(not ALL, f"the ledger {LEDGER} has no block AB")
    else:
        blk = text[i + 1:]; j = re.search(r"\n[A-Z]+\. [A-Z]", blk[5:]); blk = blk[:j.start() + 5] if j else blk
        lines = blk.splitlines(); compared = wrong = 0

        def cmp(label, what, pairs):
            """pairs: (name, value in the ledger, value computed here, tolerance or None for an exact match)."""
            global compared, wrong
            off = [(w_, a_, (round(float(b_), 3) if t_ is not None else b_)) for w_, a_, b_, t_ in pairs if (a_ != b_ if t_ is None else not close(a_, b_, t_))]
            compared += len(pairs); wrong += len(off)
            if off: check(False, f"{label}, {what}: the ledger and this program differ: {off[:6]}")

        def cmp_cells(label, what, got, mine, wf=word):
            """got: the cells of a ledger line in order; mine: the (difference, standard error) pairs computed here, in the same order."""
            global compared, wrong
            if len(got) != len(mine): compared += 1; wrong += 1; check(False, f"{label}, {what}: {len(got)} cells in the ledger, {len(mine)} computed here"); return
            pairs = []
            for q, ((d_, s_, u_, w_), (md, ms)) in enumerate(zip(got, mine)):
                pairs += [(f"cell {q}", d_, md, 0.0051), (f"cell {q} SE", s_, ms, 0.0051), (f"cell {q} in SE", u_, md / ms if ms > 0 else 0.0, 0.051), (f"cell {q} verdict", w_, wf(md, ms), None)]
            cmp(label, what, pairs)

        def after(header, start):
            """The line that starts with `start` in the part of the block that follows the line `header`."""
            k = [n for n, ln in enumerate(lines) if ln.startswith(header)]
            if len(k) != 1: return None
            ind = len(header) - len(header.lstrip())                      # the part ends at the next line that is not indented more than its header
            for ln in lines[k[0] + 1:]:
                if len(ln) - len(ln.lstrip()) <= ind: break
                if ln.startswith(start): return ln
            return None
        def line(start):
            ks = [ln for ln in lines if ln.startswith(start)]; return ks[0] if len(ks) == 1 else None
        def lists(ln): return [ast.literal_eval("[" + x + "]") for x in re.findall(r"\[([^\]]*)\]", ln)]
        def ranges(ln): return [(float(a_), float(b_)) for a_, b_ in re.findall(r"range (?:with the CUDA reference )?([+-]\d+\.\d+) to ([+-]\d+\.\d+)", ln)]

        SD = [d for d in DATA if any(d[0] == n for n, _ in NEW)]; sdn = [d[0] for d in SD]; got = {}; diffs = []; ncmp = 0; whole = False
        def track(what, d1, d2, wf=word):
            global ncmp
            ncmp += 1; w1, w2 = wf(*d1), wf(*d2)
            if w1 != w2: diffs.append((what, w1, d1, w2, d2))
        # ---- the line with the devices
        ln = line("  device of the final run of each fold seed (0 to 4):")
        mine = "; ".join(f"{label} {' '.join(args_of(fz(name, s))['device'] for s in range(5))}" for name, _, _, label, _ in DATA) + f"; new runs on CUDA: {len(NEW)}"
        cmp("all datasets", "devices", [("devices of the final runs", ln and ln.split(": ", 1)[1], mine, None)])
        # ---- (a) and (b): one pass over the four datasets
        for name, lam, rule, label, key in SD:
            Lf, Lr, Vf, Vr = stack(name, "test_lsr", False), stack(name, "test_lsr", True), stack(name, "eval_lsr", False), stack(name, "eval_lsr", True)
            ease = fz(name, 0)["test_ease"]; ftr = stack(name, "test_ftr", False); g = dict(label=label, Lf=Lf, Lr=Lr, Vf=Vf, Vr=Vr, ease=ease, ftr=ftr); got[name] = g
            ln = after("  (a) the CUDA reference minus LST of the final runs", f"    {label}: CUDA reference HR@10")
            m = ln and re.search(r"CUDA reference HR@10 ([\d.]+) \(sd over the fold seeds ([\d.]+); seeds ([\d. ]+)\) NDCG@10 ([\d.]+) HR@20 ([\d.]+) NDCG@20 ([\d.]+); LST of the final runs HR@10 ([\d.]+) NDCG@10 ([\d.]+);", ln)
            um = ln and re.search(r"new runs, fold seeds ([\d ]+): users with another rank of the test item ([\d ]+) of (\d+); each of these fold seeds alone, the new run minus the final run, HR@10: (.*?); fold seed 0 against", ln)
            tm = ln and re.search(r"users with another rank (\d+)$", ln)
            if not (m and um and tm and len(re.findall(D, ln)) == 4): check(False, f"{label}: the line of part (a) of block AB does not have the expected form"); continue
            per = [100.0 * float(H(r).mean()) for r in Lr]; ks = [s for n_, s in NEW if n_ == name]
            cmp(label, "part (a), levels", [("HR@10", m.group(1), np.mean(per), 0.0051), ("sd", m.group(2), np.std(per, ddof=1), 0.0051), ("NDCG@10", m.group(4), np.mean([100 * G(r).mean() for r in Lr]), 0.0051),
                                            ("HR@20", m.group(5), np.mean([100 * H(r, 20).mean() for r in Lr]), 0.0051), ("NDCG@20", m.group(6), np.mean([100 * G(r, 20).mean() for r in Lr]), 0.0051),
                                            ("final HR@10", m.group(7), 100 * H(Lf).mean(), 0.0051), ("final NDCG@10", m.group(8), 100 * G(Lf).mean(), 0.0051)]
                + [(f"fold seed {q}", a_, b_, 0.0051) for q, (a_, b_) in enumerate(zip(m.group(3).split(), per))] if len(m.group(3).split()) == 5 else [("number of fold seeds", len(m.group(3).split()), 5, None)])
            g["a"] = [paired(H(Lr).mean(0) - H(Lf).mean(0)), paired(G(Lr).mean(0) - G(Lf).mean(0)), paired(H(Vr).mean(0) - H(Vf).mean(0)), paired(G(Vr).mean(0) - G(Vf).mean(0))]
            cmp_cells(label, "part (a), the CUDA reference minus the final runs", re.findall(D, ln), g["a"])
            each = re.findall(E, um.group(4)); tok = np.load(os.path.join(RES, "tokens", f"lsr_tok-full_{name}.npz"))["test_lsr"]
            cmp(label, "part (a), new runs", [("fold seeds", [int(x) for x in um.group(1).split()], ks, None), ("users with another rank", [int(x) for x in um.group(2).split()], [int((Lr[s] != Lf[s]).sum()) for s in ks], None),
                                              ("users", int(um.group(3)), int(Lf.shape[1]), None), ("number of single fold seeds", len(each), len(ks), None),
                                              ("fold seed 0 against block S, users with another rank", int(tm.group(1)), int((tok != Lr[0]).sum()), None)]
                + [x for (d_, u_), s in zip(each, ks) for x in ((f"fold seed {s} alone", d_, paired(H(Lr[s]) - H(Lf[s]))[0], 0.0051), (f"fold seed {s} alone in SE", u_, (lambda t: t[0] / t[1] if t[1] > 0 else 0.0)(paired(H(Lr[s]) - H(Lf[s]))), 0.051))])
            # (b)
            ln = after("  (b) the main result with each reference", f"    {label}: LST minus EASE: final runs HR@10")
            g["b"] = [paired(H(Lf).mean(0) - H(ease)), paired(G(Lf).mean(0) - G(ease)), paired(H(Lr).mean(0) - H(ease)), paired(G(Lr).mean(0) - G(ease)),
                      paired(H(Lf).mean(0) - H(ftr).mean(0)), paired(G(Lf).mean(0) - G(ftr).mean(0)), paired(H(Lr).mean(0) - H(ftr).mean(0)), paired(G(Lr).mean(0) - G(ftr).mean(0))]
            if not ln: check(False, f"{label}: the line of part (b) of block AB is missing"); continue
            cmp_cells(label, "part (b)", re.findall(D, ln), g["b"])
            for q, nm in enumerate(("HR", "NDCG")):
                track(f"LST against EASE, {label}, {nm}@10", g["b"][q], g["b"][2 + q]); track(f"LST against Feature-MLP, {label}, {nm}@10", g["b"][4 + q], g["b"][6 + q])
        if len(got) == len(SD) and all("b" in g for g in got.values()):
            ln = line("    the CUDA reference minus LST of the final runs, four datasets:")
            if not (ln and len(lists(ln)) == 4 and len(ranges(ln)) == 4): check(False, "block AB: the summary line of part (a) does not have the expected form")
            else:
                pairs = []
                for q, nm in enumerate(("HR@10", "NDCG@10", "validation HR@10", "validation NDCG@10")):
                    o = [got[n]["a"][q] for n in sdn]
                    pairs += [(f"verdicts, {nm}", lists(ln)[q], [word(*x) for x in o], None), (f"smallest, {nm}", ranges(ln)[q][0], min(x[0] for x in o), 0.0051), (f"largest, {nm}", ranges(ln)[q][1], max(x[0] for x in o), 0.0051)]
                cmp("four datasets", "part (a), summary", pairs)
            # the main result on all five datasets with the CUDA reference
            ln = line("    with the CUDA reference on all five datasets"); rm = ln and re.search(r"LST minus EASE in HR@10, range ([+-]\d+\.\d+) to ([+-]\d+\.\d+), smallest ratio to its SE (-?\d+\.\d+); "
                                                                                                  r"LST minus Feature-MLP in HR@10, range ([+-]\d+\.\d+) to ([+-]\d+\.\d+), smallest ratio to its SE (-?\d+\.\d+)$", ln)
            if not rm: check(False, "block AB: the summary line of part (b) does not have the expected form")
            else:
                ge, gf = [], []
                for name, _, _, _, _ in DATA:
                    Lr = stack(name, "test_lsr", True); ge.append(paired(H(Lr).mean(0) - H(fz(name, 0)["test_ease"]))); gf.append(paired(H(Lr).mean(0) - H(stack(name, "test_ftr", False)).mean(0)))
                cmp("all datasets", "part (b), summary", [("EASE, smallest", rm.group(1), min(x[0] for x in ge), 0.0051), ("EASE, largest", rm.group(2), max(x[0] for x in ge), 0.0051),
                                                          ("EASE, smallest ratio", rm.group(3), min(x[0] / x[1] for x in ge), 0.051), ("Feature-MLP, smallest", rm.group(4), min(x[0] for x in gf), 0.0051),
                                                          ("Feature-MLP, largest", rm.group(5), max(x[0] for x in gf), 0.0051), ("Feature-MLP, smallest ratio", rm.group(6), min(x[0] / x[1] for x in gf), 0.051)])
            # ---- (c) fixed summaries
            C = {}
            for name, lam, rule, label, key in DATA:
                R = other5("summary", "lsr_summary", name, "test_lsr"); Vv = other5("summary", "lsr_summary", name, "eval_lsr"); nl = model5(name, "nolinks"); ease = fz(name, 0)["test_ease"]; c = dict(label=label)
                for tagr, ref in (("f", False), ("r", True)):
                    L5, V5 = stack(name, "test_lsr", ref), stack(name, "eval_lsr", ref)
                    c[tagr] = [paired(H(L5).mean(0) - H(R).mean(0)), paired(G(L5).mean(0) - G(R).mean(0)), paired(H(V5).mean(0) - H(Vv).mean(0)), paired(G(V5).mean(0) - G(Vv).mean(0))]
                    c[tagr + "p"] = exact_p(H(L5).sum(0) - H(R).sum(0)); c[tagr + "each"] = [paired(H(L5[s]) - H(R[s])) for s in range(5)]
                    c[tagr + "share"] = 100.0 * (H(R).mean() - H(ease).mean()) / (H(L5).mean() - H(ease).mean())
                    c[tagr + "tok"] = 100.0 * paired(H(R).mean(0) - H(nl).mean(0))[0] / paired(H(L5).mean(0) - H(nl).mean(0))[0]
                C[name] = c
            adjf, adjr = holm([C[n]["fp"] for n, _, _, _, _ in DATA]), holm([C[n]["rp"] for n, _, _, _, _ in DATA]); okc = True
            for (name, lam, rule, label, key), af, ar in zip(DATA, adjf, adjr):
                c = C[name]; c["fadj"], c["radj"] = af, ar
                ln = after("  (c) fixed summaries in place of the set of tokens (block AA) with each reference", f"    {label}: final runs: HR@10")
                pm = ln and re.search(r"exact test of HR@10 with the CUDA reference: p (<?[\d.]+), adjusted over the five datasets (<?[\d.]+) \(final runs: adjusted (<?[\d.]+)\); each fold seed alone with the CUDA reference, HR@10: (.*?); "
                                      r"share of the gain of the CUDA reference over EASE in HR@10 that the network reaches: (-?\d+)%; share of what the link tokens add to the network without them: (-?\d+)%(; the two references are the same runs)?$", ln)
                if not pm: okc = False; check(False, f"{label}: the line of part (c) of block AB does not have the expected form"); continue
                cmp_cells(label, "part (c)", re.findall(D, ln), c["f"] + c["r"]); each = re.findall(E, pm.group(4))
                cmp(label, "part (c), tests and shares", [("p", pm.group(1), p3(c["rp"]), None), ("adjusted p", pm.group(2), p3(ar), None), ("adjusted p of the final runs", pm.group(3), p3(af), None),
                                                          ("number of single fold seeds", len(each), 5, None), ("share over EASE", pm.group(5), c["rshare"], 0.51), ("share of the tokens", pm.group(6), c["rtok"], 0.51),
                                                          ("same runs", pm.group(7) is not None, name not in sdn, None)]
                    + [x for (d_, u_), t in zip(each, c["reach"]) for x in (("a fold seed alone", d_, t[0], 0.0051), ("a fold seed alone in SE", u_, t[0] / t[1] if t[1] > 0 else 0.0, 0.051))])
            if okc:
                ns = [d[0] for d in DATA]; lab = {d[0]: d[3] for d in DATA}; v1 = {n: word(*C[n]["f"][0]) for n in ns}; v2 = {n: word(*C[n]["r"][0]) for n in ns}
                ln = line("    HR@10: final runs ["); cm = ln and re.search(r"of the (\d+) single fold seeds \(five datasets\) with the CUDA reference, LST is higher in HR@10 in (\d+), by at least 2 SE in (\d+), lower by at least 2 SE in (\d+)$", ln)
                if not (ln and cm and len(lists(ln)) == 8 and len(ranges(ln)) == 2): check(False, "block AB: the summary line of part (c) does not have the expected form")
                else:
                    ea = [x for n in ns for x in C[n]["reach"]]; pairs = []
                    for q in range(4):
                        pairs += [(f"verdicts of the final runs, measure {q}", lists(ln)[2 * q], [word(*C[n]["f"][q]) for n in ns], None), (f"verdicts with the CUDA reference, measure {q}", lists(ln)[2 * q + 1], [word(*C[n]["r"][q]) for n in ns], None)]
                    for q in range(2): pairs += [(f"smallest, measure {q}", ranges(ln)[q][0], min(C[n]["r"][q][0] for n in ns), 0.0051), (f"largest, measure {q}", ranges(ln)[q][1], max(C[n]["r"][q][0] for n in ns), 0.0051)]
                    pairs += [("single fold seeds", int(cm.group(1)), len(ea), None), ("LST higher", int(cm.group(2)), sum(d > 0 for d, _ in ea), None), ("higher by 2 SE", int(cm.group(3)), sum(d >= 2 * s_ for d, s_ in ea), None),
                              ("lower by 2 SE", int(cm.group(4)), sum(d <= -2 * s_ for d, s_ in ea), None)]
                    cmp("all datasets", "part (c), summary", pairs)
                up = [n for n in ns if v1[n] == "win" and v2[n] == "win"]; dn = [n for n in ns if v1[n] == "loss" and v2[n] == "loss"]; one = [n for n in ns if v1[n] != v2[n]]; no = [n for n in ns if v1[n] == "tie" and v2[n] == "tie"]
                case = "a" if len(up) >= 3 and not dn else ("c" if not up else "b")
                mine = (f"LST is above the network on {len(up)} of the five datasets ({', '.join(lab[n] for n in up) or 'none'}), the network is above LST on {len(dn)} ({', '.join(lab[n] for n in dn) or 'none'}), "
                        f"the two references give different verdicts on {len(one)} ({', '.join(lab[n] + ': ' + v1[n] + ' with the final runs, ' + v2[n] + ' with the CUDA reference' for n in one) or 'none'}), "
                        f"no difference with either on {len(no)} ({', '.join(lab[n] for n in no) or 'none'}): case ({case}) of the plan with both references")
                ln = line("    the rule of the plan (HR@10, a dataset counts only if the difference is at least two standard errors with both references):")
                cmp("all datasets", "part (c), the rule of the plan", [("the outcome by the rule", ln and ln.split("): ", 1)[1], mine, None)])
                sig = [lab[n] + (" for LST" if C[n]["r"][0][0] > 0 else " for the network") for n, a_ in zip(ns, adjr) if a_ < 0.05]
                ln = line("    exact test of HR@10 with the CUDA reference, adjusted over the five datasets:"); am = ln and re.search(r"below 0\.05 on (\d) \(([^)]*)\)$", ln)
                if not am: check(False, "block AB: the line of the adjusted test does not have the expected form")
                else: cmp("all datasets", "part (c), adjusted test", [("datasets below 0.05", int(am.group(1)), len(sig), None), ("their names", am.group(2), ", ".join(sig) or "none", None)])
                ln = line("    share of the gain of the CUDA reference over EASE in HR@10 that the network reaches:"); hm = ln and re.search(r"reaches: (-?\d+)% to (-?\d+)%; share of what the link tokens add to the network without them: (-?\d+)% to (-?\d+)%$", ln)
                if not hm: check(False, "block AB: the line of the shares does not have the expected form")
                else: cmp("all datasets", "part (c), shares", [("smallest share over EASE", hm.group(1), min(C[n]["rshare"] for n in ns), 0.51), ("largest share over EASE", hm.group(2), max(C[n]["rshare"] for n in ns), 0.51),
                                                               ("smallest share of the tokens", hm.group(3), min(C[n]["rtok"] for n in ns), 0.51), ("largest share of the tokens", hm.group(4), max(C[n]["rtok"] for n in ns), 0.51)])
            # ---- (d) block U
            U = {}
            for name, lam, rule, label, key in SD:
                g = got[name]; mine = []
                for m, lab_ in ALL10:
                    M5 = model5(name, m)
                    for nm, fn in (("HR", H), ("NDCG", G)):
                        d1, d2 = paired(fn(g["Lf"]).mean(0) - fn(M5).mean(0)), paired(fn(g["Lr"]).mean(0) - fn(M5).mean(0)); U[(name, m, nm)] = (d1, d2); mine += [d1, d2]; track(f"LST against {lab_}, {label}, {nm}@10", d1, d2)
                ln = after("    block U, LST minus the model, five fold seeds:", f"      {label}: ")
                if not ln: check(False, f"{label}: the line of block U in block AB is missing"); continue
                cmp_cells(label, "part (d), block U", re.findall(D, ln), mine)
            for m, lab_ in ALL10:
                ln = line(f"      LST against {lab_} with the CUDA reference (Yelp2018: the final runs): HR@10")
                if not (ln and len(lists(ln)) == 2 and len(ranges(ln)) == 1): check(False, f"block AB: the summary line of {lab_} does not have the expected form"); continue
                o = {nm: [U[(n, m, nm)][1] if n in sdn else paired(fn(stack(n, "test_lsr", False)).mean(0) - fn(model5(n, m)).mean(0)) for n, _, _, _, _ in DATA] for nm, fn in (("HR", H), ("NDCG", G))}
                cmp("all datasets", f"part (d), LST against {lab_}", [("verdicts, HR@10", lists(ln)[0], [word(*x) for x in o["HR"]], None), ("smallest", ranges(ln)[0][0], min(x[0] for x in o["HR"]), 0.0051),
                                                                     ("largest", ranges(ln)[0][1], max(x[0] for x in o["HR"]), 0.0051), ("verdicts, NDCG@10", lists(ln)[1], [word(*x) for x in o["NDCG"]], None)])
            # ---- (d) interaction of the two new inputs
            for name, lam, rule, label, key in SD:
                g = got[name]; nl, nc, pl = model5(name, "nolinks"), model5(name, "nocc"), model5(name, "plain"); mine = []
                for nm, fn in (("HR", H), ("NDCG", G)):
                    d1 = paired((fn(g["Lf"]).mean(0) - fn(nl).mean(0)) - (fn(nc).mean(0) - fn(pl).mean(0))); d2 = paired((fn(g["Lr"]).mean(0) - fn(nl).mean(0)) - (fn(nc).mean(0) - fn(pl).mean(0)))
                    mine += [d1, d2]; track(f"interaction of the two new inputs, {label}, {nm}@10", d1, d2)
                ln = after("    the two new inputs, five fold seeds: interaction, the gain from both minus the sum of the two single gains:", f"      {label}: ")
                if not ln: check(False, f"{label}: the line of the interaction in block AB is missing"); continue
                cmp_cells(label, "part (d), interaction", re.findall(D, ln), mine)
            # ---- (d) block X
            X = {}; LONG = (("HR@10 on the test item", H, "test"), ("NDCG@10 on the test item", G, "test"), ("HR@10 on the validation item", H, "eval"), ("NDCG@10 on the validation item", G, "eval"))
            for name, lam, rule, label, key in DATA:
                for v, lab_ in SENS:
                    T5, E5 = other5("sens", f"lsr_{v}", name, "test_lsr"), other5("sens", f"lsr_{v}", name, "eval_lsr")
                    for nmlong, fn, part in LONG:
                        S5_, f5, r5 = (T5, stack(name, "test_lsr", False), stack(name, "test_lsr", True)) if part == "test" else (E5, stack(name, "eval_lsr", False), stack(name, "eval_lsr", True))
                        X[(name, v, nmlong)] = (paired(fn(S5_).mean(0) - fn(f5).mean(0)), paired(fn(S5_).mean(0) - fn(r5).mean(0)))
            for name, lam, rule, label, key in SD:
                mine = []
                for v, lab_ in SENS:
                    for nmlong, fn, part in LONG:
                        d1, d2 = X[(name, v, nmlong)]; mine += [d1, d2]; track(f"{lab_} against LST, {label}, {nmlong}", d1, d2, wf=sword)
                ln = after("    block X, the setting minus LST, five fold seeds:", f"      {label}: ")
                if not ln: check(False, f"{label}: the line of block X in block AB is missing"); continue
                cmp_cells(label, "part (d), block X", re.findall(D, ln), mine, wf=sword)
            for nmlong, fn, part in LONG:
                ln = line(f"      the six settings on the five datasets, {nmlong}:")
                cm = ln and re.search(r"final runs (\d+) better, (\d+) worse, (\d+) with no difference detected; CUDA reference \(Yelp2018: the final runs\) (\d+) better, (\d+) worse, (\d+) with no difference detected, of (\d+)$", ln)
                if not cm: check(False, f"block AB: the line of the counts of block X, {nmlong}, does not have the expected form"); continue
                w1 = [sword(*X[(n, v, nmlong)][0]) for v, _ in SENS for n, _, _, _, _ in DATA]; w2 = [sword(*X[(n, v, nmlong)][1]) for v, _ in SENS for n, _, _, _, _ in DATA]
                cmp("all datasets", f"part (d), counts of block X, {nmlong}", [(k_, int(a_), b_, None) for k_, a_, b_ in zip(("final better", "final worse", "final no difference", "CUDA better", "CUDA worse", "CUDA no difference", "cases"),
                    cm.groups(), (w1.count("better"), w1.count("worse"), w1.count("no difference"), w2.count("better"), w2.count("worse"), w2.count("no difference"), len(w2)))])
            ln = line("      64 hidden units better than LST in HR@10 on the test item:")
            b1 = [d[3] for d in DATA if sword(*X[(d[0], "d64", LONG[0][0])][0]) == "better"]; b2 = [d[3] for d in DATA if sword(*X[(d[0], "d64", LONG[0][0])][1]) == "better"]
            cmp("all datasets", "part (d), 64 hidden units", [("datasets", ln and ln.split(": ", 1)[1], f"final runs on {len(b1)} ({', '.join(b1) or 'none'}); CUDA reference on {len(b2)} ({', '.join(b2) or 'none'})", None)])
            # ---- (d) recommenders that rank the whole catalog
            W = {}
            for name, lam, rule, label, key in DATA:
                for lab_, ranks in full_models(name, key):
                    for nm, fn in (("HR", H), ("NDCG", G)):
                        c = fn(ranks).mean(0); W[(name, lab_, nm)] = (paired(fn(stack(name, "test_lsr", False)).mean(0) - c), paired(fn(stack(name, "test_lsr", True)).mean(0) - c))
            for name, lam, rule, label, key in SD:
                mine = []
                for lab_, _ in full_models(name, key):
                    for nm in ("HR", "NDCG"):
                        d1, d2 = W[(name, lab_, nm)]; mine += [d1, d2]; track(f"LST against {lab_}, {label}, {nm}@10", d1, d2)
                ln = after("    blocks C and W, LST of five fold seeds minus the recommender that ranks the whole catalog (its mean over its seeds):", f"      {label}: ")
                if not ln: check(False, f"{label}: the line of blocks C and W in block AB is missing"); continue
                cmp_cells(label, "part (d), blocks C and W", re.findall(D, ln), mine)
            for grp, glab in ((("MF", "NeuMF", "LightGCN", "SGL", "SimGCL", "XSimGCL"), "the six trained recommenders"), (("Turbo-CF", "EDLAE", "DEQL"), "the three closed-form recommenders")):
                for nm in ("HR", "NDCG"):
                    ln = line(f"      LST against {glab}, {nm}@10:")
                    cm = ln and re.search(r"final runs (\d+) wins, (\d+) ties, (\d+) losses; CUDA reference \(Yelp2018: the final runs\) (\d+) wins, (\d+) ties, (\d+) losses, of (\d+)$", ln)
                    if not cm: check(False, f"block AB: the line of the counts of {glab}, {nm}@10, does not have the expected form"); continue
                    w1 = [word(*W[(d[0], m, nm)][0]) for m in grp for d in DATA]; w2 = [word(*W[(d[0], m, nm)][1]) for m in grp for d in DATA]
                    cmp("all datasets", f"part (d), counts of {glab}, {nm}@10", [(k_, int(a_), b_, None) for k_, a_, b_ in zip(("final wins", "final ties", "final losses", "CUDA wins", "CUDA ties", "CUDA losses", "comparisons"),
                        cm.groups(), (w1.count("win"), w1.count("tie"), w1.count("loss"), w2.count("win"), w2.count("tie"), w2.count("loss"), len(w2)))])
            # ---- the verdicts that differ
            ln = line("  verdicts that differ between the two references in (b) and (d)"); hm = ln and re.match(r"  verdicts that differ between the two references in \(b\) and \(d\) \((\d+) of (\d+) comparisons\): (.*)$", ln)
            if not hm: check(False, "block AB: the line of the verdicts that differ does not have the expected form")
            else:
                ent = [] if hm.group(3) == "none" else re.findall(r"(.*?): ([a-z ]+) with the final runs \(([+-]\d+\.\d+), SE (\d+\.\d+)\), ([a-z ]+) with the CUDA reference \(([+-]\d+\.\d+), SE (\d+\.\d+)\)(?:; |$)", hm.group(3))
                pairs = [("number of verdicts that differ", int(hm.group(1)), len(diffs), None), ("number of comparisons", int(hm.group(2)), ncmp, None), ("entries listed", len(ent), len(diffs), None)]
                for (w_, a1, d1, s1, a2, d2, s2), (what, w1, x1, w2, x2) in zip(ent, diffs):
                    pairs += [("comparison", w_, what, None), ("verdict with the final runs", a1, w1, None), ("verdict with the CUDA reference", a2, w2, None), ("difference, final runs", d1, x1[0], 0.0051), ("its SE", s1, x1[1], 0.0051),
                              ("difference, CUDA reference", d2, x2[0], 0.0051), ("its SE", s2, x2[1], 0.0051)]
                cmp("all datasets", "the verdicts that differ between the two references", pairs); whole = True
            # ---- (e) the exact tests of block Y with each reference
            FAM = [("a", [("lgbm", "LambdaMART"), ("prm", "PRM-style"), ("din", "DIN-style"), ("mir", "MIR-style")]), ("b", [("smooth", "Score smoothing"), ("agg", "MLP on link statistics")]),
                   ("c", [("nolinks", "without link tokens"), ("nocc", "without the attention bias"), ("nolist", "without attention across the list"), ("plain", "plain list transformer")])]
            ns = [d[0] for d in DATA]; lab = {d[0]: d[3] for d in DATA}; P1, P2, DR, cross, okE = {}, {}, {}, [], True
            for fk, models in FAM:
                keys = [(n, m) for m, _ in models for n in ns]; p1, p2 = [], []
                for n, m in keys:
                    M5 = model5(n, m); Lf, Lr = stack(n, "test_lsr", False), stack(n, "test_lsr", True)
                    p1.append(exact_p(H(Lf).sum(0) - H(M5).sum(0))); p2.append(exact_p(H(Lr).sum(0) - H(M5).sum(0))); DR[(n, m)] = (paired(H(Lf).mean(0) - H(M5).mean(0)), paired(H(Lr).mean(0) - H(M5).mean(0)))
                for k_, a_, b_ in zip(keys, holm(p1), holm(p2)): P1[k_], P2[k_] = float(a_), float(b_)
                for m, lab_ in models:
                    ln = after("  (e) the exact tests of block Y with each reference", f"      {lab_}: ")
                    cells = ln and re.findall(r"(?:; |: )([A-Za-z0-9-]+(?: [A-Za-z0-9-]+)?) (<?[\d.]+) \| (<?[\d.]+)", ln)
                    if not (cells and len(cells) == 5): okE = False; check(False, f"block AB, part (e): the line of {lab_} does not have the expected form"); continue
                    cmp(lab_, "part (e), adjusted p", [x for (dn, a1, a2), n in zip(cells, ns) for x in (("dataset", dn, lab[n], None), (f"{lab[n]}, final runs", a1, p3(P1[(n, m)]), None), (f"{lab[n]}, CUDA reference", a2, p3(P2[(n, m)]), None))])
                lns = [l_ for l_ in lines if l_.startswith("      with the CUDA reference, by the rule of two standard errors:")]; q = [f for f, _ in FAM].index(fk)
                cm = len(lns) == len(FAM) and re.search(r"errors: (\d+) wins, (\d+) ties, (\d+) losses of (\d+); with an adjusted p below 0\.05: (\d+) in favor of LST, (\d+) in favor of the other model, (\d+) neither$", lns[q])
                if not cm: okE = False; check(False, f"block AB, part (e): the line of the counts of family ({fk}) does not have the expected form"); continue
                r2 = [word(*DR[k_][1]) for k_ in keys]; s2 = [P2[k_] < 0.05 for k_ in keys]; pos = [DR[k_][1][0] > 0 for k_ in keys]
                cmp(f"family ({fk})", "part (e), counts", [(w_, int(a_), b_, None) for w_, a_, b_ in zip(("wins", "ties", "losses", "comparisons", "for LST", "for the other model", "neither"), cm.groups(),
                    (r2.count("win"), r2.count("tie"), r2.count("loss"), len(keys), sum(a_ and b_ for a_, b_ in zip(s2, pos)), sum(a_ and not b_ for a_, b_ in zip(s2, pos)), s2.count(False)))])
                cross += [(dict(models)[m], lab[n], P1[(n, m)], P2[(n, m)]) for n, m in keys if (P1[(n, m)] < 0.05) != (P2[(n, m)] < 0.05)]
            allk = [(n, m) for _, models in FAM for m, _ in models for n in ns]
            ln = line("    all three families, 50 comparisons: with the final runs the rule counts a difference in")
            cm = ln and re.search(r"difference in (\d+) and (\d+) of these have an adjusted p below 0\.05; with the CUDA reference the rule counts a difference in (\d+) and (\d+) of these have an adjusted p below 0\.05$", ln)
            if not cm: okE = False; check(False, "block AB, part (e): the line of all three families does not have the expected form")
            else: cmp("all families", "part (e), totals", [(w_, int(a_), b_, None) for w_, a_, b_ in zip(("differences by the rule, final runs", "of these below 0.05", "differences by the rule, CUDA reference", "of these below 0.05"), cm.groups(),
                      (sum(word(*DR[k_][0]) != "tie" for k_ in allk), sum(word(*DR[k_][0]) != "tie" and P1[k_] < 0.05 for k_ in allk), sum(word(*DR[k_][1]) != "tie" for k_ in allk), sum(word(*DR[k_][1]) != "tie" and P2[k_] < 0.05 for k_ in allk)))])
            ln = line("    comparisons whose adjusted p is on another side of 0.05 with the CUDA reference than with the final runs")
            hm = ln and re.match(r"    comparisons whose adjusted p is on another side of 0\.05 with the CUDA reference than with the final runs \((\d+) of (\d+)\): (.*)$", ln)
            if not hm: okE = False; check(False, "block AB, part (e): the line of the comparisons that cross 0.05 does not have the expected form")
            else:
                ent = [] if hm.group(3) == "none" else re.findall(r"(.*?), ([A-Za-z0-9-]+(?: [A-Za-z0-9-]+)?): adjusted p (\d\.\d+) with the final runs, (\d\.\d+) with the CUDA reference(?:; |$)", hm.group(3))
                pairs = [("number that cross", int(hm.group(1)), len(cross), None), ("comparisons", int(hm.group(2)), len(allk), None), ("entries listed", len(ent), len(cross), None)]
                for (m_, n_, a1, a2), (lm, ln_, x1, x2) in zip(ent, cross): pairs += [("model", m_, lm, None), ("dataset", n_, ln_, None), ("adjusted p, final runs", a1, x1, 0.000051), ("adjusted p, CUDA reference", a2, x2, 0.000051)]
                cmp("all families", "part (e), the comparisons that cross 0.05", pairs)
            for m, lab_ in FAM[2][1]:
                ln = line(f"    {lab_}: adjusted p below 0.05 with the final runs on"); s1 = [lab[n] for n in ns if P1[(n, m)] < 0.05]; s2 = [lab[n] for n in ns if P2[(n, m)] < 0.05]; sb = [x for x in s1 if x in s2]
                mine = f"{len(s1)} ({', '.join(s1) or 'none'}), with the CUDA reference on {len(s2)} ({', '.join(s2) or 'none'}), with both on {len(sb)} ({', '.join(sb) or 'none'})"
                cmp(lab_, "part (e), datasets below 0.05", [("datasets", ln and ln.split("with the final runs on ", 1)[1], mine, None)])
            whole = whole and okE
        check(wrong == 0 and whole and len(got) == len(SD), f"block AB of the ledger: {len(got)} datasets with new runs, {compared} values and verdicts computed again, {wrong} differ"
              + ("" if whole else "; NOT EVERY PART OF THE BLOCK WAS COMPARED"))
        try:
            sys.path.insert(0, os.path.join(REPO, "exp")); sys.path.insert(0, REPO)
            import lsr_summary as S                                       # it loads exp/lsr.py first
            n = sum(p.numel() for p in S.L.LSR(11, 6, 4, 32, 4, 2).parameters())
            check(n == 22170, f"parameters of one network, counted on the frozen class of exp/lsr.py: {n}")
        except ImportError as e:
            print(f"  note  the parameters were not counted on the class ({e})")
elif os.path.exists(LEDGER):
    print(f"block AB is written only when all {len(PLAN)} runs exist ({have} now): part 6 skipped")
else:
    print(f"no ledger at {LEDGER}: part 6 skipped")
print("\nALL CHECKS PASSED" if not FAILED else f"\n{len(FAILED)} CHECK(S) FAILED")
sys.exit(1 if FAILED else 0)
