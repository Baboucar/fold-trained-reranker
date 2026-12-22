#!/usr/bin/env python
"""Checks of the runs of the frozen model on the shortlists of DEQL (results/lsr/first), as planned in NOTES.md before
the runs ("LST on the shortlists of DEQL").

    python exp/check_first_runs.py [--first DIR] [--ledger FILE] [--runlog FILE] [--all]

1. Files: which of the 25 result files are there (five datasets, five fold seeds); each stores the variant "full",
   the device "cuda", the frozen settings and the tag with the lam of the selected DEQL setting; the users equal
   those of the final runs; the first-stage ranks are the same in the five fold seeds of a dataset.
2. First stage: the first-stage rank of the test item equals the saved rank of DEQL alone
   (results/lsr/recent/deql_<name>.npz) for at least 99% of the users, and the hit rate at 10 differs by at most
   0.05 points.
3. Logs: the log of the lists names DEQL with the selected setting and reports its end; the log of the training
   reports the variant, 32 hidden units, 2 blocks, three trained networks and its end; the check that no input
   depends on the test item passed on the lists of DEQL for every dataset.
4. Run log (--runlog, once per file): the checks of the launcher passed, and every step ended with exit code 0.
5. Ledger (--ledger, default tables/lst/numbers.txt): the numbers of block AC are computed again here from the
   result files, in another way than lst_tables.py computes them, and compared.

--all makes a missing result file or log an error. The program ends with exit code 1 if a check fails. No model is
trained and nothing is written.
"""
import os, re, sys, ast, json, numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(REPO, "results", "lsr")
def opt(k, d): return os.path.abspath(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
FIRST = opt("--first", os.path.join(RES, "first")); LEDGER = opt("--ledger", os.path.join(REPO, "tables", "lst", "numbers.txt"))
RUNLOGS = [os.path.abspath(sys.argv[i + 1]) for i, a in enumerate(sys.argv) if a == "--runlog"]; ALL = "--all" in sys.argv
DATA = [("ml-1m", "recent", "MovieLens-1M"), ("amazon-beauty", "recent", "Amazon Beauty"), ("pinterest-20", "random", "Pinterest-20"), ("gowalla", "random", "Gowalla"), ("yelp2018", "random", "Yelp2018")]
FROZEN = dict(d=32, layers=2, L=16, seeds=3, epochs=15, lr=0.002, wd=0.01, drop=0.1, bs=256, variant="full", device="cuda", part="eval,test")
TRUE3 = "identical under different test targets: True; validation item absent from every test shortlist: True; training items absent from the test shortlists: True"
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
def fname(name, s): return os.path.join(FIRST, f"lsr_deql_{name}_s{s}")
def setting(name):
    s = json.load(open(os.path.join(RES, "recent", f"deql_{name}.json")))["selected"]; assert s["model"] == "deql"; return s
def lists_line(text):
    m = re.search(r"^(\S+): (\d+) training lists \((\d+) held out[^;]*; variant (\w+); d (\d+); layers (\d+)", text, re.M); return m.groups() if m else None


# ---------------------------------------------------------------- 1 to 3. files, first stage, logs
print(f"runs in {FIRST}")
have = 0
for name, rule, label in DATA:
    prm = setting(name); pub = npz(os.path.join(RES, "recent", f"deql_{name}.npz")); first = None
    for s in range(5):
        f = fname(name, s); tag = f"{name}_lam{prm['lam']:g}_{rule}_s{s}"; fl = os.path.join(FIRST, f"lists_deql_{name}_s{s}.log")
        if not (os.path.exists(f + ".npz") and os.path.exists(f + ".log") and os.path.exists(fl)):
            check(not ALL, f"{tag}: result file or log missing"); continue
        have += 1; z = npz(f + ".npz"); a = args_of(z); notes = []
        if a["tag"] != tag: notes.append(f"the stored tag is {a['tag']}")
        notes += [f"{k} is {a.get(k)!r}, not {v!r}" for k, v in FROZEN.items() if a.get(k) != v]
        if not (np.array_equal(z["test_users"], fz(name, s)["test_users"]) and np.array_equal(z["eval_users"], fz(name, s)["eval_users"])): notes.append("the users differ from those of the final run")
        if not np.array_equal(z["test_users"], pub["test_users"]): notes.append("the users differ from those of the saved ranks of DEQL")
        if first is None: first = z
        elif not (np.array_equal(z["test_ease"], first["test_ease"]) and np.array_equal(z["eval_ease"], first["eval_ease"])): notes.append("the first-stage ranks differ from those of another fold seed")
        x, y = np.asarray(z["test_ease"], float), np.asarray(pub["test_ranks"], float); same = float((x == y).mean()); dh = 100.0 * float((x < 10).mean() - (y < 10).mean())
        if same < 0.99 or abs(dh) > 0.05: notes.append(f"the first-stage rank equals the saved rank of DEQL alone for {100 * same:.2f}% of the users only, HR@10 differs by {dh:+.3f}")
        tl = open(fl).read(); m = re.search(r"^first stage: DEQL with the setting selected for DEQL alone: p ([\d.e+-]+), lam ([\d.e+-]+), b ([\d.e+-]+), ", tl, re.M)
        if not m or tuple(float(v) for v in m.groups()) != (float(prm["p"]), float(prm["lam"]), float(prm["b"])): notes.append("the log of the lists does not name DEQL with the selected setting")
        if not re.search(r"^done \d+s", tl, re.M): notes.append("the log of the lists does not report its end")
        text = open(f + ".log").read(); ll = lists_line(text)
        if ll is None or ll[0] != tag or ll[3:] != ("full", "32", "2"): notes.append("the log of the training does not report the tag, the variant full, d 32 and layers 2")
        if len(re.findall(r"^  network seed \d: best epoch", text, re.M)) != 3: notes.append("the log does not report three trained networks")
        if not re.search(r"^done \d+s", text, re.M): notes.append("the log does not report the end of the run")
        check(not notes, f"{tag}: result file and logs; first-stage rank equal to that of DEQL alone for {100 * same:.2f}% of the users" + ("" if not notes else ": " + "; ".join(notes)))
    fs = os.path.join(FIRST, f"selfcheck_deql_{name}.log")
    if os.path.exists(fs): check(TRUE3 in open(fs).read(), f"{name}: no input of the network depends on the test item, on the lists of DEQL")
    else: check(not ALL, f"{name}: the log of the check that no input depends on the test item is missing")
check(have == 25 or not ALL, f"result files: {have} of 25")

# ---------------------------------------------------------------- 4. the log of the launcher
for f in RUNLOGS:
    text = open(f).read(); lines = [ln for ln in text.splitlines() if re.search(r": exit \d+ ", ln)]; bad = [ln for ln in lines if not re.search(r": exit 0 ", ln)]
    c1 = "check (i) passed: 7 files compared: ALL IDENTICAL" in text; c3 = len(re.findall(r"^check \(iii\) passed on ", text, re.M)); c2 = len(re.findall(r"^check \(ii\) on \S+: .*: PASSED$", text, re.M))
    check(c1 and c3 == 5 and c2 == 5 and not bad and len(lines) == 25 and "nothing more is run" not in text,
          f"{os.path.basename(f)}: check (i) " + ("passed" if c1 else "DID NOT PASS") + f"; check (iii) passed on {c3} datasets; check (ii) passed on {c2}; {len(lines)} steps, {len(lines) - len(bad)} with exit code 0")

# ---------------------------------------------------------------- 5. block AC of the ledger, computed again
def H(r, k=10): return (np.asarray(r, float) < k).astype(float)
def G(r, k=10):
    r = np.asarray(r, float); g = np.zeros(r.shape); m = r < k; g[m] = 1.0 / np.log2(r[m] + 2.0); return g
def paired(x):
    n = x.shape[0]; mu = x.sum() / n; return 100.0 * mu, 100.0 * float(np.sqrt(((x - mu) ** 2).sum() / (n - 1) / n))
def word(d, se): return "tie" if abs(d) < 2 * se else ("win" if d > 0 else "loss")
def close(a, b, tol=0.0051): return abs(float(a) - float(b)) <= tol
def p3(p): return "<0.001" if p < 0.001 else f"{p:.3f}"


def exact_p(d):
    """Exact two-sided paired randomization test for whole-number differences: the distribution of the sum under random
    signs, built by multiplying the polynomials of the users (one polynomial per size of difference, by repeated squaring)."""
    d = np.rint(np.asarray(d, float)).astype(int); obs = abs(int(d.sum())); a = np.abs(d[d != 0]); span = int(a.sum())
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


D = r"([+-]\d+\.\d+) \(SE (\d+\.\d+), ([+-]\d+\.\d+) SE, (win|tie|loss)\)"
E = r"([+-]\d+\.\d+) \(([+-]\d+\.\d+) SE\)"
if os.path.exists(LEDGER) and have == 25:
    text = open(LEDGER).read(); i = text.find("\nAC. LST ON THE SHORTLISTS OF DEQL")
    if i < 0: check(not ALL, f"the ledger {LEDGER} has no block AC")
    else:
        blk = text[i + 1:]; j = re.search(r"\n[A-Z]+\. [A-Z]", blk[5:]); blk = blk[:j.start() + 5] if j else blk
        lines = blk.splitlines(); compared = wrong = 0; whole = False; got = {}

        def cmp(label, what, pairs):
            """pairs: (name, value in the ledger, value computed here, tolerance or None for an exact match)."""
            global compared, wrong
            off = [(w_, a_, (round(float(b_), 4) if t_ is not None else b_)) for w_, a_, b_, t_ in pairs if (a_ != b_ if t_ is None else not close(a_, b_, t_))]
            compared += len(pairs); wrong += len(off)
            if off: check(False, f"{label}, {what}: the ledger and this program differ: {off[:6]}")

        def cmp_cells(label, what, found, mine):
            global compared, wrong
            if len(found) != len(mine): compared += 1; wrong += 1; check(False, f"{label}, {what}: {len(found)} cells in the ledger, {len(mine)} computed here"); return
            pairs = []
            for q, ((d_, s_, u_, w_), (md, ms)) in enumerate(zip(found, mine)):
                pairs += [(f"cell {q}", d_, md, 0.0051), (f"cell {q} SE", s_, ms, 0.0051), (f"cell {q} in SE", u_, md / ms if ms > 0 else 0.0, 0.051), (f"cell {q} verdict", w_, word(md, ms), None)]
            cmp(label, what, pairs)

        def line(start):
            ks = [ln for ln in lines if ln.startswith(start)]; return ks[0] if len(ks) == 1 else None
        def lists(ln): return [ast.literal_eval("[" + x + "]") for x in re.findall(r"\[([^\]]*)\]", ln)]
        def ranges(ln): return [(float(a_), float(b_)) for a_, b_ in re.findall(r"range ([+-]\d+\.\d+) to ([+-]\d+\.\d+)", ln)]
        def stack(name, key, final=False, ref=False):
            if ref: return np.vstack([(npz(os.path.join(RES, "same", f"lsr_same_{name}_s{s}.npz")) if os.path.exists(os.path.join(RES, "same", f"lsr_same_{name}_s{s}.npz")) else fz(name, s))[key] for s in range(5)])
            return np.vstack([(fz(name, s) if final else npz(fname(name, s) + ".npz"))[key] for s in range(5)])
        hasref = any("minus EASE with LST of the CUDA reference: HR@10" in ln for ln in lines)

        for name, rule, label in DATA:
            k = [n for n, ln in enumerate(lines) if ln.startswith(f"  {label}: DEQL setting p ")]
            if len(k) != 1: check(False, f"{label}: not in block AC of the ledger"); continue
            l1, l2, l3, l4 = lines[k[0]:k[0] + 4]; prm = setting(name); pub = np.asarray(npz(os.path.join(RES, "recent", f"deql_{name}.npz"))["test_ranks"], float)
            L, Ft, Vl, Vf = stack(name, "test_lsr"), stack(name, "test_ftr"), stack(name, "eval_lsr"), stack(name, "eval_ftr"); d = np.asarray(npz(fname(name, 0) + ".npz")["test_ease"], float)
            vd = np.asarray(npz(fname(name, 0) + ".npz")["eval_ease"], float); Lf = stack(name, "test_lsr", final=True); ease = np.asarray(fz(name, 0)["test_ease"], float)
            m = re.search(r"DEQL setting p ([\d.e+-]+), lam ([\d.e+-]+), b ([\d.e+-]+); first-stage rank of the test item equal to the saved rank of DEQL alone for ([\d.]+)% of the users, difference in HR@10 ([+-]\d+\.\d+); "
                          r"test item in the shortlist of DEQL ([\d.]+)% \(of EASE ([\d.]+)%\)$", l1)
            if not m: check(False, f"{label}: the first line of block AC does not have the expected form"); continue
            cmp(label, "first line", [("p", float(m.group(1)), float(prm["p"]), None), ("lam", float(m.group(2)), float(prm["lam"]), None), ("b", float(m.group(3)), float(prm["b"]), None),
                                      ("users with the saved rank", m.group(4), 100.0 * (d == pub).mean(), 0.0051), ("difference in HR@10", m.group(5), 100.0 * ((d < 10).mean() - (pub < 10).mean()), 0.00051),
                                      ("test item in the shortlist of DEQL", m.group(6), 100.0 * (d < 50).mean(), 0.051), ("test item in the shortlist of EASE", m.group(7), 100.0 * (ease < 50).mean(), 0.051)])
            m = re.search(r"DEQL: HR@10 ([\d.]+) NDCG@10 ([\d.]+) HR@20 ([\d.]+) NDCG@20 ([\d.]+); with Feature-MLP: HR@10 ([\d.]+) \(sd over the fold seeds ([\d.]+)\) NDCG@10 ([\d.]+); with LST: HR@10 ([\d.]+) "
                          r"\(sd over the fold seeds ([\d.]+); seeds ([\d. ]+)\) NDCG@10 ([\d.]+) HR@20 ([\d.]+) NDCG@20 ([\d.]+)$", l2)
            if not m or len(m.group(10).split()) != 5: check(False, f"{label}: the second line of block AC does not have the expected form"); continue
            per = [100.0 * H(r).mean() for r in L]; perf = [100.0 * H(r).mean() for r in Ft]
            cmp(label, "second line", [("DEQL HR@10", m.group(1), 100 * H(d).mean(), 0.0051), ("DEQL NDCG@10", m.group(2), 100 * G(d).mean(), 0.0051), ("DEQL HR@20", m.group(3), 100 * H(d, 20).mean(), 0.0051),
                                       ("DEQL NDCG@20", m.group(4), 100 * G(d, 20).mean(), 0.0051), ("Feature-MLP HR@10", m.group(5), np.mean(perf), 0.0051), ("Feature-MLP sd", m.group(6), np.std(perf, ddof=1), 0.0051),
                                       ("Feature-MLP NDCG@10", m.group(7), 100 * G(Ft).mean(), 0.0051), ("LST HR@10", m.group(8), np.mean(per), 0.0051), ("LST sd", m.group(9), np.std(per, ddof=1), 0.0051),
                                       ("LST NDCG@10", m.group(11), 100 * G(L).mean(), 0.0051), ("LST HR@20", m.group(12), 100 * H(L, 20).mean(), 0.0051), ("LST NDCG@20", m.group(13), 100 * G(L, 20).mean(), 0.0051)]
                + [(f"fold seed {q}", a_, b_, 0.0051) for q, (a_, b_) in enumerate(zip(m.group(10).split(), per))])
            main = [paired(H(L).mean(0) - H(d)), paired(G(L).mean(0) - G(d)), paired(H(Vl).mean(0) - H(vd)), paired(G(Vl).mean(0) - G(vd))]
            pm = re.search(r"randomization test of HR@10 \(100,000 sign changes\): p ([\d.e+-]+), adjusted over the five datasets ([\d.e+-]+); the same test computed exactly: p (<?[\d.]+), adjusted (<?[\d.]+); each fold seed alone, HR@10: (.*)$", l3)
            if not (pm and l3.startswith("    DEQL with LST minus DEQL: HR@10 ")): check(False, f"{label}: the third line of block AC does not have the expected form"); continue
            cmp_cells(label, "third line", re.findall(D, l3), main); each = re.findall(E, pm.group(5)); px = exact_p(H(L).sum(0) - 5 * H(d))
            cmp(label, "third line, fold seeds", [("number of single fold seeds", len(each), 5, None)] + [x for (d_, u_), s in zip(each, range(5)) for x in
                ((f"fold seed {s} alone", d_, paired(H(L[s]) - H(d))[0], 0.0051), (f"fold seed {s} alone in SE", u_, (lambda t: t[0] / t[1] if t[1] > 0 else 0.0)(paired(H(L[s]) - H(d))), 0.051))])
            got[name] = dict(label=label, main=main, px=px, pmc=float(pm.group(1)), adjmc=float(pm.group(2)), ledger_px=pm.group(3), ledger_adjx=pm.group(4), each=[paired(H(L[s]) - H(d)) for s in range(5)])
            desc = [paired(H(L).mean(0) - H(Ft).mean(0)), paired(G(L).mean(0) - G(Ft).mean(0)), paired(H(Ft).mean(0) - H(d)), paired(G(Ft).mean(0) - G(d)), paired(H(Vf).mean(0) - H(vd)),
                    paired(H(L).mean(0) - H(Lf).mean(0)), paired(G(L).mean(0) - G(Lf).mean(0))]
            if hasref:
                Lr = stack(name, "test_lsr", ref=True); desc += [paired(H(L).mean(0) - H(Lr).mean(0)), paired(G(L).mean(0) - G(Lr).mean(0))]
            desc += [paired(H(d) - H(ease)), paired(G(d) - G(ease)), paired(H(Lf).mean(0) - H(ease))]
            sm = re.search(r"share of the gain of LST over DEQL in HR@10 that Feature-MLP reaches: (-?\d+)%; validation item levels, HR@10: DEQL ([\d.]+), with LST ([\d.]+)$", l4)
            if not (sm and l4.startswith("    descriptions: ")): check(False, f"{label}: the fourth line of block AC does not have the expected form"); continue
            cmp_cells(label, "fourth line", re.findall(D, l4), desc); share = 100.0 * desc[2][0] / main[0][0] if main[0][0] else float("nan")
            cmp(label, "fourth line, share and levels", [("share of Feature-MLP", sm.group(1), share, 0.51), ("validation HR@10 of DEQL", sm.group(2), 100 * H(vd).mean(), 0.0051), ("validation HR@10 with LST", sm.group(3), 100 * H(Vl).mean(), 0.0051)])
            got[name].update(desc=desc, share=share, reach=100.0 * (d < 50).mean(), same=100.0 * (d == pub).mean())
        if len(got) == 5 and all("desc" in g for g in got.values()):
            gs = [got[n] for n, _, _ in DATA]; adjx = holm([g["px"] for g in gs])
            for g, a_ in zip(gs, adjx):
                g["adjx"] = float(a_); tol = max(0.005, 4 * (g["px"] * (1 - g["px"]) / 100000) ** 0.5)
                cmp(g["label"], "tests", [("exact p", g["ledger_px"], p3(g["px"]), None), ("adjusted exact p", g["ledger_adjx"], p3(a_), None), ("the test with 100,000 sign changes against the exact test", g["pmc"], g["px"], tol)])
            ln = line("  DEQL with LST against DEQL: HR@10 ["); cm = ln and re.search(r"smallest ratio to its SE (-?[\d.]+); .*of the (\d+) single fold seeds \(five datasets\), DEQL with LST is higher in HR@10 in (\d+), by at least 2 SE in (\d+), lower by at least 2 SE in (\d+)$", ln)
            if not (ln and cm and len(lists(ln)) == 4 and len(ranges(ln)) == 3): check(False, "block AC: the line of DEQL with LST against DEQL does not have the expected form")
            else:
                ea = [x for g in gs for x in g["each"]]; pairs = []
                for q in range(4): pairs.append((f"verdicts, measure {q}", lists(ln)[q], [word(*g["main"][q]) for g in gs], None))
                for q in range(3): pairs += [(f"smallest, measure {q}", ranges(ln)[q][0], min(g["main"][q][0] for g in gs), 0.0051), (f"largest, measure {q}", ranges(ln)[q][1], max(g["main"][q][0] for g in gs), 0.0051)]
                pairs += [("smallest ratio", cm.group(1), min(g["main"][0][0] / g["main"][0][1] for g in gs), 0.051), ("single fold seeds", int(cm.group(2)), len(ea), None), ("higher", int(cm.group(3)), sum(x > 0 for x, _ in ea), None),
                          ("higher by 2 SE", int(cm.group(4)), sum(x >= 2 * s_ for x, s_ in ea), None), ("lower by 2 SE", int(cm.group(5)), sum(x <= -2 * s_ for x, s_ in ea), None)]
                cmp("all datasets", "DEQL with LST against DEQL", pairs)
            vh = [word(*g["main"][0]) for g in gs]; nw, nl = vh.count("win"), vh.count("loss"); case = "a" if nw == 5 else ("b" if nw >= 3 and nl == 0 else "c")
            mine = (f"gain on {nw} of the five datasets ({', '.join(g['label'] for g, v_ in zip(gs, vh) if v_ == 'win') or 'none'}), loss on {nl} ({', '.join(g['label'] for g, v_ in zip(gs, vh) if v_ == 'loss') or 'none'}), "
                    f"no difference detected on {vh.count('tie')} ({', '.join(g['label'] for g, v_ in zip(gs, vh) if v_ == 'tie') or 'none'}): case ({case}) of the plan")
            ln = line("  the rule of the plan (HR@10):"); cmp("all datasets", "the rule of the plan", [("the outcome by the rule", ln and ln.split("(HR@10): ", 1)[1], mine, None)])
            ln = line("  adjusted randomization test of HR@10 below 0.05:"); am = ln and re.search(r"with 100,000 sign changes on (\d) of the five datasets, computed exactly on (\d) \(([^)]*)\); largest adjusted p of the exact test (<?[\d.]+)$", ln)
            if not am: check(False, "block AC: the line of the adjusted test does not have the expected form")
            else: cmp("all datasets", "adjusted test", [("below 0.05, 100,000 sign changes", int(am.group(1)), sum(g["adjmc"] < 0.05 for g in gs), None), ("below 0.05, exact", int(am.group(2)), sum(g["adjx"] < 0.05 for g in gs), None),
                                                           ("their names", am.group(3), ", ".join(g["label"] for g in gs if g["adjx"] < 0.05) or "none", None), ("largest adjusted exact p", am.group(4), p3(max(g["adjx"] for g in gs)), None)])
            order = [("DEQL with LST minus DEQL with Feature-MLP", 0), ("DEQL with Feature-MLP minus DEQL", 2), ("DEQL with LST minus EASE with LST of the final runs", 5)] + ([("DEQL with LST minus EASE with LST of the CUDA reference", 7)] if hasref else []) \
                    + [("DEQL minus EASE", 9 if hasref else 7)]
            for lab_, q in order:
                ln = line(f"  {lab_}: HR@10 [")
                if not (ln and len(lists(ln)) == 2 and len(ranges(ln)) == 2): check(False, f"block AC: the line of {lab_} does not have the expected form"); continue
                pairs = []
                for w_, a_, (lo, hi) in zip((0, 1), lists(ln), ranges(ln)):
                    o = [g["desc"][q + w_] for g in gs]; pairs += [(f"verdicts {w_}", a_, [word(*x) for x in o], None), (f"smallest {w_}", lo, min(x[0] for x in o), 0.0051), (f"largest {w_}", hi, max(x[0] for x in o), 0.0051)]
                cmp("all datasets", lab_, pairs)
            ln = line("  share of the gain of LST over DEQL in HR@10 that Feature-MLP reaches:")
            hm = ln and re.search(r"reaches: (-?\d+)% to (-?\d+)%; test item in the shortlist of DEQL: ([\d.]+)% to ([\d.]+)%; first-stage rank equal to the saved rank of DEQL alone for at least ([\d.]+)% of the users$", ln)
            if not hm: check(False, "block AC: the last line does not have the expected form")
            else:
                cmp("all datasets", "the last line", [("smallest share", hm.group(1), min(g["share"] for g in gs), 0.51), ("largest share", hm.group(2), max(g["share"] for g in gs), 0.51), ("smallest reach", hm.group(3), min(g["reach"] for g in gs), 0.051),
                                                      ("largest reach", hm.group(4), max(g["reach"] for g in gs), 0.051), ("smallest share of equal ranks", hm.group(5), min(g["same"] for g in gs), 0.0051)]); whole = True
        check(wrong == 0 and whole and len(got) == 5, f"block AC of the ledger: {len(got)} datasets, {compared} values and verdicts computed again, {wrong} differ" + ("" if whole else "; NOT EVERY PART OF THE BLOCK WAS COMPARED"))
elif os.path.exists(LEDGER):
    print(f"block AC is written only when all 25 runs exist ({have} now): part 5 skipped")
else:
    print(f"no ledger at {LEDGER}: part 5 skipped")
print("\nALL CHECKS PASSED" if not FAILED else f"\n{len(FAILED)} CHECK(S) FAILED")
sys.exit(1 if FAILED else 0)
