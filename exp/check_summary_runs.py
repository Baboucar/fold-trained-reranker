#!/usr/bin/env python
"""Checks of the runs with fixed summaries in place of the set of tokens (results/lsr/summary), as planned in
NOTES.md before the runs ("Fixed summaries in place of the set of tokens").

    python exp/check_summary_runs.py [--summary DIR] [--ledger FILE] [--runlog FILE] [--all]

1. Files: which of the 25 result files are there (five datasets, five fold seeds); the variant stored in each file
   is "summary" and every other setting is the frozen one; the users and the ranks of EASE equal those of the
   final run of the same fold seed.
2. Logs: every log reports the numbers of training lists and of held-out lists of the final run of the same fold
   seed, the variant, 32 hidden units and 2 blocks, a branch of 4,440 parameters in a network of 22,193, three
   trained networks and the end of the run.
3. Feature-MLP: the Feature-MLP that a run trains on its lists is compared with the Feature-MLP of the final run
   of the same fold seed. Where the final run was made on the machine of these runs (CUDA), the ranks must be
   equal.
4. Run log (--runlog, once per file): the check with the frozen model passed before the runs, and every step
   ended with exit code 0.
5. Ledger (--ledger, default tables/lst/numbers.txt): the numbers of block AA are computed again here from the
   result files, in another way than lst_tables.py computes them, and compared. The numbers of parameters are
   counted on the classes themselves.

--all makes a missing result file or log an error. The program ends with exit code 1 if a check fails. No model is
trained and nothing is written.
"""
import os, re, sys, ast, numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(REPO, "results", "lsr")
def opt(k, d): return os.path.abspath(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
SUMM = opt("--summary", os.path.join(RES, "summary")); LEDGER = opt("--ledger", os.path.join(REPO, "tables", "lst", "numbers.txt"))
RUNLOGS = [os.path.abspath(sys.argv[i + 1]) for i, a in enumerate(sys.argv) if a == "--runlog"]; ALL = "--all" in sys.argv
DATA = [("ml-1m", 1000, "recent", "MovieLens-1M"), ("amazon-beauty", 100, "recent", "Amazon Beauty"), ("pinterest-20", 300, "random", "Pinterest-20"),
        ("gowalla", 30, "random", "Gowalla"), ("yelp2018", 300, "random", "Yelp2018")]
FROZEN = dict(d=32, layers=2, L=16, seeds=3, epochs=15, lr=0.002, wd=0.01, drop=0.1, bs=256, variant="summary")
SIZES = (4440, 4417, 22193, 22170)          # the branch on the statistics, the branch that it replaces, one network of the variant, one of the frozen model
FAILED = []


def check(ok, msg):
    if not ok: FAILED.append(msg)
    print(("  ok    " if ok else "  FAIL  ") + msg)


def fname(name, s): return os.path.join(SUMM, f"lsr_summary_{name}_s{s}")
def lists_line(text):
    m = re.search(r"^(\S+): (\d+) training lists \((\d+) held out[^;]*; variant (\w+); d (\d+); layers (\d+)", text, re.M); return m.groups() if m else None


# ------------------------------------------------------------------ 1 to 3
print(f"runs in {SUMM}")
have = 0
for name, lam, rule, label in DATA:
    for s in range(5):
        tag = f"{name}_lam{lam}_{rule}_s{s}"; final = os.path.join(RES, "final", f"lsr_final_{name}_s{s}"); f = fname(name, s)
        if not os.path.exists(f + ".npz"): continue
        have += 1; notes = []
        Z = np.load(final + ".npz"); dev = ast.literal_eval(str(Z["args"]))["device"]; fin = lists_line(open(final + ".log").read())
        z = np.load(f + ".npz"); a = ast.literal_eval(str(z["args"]))
        if a["tag"] != tag or any(a[k] != FROZEN[k] for k in FROZEN): notes.append(f"stored settings {[(k, a[k]) for k in FROZEN if a[k] != FROZEN[k]] or a['tag']}")
        for part in ("test", "eval"):
            if not (np.array_equal(z[f"{part}_users"], Z[f"{part}_users"]) and np.array_equal(z[f"{part}_ease"], Z[f"{part}_ease"])
                    and np.array_equal(z[f"{part}_ease_samp"], Z[f"{part}_ease_samp"])): notes.append(f"users or ranks of EASE ({part}) differ from the final run")
            if z[f"{part}_lsr"].shape != Z[f"{part}_lsr"].shape: notes.append(f"the ranks of the variant ({part}) have another shape")
        nd = int((z["test_ftr"] != Z["test_ftr"]).sum()); nv = int((z["eval_ftr"] != Z["eval_ftr"]).sum())
        if dev == "cuda" and (nd or nv): notes.append(f"Feature-MLP differs from the final run for {nd} users (test item) and {nv} (validation item) although both were made on CUDA")
        if os.path.exists(f + ".log"):
            text = open(f + ".log").read(); ll = lists_line(text)
            if ll is None or fin is None or ll[:3] != fin[:3]: notes.append(f"the log reports {ll and ll[:3]}, the final run {fin and fin[:3]}")
            elif (ll[3], int(ll[4]), int(ll[5])) != ("summary", 32, 2): notes.append(f"the log names the setting {ll[3:]}")
            m = re.search(r"parameters of this branch (\d+) \(the set encoder and pooling that it replaces: (\d+)\); parameters of one network (\d+) \(frozen model: (\d+)\)", text)
            if not m or tuple(int(x) for x in m.groups()) != SIZES: notes.append(f"the log reports the sizes {m and m.groups()}")
            if "branch summary:" not in text: notes.append("the log does not name the branch summary")
            if len(re.findall(r"^  network seed \d: best epoch", text, re.M)) != 3: notes.append("the log does not report three trained networks")
            if not re.search(r"^done \d+s", text, re.M): notes.append("the log does not report the end of the run")
        elif ALL: notes.append("no log")
        check(not notes, f"{tag}: result file and log; Feature-MLP against the final run (made on {dev}): another rank for {nd} of {len(Z['test_ftr'])} users" + ("; " + "; ".join(notes) if notes else ""))
check(have == 25 or not ALL, f"result files: {have} of 25")

# ------------------------------------------------------------------ 4. run logs
for f in RUNLOGS:
    text = open(f).read(); lines = [ln for ln in text.splitlines() if re.search(r": exit \d+ ", ln)]
    bad = [ln for ln in lines if not re.search(r": exit 0 ", ln)]; passed = "check with the frozen model passed: 14 arrays compared: ALL IDENTICAL" in text
    check(passed and lines and not bad and (len(lines) == 25 or not ALL), f"{os.path.basename(f)}: the check with the frozen model before the runs " + ("passed" if passed else "DID NOT PASS")
          + f"; {len(lines)} steps, {len(lines) - len(bad)} with exit code 0" + (f"; failed: {bad[:3]}" if bad else ""))

# ------------------------------------------------------------------ 5. the ledger, block AA, computed again
def H(r, k=10): return (np.asarray(r, float) < k).astype(float)
def G(r, k=10):
    r = np.asarray(r, float); g = np.zeros(r.shape); m = r < k; g[m] = 1.0 / np.log2(r[m] + 2.0); return g
def paired(x):
    n = x.shape[0]; mu = x.sum() / n; return 100.0 * mu, 100.0 * float(np.sqrt(((x - mu) ** 2).sum() / (n - 1) / n))
def word(d, se): return "tie" if abs(d) < 2 * se else ("win" if d > 0 else "loss")
def close(a, b, tol=0.0051): return abs(float(a) - float(b)) <= tol
def p3(p): return "<0.001" if p < 0.001 else f"{p:.3f}"


def exact_p(d):
    """Two-sided paired randomization test for whole-number differences, exact. Every user with a difference of size
    k adds -k or +k with probability one half; the distribution of the sum is built by multiplying the polynomials
    of the users, those of one size by repeated squaring. (lst_tables.py uses binomial weights instead.)"""
    d = np.rint(np.asarray(d, float)).astype(np.int64); d = d[d != 0]
    if d.size == 0: return 1.0
    obs = abs(int(d.sum())); pmf = np.ones(1); tot = 0
    for k in sorted(set(np.abs(d).tolist())):
        e = int((np.abs(d) == k).sum()); tot += k * e
        b = np.zeros(2 * k + 1); b[0] = 0.5; b[2 * k] = 0.5; res = np.ones(1)
        while e:
            if e & 1: res = np.convolve(res, b)
            e >>= 1
            if e: b = np.convolve(b, b)
        pmf = np.convolve(pmf, res)
    sums = np.arange(len(pmf)) - tot
    return float(min(1.0, pmf[np.abs(sums) >= obs].sum()))


def holm(ps):
    m = len(ps); adj = [0.0] * m; run = 0.0
    for j, i in enumerate(sorted(range(m), key=lambda i_: ps[i_])): run = max(run, (m - j) * ps[i]); adj[i] = min(1.0, run)
    return adj


def five(name, kind):
    """Ranks of the test item under another model of the study, fold seeds 0 to 4."""
    if kind == "agg":
        return np.vstack([np.load(os.path.join(RES, "compare", f"baselines_{name}.npz"))["test_agg"]]
                         + [np.load(os.path.join(RES, "seeds", f"closest_{name}_s{s}.npz"))["test_agg"] for s in range(1, 5)])
    return np.vstack([np.load(os.path.join(RES, "compare", f"lsr_{kind}_{name}.npz"))["test_lsr"]]
                     + [np.load(os.path.join(RES, "seeds", f"lsr_{kind}_{name}_s{s}.npz"))["test_lsr"] for s in range(1, 5)])


D = r"([+-]\d+\.\d+) \(SE (\d+\.\d+), ([+-]\d+\.\d+) SE, (win|tie|loss)\)"
OTH = [("agg", "the MLP on link statistics"), ("nolinks", "LST without link tokens"), ("plain", "the plain list transformer"), ("ftr", "Feature-MLP"), ("ease", "EASE")]
if os.path.exists(LEDGER) and have == 25:
    text = open(LEDGER).read(); i = text.find("\nAA. FIXED SUMMARIES IN PLACE OF THE SET OF TOKENS")
    if i < 0: check(not ALL, f"the ledger {LEDGER} has no block AA")
    else:
        blk = text[i + 1:]; j = re.search(r"\n[A-Z]+\. [A-Z]", blk[5:]); blk = blk[:j.start() + 5] if j else blk
        lines = blk.splitlines(); compared = wrong = 0; got = {}

        def cmp(label, what, pairs):
            """pairs: (value in the ledger, value computed here, tolerance or None for an exact match)."""
            global compared, wrong
            off = [(what_, a_, (round(float(b_), 3) if t_ is not None else b_)) for what_, a_, b_, t_ in pairs if (a_ != b_ if t_ is None else not close(a_, b_, t_))]
            compared += len(pairs); wrong += len(off)
            if off: check(False, f"{label}, {what}: the ledger and this program differ: {off}")

        for name, lam, rule, label in DATA:
            k = [n for n, ln in enumerate(lines) if ln.startswith(f"  {label}: LST, five fold seeds:")]
            if len(k) != 1: check(False, f"{label}: not in block AA of the ledger"); continue
            l1, l2, l3 = lines[k[0]], lines[k[0] + 1], lines[k[0] + 2]
            Zs = [np.load(os.path.join(RES, "final", f"lsr_final_{name}_s{s}.npz")) for s in range(5)]; zs = [np.load(fname(name, s) + ".npz") for s in range(5)]
            lst = np.vstack([z["test_lsr"] for z in Zs]); vlst = np.vstack([z["eval_lsr"] for z in Zs]); ftr = np.vstack([z["test_ftr"] for z in Zs]); ease = Zs[0]["test_ease"]
            R = np.vstack([z["test_lsr"] for z in zs]); Vv = np.vstack([z["eval_lsr"] for z in zs]); per = [100.0 * float(H(r).mean()) for r in R]
            # ---- the first line
            m = re.search(r"LST, five fold seeds: HR@10 ([\d.]+) NDCG@10 ([\d.]+); the variant: HR@10 ([\d.]+) \(sd over the fold seeds ([\d.]+); seeds ([\d. ]+)\) NDCG@10 ([\d.]+) HR@20 ([\d.]+) NDCG@20 ([\d.]+);", l1)
            pm = re.search(r"exact test of HR@10: p (<?[\d.]+), adjusted over the five datasets (<?[\d.]+);", l1); vm = re.search(r"validation item: HR@10 ([\d.]+),", l1)
            em = re.search(r"each fold seed alone, HR@10: (.*?); validation item", l1); ds = re.findall(D, l1)
            if not (m and pm and vm and em and len(ds) == 4): check(False, f"{label}: the first line of block AA does not have the expected form"); continue
            each = re.findall(r"([+-]\d+\.\d+) \(([+-]\d+\.\d+) SE\)", em.group(1)); seeds = m.group(5).split()
            if len(each) != 5 or len(seeds) != 5: check(False, f"{label}: block AA does not give five fold seeds"); continue
            pairs = [("HR@10 of LST", m.group(1), 100.0 * float(H(lst).mean()), 0.0051), ("NDCG@10 of LST", m.group(2), 100.0 * float(G(lst).mean()), 0.0051),
                     ("HR@10", m.group(3), np.mean(per), 0.0051), ("sd over the fold seeds", m.group(4), np.std(per, ddof=1), 0.0051),
                     ("NDCG@10", m.group(6), 100.0 * float(G(R).mean()), 0.0051), ("HR@20", m.group(7), 100.0 * float(H(R, 20).mean()), 0.0051),
                     ("NDCG@20", m.group(8), 100.0 * float(G(R, 20).mean()), 0.0051), ("validation HR@10", vm.group(1), 100.0 * float(H(Vv).mean()), 0.0051)]
            pairs += [(f"fold seed {s}", a_, b_, 0.0051) for s, (a_, b_) in enumerate(zip(seeds, per))]
            mine = [paired(H(lst).mean(0) - H(R).mean(0)), paired(G(lst).mean(0) - G(R).mean(0)), paired(H(vlst).mean(0) - H(Vv).mean(0)), paired(G(vlst).mean(0) - G(Vv).mean(0))]
            for nm, (d_, s_, u_, w_), (md, ms) in zip(("LST minus it, HR@10", "LST minus it, NDCG@10", "validation HR@10", "validation NDCG@10"), ds, mine):
                pairs += [(nm, d_, md, 0.0051), (nm + " SE", s_, ms, 0.0051), (nm + " in SE", u_, md / ms if ms > 0 else 0.0, 0.051), (nm + " verdict", w_, word(md, ms), None)]
            for s, (e_, u_) in enumerate(each):
                md, ms = paired(H(lst[s]) - H(R[s])); pairs += [(f"fold seed {s} alone", e_, md, 0.0051), (f"fold seed {s} alone in SE", u_, md / ms if ms > 0 else 0.0, 0.051)]
            p = exact_p(H(lst).sum(0) - H(R).sum(0)); pairs.append(("exact p", pm.group(1), p3(p), None))
            got[name] = dict(p=p, adj=pm.group(2), hr=mine[0], nd=mine[1], vhr=mine[2], vnd=mine[3], each=[paired(H(lst[s]) - H(R[s])) for s in range(5)], label=label)
            cmp(label, "first line", pairs)
            # ---- the second line: the variant minus other models
            ds2 = re.findall(D, l2); sm = re.search(r"that the variant reaches: (-?\d+)%$", l2)
            if not (l2.startswith("    the variant minus ") and len(ds2) == 10 and sm): check(False, f"{label}: the second line of block AA does not have the expected form"); continue
            pairs = []; got[name]["oth"] = {}
            for q, (kind, lab) in enumerate(OTH):
                other = ftr if kind == "ftr" else (ease[None, :] if kind == "ease" else five(name, kind))
                for nm, fn, (d_, s_, u_, w_) in (("HR@10", H, ds2[2 * q]), ("NDCG@10", G, ds2[2 * q + 1])):
                    md, ms = paired(fn(R).mean(0) - fn(other).mean(0)); got[name]["oth"][(kind, nm)] = (md, ms)
                    pairs += [(f"minus {lab}, {nm}", d_, md, 0.0051), (f"minus {lab}, {nm} SE", s_, ms, 0.0051), (f"minus {lab}, {nm} in SE", u_, md / ms if ms > 0 else 0.0, 0.051),
                              (f"minus {lab}, {nm} verdict", w_, word(md, ms), None)]
            share = 100.0 * (H(R).mean() - H(ease).mean()) / (H(lst).mean() - H(ease).mean()); got[name]["share"] = share
            got[name]["tok"] = paired(H(lst).mean(0) - H(five(name, "nolinks")).mean(0))[0]      # what the link tokens add to the network without them
            pairs.append(("share of the gain", sm.group(1), share, 0.51)); cmp(label, "second line", pairs)
            # ---- the third line: Feature-MLP of these runs against that of the final runs
            fm = re.search(r"users with another rank ([\d ]+) of (\d+)$", l3)
            if not fm: check(False, f"{label}: the third line of block AA does not have the expected form"); continue
            cmp(label, "third line", [("Feature-MLP, users with another rank", [int(x) for x in fm.group(1).split()], [int((z["test_ftr"] != Z["test_ftr"]).sum()) for z, Z in zip(zs, Zs)], None),
                                      ("users", int(fm.group(2)), int(len(ease)), None)])
        if len(got) == 5 and all("share" in g for g in got.values()):
            gs = [got[n] for n, _, _, _ in DATA]; adj = holm([g["p"] for g in gs]); labs = [g["label"] for g in gs]
            cmp("all datasets", "adjusted p", [(g["label"], g["adj"], p3(a_), None) for g, a_ in zip(gs, adj)])
            def line(start):
                ks = [ln for ln in lines if ln.startswith(start)]; return ks[0] if len(ks) == 1 else None
            def lists(ln): return [ast.literal_eval("[" + x + "]") for x in re.findall(r"\[([^\]]*)\]", ln)]
            def ranges(ln): return [(float(a_), float(b_)) for a_, b_ in re.findall(r"range ([+-]\d+\.\d+) to ([+-]\d+\.\d+)", ln)]
            # ---- LST against the variant, over the datasets
            ln = line("  LST against the network with fixed summaries:"); cm = ln and re.search(r"of the (\d+) single fold seeds \(five datasets\), LST is higher in HR@10 in (\d+), by at least 2 SE in (\d+), lower by at least 2 SE in (\d+)$", ln)
            if not (ln and cm and len(lists(ln)) == 4 and len(ranges(ln)) == 3): check(False, "block AA: the line of LST against the variant does not have the expected form")
            else:
                vs = [[word(*g[k_]) for g in gs] for k_ in ("hr", "nd", "vhr", "vnd")]; ea = [x for g in gs for x in g["each"]]; pairs = []
                for nm, a_, b_ in zip(("HR@10", "NDCG@10", "validation HR@10", "validation NDCG@10"), lists(ln), vs): pairs.append((f"verdicts, {nm}", a_, b_, None))
                for nm, (lo, hi), k_ in zip(("HR@10", "NDCG@10", "validation HR@10"), ranges(ln), ("hr", "nd", "vhr")):
                    pairs += [(f"smallest, {nm}", lo, min(g[k_][0] for g in gs), 0.0051), (f"largest, {nm}", hi, max(g[k_][0] for g in gs), 0.0051)]
                pairs += [("single fold seeds", int(cm.group(1)), len(ea), None), ("LST higher", int(cm.group(2)), sum(d > 0 for d, _ in ea), None),
                          ("higher by 2 SE", int(cm.group(3)), sum(d >= 2 * s_ for d, s_ in ea), None), ("lower by 2 SE", int(cm.group(4)), sum(d <= -2 * s_ for d, s_ in ea), None)]
                cmp("all datasets", "LST against the variant", pairs)
                # ---- the rule of the plan
                ln = line("  the rule of the plan (HR@10):")
                rm = ln and re.search(r"LST is above the variant on (\d) of the five datasets \(([^)]*)\), the variant is above LST on (\d) \(([^)]*)\), no difference detected on (\d) \(([^)]*)\): case \(([abc])\) of the plan$", ln)
                if not rm: check(False, "block AA: the line of the rule of the plan does not have the expected form")
                else:
                    nw, nl = vs[0].count("win"), vs[0].count("loss"); case = "a" if nw >= 3 and nl == 0 else ("c" if nw == 0 else "b")
                    names = lambda w: ", ".join(l for l, v_ in zip(labs, vs[0]) if v_ == w) or "none"
                    cmp("all datasets", "the rule of the plan", [("LST above", int(rm.group(1)), nw, None), ("their names", rm.group(2), names("win"), None), ("variant above", int(rm.group(3)), nl, None),
                                                                ("their names", rm.group(4), names("loss"), None), ("no difference", int(rm.group(5)), vs[0].count("tie"), None),
                                                                ("their names", rm.group(6), names("tie"), None), ("case", rm.group(7), case, None)])
            # ---- adjusted exact test, the other models, the share
            ln = line("  exact test of HR@10, adjusted over the five datasets:"); am = ln and re.search(r"below 0\.05 on (\d) \(([^)]*)\)$", ln)
            if not am: check(False, "block AA: the line of the adjusted test does not have the expected form")
            else:
                sig = [g["label"] + (" for LST" if g["hr"][0] > 0 else " for the variant") for g, a_ in zip(gs, adj) if a_ < 0.05]
                cmp("all datasets", "adjusted test", [("datasets below 0.05", int(am.group(1)), len(sig), None), ("their names", am.group(2), ", ".join(sig) or "none", None)])
            for kind, lab in OTH:
                ln = line(f"  the variant minus {lab}: HR@10")
                if not (ln and len(lists(ln)) == 2 and len(ranges(ln)) == 2): check(False, f"block AA: the line of the variant minus {lab} does not have the expected form"); continue
                pairs = []
                for nm, a_, (lo, hi) in zip(("HR@10", "NDCG@10"), lists(ln), ranges(ln)):
                    o = [g["oth"][(kind, nm)] for g in gs]
                    pairs += [(f"verdicts, {nm}", a_, [word(*x) for x in o], None), (f"smallest, {nm}", lo, min(x[0] for x in o), 0.0051), (f"largest, {nm}", hi, max(x[0] for x in o), 0.0051)]
                cmp("all datasets", f"the variant minus {lab}", pairs)
            ln = line("  share of the gain of LST over EASE in HR@10 that the variant reaches:"); hm = ln and re.search(r"reaches: (-?\d+)% to (-?\d+)%$", ln)
            if not hm: check(False, "block AA: the line of the share does not have the expected form")
            else: cmp("all datasets", "share of the gain", [("smallest", hm.group(1), min(g["share"] for g in gs), 0.51), ("largest", hm.group(2), max(g["share"] for g in gs), 0.51)])
            # ---- the share with the network without link tokens as its base (a line added to block AA on 21 December 2026)
            ln = line("  what the link tokens add to the network without them, LST minus LST without link tokens, HR@10 (block U):")
            tm = ln and re.search(r"\(block U\): ((?:[+-]\d+\.\d+(?:, )?){5}); share of it that the variant reaches \(the variant minus LST without link tokens, divided by it\): "
                                  r"((?:-?\d+%(?:, )?){5}); smallest and largest: (-?\d+)% to (-?\d+)%$", ln)
            if not tm: check(False, "block AA: the line of the share of what the link tokens add does not have the expected form")
            else:
                sh2 = [100.0 * g["oth"][("nolinks", "HR@10")][0] / g["tok"] for g in gs]
                cmp("all datasets", "share of what the link tokens add",
                    [(f"LST minus LST without link tokens, {g['label']}", a_, g["tok"], 0.0051) for g, a_ in zip(gs, tm.group(1).split(", "))]
                    + [(f"share, {g['label']}", a_.rstrip("%"), s_, 0.51) for g, a_, s_ in zip(gs, tm.group(2).split(", "), sh2)]
                    + [("smallest share", tm.group(3), min(sh2), 0.51), ("largest share", tm.group(4), max(sh2), 0.51)])
        check(wrong == 0 and len(got) == 5, f"block AA of the ledger: {len(got)} datasets, {compared} values and verdicts computed again, {wrong} differ")
        m = re.search(r"parameters: the branch on the statistics ([\d,]+); the set encoder and pooling that it replaces ([\d,]+); one network of the variant ([\d,]+); one network of the frozen LST ([\d,]+)", blk)
        led = tuple(int(x.replace(",", "")) for x in m.groups()) if m else None
        try:
            sys.path.insert(0, os.path.join(REPO, "exp")); sys.path.insert(0, REPO)
            import lsr_summary as S                                       # it loads exp/lsr.py first
            cnt = lambda *mods: sum(p.numel() for mod in mods for p in mod.parameters())
            frozen = S.L.LSR(11, 6, 4, 32, 4, 2, 0.1, "full"); new = S.SummaryLSR(11, 6, 4, 32, 4, 2, 0.1, "summary")
            mine = (cnt(new.summ), cnt(frozen.link, frozen.att, frozen.pool), cnt(new), cnt(frozen))
            check(mine == SIZES and led == SIZES, f"parameters, counted on the classes of exp/lsr_summary.py and exp/lsr.py: {mine}" + ("" if led == SIZES else f"; the ledger says {led}"))
        except ImportError:
            check(led == SIZES, f"parameters in the ledger: {led} (torch is not installed here: they were not counted again on the classes)")
elif have != 25:
    print(f"block AA is written only when all 25 runs exist ({have} now): part 5 skipped")
else:
    print(f"no ledger at {LEDGER}: part 5 skipped")

print("\nALL CHECKS PASSED" if not FAILED else f"\n{len(FAILED)} CHECK(S) FAILED")
sys.exit(1 if FAILED else 0)
