#!/usr/bin/env python
"""Checks of the sensitivity runs (results/lsr/sens), as planned in NOTES.md before the runs
("Sensitivity of LST to three of its settings").

    python exp/check_sens_runs.py [--sens DIR] [--ledger FILE] [--runlog FILE] [--runlog FILE] [--all]

1. Files: which of the 150 result files are there (six settings, five datasets, five fold seeds); the settings
   stored in each file are those of its name, and every other setting is the frozen one; the users and the ranks
   of EASE equal those of the final run of the same fold seed.
2. Training lists: every log reports the numbers of training lists and of held-out lists of the final run of the
   same fold seed, and the setting of its name.
3. Feature-MLP: the Feature-MLP that a run trains on its lists is compared with the Feature-MLP of the final run
   of the same fold seed. Where the final run was made on the machine of these runs (CUDA), the ranks must be
   equal. The list features do not depend on the three settings, so all runs of a dataset and fold seed must hold
   the same ranks of Feature-MLP.
4. Run logs (--runlog, once per file): every step ended with exit code 0.
5. Ledger (--ledger, default tables/lst/numbers.txt): the numbers of block X are computed again here from the
   result files, in another way than lst_tables.py computes them, and compared. The numbers of parameters are
   counted on the network class itself.

--all makes a missing result file or log an error. The program ends with exit code 1 if a check fails. No model is
trained and nothing is written.
"""
import os, re, sys, ast, numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(REPO, "results", "lsr")
def opt(k, d): return os.path.abspath(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
SENS = opt("--sens", os.path.join(RES, "sens")); LEDGER = opt("--ledger", os.path.join(REPO, "tables", "lst", "numbers.txt"))
RUNLOGS = [os.path.abspath(sys.argv[i + 1]) for i, a in enumerate(sys.argv) if a == "--runlog"]; ALL = "--all" in sys.argv
DATA = [("ml-1m", 1000, "recent", "MovieLens-1M"), ("amazon-beauty", 100, "recent", "Amazon Beauty"), ("pinterest-20", 300, "random", "Pinterest-20"),
        ("gowalla", 30, "random", "Gowalla"), ("yelp2018", 300, "random", "Yelp2018")]
SET = {"d16": ("16 hidden units", dict(d=16)), "d64": ("64 hidden units", dict(d=64)), "b1": ("1 block", dict(layers=1)), "b3": ("3 blocks", dict(layers=3)),
       "t8": ("8 link tokens", dict(L=8)), "t32": ("32 link tokens", dict(L=32))}
FROZEN = dict(d=32, layers=2, L=16, seeds=3, epochs=15, lr=0.002, wd=0.01, drop=0.1, bs=256, variant="full")
FAILED = []


def check(ok, msg):
    if not ok: FAILED.append(msg)
    print(("  ok    " if ok else "  FAIL  ") + msg)


def fname(v, name, s): return os.path.join(SENS, f"lsr_{v}_{name}_s{s}")
def lists_line(path):
    m = re.search(r"^(\S+): (\d+) training lists \((\d+) held out[^;]*; variant (\w+); d (\d+); layers (\d+)", open(path).read(), re.M); return m.groups() if m else None


# ------------------------------------------------------------------ 1 to 3
print(f"runs in {SENS}")
have = 0
for name, lam, rule, label in DATA:
    for s in range(5):
        tag = f"{name}_lam{lam}_{rule}_s{s}"; final = os.path.join(RES, "final", f"lsr_final_{name}_s{s}")
        Z = np.load(final + ".npz"); dev = ast.literal_eval(str(Z["args"]))["device"]; fin = lists_line(final + ".log")
        there = [v for v in SET if os.path.exists(fname(v, name, s) + ".npz")]; have += len(there)
        if not there: continue
        notes = []; ftr = {}
        for v in there:
            z = np.load(fname(v, name, s) + ".npz"); a = ast.literal_eval(str(z["args"])); want = dict(FROZEN); want.update(SET[v][1])
            if a["tag"] != tag or any(a[k] != want[k] for k in want): notes.append(f"{v}: stored settings {[(k, a[k]) for k in want if a[k] != want[k]] or a['tag']}")
            for part in ("test", "eval"):
                if not (np.array_equal(z[f"{part}_users"], Z[f"{part}_users"]) and np.array_equal(z[f"{part}_ease"], Z[f"{part}_ease"])): notes.append(f"{v}: users or ranks of EASE ({part}) differ from the final run")
            ftr[v] = z["test_ftr"]
            lg = fname(v, name, s) + ".log"
            if os.path.exists(lg):
                ll = lists_line(lg)
                if ll is None or fin is None or ll[:3] != fin[:3]: notes.append(f"{v}: the log reports {ll and ll[:3]}, the final run {fin and fin[:3]}")
                elif (ll[3], int(ll[4]), int(ll[5])) != ("full", want["d"], want["layers"]): notes.append(f"{v}: the log names the setting {ll[3:]}")
            elif ALL: notes.append(f"{v}: no log")
        # the six list features do not depend on the three settings, so Feature-MLP has the same ranks in all runs of a dataset and fold seed
        same = all(np.array_equal(ftr[v], ftr[there[0]]) for v in there)
        if not same: notes.append("Feature-MLP differs between the runs of this dataset and fold seed")
        nd = int((ftr[there[0]] != Z["test_ftr"]).sum())
        if dev == "cuda" and nd: notes.append(f"Feature-MLP differs from the final run for {nd} users although both were made on CUDA")
        check(not notes, f"{tag}: {len(there)} of 6 result files; Feature-MLP against the final run (made on {dev}): another rank for {nd} of {len(Z['test_ftr'])} users"
              + ("; " + "; ".join(notes) if notes else ""))
check(have == 150 or not ALL, f"result files: {have} of 150")

# ------------------------------------------------------------------ 4. run logs
for f in RUNLOGS:
    lines = [ln for ln in open(f).read().splitlines() if re.search(r": exit \d+ ", ln)]
    bad = [ln for ln in lines if not re.search(r": exit 0 ", ln)]
    check(lines and not bad, f"{os.path.basename(f)}: {len(lines)} steps, {len(lines) - len(bad)} with exit code 0" + (f"; failed: {bad[:3]}" if bad else ""))

# ------------------------------------------------------------------ 5. the ledger, block X, computed again
def H(r, k=10): return (np.asarray(r, float) < k).astype(float)
def G(r, k=10):
    r = np.asarray(r, float); g = np.zeros(r.shape); m = r < k; g[m] = 1.0 / np.log2(r[m] + 2.0); return g
def paired(x):
    n = x.shape[0]; mu = x.sum() / n; return 100.0 * mu, 100.0 * float(np.sqrt(((x - mu) ** 2).sum() / (n - 1) / n))
def word(d, se): return "no difference" if abs(d) < 2 * se else ("better" if d > 0 else "worse")
def close(a, b): return abs(float(a) - float(b)) <= 0.0051


if os.path.exists(LEDGER) and have == 150:
    text = open(LEDGER).read(); i = text.find("\nX. SENSITIVITY OF LST TO THREE SETTINGS")
    if i < 0: check(not ALL, f"the ledger {LEDGER} has no block X")
    else:
        blk = text[i + 1:]
        D = r"([+-][\d.]+) \(SE ([\d.]+), [^)]*?(better|worse|no difference)\)"
        PAT = re.compile(r"^    (?P<lab>.+?)\s+HR@10 (?P<hr>[\d.]+) \(sd over the fold seeds (?P<sd>[\d.]+); seeds (?P<seeds>[\d. ]+)\) NDCG@10 (?P<nd>[\d.]+); it minus LST: HR@10 " + D
                         + r", NDCG@10 " + D + r"; each fold seed alone, HR@10: (?P<each>.*?); validation item: HR@10 (?P<vhr>[\d.]+), it minus LST HR@10 " + D + r", NDCG@10 " + D + r"$")
        compared = wrong = rows = 0
        for name, lam, rule, label in DATA:
            a = blk.find(f"\n  {label}: frozen LST"); assert a >= 0, label
            b = min([x for x in [blk.find(f"\n  {l}: frozen LST", a + 1) for _, _, _, l in DATA] + [blk.find(" against the frozen LST: ", a), len(blk)] if x > a])
            lines = {m_.group("lab").strip(): m_ for m_ in (PAT.match(ln) for ln in blk[a:b].splitlines()) if m_}
            Zs = [np.load(os.path.join(RES, "final", f"lsr_final_{name}_s{s}.npz")) for s in range(5)]
            lst = np.vstack([z["test_lsr"] for z in Zs]); vlst = np.vstack([z["eval_lsr"] for z in Zs])
            for v, (lab, _) in SET.items():
                if lab not in lines: check(False, f"{label}, {lab}: not in block X of the ledger"); continue
                zs = [np.load(fname(v, name, s) + ".npz") for s in range(5)]
                R = np.vstack([z["test_lsr"] for z in zs]); Vv = np.vstack([z["eval_lsr"] for z in zs]); g = lines[lab].groups(); gd = lines[lab]; rows += 1
                per = [100.0 * float(H(r).mean()) for r in R]
                dh, sh = paired(H(R).mean(0) - H(lst).mean(0)); dn, sn = paired(G(R).mean(0) - G(lst).mean(0))
                vh, vsh = paired(H(Vv).mean(0) - H(vlst).mean(0)); vn, vsn = paired(G(Vv).mean(0) - G(vlst).mean(0))
                nums = re.findall(D, lines[lab].group(0))                 # the four differences in the order of the line: HR, NDCG, validation HR, validation NDCG
                assert len(nums) == 4, (label, lab, len(nums))
                pairs = [(gd.group("hr"), np.mean(per)), (gd.group("sd"), np.std(per, ddof=1)), (gd.group("nd"), 100.0 * float(G(R).mean())), (gd.group("vhr"), 100.0 * float(H(Vv).mean()))]
                pairs += list(zip(gd.group("seeds").split(), per))
                for (d_, s_, w_), (md, ms) in zip(nums, [(dh, sh), (dn, sn), (vh, vsh), (vn, vsn)]):
                    pairs += [(d_, md), (s_, ms)]
                    if w_ != word(md, ms): pairs.append((0, 1))          # a verdict that differs counts as a wrong value
                each = re.findall(r"([+-][\d.]+) \(", gd.group("each")); pairs += [(e_, paired(H(R[s]) - H(lst[s]))[0]) for s, e_ in enumerate(each)]
                off = [(a_, round(float(b_), 3)) for a_, b_ in pairs if not close(a_, b_)]
                if len(each) != 5: off.append(("fold seeds alone", len(each)))
                compared += len(pairs) + 4; wrong += len(off)
                if off: check(False, f"{label}, {lab}: the ledger and this program differ: {off}")
        check(wrong == 0 and rows == 30, f"block X of the ledger: {rows} rows (dataset and setting), {compared} values and verdicts computed again, {wrong} differ")
        m = re.search(r"parameters of one network: frozen LST ([\d,]+); (.*)", blk)
        try:
            import torch
            sys.path.insert(0, os.path.join(REPO, "exp")); sys.path.insert(0, REPO); import lsr
            def count(d, layers): return sum(p.numel() for p in lsr.LSR(11, 6, 4, d, 4, layers, 0.1, "full").parameters())
            mine = {"frozen": count(32, 2)}
            for v, (lab, ch) in SET.items(): mine[lab] = count(ch.get("d", 32), ch.get("layers", 2))
            led = {"frozen": int(m.group(1).replace(",", ""))}
            for part in m.group(2).split("; "): led[part.rsplit(" ", 1)[0]] = int(part.rsplit(" ", 1)[1].replace(",", ""))
            check(mine == led, f"parameters of one network, counted on the class of exp/lsr.py: {mine}" + ("" if mine == led else f"; the ledger says {led}"))
        except ImportError:
            print("  (torch is not installed here: the numbers of parameters were not counted again)")
elif have != 150:
    print(f"block X is written only when all 150 runs exist ({have} now): part 5 skipped")
else:
    print(f"no ledger at {LEDGER}: part 5 skipped")

print("\nALL CHECKS PASSED" if not FAILED else f"\n{len(FAILED)} CHECK(S) FAILED")
sys.exit(1 if FAILED else 0)
