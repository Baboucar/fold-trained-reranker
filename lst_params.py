#!/usr/bin/env python
"""Number of learned parameters of every re-ranker, counted from the model classes of the released code.

    python lst_params.py [--out DIR]     writes DIR/params.txt and DIR/tab_params.tex (DIR is tables/lst by default)

The classes are built with the settings of the paper (11 list features, 6 numbers per link token, 4 user numbers,
32 hidden units, 4 heads, 2 blocks); nothing is trained."""
import os, sys, types
import torch
REPO = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else os.path.join(REPO, "tables", "lst")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "exp")); sys.path.insert(0, REPO)
import lsr as LS, rerank_baselines as RB

ITEMS = [("MovieLens-1M", 3706), ("Amazon Beauty", 12101), ("Pinterest-20", 9916), ("Gowalla", 40981), ("Yelp2018", 38048)]
FC, FL, FU = 11, 6, 4
a = types.SimpleNamespace(d=32, layers=2, drop=0.1)
n = lambda net: sum(p.numel() for p in net.parameters())
out, rows = [], []

def lst(variant):
    net = LS.LSR(FC, FL, FU, d=32, nh=4, layers=2, p=0.1, variant=variant); used = n(net)
    # parts that the variant never calls are still created by the class; they are not counted
    if variant in ("nolinks", "plain"): used -= n(net.link) + n(net.att) + n(net.pool)
    if variant in ("nocc", "plain", "nolist"): used -= n(net.bias)
    return net, used

full, n_full = lst("full")
parts = dict(link=n(full.link), att=n(full.att), pool=n(full.pool), cand=n(full.cand), user=n(full.user), blocks=n(full.blocks), bias=n(full.bias), out=n(full.out), skip=n(full.skip))
assert sum(parts.values()) == n_full
out.append(f"LST: {n_full} parameters; parts {parts}; token encoder with pooling {parts['link'] + parts['att'] + parts['pool']}")
ftr = torch.nn.Sequential(torch.nn.Linear(FC, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
out.append(f"Feature-MLP: {n(ftr)}")
fixed = [("LST", n_full), ("Feature-MLP", n(ftr))]
for v, lab in (("nolinks", "LST without link tokens"), ("nocc", "LST without the attention bias"), ("nolist", "LST without attention across the list"), ("plain", "Plain list transformer")):
    fixed.append((lab, lst(v)[1])); out.append(f"{lab}: {fixed[-1][1]}")
for cls, lab in ((RB.PRM, "PRM-style"), (RB.Agg, "MLP on link statistics")):
    fixed.append((lab, n(cls(FC, FL, FU, 100, a)))); out.append(f"{lab}: {fixed[-1][1]}")
for lab, c in fixed: rows.append(f"{lab} & " + " & ".join(f"{c:,}" for _ in ITEMS) + "\\\\")
for cls, lab in ((RB.DIN, "DIN-style"), (RB.MIR, "MIR-style")):
    cs = [n(cls(FC, FL, FU, ni, a)) for _, ni in ITEMS]
    rows.append(f"{lab} & " + " & ".join(f"{c:,}" for c in cs) + "\\\\"); out.append(f"{lab}: " + ", ".join(f"{d} {c}" for (d, _), c in zip(ITEMS, cs)))
out.append(f"inputs of the MLP on link statistics: {FC + 4 * FL + 1 + FU}; inputs of LambdaMART: {FC + (4 * FL + 1) + 15 + FU}")
open(os.path.join(OUT, "tab_params.tex"), "w").write("\n".join(rows) + "\n")
open(os.path.join(OUT, "params.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
