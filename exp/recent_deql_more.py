#!/usr/bin/env python
"""Continuation of the DEQL search (NOTES.md, 18 December 2026; made after the test results of the first search).

    python exp/recent_deql_more.py <data prefix> [--out DIR]

Starts from results/lsr/recent/deql_<name>.json (written by exp/recent_baselines.py; every setting evaluated there
counts as already seen) and repeats, from DEQL's selected setting: (a) b over the grid of b, with the edge rule,
times the two versions at the selected (p, lam); (b) the neighbouring values of p and of lam, on the grids widened by
the edge values, at the selected (b, version). It stops when a round leaves the selection unchanged, after at most
three rounds. Selection by validation HR@10. The test item is read once for the final selection; if the selection
is the one of the first search, its test ranks are copied instead. Writes deql_cont_<name>.json and .npz; the
files of the first search are not changed.
"""
import os, sys, json, shutil, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import recent_baselines as RB

KEYS = ("p", "lam", "b", "zd")


def main():
    a = sys.argv; prefix = a[1]; name = os.path.basename(prefix)
    out_dir = a[a.index("--out") + 1] if "--out" in a else os.path.join(os.path.dirname(HERE), "results", "lsr", "recent")
    J = json.load(open(os.path.join(out_dir, f"deql_{name}.json")))
    first = {k: J["selected"][k] for k in KEYS}
    S = RB.Search("deql-cont"); S.rows = [dict(r) for r in J["search"]]
    n0 = len(S.rows)
    RB.log(f"{name}: {n0} settings from the first search; DEQL selected there {json.dumps(first)} (validation HR@10 "
           f"{J['validation_hr10']:.2f})")
    D = RB.R.load_data(prefix); L = None
    def run(prm):
        nonlocal L
        if L is None:
            L = RB.Linear(D)
        S.add(prm, L.ranks("deql", prm, "val")["deql"])
    p_all = sorted(set(RB.P_GRID) | set(RB.EXT["p"][0]) | set(RB.EXT["p"][1]))
    lam_all = sorted(set(RB.LAM_GRID) | set(RB.EXT["lam"][0]) | set(RB.EXT["lam"][1]))
    for rnd in range(1, 4):
        start = {k: S.best(model="deql")[k] for k in KEYS}
        for b in RB.B_GRID:                                                       # (a)
            for zd in (False, True):
                prm = dict(model="deql", p=start["p"], lam=start["lam"], b=b, zd=zd)
                if not S.seen(prm):
                    run(prm)
        d = S.best(model="deql")
        RB.extend(S, "b", RB.B_GRID, run, dict(model="deql", p=d["p"], lam=d["lam"], zd=d["zd"]))
        d = S.best(model="deql")
        for p in RB.neighbours(p_all, d["p"]):                                    # (b)
            for lam in RB.neighbours(lam_all, d["lam"]):
                prm = dict(model="deql", p=p, lam=lam, b=d["b"], zd=d["zd"])
                if not S.seen(prm):
                    run(prm)
        end = {k: S.best(model="deql")[k] for k in KEYS}
        RB.log(f"round {rnd}: selection {json.dumps(end)}" + (" (unchanged, stop)" if end == start else ""))
        if end == start:
            break
    sel = S.best(model="deql"); prm = dict(model="deql", **{k: sel[k] for k in KEYS})
    out = dict(selected=prm, validation_hr10=sel["hr10"], validation_ndcg10=sel["ndcg10"], first_search_selected=first,
               settings_first_search=n0, settings_added=len(S.rows) - n0)
    base = os.path.join(out_dir, f"deql_cont_{name}")
    if {k: sel[k] for k in KEYS} == first:
        shutil.copyfile(os.path.join(out_dir, f"deql_{name}.npz"), base + ".npz")
        out.update(test_hr10=J["test_hr10"], test_ndcg10=J["test_ndcg10"], test_from="first search (same selection)")
        RB.log(f"{name}: selection unchanged; test ranks copied from the first search")
    else:
        if L is None:
            L = RB.Linear(D)
        r = L.ranks("deql", prm, "test")["deql"]; h, n = RB.metrics(r)
        np.savez(base + ".npz", test_users=D["test_users"], test_ranks=r)
        out.update(test_hr10=h, test_ndcg10=n, test_from="this continuation")
        RB.log(f"{name}: DEQL continuation selected {json.dumps(prm)}: validation HR@10 {sel['hr10']:.2f}; "
               f"TEST full ranking HR@10 {h:.2f} NDCG@10 {n:.2f}")
    with open(base + ".json", "w") as fh:
        json.dump(dict(out, search=S.rows), fh, indent=1)
    RB.log(f"wrote {base}.json and .npz ({len(S.rows) - n0} settings added)")


if __name__ == "__main__":
    main()
