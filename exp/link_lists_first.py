#!/usr/bin/env python
"""Shortlists and link tokens of another first stage in place of EASE. Made AFTER all test results were known; the plan
and the rule for reading the result are in NOTES.md ("LST on the shortlists of DEQL"), written before any run.

exp/link_lists.py builds, for one dataset and one fold seed, the lists on which LST is trained and scored. It takes
the item-item weights from one function, ease_head.fit. This file calls exp/link_lists.py with that one function
exchanged, so that the weights are those of DEQL (exp/recent_baselines.py) with the setting that was selected for DEQL
alone (results/lsr/recent/deql_<name>.json). Nothing else is exchanged: the shortlist of 50, the link tokens and the
rule that keeps 16 of them, the list features, the weights between the candidates, the folds and their random draws,
and the files that are written. The frozen files are imported and not changed. Where a log line of exp/link_lists.py
says EASE, the first stage of the run is meant.

    python exp/link_lists_first.py deql <data prefix> <lam> <out dir> [--recent] [--seed 0] [--test] [--selfcheck]
    python exp/link_lists_first.py ease <data prefix> <lam> <out dir> ...   nothing is exchanged (a check: the files must
                                                                             equal those of exp/link_lists.py)

<lam> goes into the names of the files, as in exp/link_lists.py; with deql it must be the lam of the selected setting.
Use an out dir of its own: the names do not say which first stage built a file.

The diagonal of the DEQL matrix is set to zero. It does not enter the score of an item that the user has not
interacted with, so the ranking of DEQL is unchanged, and the weights between the candidates then have the form that
they have with EASE (zero for a candidate with itself).
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, scipy.sparse as sp                 # numpy before anything else, as in exp/link_lists.py
import link_lists as LL
import recent_baselines as RB


def selected(name):
    """The setting that was selected for DEQL alone on the validation item (the DEQL of the main table)."""
    j = json.load(open(os.path.join(os.path.dirname(HERE), "results", "lsr", "recent", f"deql_{name}.json")))
    s = j["selected"]; assert s["model"] == "deql", s
    return dict(p=float(s["p"]), lam=float(s["lam"]), b=float(s["b"]), zd=bool(s["zd"]))


def deql_fit(prm):
    """A function with the arguments and the results of ease_head.fit: binary matrix X (float32), weights B (float32,
    C-ordered, zero diagonal; score(u, .) = x_u B) and item degrees, for DEQL with the setting prm."""
    def fit(tu, ti, nu, ni, lam):
        assert float(lam) == prm["lam"], (lam, prm["lam"])
        dt = np.float64 if ni <= RB.MAX64 else np.float32                    # as exp/recent_baselines.py
        X = sp.csr_matrix((np.ones(len(tu), dt), (tu, ti)), shape=(nu, ni)); X.data[:] = 1.0
        Xc = X.tocsc(); Xt = Xc.T.tocsr(); g = np.asarray(X.sum(0), dtype=np.float64).ravel()
        A = np.zeros((ni, ni), dtype=dt, order="F"); RB.gram_into(A, Xc, Xt)
        RB.inverse_inplace(A, prm["p"] / (1.0 - prm["p"]) * g + prm["lam"])
        B = RB.deql_inplace(A, Xc, Xt, g, prm["p"], prm["lam"], prm["b"], prm["zd"])
        B[np.diag_indices_from(B)] = 0.0
        if B.dtype != np.float32: B = np.ascontiguousarray(B, dtype=np.float32)
        del A, Xc, Xt
        X = X.astype(np.float32)
        return X, B, np.asarray(X.sum(0)).ravel()
    return fit


def main():
    a = sys.argv
    assert len(a) > 4 and a[1] in ("deql", "ease"), "usage: link_lists_first.py deql|ease <data prefix> <lam> <out dir> [options of exp/link_lists.py]"
    which = a[1]; del a[1]                                                   # what is left is the command line of exp/link_lists.py
    if which == "deql":
        prm = selected(os.path.basename(a[1]))
        assert float(a[2]) == prm["lam"], f"the lam of the selected DEQL setting is {prm['lam']:g}"
        LL.EH.fit = deql_fit(prm)
        LL.log(f"first stage: DEQL with the setting selected for DEQL alone: p {prm['p']:g}, lam {prm['lam']:g}, b {prm['b']:g}, zero diagonal in its own solution: {prm['zd']}; "
               "the diagonal of the matrix is set to zero for the lists")
    else:
        LL.log("first stage: EASE; nothing is exchanged, this run must give the files of exp/link_lists.py")
    LL.main()


if __name__ == "__main__":
    main()
