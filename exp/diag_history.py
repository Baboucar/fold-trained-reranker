#!/usr/bin/env python
"""Diagnostic on development data only (17 December 2026, made after the first test results were known).

On the MovieLens-1M development target (each user's latest training item, `--dev latest` caches), the DIN-style
and MIR-style comparison re-rankers of exp/rerank_baselines.py did as well as LST. Both read the user's 32 MOST
RECENT history items through learned item vectors. This script asks which of the two carries their accuracy:
it runs exp/rerank_baselines.py unchanged, except that the history of every list is 32 of the user's training
items drawn at random (all of them when there are 32 or fewer), so the order of the history is lost and the item
vectors stay. If their accuracy falls to LST's level or below, the order of the history was their advantage.

    python exp/diag_history.py <cache dir> <tag> <data prefix> --models din,mir --part eval [--lsr f.npz] [--save f.npz]

Arguments as for exp/rerank_baselines.py. The model files and the comparison file itself are not changed.
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rerank_baselines as RB


def histories_random(D, prefix, tag, worlds, seed=0):
    """RB.histories with the order ignored: [rows, LH] history items (padded with 0) and mask, the kept rows of
    every world in order; a list's history is the user's training items as the EASE model of that list saw them,
    32 of them at random."""
    nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
    if tag.endswith("_devlatest"):                     # the evaluation world of a --dev latest cache removed the latest item
        ev = worlds["eval"]; drop = np.isin(tu * ni + ti, ev["users"] * ni + ev["targets"]); tu, ti = tu[~drop], ti[~drop]
    order = np.argsort(tu, kind="stable"); tu, ti = tu[order], ti[order]
    ptr = np.searchsorted(tu, np.arange(nu + 1)); rng = np.random.default_rng(seed); out = {}
    for name, w in worlds.items():
        keep = w["keep"]; us = w["users"][keep]
        rem = w["targets"][keep] if name.startswith("fold") else np.full(len(us), -1)
        H = np.zeros((len(us), RB.LH), np.int64); M = np.zeros((len(us), RB.LH), bool)
        for r, (u, q) in enumerate(zip(us, rem)):
            h = ti[ptr[u]:ptr[u + 1]]; h = h[h != q]
            if len(h) > RB.LH:
                h = h[rng.permutation(len(h))[:RB.LH]]
            H[r, :len(h)] = h; M[r, :len(h)] = True
        out[name] = (H, M)
    return out


if __name__ == "__main__":
    RB.histories = histories_random
    RB.log("diagnostic: history = 32 training items at random (order ignored), see exp/diag_history.py")
    RB.main()
