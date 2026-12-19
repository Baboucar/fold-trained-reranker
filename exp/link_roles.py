"""Other choices of the links and another attention bias for the link-set re-ranker (analysis of 19 December 2026,
made after the test runs; the plan is in NOTES.md, Part 3, "Roles of the EASE weights").

exp/link_lists.py keeps, for a candidate, the history items with the largest and the smallest EASE weights, and it
stores the EASE weights between the candidates for the attention bias. For the SAME shortlists (read from the cache
of exp/link_lists.py) this file writes what other rules give:
    Tcos    link tokens of the LK history items with the largest cosine to the candidate (ties: order of the history)
    Trand   link tokens of LK history items drawn at random, separately for every candidate
    CCcos   the cosine between two candidates, zero on the diagonal
and, in a small second file per world, the number of history items of every list.
A token holds the five numbers of exp/link_lists.py; only the choice of the history items differs. With at most LK
history items every rule keeps all links, in the order of the frozen rule.

Every world (validation item, test item, the five folds) is formed again as in exp/link_lists.py: same pairs, same
EASE fit (link_lists.fold_worlds forms the folds; nothing in the earlier files is changed). Checks, which stop the
program: the tokens of the frozen rule, the number of tokens, the weights between the candidates and the user
numbers are computed again in the same loop and must equal the cache; the users and the removed items of every fold
must equal the cached ones. No target enters any of the new arrays.

    python exp/link_roles.py <data prefix> <lam> <cache dir> <out dir> [--recent] [--seed 0]
"""
import os, sys, gc, time, hashlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import link_lists as LL

EH, R, K, log = LL.EH, LL.R, LL.K, LL.log
LK, LNEG = 16, 4                # the frozen model reads 16 tokens: the first 12 and the last 4 of the cached order (lsr.prep)


def build(X, B, di, C, rng):
    """New arrays for the kept lists of the cached world C, and the check of the frozen rule against C."""
    users = C["users"][C["keep"]]; cand = C["cand"][C["keep"]]; n = len(users); F = len(LL.LINK); L, LN = LL.L, LL.LN
    T0, NT0, CC0, U0 = C["T"], C["NT"], C["CC"], C["U"]; assert T0.shape == (n, K, L, F) and CC0.shape == (n, K, K, 2)
    Tc = np.zeros((n, K, LK, F), np.float16); Tr = np.zeros((n, K, LK, F), np.float16); NTa = np.zeros((n, K), np.int16)
    CCc = np.empty((n, K, K), np.float16); mh = np.zeros(n, np.int32)
    Xc = X.tocsc(); lp = np.log1p(di).astype(np.float32); sq = np.sqrt(np.maximum(di, 1.0)).astype(np.float32)
    bad = dict(T=0, NT=0, CC=0, U=0); nlong = 0; shared = np.zeros(2)
    for r in range(n):
        u = users[r]; c = cand[r]; h = X.indices[X.indptr[u]:X.indptr[u + 1]]; m = len(h); Xk = Xc[:, c]
        fwd = B[np.ix_(h, c)]; rev = B[np.ix_(c, h)].T                      # [m, K], as in link_lists.tokens
        co = np.asarray((Xc[:, h].T @ Xk).todense(), dtype=np.float32)
        cos = co / (sq[h][:, None] * sq[c][None, :])
        pj = np.broadcast_to(lp[h][:, None], (m, K))
        vals = (fwd, rev, np.log1p(co), cos, pj)
        # the frozen rule of link_lists.tokens, computed again and compared with the cache
        order = np.argsort(-fwd, axis=0, kind="stable")                      # per candidate: strongest link first
        if m > L:
            order = np.concatenate([order[:L - LN], order[m - LN:]], 0)
        k = order.shape[0]; t = np.zeros((K, L, F), np.float16)
        for f, A in enumerate(vals):
            t[:, :k, f] = np.take_along_axis(A, order, 0).T
        blk = B[np.ix_(c, c)]
        bad["T"] += int((t != T0[r]).sum()); bad["NT"] += int((NT0[r] != k).sum())
        bad["CC"] += int((blk.astype(np.float16) != CC0[r, :, :, 0]).sum() + (blk.T.astype(np.float16) != CC0[r, :, :, 1]).sum())
        bad["U"] += int((np.array((np.log1p(m), lp[h].mean(), lp[h].std(), np.log1p(m) - np.log1p(K)), np.float32) != U0[r]).sum())
        # the other rules; with at most LK history items every rule keeps all links
        kk = min(m, LK)
        if m <= LK:
            oc = orr = order
        else:
            e16 = np.concatenate([order[:LK - LNEG], order[k - LNEG:]], 0)   # what the frozen model reads (lsr.prep)
            oc = np.argsort(-cos, axis=0, kind="stable")[:LK]                # the LK largest cosines
            orr = np.argsort(rng.random((m, K)), axis=0)[:LK]                # LK history items at random, per candidate
            me = np.zeros((m, K), bool); np.put_along_axis(me, e16, True, 0); nlong += 1
            shared += (np.take_along_axis(me, oc, 0).sum(), np.take_along_axis(me, orr, 0).sum())
        for f, A in enumerate(vals):
            Tc[r, :, :kk, f] = np.take_along_axis(A, oc, 0).T; Tr[r, :, :kk, f] = np.take_along_axis(A, orr, 0).T
        NTa[r] = kk; mh[r] = m
        g = np.asarray((Xk.T @ Xk).todense(), dtype=np.float32) / (sq[c][:, None] * sq[c][None, :]); np.fill_diagonal(g, 0.0)
        CCc[r] = g
    info = (f"{n} lists; more than {LK} history items in {100 * nlong / max(n, 1):.1f}% of them, where the cosine rule keeps "
            f"{shared[0] / max(nlong * K, 1):.2f} and the random rule {shared[1] / max(nlong * K, 1):.2f} of the {LK} links of the frozen rule; "
            f"entries that differ from the cache: tokens {bad['T']}, number of tokens {bad['NT']}, weights between candidates {bad['CC']}, user numbers {bad['U']}")
    return dict(Tcos=Tc, Trand=Tr, NTa=NTa, CCcos=CCc), mh, info, sum(bad.values())


def main():
    a = sys.argv; prefix, lam, cache, out = a[1], float(a[2]), a[3], a[4]; t0 = time.time(); recent = "--recent" in a
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 0
    os.makedirs(out, exist_ok=True); name = os.path.basename(prefix)
    D = R.load_data(prefix); nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
    vu, xu = D["val_users"].astype(np.int64), D["test_users"].astype(np.int64)
    times = EH.pair_times(prefix, tu, ti, ni) if recent else None
    tag = f"{name}_lam{lam:g}_{'recent' if recent else 'random'}_s{seed}"
    log(f"{name}: {nu} users, {ni} items, {len(tu)} training pairs; EASE lam {lam:g}; folds {'recent' if recent else 'random'}; seed {seed}")
    fit = {}

    def side(part, tu_w, ti_w, users, k):
        """Writes the new arrays of one world. `users` are the users that exp/link_lists.py passes for it."""
        z = np.load(os.path.join(cache, f"{tag}_{part}.npz")); C = {key: z[key] for key in z.files}
        assert len(C["users"]) == len(users) and (C["users"] == users).all(), f"{part}: the users of the cache differ"
        key = hashlib.sha1(tu_w.tobytes() + ti_w.tobytes()).hexdigest()
        if fit.get("key") != key:                                            # validation and test world share one fit
            fit.clear(); gc.collect(); fit.update(key=key, val=EH.fit(tu_w, ti_w, nu, ni, lam))
        X, B, di = fit["val"]
        arrays, mh, info, nbad = build(X, B, di, C, np.random.default_rng([20261219, seed, k]))
        log(f"{part}: {info}; {time.time() - t0:.0f}s")
        assert nbad == 0, f"{part}: the cache is not reproduced"
        np.savez(os.path.join(out, f"{tag}_{part}_roles.npz"), ck=C["cand"][C["keep"]].astype(np.int32), **arrays)
        np.savez(os.path.join(out, f"{tag}_{part}_hist.npz"), users=C["users"][C["keep"]], m=mh)   # history length of every list
        return {key: C[key] for key in ("keep", "cand", "trank", "targets", "y") if key in C}

    side("eval", tu, ti, vu, 0)
    side("test", tu, ti, xu, 1)
    state = dict(f=0)

    def world(tu_f, ti_f, nu_, ni_, lam_, users, targets, mat=None, rows_ok=None, exclude=None):
        f = state["f"]; state["f"] += 1
        C = side(f"fold{f}", tu_f, ti_f, users, 2 + f)
        assert (C["targets"] == targets).all(), f"fold {f}: the removed items of the cache differ"
        state["y"] = C["y"]
        return dict(keep=C["keep"], cand=C["cand"], trank=C["trank"])

    LL.world = world                                                         # link_lists.fold_worlds forms the folds
    for f, Wf in LL.fold_worlds(tu, ti, nu, ni, lam, seed, times if recent else None, t0):
        assert (Wf["y"] == state["y"]).all(), f"fold {f}: the positions of the removed items differ"
    assert state["f"] == LL.NF
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
