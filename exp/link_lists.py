"""Shortlists of EASE with the links themselves (development of the link-set re-ranker; CPU only).

For every shortlist item i of a user with history H this file keeps, next to the six features of
exp/ease_head.py, a SET OF LINK TOKENS: one token per history item j, with
    fwd   B(j, i)   the EASE weight from the history item to the candidate (their sum is the EASE score)
    rev   B(i, j)   the weight in the other direction
    co    number of users who have both items
    cos   co / sqrt(deg(j) deg(i))
    popj  log(1 + deg(j))
If the history has more than L items, the L - LN tokens with the largest fwd and the LN tokens with the smallest
fwd are kept. It also keeps the K x K block of B between the candidates and a few numbers per user.

"Worlds" are built exactly as in exp/ease_head.py (same EASE fit, same lists, same folds), by calling its
functions; nothing in the frozen files is changed.

    python exp/link_lists.py <data prefix> <lam> <out dir> [--recent] [--dev latest] [--seed 0] [--test]
--dev latest   development on the training data only: every user's latest training item is removed and becomes
               the target (the user's test item is the latest one of all); folds are then formed in what is left
--test         also writes the test world (final runs only, after the design is frozen)
"""
import os, sys, time, numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, fold_head as FH, ease as E, ease_head as EH

K, NF = EH.K, EH.NF
L, LN = 32, 8
LINK = ("fwd", "rev", "co", "cos", "popj")
log = EH.log


def tokens(X, B, di, users, cand):
    """Link tokens [n, K, L, 5] (float16), number of tokens per list item [n, K], candidate block [n, K, K, 2]
    and user numbers [n, 4] for the lists `cand` of `users` (X, B, di as returned by EH.fit)."""
    n = len(users); F = len(LINK)
    T = np.zeros((n, K, L, F), np.float16); NT = np.zeros((n, K), np.int16)
    CC = np.empty((n, K, K, 2), np.float16); U = np.empty((n, 4), np.float32)
    Xc = X.tocsc(); lp = np.log1p(di).astype(np.float32); sq = np.sqrt(np.maximum(di, 1.0)).astype(np.float32)
    ar = np.arange(K)
    for r in range(n):
        u = users[r]; c = cand[r]; h = X.indices[X.indptr[u]:X.indptr[u + 1]]; m = len(h)
        fwd = B[np.ix_(h, c)]; rev = B[np.ix_(c, h)].T                      # [m, K]
        co = np.asarray((Xc[:, h].T @ Xc[:, c]).todense(), dtype=np.float32)
        cos = co / (sq[h][:, None] * sq[c][None, :])
        pj = np.broadcast_to(lp[h][:, None], (m, K))
        order = np.argsort(-fwd, axis=0, kind="stable")                      # per candidate: strongest link first
        if m > L:
            order = np.concatenate([order[:L - LN], order[m - LN:]], 0)
        k = order.shape[0]
        for f, A in enumerate((fwd, rev, np.log1p(co), cos, pj)):
            T[r, :, :k, f] = np.take_along_axis(A, order, 0).T
        NT[r] = k
        blk = B[np.ix_(c, c)]; CC[r, :, :, 0] = blk; CC[r, :, :, 1] = blk.T
        U[r] = (np.log1p(m), lp[h].mean(), lp[h].std(), np.log1p(m) - np.log1p(K))
    return T, NT, CC, U


def world(tu, ti, nu, ni, lam, users, targets, mat=None, rows_ok=None, exclude=None):
    """EH.world plus the link tokens of the rows that are kept."""
    X, B, di = EH.fit(tu, ti, nu, ni, lam)
    W, F, keep = EH.lists(X, B, di, users, targets, mat, rows_ok, 1000, exclude)
    T, NT, CC, U = tokens(X, B, di, users[keep], W["cand"][keep])
    del B
    out = dict(users=users, cand=W["cand"], gv=W["gv"], trank=W["trank"], keep=keep, T=T, NT=NT, CC=CC, U=U,
               **{"F_" + k: v for k, v in F.items()})
    if mat is not None: out["pm"] = W["probes"]["mat"]
    return out


def fold_worlds(tu, ti, nu, ni, lam, seed=0, times=None, t0=None):
    """The NF fold worlds of EH.fit_heads (same users, same removed items, same order of the random draws)."""
    t0 = t0 or time.time(); rng = np.random.default_rng(seed); du = np.bincount(tu, minlength=nu)
    order = np.argsort(tu, kind="stable"); ki = ti[order]; ptr = np.searchsorted(tu[order], np.arange(nu + 1))
    hu = np.where(du >= NF + 2)[0]
    if times is None:
        perm = {int(u): rng.permutation(int(du[u]))[:NF] for u in hu}
    else:
        tb = times[order]; perm = {int(u): np.lexsort((rng.random(int(du[u])), -tb[ptr[u]:ptr[u + 1]]))[:NF] for u in hu}
    for f in range(NF):
        hq = np.array([ki[ptr[u] + perm[int(u)][f]] for u in hu], np.int64)
        drop = np.isin(tu * ni + ti, hu * ni + hq); assert drop.sum() == len(hu)
        Wf = world(tu[~drop], ti[~drop], nu, ni, lam, hu, hq, rows_ok=True)
        ok = Wf["keep"]; Wf["y"] = (Wf["cand"][ok] == hq[ok, None]).argmax(1); Wf["targets"] = hq
        log(f"fold {f}: {len(ok)} lists; fold EASE HR@10 of the removed item {100 * (Wf['trank'] < 10).mean():.2f}; {time.time() - t0:.0f}s")
        yield f, Wf


def save(path, Wd):
    np.savez(path, **{k: v for k, v in Wd.items() if v is not None})


def main():
    a = sys.argv; prefix, lam, out = a[1], float(a[2]), a[3]; t0 = time.time(); recent = "--recent" in a
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 0
    dev = a[a.index("--dev") + 1] if "--dev" in a else "val"
    os.makedirs(out, exist_ok=True); name = os.path.basename(prefix)
    D = R.load_data(prefix); nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
    vu, vt, vm = D["val_users"].astype(np.int64), D["val_mat"][:, 0].astype(np.int64), D["val_mat"].astype(np.int64)
    times = EH.pair_times(prefix, tu, ti, ni) if (recent or dev == "latest") else None
    tag = f"{name}_lam{lam:g}_{'recent' if recent else 'random'}_s{seed}" + ("_devlatest" if dev == "latest" else "")
    log(f"{name}: {nu} users, {ni} items, {len(tu)} training pairs; EASE lam {lam:g}; folds {'recent' if recent else 'random'}; seed {seed}; dev target: {dev}")
    if "--selfcheck" in a:
        # no metric is printed: the test lists and every input of the network must not depend on the test item
        xu, xt, xm = D["test_users"].astype(np.int64), D["test_mat"][:, 0].astype(np.int64), D["test_mat"].astype(np.int64)
        vitem = np.full(nu, -1, np.int64); vitem[vu] = vt; keys = tu * ni + ti
        assert not np.isin(xu * ni + xt, keys).any() and not np.isin(vu * ni + vt, keys).any() and not (vitem[xu] == xt).any()
        W1 = world(tu, ti, nu, ni, lam, xu, xt, mat=xm, exclude=vitem[xu]); W2 = world(tu, ti, nu, ni, lam, xu, xm[:, 1].copy(), mat=xm, exclude=vitem[xu])
        same = all((W1[k] == W2[k]).all() for k in ["cand", "gv", "keep", "T", "NT", "CC", "U"] + [k for k in W1 if k.startswith("F_")])
        log(f"selfcheck: shortlists, link tokens and all other inputs identical under different test targets: {bool(same)}; "
            f"validation item absent from every test shortlist: {bool((W1['cand'] != vitem[xu][:, None]).all())}; "
            f"training items absent from the test shortlists: {not np.isin(xu[:, None] * ni + W1['cand'], keys).any()}")
        return
    if dev == "latest":
        # training data only: remove each user's latest training item (ties at random) and predict it
        rng = np.random.default_rng(99); du = np.bincount(tu, minlength=nu); users = np.where(du >= NF + 3)[0]
        order = np.argsort(tu, kind="stable"); ptr = np.searchsorted(tu[order], np.arange(nu + 1)); Lt = np.empty(len(users), np.int64)
        for j, u in enumerate(users):
            idx = order[ptr[u]:ptr[u + 1]]; t = times[idx]; Lt[j] = ti[rng.choice(idx[t == t.max()])]
        drop = np.isin(tu * ni + ti, users * ni + Lt); assert drop.sum() == len(users)
        tu, ti, times = tu[~drop], ti[~drop], times[~drop]
        dummy = np.stack([Lt, Lt], 1); We = world(tu, ti, nu, ni, lam, users, Lt, mat=dummy); We["targets"] = Lt; We["mat"] = dummy
    else:
        We = world(tu, ti, nu, ni, lam, vu, vt, mat=vm); We["targets"] = vt; We["mat"] = vm
    save(os.path.join(out, tag + "_eval.npz"), We)
    log(f"evaluation world ready: target in the shortlist of {K}: {100 * (We['cand'] == We['targets'][:, None]).any(1).mean():.1f}%; "
        f"EASE HR@10 {100 * (We['trank'] < 10).mean():.2f}; {time.time() - t0:.0f}s")
    if "--test" in a:
        assert dev == "val"
        xu, xt, xm = D["test_users"].astype(np.int64), D["test_mat"][:, 0].astype(np.int64), D["test_mat"].astype(np.int64)
        vitem = np.full(nu, -1, np.int64); vitem[vu] = vt
        Wt = world(tu, ti, nu, ni, lam, xu, xt, mat=xm, exclude=vitem[xu]); Wt["targets"] = xt; Wt["mat"] = xm
        save(os.path.join(out, tag + "_test.npz"), Wt); del Wt
    del We
    for f, Wf in fold_worlds(tu, ti, nu, ni, lam, seed, times if recent else None, t0):
        save(os.path.join(out, tag + f"_fold{f}.npz"), Wf)
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
