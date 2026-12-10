"""Development check (VALIDATION ONLY, CPU): the fold-trained re-ranking head of fold_head.py with EASE
(exp/ease.py) as the first stage in place of the graph filter. Same recipe: shortlist of the K best unseen
items, a fold removes one random training item per user, EASE is refitted without those pairs, the removed
item is the label. The item-item operator of the features is the EASE weight matrix B (dense, signed):
    mmax   strongest single link max_j B(j, i) over the user's history
    mcount share of history items with a positive link to i
    mratio strongest link over the sum of the positive links

    python exp/ease_head.py <data prefix> <lam> [fold seed] [--recent] [--save ranks.npz]
--recent: folds remove each user's most recent training items (for data whose test item is the latest one).
"""
import os, sys, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, fold_head as FH, ease as E

K, NF, NH = 50, 5, 3
log = lambda *x: print(*x, flush=True)


def fit(tu, ti, nu, ni, lam):
    """EASE fitted on the pairs (tu, ti): binary matrix X, weights B (float32, C-ordered), item degrees.
    Above E.MAX_ITEMS items B comes from the in-place float32 path of ease.py."""
    if ni > E.MAX_ITEMS:
        X = E.sp.csr_matrix((np.ones(len(tu), np.float32), (tu, ti)), shape=(nu, ni)); X.data[:] = 1.0
        B = E.weights_lowmem(X, lam)
    else:
        X, G = E.gram(tu, ti, nu, ni); B = E.weights(G, lam).astype(np.float32); X = X.astype(np.float32)
    return X, B, np.asarray(X.sum(0)).ravel()


def lists(X, B, di, users, targets, mat=None, rows_ok=None, chunk=1000, exclude=None):
    """Shortlist (the K best items outside the user's pairs and other than exclude[u] >= 0), its features, the
    first-stage mid-rank of targets[u] among the eligible items and the first-stage values at mat[u, :].
    The targets enter only that rank and, with rows_ok (fold lists), the choice of the rows that are kept."""
    n = len(users); cand = np.empty((n, K), np.int64); gv = np.empty((n, K), np.float32); trank = np.empty(n)
    pm = np.empty(mat.shape, np.float32) if mat is not None else None
    for s0 in range(0, n, chunk):
        us = users[s0:s0 + chunk]; m = len(us); ar = np.arange(m); sl = slice(s0, s0 + m)
        S = np.asarray(X[us] @ B, dtype=np.float32)
        if mat is not None: pm[sl] = np.take_along_axis(S, mat[sl], 1)
        lo, hi = X.indptr[us], X.indptr[us + 1]
        S[np.repeat(ar, hi - lo), np.concatenate([X.indices[l:h] for l, h in zip(lo, hi)])] = -np.inf
        if exclude is not None:                              # a second held-out item that must not be ranked
            ex = exclude[sl]; ok = ex >= 0; S[ar[ok], ex[ok]] = -np.inf
        ts = S[ar, targets[sl]]; assert np.isfinite(ts).all(), "a target is among the masked items"
        trank[sl] = (S > ts[:, None]).sum(1) + 0.5 * ((S == ts[:, None]).sum(1) - 1)
        part = np.argpartition(-S, K, axis=1)[:, :K]; v = np.take_along_axis(S, part, 1); srt = np.argsort(-v, axis=1, kind="stable")
        cand[sl] = np.take_along_axis(part, srt, 1); gv[sl] = np.take_along_axis(v, srt, 1)
    assert np.isfinite(gv).all()
    keep = np.arange(n) if rows_ok is None else np.where((cand == targets[:, None]).any(1))[0]
    m = len(keep); F = dict(g=gv[keep], logrank=np.tile(np.log1p(np.arange(K, dtype=np.float32)), (m, 1)),
                            logpop=np.log1p(di[cand[keep]]).astype(np.float32),
                            mmax=np.zeros((m, K), np.float32), mcount=np.zeros((m, K), np.float32), mratio=np.zeros((m, K), np.float32))
    for r, j in enumerate(keep):
        u = users[j]; h = X.indices[X.indptr[u]:X.indptr[u + 1]]; sub = B[np.ix_(h, cand[j])]
        mx = sub.max(0); pos = np.maximum(sub, 0)
        F["mmax"][r] = mx; F["mcount"][r] = (sub > 0).mean(0); F["mratio"][r] = np.maximum(mx, 0) / (pos.sum(0) + 1e-12)
    W = dict(users=users, cand=cand, gv=gv, trank=trank, probes={"mat": pm})
    return W, F, keep


def world(tu, ti, nu, ni, lam, users, targets, mat=None, rows_ok=None, chunk=1000, exclude=None):
    X, B, di = fit(tu, ti, nu, ni, lam)
    out = lists(X, B, di, users, targets, mat, rows_ok, chunk, exclude); del B
    return out


def pair_times(prefix, tu, ti, ni):
    """Timestamp of every training pair (the largest one of repeated rows), from column 4 of the training file."""
    raw = np.loadtxt(prefix + ".train.rating", dtype=np.int64, usecols=(0, 1, 3)); ts = {}
    for u, i, t in raw.tolist():
        k = u * ni + i; ts[k] = max(ts.get(k, -1), t)
    return np.array([ts[k] for k in (tu * ni + ti).tolist()], np.int64)


def fit_heads(tu, ti, nu, ni, lam, seed=0, times=None, t0=None):
    """Heads trained on NF folds of the pairs (tu, ti). A fold removes one item per user: a random one, or,
    when `times` is given, the user's (f+1)-th most recent one (ties in time broken at random)."""
    t0 = t0 or time.time(); rng = np.random.default_rng(seed); du = np.bincount(tu, minlength=nu)
    order = np.argsort(tu, kind="stable"); ki = ti[order]; ptr = np.searchsorted(tu[order], np.arange(nu + 1))
    hu = np.where(du >= NF + 2)[0]
    if times is None:
        perm = {int(u): rng.permutation(int(du[u]))[:NF] for u in hu}
    else:
        tb = times[order]; perm = {int(u): np.lexsort((rng.random(int(du[u])), -tb[ptr[u]:ptr[u + 1]]))[:NF] for u in hu}
    TR = {k: [] for k in FH.FEATS}; Y = []
    for f in range(NF):
        hq = np.array([ki[ptr[u] + perm[int(u)][f]] for u in hu], np.int64)
        drop = np.isin(tu * ni + ti, hu * ni + hq); assert drop.sum() == len(hu)
        WF, X, ok = world(tu[~drop], ti[~drop], nu, ni, lam, hu, hq, rows_ok=True)
        for k in FH.FEATS: TR[k].append(X[k])
        Y.append((WF["cand"][ok] == hq[ok, None]).argmax(1))
        log(f"fold {f}: {len(ok)} lists; fold EASE HR@10 of the removed item {100 * (WF['trank'] < 10).mean():.2f}; {time.time() - t0:.0f}s")
    TR = {k: np.concatenate(v) for k, v in TR.items()}; y = torch.from_numpy(np.concatenate(Y))
    Xt, st = FH.design(TR)
    return [FH.train_head(Xt, y, s) for s in range(NH)], st


def main():
    prefix, lam = sys.argv[1], float(sys.argv[2]); t0 = time.time()
    seed = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else 0
    D = R.load_data(prefix); nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
    vu, vt, vm = D["val_users"].astype(np.int64), D["val_mat"][:, 0].astype(np.int64), D["val_mat"].astype(np.int64)
    WV, XV, _ = world(tu, ti, nu, ni, lam, vu, vt, mat=vm)
    log(f"{os.path.basename(prefix)}: EASE lam {lam:g}; validation target in the shortlist of {K}: {100 * (WV['cand'] == vt[:, None]).any(1).mean():.1f}%; {time.time() - t0:.0f}s")
    times = pair_times(prefix, tu, ti, ni) if "--recent" in sys.argv else None
    if times is not None: log("folds remove the most recent training items")
    heads, st = fit_heads(tu, ti, nu, ni, lam, seed, times, t0); Xv, _ = FH.design(XV, st)
    with torch.no_grad(): SV = [h(Xv).squeeze(-1).numpy() for h in heads]
    re = FH.evaluate(WV, WV["gv"], vt, vm); hs = FH.zl(np.mean([FH.zl(s) for s in SV], 0)); rh = FH.evaluate(WV, hs, vt, vm)
    log("VALIDATION (full ranking HR@10 NDCG@10 | sampled HR@10 NDCG@10)")
    for nm, r in (("EASE", re), (f"EASE + head (mean of {NH})", rh)):
        log(f"  {nm:28s} {FH.met(r[0])[0]:6.2f} {FH.met(r[0])[1]:6.2f} | {FH.met(r[1])[0]:6.2f} {FH.met(r[1])[1]:6.2f}")
    log("  head, one seed each: " + " ".join(f"{FH.met(FH.evaluate(WV, s, vt, vm)[0])[0]:.2f}" for s in SV))
    d, se = FH.paired(rh[0], re[0]); log(f"  head minus EASE: {d:+.2f} (paired SE {se:.2f}); {time.time() - t0:.0f}s")
    if "--save" in sys.argv:
        np.savez(sys.argv[sys.argv.index("--save") + 1], users=vu, ease=re[0], head=rh[0])


if __name__ == "__main__":
    main()
