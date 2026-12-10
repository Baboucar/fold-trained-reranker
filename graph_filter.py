"""Training-free graph filter over the user-item graph (development code, CGP study).

A LightGCN-style model propagates d-dimensional embeddings, so its score matrix has rank d.
Propagating a user's raw interaction row through the same graph needs no parameters and is
full rank; this is the linear filter of GF-CF (Shen et al., CIKM 2021), and following it with a
sharpening term is the idea of BSPM (Choi et al., SIGIR 2023). With R the binary training
matrix and d_u, d_i its degrees:

    C  = R^T diag(d_u^-a) R, diagonal set to zero        item co-occurrence
    M  = diag(d_i^-b) C diag(d_i^-c)
    F1 = R M                                             three hops (a = 1, b = c = 0.5: GF-CF's linear filter)
    F2 = topK_row(F1) M                                  five hops
    g  = z( z(F1) + lam z(F2) )                          z = standardisation over the items of one user

lam < 0 sharpens. g is returned as a dense float16 table (users x items).

Leave-one-out values for training pairs. F1(u, p) of a training pair is inflated, because the
pair itself is in R: the co-occurrences contributed by u's own row are
    own(u, p) = d_p^-c d_u^-a (W_u - w_p),      w_j = d_j^-b,  W_u = sum of w_j over the items of u,
and removing the pair also lowers d_p by one. The value the filter would give the pair if it
were held out is therefore, exactly for the three-hop term,
    F1_loo(u, p) = (F1(u, p) - own(u, p)) ((d_p - 1) / d_p)^-c        (0 if d_p = 1).
`delta` is the corresponding change of g, (F1 - F1_loo) / (std_row(F1) std_row(z(F1) + lam z(F2))),
which leaves the row statistics and the five-hop term as they are (an approximation).

`top` lists, for every user, the TOP_N items with the highest g among the items the user has not
interacted with in training, best first: the filter's own recommendations, used as hard negatives.
"""
import os, time
import numpy as np
import scipy.sparse as sp

VERSION = 3                                                 # part of the cache name: raise it when the computation changes
TOP_N = 200


def _pw(x, e):
    out = np.zeros(len(x), np.float32); m = x > 0
    out[m] = np.power(x[m].astype(np.float64), -e); return out


def _z(X):
    mu = X.mean(1, keepdims=True); sd = X.std(1, keepdims=True) + 1e-12
    return (X - mu) / sd, sd[:, 0]


def operator(tu, ti, n_users, n_items, a, b, c):
    R = sp.csr_matrix((np.ones(len(tu), np.float32), (tu, ti)), shape=(n_users, n_items))
    R.data[:] = 1.0                                         # binary, whatever the multiplicity of a row
    R.sort_indices()
    du = np.asarray(R.sum(1)).ravel(); di = np.asarray(R.sum(0)).ravel()
    C = (R.T.tocsr() @ sp.diags(_pw(du, a)) @ R).tocsr()
    C.setdiag(0); C.eliminate_zeros()
    M = (sp.diags(_pw(di, b)) @ C @ sp.diags(_pw(di, c))).tocsr()
    return R, du, di, M


def filter_rows(R, M, us, lam, K):
    """g(u, .) in float32 for the users `us` (a slice or an index array): the arithmetic of build()
    before the table is stored in float16."""
    F1 = np.asarray((R[us] @ M).todense(), dtype=np.float32)
    z1, _ = _z(F1)
    if lam != 0:
        k = min(K, F1.shape[1] - 1)
        idx = np.argpartition(-F1, k, axis=1)[:, :k].copy(); rows = np.repeat(np.arange(F1.shape[0]), k)
        Fk = sp.csr_matrix((F1[rows, idx.ravel()], (rows, idx.ravel())), shape=F1.shape)
        z2, _ = _z(np.asarray((Fk @ M).todense(), dtype=np.float32))
        z1 = z1 + lam * z2
    return _z(z1)[0]


def build(tu, ti, n_users, n_items, a=0.5, b=1.0, c=0.25, lam=-0.5, K=200, chunk=500, log=None):
    """Returns (g, keys, delta, top): the float16 table, the sorted keys u * n_items + p of the training
    pairs, the leave-one-out correction of g for each of them (float32, same order), and the int32
    table [users, TOP_N] of each user's best non-training items."""
    t0 = time.time()
    R, du, di, M = operator(tu, ti, n_users, n_items, a, b, c)
    w = _pw(di, b); W = np.asarray(R @ w).ravel()
    dua = _pw(du, a); dic = _pw(di, c)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(di > 1, np.power(np.maximum(di - 1, 1) / np.maximum(di, 1), -c), 0.0).astype(np.float32)
    g = np.empty((n_users, n_items), np.float16)
    delta = np.empty(R.nnz, np.float32)
    n_top = min(TOP_N, n_items - int(du.max()) - 1); assert n_top > 0
    top = np.empty((n_users, n_top), np.int32)
    for s0 in range(0, n_users, chunk):
        s1 = min(n_users, s0 + chunk); Ru = R[s0:s1]
        F1 = np.asarray((Ru @ M).todense(), dtype=np.float32)
        z1, sd1 = _z(F1)
        if lam != 0:
            k = min(K, n_items - 1)
            idx = np.argpartition(-F1, k, axis=1)[:, :k].copy(); rows = np.repeat(np.arange(s1 - s0), k)
            Fk = sp.csr_matrix((F1[rows, idx.ravel()], (rows, idx.ravel())), shape=F1.shape)
            z2, _ = _z(np.asarray((Fk @ M).todense(), dtype=np.float32))
            z1 = z1 + lam * z2
        gz, sds = _z(z1)
        g[s0:s1] = gz.astype(np.float16)
        # leave-one-out correction for the training pairs of these users
        lo, hi = R.indptr[s0], R.indptr[s1]
        cols = R.indices[lo:hi]; rloc = np.repeat(np.arange(s1 - s0), np.diff(R.indptr[s0:s1 + 1]))
        f1 = F1[rloc, cols]
        own = dic[cols] * dua[s0 + rloc] * (W[s0 + rloc] - w[cols])
        f1_loo = np.maximum(f1 - own, 0.0) * ratio[cols]
        delta[lo:hi] = (f1 - f1_loo) / (sd1[rloc] * sds[rloc])
        gq = gz.astype(np.float32, copy=True); gq[rloc, cols] = -np.inf   # float32 values (no float16 ties), training items removed
        part = np.argpartition(-gq, n_top, axis=1)[:, :n_top]
        srt = np.argsort(-np.take_along_axis(gq, part, 1), axis=1, kind="stable")
        top[s0:s1] = np.take_along_axis(part, srt, 1)
    keys = np.repeat(np.arange(n_users, dtype=np.int64), np.diff(R.indptr)) * n_items + R.indices.astype(np.int64)
    if log:
        log(f"graph filter: a={a} b={b} c={c} lam={lam} K={K}; item-item operator {M.nnz} non-zeros; "
            f"table {g.nbytes / 1e9:.2f} GB; built in {time.time() - t0:.0f}s")
    return g, keys, delta, top


def cached(prefix, tu, ti, n_users, n_items, cache_dir, log=None, **kw):
    """build() with a disk cache keyed by the dataset, the settings and a hash of the training pairs
    themselves, so a table built from other pairs (another split, another conversion of the data) can
    never be returned."""
    import hashlib
    os.makedirs(cache_dir, exist_ok=True)
    pairs = np.unique(np.asarray(tu, np.int64) * n_items + np.asarray(ti, np.int64))
    h = hashlib.sha1(np.array([n_users, n_items], np.int64).tobytes() + pairs.tobytes()).hexdigest()[:10]
    name = (f"{os.path.basename(prefix)}_n{len(tu)}_a{kw.get('a', 0.5):g}_b{kw.get('b', 1.0):g}_c{kw.get('c', 0.25):g}"
            f"_lam{kw.get('lam', -0.5):g}_K{kw.get('K', 200)}_v{VERSION}_{h}")
    fg, fl = os.path.join(cache_dir, name + ".g.npy"), os.path.join(cache_dir, name + ".loo.npz")
    if os.path.exists(fg) and os.path.exists(fl):
        z = np.load(fl); assert np.array_equal(z["keys"], pairs), "cached filter does not match the training pairs"
        if log:
            log(f"graph filter: loaded {fg}")
        return np.load(fg, mmap_mode="r"), z["keys"], z["delta"], z["top"]
    g, keys, delta, top = build(tu, ti, n_users, n_items, log=log, **kw)
    tmp = fg + f".{os.getpid()}.tmp.npy"; np.save(tmp, g); os.replace(tmp, fg)
    tmp = fl + f".{os.getpid()}.tmp.npz"; np.savez(tmp, keys=keys, delta=delta, top=top); os.replace(tmp, fl)
    return g, keys, delta, top


def full_ranks(score_rows, users, targets, known_u, known_i):
    """Mid-rank (0 = top) of each target among all items, known items masked, target never masked.
    score_rows(us) must return a float array [len(us), n_items]."""
    order = np.argsort(known_u, kind="stable"); ku, ki = known_u[order], known_i[order]
    st = np.searchsorted(ku, users, side="left"); en = np.searchsorted(ku, users, side="right")
    out = np.zeros(len(users))
    for s0 in range(0, len(users), 1500):
        us = users[s0:s0 + 1500]; S = np.array(score_rows(us), dtype=np.float32)
        ar = np.arange(len(us)); tg = targets[s0:s0 + len(us)]; ts = S[ar, tg].copy()
        rows = np.repeat(ar, en[s0:s0 + len(us)] - st[s0:s0 + len(us)])
        cols = np.concatenate([ki[st[j]:en[j]] for j in range(s0, s0 + len(us))]) if rows.size else np.zeros(0, np.int64)
        S[rows, cols] = -np.inf; S[ar, tg] = ts
        out[s0:s0 + len(us)] = (S > ts[:, None]).sum(1) + 0.5 * ((S == ts[:, None]).sum(1) - 1)
    return out
