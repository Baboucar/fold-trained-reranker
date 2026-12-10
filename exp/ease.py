"""EASE (Steck, "Embarrassingly shallow autoencoders for sparse data", WWW 2019) under the protocol of this study.
Closed form, CPU only:
    G = X^T X + lam I,   P = G^-1,   B = I - P diag(1 / diag(P))   (so diag(B) = 0),   score(u, .) = x_u B
X is the binary training matrix. The only hyper-parameter, lam, is chosen on validation (full-ranking HR@10,
the selection rule of the study) from LAMS. The item-item matrix is dense. The plain path (float64, numpy inv)
needs about 3 * 8 * n_items^2 bytes (Gowalla, 40,981 items: about 40 GB). Above MAX_ITEMS items, or with
--lowmem, one float32 matrix is inverted in place by Cholesky (LAPACK potrf + potri): 4 * n_items^2 bytes
(Gowalla: 6.7 GB). The two paths are compared on MovieLens-1M with --lowmem.

    python exp/ease.py <data prefix>             validation metrics for every lam
    python exp/ease.py <data prefix> --test      also the test metrics of the selected lam (final tables only)
"""
import os, sys, time, numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, graph_filter as gf
from gfcf import sampled, metrics

LAMS = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
MAX_ITEMS = 15000


def gram(tu, ti, nu, ni):
    X = sp.csr_matrix((np.ones(len(tu), np.float64), (tu, ti)), shape=(nu, ni)); X.data[:] = 1.0
    return X, np.asarray((X.T @ X).todense(), dtype=np.float64)


def weights(G, lam):
    A = G.copy(); A[np.diag_indices_from(A)] += lam
    P = np.linalg.inv(A); B = P / (-np.diag(P)[None, :]); B[np.diag_indices_from(B)] = 0.0
    return B


def weights_lowmem(X, lam, blk=2000):
    """Same B as weights(), float32, one n_items x n_items array in memory, nothing copied."""
    from scipy.linalg import lapack
    ni = X.shape[1]; Xc = X.tocsc().astype(np.float32); Xt = Xc.T.tocsr()
    A = np.zeros((ni, ni), dtype=np.float32, order="F")
    for c0 in range(0, ni, blk):
        A[:, c0:c0 + blk] = (Xt @ Xc[:, c0:c0 + blk]).toarray()
    A[np.diag_indices_from(A)] += np.float32(lam)
    c, info = lapack.spotrf(A, lower=1, overwrite_a=1); assert info == 0 and np.shares_memory(c, A), info
    P, info = lapack.spotri(c, lower=1, overwrite_c=1); assert info == 0 and np.shares_memory(P, A), info
    for i0 in range(0, ni, blk):                             # potri fills the lower triangle only
        d = P[i0:i0 + blk, i0:i0 + blk]; il = np.tril_indices(d.shape[0], -1); d.T[il] = d[il]
        P[i0:i0 + blk, i0 + blk:] = P[i0 + blk:, i0:i0 + blk].T
    # P is symmetric, so scaling its ROWS gives B^T; the transpose is then B as a C-ordered view, which the
    # sparse product of the scoring step reads without copying (an F-ordered matrix is copied whole there)
    dg = np.diag(P).copy()
    for c0 in range(0, ni, blk):
        P[:, c0:c0 + blk] /= -dg[:, None]
    P[np.diag_indices_from(P)] = 0.0
    return P.T


def main():
    prefix = sys.argv[1]; t0 = time.time()
    D = R.load_data(prefix); nu, ni = D["n_users"], D["n_items"]
    low = ni > MAX_ITEMS or "--lowmem" in sys.argv
    lams = tuple(float(x) for x in sys.argv[sys.argv.index("--lams") + 1].split(",")) if "--lams" in sys.argv else LAMS
    if low:
        X = sp.csr_matrix((np.ones(len(D["tu"]), np.float32), (D["tu"], D["ti"])), shape=(nu, ni)); X.data[:] = 1.0
        weights_of = lambda lam: weights_lowmem(X, lam)
        print(f"low-memory path: one float32 {ni} x {ni} matrix ({4 * ni * ni / 2**30:.1f} GB), inverted in place", flush=True)
    else:
        X, G = gram(D["tu"], D["ti"], nu, ni); weights_of = lambda lam: weights(G, lam)
    print(f"EASE on {os.path.basename(prefix)}: {nu} users, {ni} items, {len(D['tu'])} training pairs", flush=True)
    best = None
    for lam in lams:
        B = None; B = weights_of(lam); rows = lambda us: np.asarray(X[us] @ B)
        rf = gf.full_ranks(rows, D["val_users"], D["val_mat"][:, 0], D["tu"], D["ti"])
        rs = sampled(rows, D["val_users"], D["val_mat"])
        mf, ms = metrics(rf), metrics(rs)
        print("lam %-6g validation  full ranking HR@10 %.2f NDCG@10 %.2f | sampled HR@10 %.2f NDCG@10 %.2f | %.0fs"
              % (lam, *mf, *ms, time.time() - t0), flush=True)
        if best is None or mf[0] > best[1]: best = (lam, mf[0])
    edge = " (at the edge of the grid)" if best[0] in (lams[0], lams[-1]) else ""
    print(f"selected lam {best[0]:g}{edge}: validation full-ranking HR@10 {best[1]:.2f}", flush=True)
    if "--test" in sys.argv:
        # as for the other models: fitted without the validation interaction, which is masked at test time
        B = None; B = weights_of(best[0]); rows = lambda us: np.asarray(X[us] @ B)
        rf = gf.full_ranks(rows, D["test_users"], D["test_mat"][:, 0], D["known_u"], D["known_i"])
        rs = sampled(rows, D["test_users"], D["test_mat"])
        print("test        full ranking HR@10 %.2f NDCG@10 %.2f | sampled HR@10 %.2f NDCG@10 %.2f" % (*metrics(rf), *metrics(rs)), flush=True)


if __name__ == "__main__":
    main()
