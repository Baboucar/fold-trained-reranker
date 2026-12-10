"""GF-CF (Shen et al., CIKM 2021) under the protocol of this study. Training-free, CPU only.

Follows the released code (github.com/yshenaw/GF_CF, Table3&4/model.py, class GF_CF):
    R_hat = D_u^-1/2 R D_i^-1/2
    score(u, .) = r_u R_hat^T R_hat + 0.3 r_u D_i^-1/2 V V^T D_i^1/2,    V = top-256 right singular vectors of R_hat
with the released values 256 and 0.3 (nothing is tuned). r_u is the binary training row. An item without
training interactions gets D_i^1/2 = 0 here (the released code divides by zero for it).

    python exp/gfcf.py <data prefix>             validation metrics only
    python exp/gfcf.py <data prefix> --test      also the test metrics (for the final tables, not for development)
"""
import os, sys, time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, graph_filter as gf

K_SVD, W_IDEAL = 256, 0.3


def build(tu, ti, nu, ni):
    Rm = sp.csr_matrix((np.ones(len(tu), np.float64), (tu, ti)), shape=(nu, ni)); Rm.data[:] = 1.0
    du = np.asarray(Rm.sum(1)).ravel(); di = np.asarray(Rm.sum(0)).ravel()
    dui = np.where(du > 0, np.power(np.maximum(du, 1), -0.5), 0.0); dii = np.where(di > 0, np.power(np.maximum(di, 1), -0.5), 0.0)
    Rh = (sp.diags(dui) @ Rm @ sp.diags(dii)).tocsr()
    _, s, vt = svds(Rh.tocsc(), k=min(K_SVD, min(nu, ni) - 1), random_state=0)
    G = (Rh.T @ Rh).tocsr()                                 # item-item matrix of the linear filter (diagonal kept, as released)
    dis = np.where(di > 0, np.sqrt(di), 0.0)
    def rows(us):
        Ru = Rm[us]
        u2 = np.asarray((Ru @ G).todense())
        u1 = ((Ru @ sp.diags(dii)) @ vt.T) @ vt * dis[None, :]
        return u2 + W_IDEAL * u1
    return rows, float(s.min())


def sampled(score_rows, users, mat, drop_dup=True, k=10):
    """Mirror of run_exp.eval_sampled: column 0 is the held-out item, mid-rank for ties."""
    rank = np.zeros(len(users))
    for s0 in range(0, len(users), 1500):
        us = users[s0:s0 + 1500]; m = mat[s0:s0 + len(us)]; S = score_rows(us)
        s = np.take_along_axis(S, m, 1)
        keep = (m[:, 1:] != m[:, :1]) if drop_dup else np.ones_like(m[:, 1:], dtype=bool)
        rank[s0:s0 + len(us)] = ((s[:, 1:] > s[:, :1]) & keep).sum(1) + 0.5 * ((s[:, 1:] == s[:, :1]) & keep).sum(1)
    return rank


def metrics(r, k=10):
    h = r < k; return 100 * h.mean(), 100 * np.where(h, 1 / np.log2(r + 2), 0).mean()


def main():
    prefix = sys.argv[1]; t0 = time.time()
    D = R.load_data(prefix); nu, ni = D["n_users"], D["n_items"]
    rows, smin = build(D["tu"], D["ti"], nu, ni)
    print(f"GF-CF on {os.path.basename(prefix)}: {nu} users, {ni} items, {len(D['tu'])} training pairs; "
          f"smallest of the {K_SVD} singular values {smin:.4f}; built in {time.time() - t0:.0f}s", flush=True)
    rf = gf.full_ranks(rows, D["val_users"], D["val_mat"][:, 0], D["tu"], D["ti"])
    rs = sampled(rows, D["val_users"], D["val_mat"])
    print("validation  full ranking HR@10 %.2f NDCG@10 %.2f | sampled HR@10 %.2f NDCG@10 %.2f" % (*metrics(rf), *metrics(rs)), flush=True)
    if "--test" in sys.argv:
        # at test time the validation interaction is known: it is masked, and it is not part of the filter's input
        rf = gf.full_ranks(rows, D["test_users"], D["test_mat"][:, 0], D["known_u"], D["known_i"])
        rs = sampled(rows, D["test_users"], D["test_mat"])
        print("test        full ranking HR@10 %.2f NDCG@10 %.2f | sampled HR@10 %.2f NDCG@10 %.2f" % (*metrics(rf), *metrics(rs)), flush=True)


if __name__ == "__main__":
    main()
