#!/usr/bin/env python
"""Recent closed-form baselines under the protocol of this study (CPU only; nothing in the frozen files is changed).

  EDLAE     Steck, "Autoencoders that don't overfit towards the identity", NeurIPS 2020 (zero diagonal).
  DEQL      Guo, Li, Zhou, Zhou and Jin, "Generalizing linear autoencoder recommenders with decoupled expected
            quadratic loss", ICLR 2026. Official code: github.com/coderaBruce/DEQL, models/model.py (MIT licence).
  Turbo-CF  Park, Shin and Shin, "Turbo-CF: matrix decomposition-free graph filtering for fast recommendation",
            SIGIR 2024. Official code: github.com/jindeok/Turbo-CF, main.py and utils.py (MIT licence).

Protocol, as for EASE in exp/ease.py: every model is fitted on the training file minus each user's validation item
(run_exp.load_data); each setting of the grid ranks the validation item among all items with the training items
masked (the rules of graph_filter.full_ranks: mid-rank ties, the target never masked); the setting with the best
full-ranking validation HR@10 is selected; with --test, the selected setting ranks the test item once, with the
training and validation items masked. The grids and the selection rules are in NOTES.md (17 December 2026), written
before any run.

DEQL in one matrix. With a = 1, the official code inverts H0 = c1 X^T X + diag((d1 - c1) g + L), with g = diag(X^T X),
c1 = (1-p)^2 p + (1-p)^3 b^2 and d1 = (1-p) p + (1-p)^2 b^2. As (d1 - c1) / c1 = p / (1 - p) for every b,
    H0^-1 = P / c1,   P = (X^T X + diag(p / (1 - p) g + lam))^-1,   lam = L / c1.
Its other matrices (V, E1, E2) are X^T X scaled on and off the diagonal, so S1 = H0^-1 V and S2 = H0^-1 E1 are a
multiple of I plus H0^-1 times a diagonal matrix, and column i of B needs only column i of P and of X^T X. One float
n x n array is therefore enough: it is inverted in place by Cholesky (as exp/ease.py) and then overwritten, block by
block, with B^T. The "check" mode compares this file with the official code of both papers on a small dataset.

    python exp/recent_baselines.py <data prefix> edlae|deql|turbocf [--test] [--out DIR]
    python exp/recent_baselines.py <data prefix> ease --lam LAM [--test] [--out DIR]   (check against the study's EASE)
    python exp/recent_baselines.py <data prefix> check <DEQL repo> <Turbo-CF repo>
"""
import os, sys, time, json, numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R

MAX64 = 15000                                    # as exp/ease.py: float64 up to this many items, float32 above
P_GRID = (0.1, 0.2, 0.33, 0.5, 0.8)
LAM_GRID = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
B_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
ALPHA_GRID = (0.4, 0.5, 0.6, 0.7)
S_GRID = (0.6, 0.8, 1.0, 1.2, 1.4)
# one more step beyond each edge, used at most twice (NOTES.md)
EXT = {"p": ((0.05, 0.02), (0.9, 0.95)), "lam": ((3.0, 1.0), (10000.0, 30000.0)), "b": ((0.1, 0.05), (3.0, 4.0)),
       "alpha": ((0.3, 0.2), (0.8, 0.9)), "s": ((0.4, 0.2), (1.6, 1.8))}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ----------------------------------------------------------------------------------------------- evaluation
def ranks_multi(score_rows, users, targets, known_u, known_i, nout=1, bs=1500):
    """graph_filter.full_ranks for nout score arrays at once (same rules, same float32 cast):
    score_rows(us) returns a list of nout arrays [len(us), n_items]."""
    order = np.argsort(known_u, kind="stable"); ku, ki = known_u[order], known_i[order]
    st = np.searchsorted(ku, users, side="left"); en = np.searchsorted(ku, users, side="right")
    out = np.zeros((nout, len(users)))
    for s0 in range(0, len(users), bs):
        us = users[s0:s0 + bs]; ar = np.arange(len(us)); tg = targets[s0:s0 + len(us)]
        rows = np.repeat(ar, en[s0:s0 + len(us)] - st[s0:s0 + len(us)])
        cols = np.concatenate([ki[st[j]:en[j]] for j in range(s0, s0 + len(us))]) if rows.size else np.zeros(0, np.int64)
        for o, S in enumerate(score_rows(us)):
            S = np.array(S, dtype=np.float32); ts = S[ar, tg].copy()
            S[rows, cols] = -np.inf; S[ar, tg] = ts
            out[o, s0:s0 + len(us)] = (S > ts[:, None]).sum(1) + 0.5 * ((S == ts[:, None]).sum(1) - 1)
    return out


def metrics(r):
    h = r < 10
    return 100 * h.mean(), 100 * np.where(h, 1.0 / np.log2(r + 2.0), 0.0).mean()


def part(D, which):
    if which == "val":
        return D["val_users"], D["val_mat"][:, 0], D["tu"], D["ti"]
    return D["test_users"], D["test_mat"][:, 0], D["known_u"], D["known_i"]


# ----------------------------------------------------------------------------------------------- linear models
def train_matrix(D, dt):
    X = sp.csr_matrix((np.ones(len(D["tu"]), dt), (D["tu"], D["ti"])), shape=(D["n_users"], D["n_items"]))
    X.data[:] = 1.0
    return X


def gram_into(A, Xc, Xt, blk=2000):
    for c0 in range(0, A.shape[1], blk):
        A[:, c0:c0 + blk] = (Xt @ Xc[:, c0:c0 + blk]).toarray()


def inverse_inplace(A, add, blk=2000):
    """A (F-ordered, holding X^T X) becomes (X^T X + diag(add))^-1, full and symmetric, in place (as exp/ease.py)."""
    from scipy.linalg import lapack
    A[np.diag_indices_from(A)] += add.astype(A.dtype)
    potrf, potri = (lapack.spotrf, lapack.spotri) if A.dtype == np.float32 else (lapack.dpotrf, lapack.dpotri)
    c, info = potrf(A, lower=1, overwrite_a=1); assert info == 0 and np.shares_memory(c, A), info
    P, info = potri(c, lower=1, overwrite_c=1); assert info == 0 and np.shares_memory(P, A), info
    n = A.shape[0]
    for i0 in range(0, n, blk):                                  # potri fills the lower triangle only
        d = A[i0:i0 + blk, i0:i0 + blk]; il = np.tril_indices(d.shape[0], -1); d.T[il] = d[il]
        A[i0:i0 + blk, i0 + blk:] = A[i0 + blk:, i0:i0 + blk].T


def zero_diag_inplace(A, blk=2000):
    """A holds a symmetric P. B = I - P diag(1 / diag P) (EASE, EDLAE): A becomes B^T; returns B (C-ordered view)."""
    dg = np.diag(A).copy()
    for c0 in range(0, A.shape[1], blk):
        A[:, c0:c0 + blk] /= -dg[:, None]                        # row r divided by -P_rr: row r of B^T
    A[np.diag_indices_from(A)] = 0.0
    return A.T


def deql_inplace(A, Xc, Xt, g, p, lam, b, zero_diag, blk=512):
    """A holds P = (X^T X + diag(p / (1 - p) g + lam))^-1 (symmetric). A becomes B^T, where B is the solution of the
    official code (models/model.py: EDLAE_b_geq_0_L2const, or EDLAE_b_geq_0_diag0_L2const if zero_diag) with
    a = 1, this b and p, and L2const = lam * c1; returns B (C-ordered view). Rows J of A are read before they are
    written, and later blocks read only their own rows, so the overwrite is safe."""
    b2 = b * b; q = 1.0 - p
    c1 = q * q * p + q ** 3 * b2; d1 = q * p + q * q * b2       # G0 of the official code: off-diagonal, diagonal
    c2 = q * p + q * q * b2;      d2 = q * b2                   # V
    c3 = q * q * p * (b2 - 1.0);  d3 = q * p * (b2 - 1.0)       # E1 (E2 = E1 with a zero diagonal)
    h = (d1 - c1) * g + lam * c1                                # H0 = c1 X^T X + diag(h)
    w = (d2 - c2) * g - (c2 / c1) * h                           # S1 = (c2 / c1) I + H0^-1 diag(w)
    v = (d3 - c3) * g - (c3 / c1) * h                           # S2 = (c3 / c1) I + H0^-1 diag(v)
    n = A.shape[0]
    for j0 in range(0, n, blk):
        J = np.arange(j0, min(j0 + blk, n)); m = len(J); ar = np.arange(m)
        Hc = np.array(A[J, :].T, dtype=np.float64) / c1         # columns J of H0^-1
        S2 = Hc * v[J]; S2[J, ar] += c3 / c1
        S1 = Hc * w[J]; S1[J, ar] += c2 / c1
        s2ii, s1ii, hii = S2[J, ar].copy(), S1[J, ar].copy(), Hc[J, ar].copy()
        S = S1 - (s1ii / (1.0 + s2ii)) * S2; del S1             # s of the official loop
        T = Hc - (hii / (1.0 + s2ii)) * S2; del S2, Hc          # t (equal to s_corr of the zero-diagonal version)
        E2 = (Xt @ Xc[:, J]).toarray().astype(np.float64) * c3; E2[J, ar] = 0.0
        es, et = (E2 * S).sum(0), (E2 * T).sum(0); del E2
        Bc = S - (es / (1.0 + et)) * T
        if zero_diag:                                           # corr_term of the official code reduces to this
            Bc -= (Bc[J, ar] / T[J, ar]) * T
        A[J, :] = Bc.T
    return A.T


class Linear:
    """EASE, EDLAE and DEQL with one float n x n array (float64 up to MAX64 items, float32 above)."""

    def __init__(self, D):
        self.D = D; n = D["n_items"]; self.dt = np.float64 if n <= MAX64 else np.float32
        self.X = train_matrix(D, self.dt); self.Xc = self.X.tocsc(); self.Xt = self.Xc.T.tocsr()
        self.g = np.asarray(self.X.sum(0), dtype=np.float64).ravel()
        self.A = np.zeros((n, n), dtype=self.dt, order="F")
        log(f"linear models: {n} x {n} {np.dtype(self.dt).name} matrix ({self.A.nbytes / 2**30:.1f} GB)")

    def fit(self, model, prm):
        gram_into(self.A, self.Xc, self.Xt)
        if model == "ease":
            add = np.full(len(self.g), prm["lam"])
        else:
            add = prm["p"] / (1.0 - prm["p"]) * self.g + prm["lam"]
        inverse_inplace(self.A, add)
        if model in ("ease", "edlae"):
            return zero_diag_inplace(self.A)
        return deql_inplace(self.A, self.Xc, self.Xt, self.g, prm["p"], prm["lam"], prm["b"], prm["zd"])

    def ranks(self, model, prm, which):
        B = self.fit(model, prm); X = self.X
        r = ranks_multi(lambda us: [np.asarray(X[us] @ B)], *part(self.D, which))[0]
        return {model: r}


# ----------------------------------------------------------------------------------------------- Turbo-CF
class Turbo:
    FILTERS = (1, 2, 3)

    def __init__(self, D):
        self.D = D; n = D["n_items"]
        self.X = train_matrix(D, np.float32)
        self.P = np.empty((n, n), dtype=np.float32)              # C-ordered
        try:
            import torch; self.torch = torch
        except ImportError:
            self.torch = None
        log(f"Turbo-CF: {n} x {n} float32 matrix ({self.P.nbytes / 2**30:.1f} GB); dense products with "
            f"{'torch' if self.torch is not None else 'numpy'}")

    def build(self, alpha, s, blk=2000):
        """P of the official main.py: R_norm = D_U^-alpha R D_I^(alpha - 1), P = R_norm^T R_norm, P **= s.
        Users or items without training interactions get weight 0 (the official code would divide by zero)."""
        X = self.X; du = np.asarray(X.sum(1), dtype=np.float64).ravel(); di = np.asarray(X.sum(0), dtype=np.float64).ravel()
        ru = np.zeros_like(du); ru[du > 0] = du[du > 0] ** (-alpha)
        ci = np.zeros_like(di); ci[di > 0] = di[di > 0] ** (alpha - 1.0)
        Rn = (sp.diags(ru) @ X.astype(np.float64) @ sp.diags(ci)).tocsr()
        Rc = Rn.tocsc(); Rt = Rc.T.tocsr()
        for c0 in range(0, self.P.shape[1], blk):
            self.P[:, c0:c0 + blk] = (Rt @ Rc[:, c0:c0 + blk]).toarray()
        if s != 1.0:
            np.power(self.P, np.float32(s), out=self.P)

    def scores(self, us):
        """The three filters of the official main.py for users us: R P, R (2P - P^2), R (P + 0.01 (-P^3 + 10 P^2 - 29 P))."""
        Y1 = np.asarray(self.X[us] @ self.P)
        if self.torch is not None:
            Pt = self.torch.from_numpy(self.P); Y2 = (self.torch.from_numpy(Y1) @ Pt); Y3 = (Y2 @ Pt).numpy(); Y2 = Y2.numpy()
        else:
            Y2 = Y1 @ self.P; Y3 = Y2 @ self.P
        return [Y1, 2.0 * Y1 - Y2, Y1 + 0.01 * (-Y3 + 10.0 * Y2 - 29.0 * Y1)]

    def ranks_all(self, alpha, s, which):
        self.build(alpha, s)
        r = ranks_multi(self.scores, *part(self.D, which), nout=3)
        return {f: r[k] for k, f in enumerate(self.FILTERS)}


# ----------------------------------------------------------------------------------------------- search
def neighbours(grid, x):
    g = sorted(grid); i = g.index(x)
    return [g[j] for j in (i - 1, i, i + 1) if 0 <= j < len(g)]


class Search:
    """Evaluates settings on the validation item, remembers every result, selects by full-ranking HR@10."""

    def __init__(self, name):
        self.name, self.rows, self.t0 = name, [], time.time()

    def add(self, prm, r):
        h, n = metrics(r); self.rows.append(dict(prm, hr10=h, ndcg10=n))
        log(f"{self.name} {json.dumps(prm)}: validation HR@10 {h:.2f} NDCG@10 {n:.2f} ({time.time() - self.t0:.0f}s)")

    def seen(self, prm):
        return any(all(row.get(k) == v for k, v in prm.items()) for row in self.rows)

    def best(self, **fix):
        ok = [r for r in self.rows if all(r.get(k) == v for k, v in fix.items())]
        return max(ok, key=lambda r: r["hr10"])


def extend(search, key, grid, run, fix):
    """Edge rule of NOTES.md: while the selected value of `key` (other keys fixed at `fix`) is at an edge of the
    values tried, try the next value beyond that edge (at most two more values per side)."""
    low, high = EXT[key]; tried = sorted(set(grid))
    for _ in range(2):
        b = search.best(**fix); x = b[key]; vals = sorted({r[key] for r in search.rows if all(r.get(k) == v for k, v in fix.items())})
        if x == vals[0] and x <= tried[0]:
            nxt = next((v for v in low if v < x), None)
        elif x == vals[-1] and x >= tried[-1]:
            nxt = next((v for v in high if v > x), None)
        else:
            return
        if nxt is None:
            return
        prm = {k: b[k] for k in b if k not in ("hr10", "ndcg10")}; prm[key] = nxt
        if not search.seen(prm):
            run(prm)
        tried.append(nxt); tried.sort()


def run_linear(D, model, test, lam_fixed=None):
    """model "deql" searches EDLAE's grid first (its starting point) and reports both EDLAE and DEQL."""
    L = Linear(D); S = Search(model)
    def run(prm):
        m = prm.get("model", model)
        S.add(prm, L.ranks(m, prm, "val")[m])
    if model == "ease":
        run(dict(lam=lam_fixed))
    else:
        for p in P_GRID:                                             # EDLAE grid (also DEQL's starting point)
            for lam in LAM_GRID:
                run(dict(model="edlae", p=p, lam=lam))
        e = S.best(model="edlae")
        extend(S, "lam", LAM_GRID, run, dict(model="edlae", p=e["p"]))
        extend(S, "p", P_GRID, run, dict(model="edlae", lam=S.best(model="edlae")["lam"]))
        if model == "deql":
            e = S.best(model="edlae")
            for b in B_GRID:                                         # stage 1
                for zd in (False, True):
                    run(dict(model="deql", p=e["p"], lam=e["lam"], b=b, zd=zd))
            d = S.best(model="deql")
            extend(S, "b", B_GRID, run, dict(model="deql", p=d["p"], lam=d["lam"], zd=d["zd"]))
            d = S.best(model="deql")
            for p in neighbours(sorted({r["p"] for r in S.rows}), d["p"]):        # stage 2
                for lam in neighbours(sorted({r["lam"] for r in S.rows}), d["lam"]):
                    prm = dict(model="deql", p=p, lam=lam, b=d["b"], zd=d["zd"])
                    if not S.seen(prm):
                        run(prm)
    outs = {}
    for m in (["ease"] if model == "ease" else ["edlae"] + (["deql"] if model == "deql" else [])):
        sel = S.best(model=m) if m != "ease" else S.best()
        prm = {k: sel[k] for k in sel if k not in ("hr10", "ndcg10")}
        log(f"{m} selected {json.dumps(prm)}: validation HR@10 {sel['hr10']:.2f} NDCG@10 {sel['ndcg10']:.2f}")
        o = dict(selected=prm, validation_hr10=sel["hr10"], validation_ndcg10=sel["ndcg10"])
        if test:
            r = L.ranks(m, prm, "test")[m]
            h, n = metrics(r); log(f"{m} TEST full ranking HR@10 {h:.2f} NDCG@10 {n:.2f}")
            o.update(test_ranks=r, test_hr10=h, test_ndcg10=n)
        outs[m] = o
    return outs, S.rows


def run_turbo(D, test):
    T = Turbo(D); S = Search("turbocf")
    def run_pair(alpha, s):
        r = T.ranks_all(alpha, s, "val")
        for f in T.FILTERS:
            S.add(dict(alpha=alpha, s=s, filter=f), r[f])
    for alpha in ALPHA_GRID:
        for s in S_GRID:
            run_pair(alpha, s)
    def run(prm):                                                    # edge steps evaluate all three filters
        if not S.seen(dict(alpha=prm["alpha"], s=prm["s"], filter=1)):
            run_pair(prm["alpha"], prm["s"])
    b = S.best(); extend(S, "alpha", ALPHA_GRID, run, dict(filter=b["filter"], s=b["s"]))
    b = S.best(); extend(S, "s", S_GRID, run, dict(filter=b["filter"], alpha=b["alpha"]))
    sel = S.best(); prm = {k: sel[k] for k in sel if k not in ("hr10", "ndcg10")}
    log(f"turbocf selected {json.dumps(prm)}: validation HR@10 {sel['hr10']:.2f} NDCG@10 {sel['ndcg10']:.2f}")
    out = dict(selected=prm, validation_hr10=sel["hr10"], validation_ndcg10=sel["ndcg10"])
    if test:
        r = T.ranks_all(prm["alpha"], prm["s"], "test")[prm["filter"]]
        h, n = metrics(r); log(f"turbocf TEST full ranking HR@10 {h:.2f} NDCG@10 {n:.2f}")
        out.update(test_ranks=r, test_hr10=h, test_ndcg10=n)
    return {"turbocf": out}, S.rows


# ----------------------------------------------------------------------------------------------- check
def check(D, deql_repo, turbo_repo):
    """Compares this file with the official code of DEQL and Turbo-CF on the training matrix of D (small data only)."""
    import types, importlib.util, tempfile, torch
    n = D["n_items"]; assert n <= 5000, "check mode is meant for a small dataset"
    X = train_matrix(D, np.float64); Xc = X.tocsc(); Xt = Xc.T.tocsr(); g = np.asarray(X.sum(0)).ravel()
    # --- DEQL: the official classes, with stand-ins for the modules that read a config file or are unused
    w = types.ModuleType("world"); w.config_dict = {"device": "cpu"}; sys.modules["world"] = w
    s = types.ModuleType("sparsesvd"); s.sparsesvd = None; sys.modules["sparsesvd"] = s
    u = types.ModuleType("utils"); u.__path__ = []; sys.modules["utils"] = u
    ch = types.ModuleType("utils.compute_helper"); ch.torch_partitionMM = None; sys.modules["utils.compute_helper"] = ch
    spec = importlib.util.spec_from_file_location("deql_model", os.path.join(deql_repo, "models", "model.py"))
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    with tempfile.TemporaryDirectory() as tmp:
        csv = os.path.join(tmp, "train.csv")
        with open(csv, "w") as fh:
            fh.write("uid,sid\n"); fh.writelines(f"{a},{b}\n" for a, b in zip(D["tu"], D["ti"]))
        reader = types.SimpleNamespace(n_items=n, train_mat_path=csv)
        A = np.zeros((n, n), dtype=np.float64, order="F")
        worst = 0.0
        for (p, b, L, zd) in [(0.33, 0.5, 100.0, True), (0.2, 1.5, 30.0, True), (0.5, 0.75, 300.0, False), (0.1, 2.0, 10.0, False),
                              (0.33, 0.0, 100.0, True)]:
            cls = M.EDLAE_b_geq_0_diag0_L2const if zd else M.EDLAE_b_geq_0_L2const
            ref = cls(dict(a=1.0, b=b, p=p, L2const=L), reader).B
            q = 1.0 - p; c1 = q * q * p + q ** 3 * b * b; lam = L / c1
            gram_into(A, Xc, Xt); inverse_inplace(A, p / q * g + lam)
            mine = np.array(deql_inplace(A, Xc, Xt, g, p, lam, b, zd))
            off = ~np.eye(n, dtype=bool); scale = np.abs(ref[off]).max()
            err = np.abs(mine - ref)[off].max() / scale; worst = max(worst, err)
            msg = f"DEQL p={p} b={b} L2const={L} zero_diag={zd}: largest off-diagonal difference {err:.1e} of the largest weight"
            if b == 0.0:                                             # Theorem 3.4 of the DEQL paper: EDLAE
                gram_into(A, Xc, Xt); inverse_inplace(A, p / q * g + lam); ed = np.array(zero_diag_inplace(A))
                msg += (f"; EDLAE closed form vs official b=0: {np.abs(ed - ref)[off].max() / scale:.1e}, "
                        f"vs official b=0 times (1 - p): {np.abs(ed - q * ref)[off].max() / scale:.1e}")
            log(msg)
    # --- Turbo-CF: the official normalisation and filters (main.py, utils.py) on the same training matrix
    spec = importlib.util.spec_from_file_location("turbo_utils", os.path.join(turbo_repo, "utils.py"))
    TU = importlib.util.module_from_spec(spec); spec.loader.exec_module(TU)
    T = Turbo(D)
    # the official normalisation divides by zero for an item (or user) without training interactions, and the nan
    # then reaches every score; the comparison is therefore made on the items and users that have interactions
    ku = np.where(np.asarray(T.X.sum(1)).ravel() > 0)[0]; ki = np.where(np.asarray(T.X.sum(0)).ravel() > 0)[0]
    log(f"Turbo-CF check on {len(ku)} of {D['n_users']} users and {len(ki)} of {n} items (the others have no training interaction)")
    for alpha, pw in [(0.5, 1.0), (0.6, 0.7), (0.4, 1.4)]:
        Rd = torch.tensor(T.X[ku][:, ki].toarray(), dtype=torch.float32)
        Rn = TU.normalize_sparse_adjacency_matrix(Rd, alpha); Pref = Rn.T @ Rn; Pref.data **= pw
        refs = [Rd @ Pref, Rd @ (2 * Pref - Pref @ Pref), Rd @ (Pref + 0.01 * (-Pref @ Pref @ Pref + 10 * Pref @ Pref - 29 * Pref))]
        T.build(alpha, pw); mine = [np.asarray(m)[:, ki] for m in T.scores(ku)]
        errs = [float((torch.from_numpy(m) - r).abs().max() / r.abs().max()) for m, r in zip(mine, refs)]
        log(f"Turbo-CF alpha={alpha} s={pw}: largest score difference per filter " + ", ".join(f"{e:.1e}" for e in errs))
    # --- ranking: ranks_multi against graph_filter.full_ranks
    import graph_filter as gf
    rows = lambda us: np.asarray(T.X[us] @ T.P)
    a = gf.full_ranks(rows, *part(D, "val")); b = ranks_multi(lambda us: [rows(us)], *part(D, "val"))[0]
    log(f"ranks_multi equals graph_filter.full_ranks on the validation item: {bool(np.array_equal(a, b))}")
    log(f"largest DEQL difference over all settings: {worst:.1e}")


def main():
    a = sys.argv; prefix, model = a[1], a[2]; name = os.path.basename(prefix)
    D = R.load_data(prefix)
    log(f"{name}: {D['n_users']} users, {D['n_items']} items, {len(D['tu'])} training pairs (validation items removed)")
    if model == "check":
        return check(D, a[3], a[4])
    test = "--test" in a
    out_dir = a[a.index("--out") + 1] if "--out" in a else os.path.join(os.path.dirname(HERE), "results", "lsr", "recent")
    os.makedirs(out_dir, exist_ok=True)
    if model == "turbocf":
        outs, rows = run_turbo(D, test)
    else:
        outs, rows = run_linear(D, model, test, float(a[a.index("--lam") + 1]) if "--lam" in a else None)
    for m, res in outs.items():
        base = os.path.join(out_dir, f"{m}_{name}")
        with open(base + ".json", "w") as fh:
            json.dump(dict({k: v for k, v in res.items() if k != "test_ranks"}, search=rows), fh, indent=1)
        if test:
            np.savez(base + ".npz", test_users=D["test_users"], test_ranks=res["test_ranks"])
        log(f"wrote {base}.json" + (" and .npz" if test else ""))


if __name__ == "__main__":
    main()
