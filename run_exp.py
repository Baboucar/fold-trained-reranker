"""
Unified experiment runner for the CGP study.

One data pipeline, one training loop and one evaluator for every method, so that all
reported numbers share the same protocol:

  * Validation split. One distinct training item per user is held out (fixed split seed,
    identical for every run and method; stored next to the data and verified on every
    run) and ranked against 99 sampled negatives.
  * Model selection. The sampled-protocol numbers come from the epoch with the best
    sampled validation HR@10; the full-ranking numbers come from the epoch with the best
    full-ranking validation HR@10. The test set is never used to choose anything.
  * Seeds. --seed controls initialisation, shuffling, negative sampling and noise.
  * Saved outputs. Each run writes a JSON (configuration, full history, final metrics)
    and an NPZ with per-user test hits, NDCG and full-ranking ranks, so paired
    significance tests need no checkpoint.
  * Metrics. Sampled leave-one-out HR@10 / NDCG@10 (99 negatives, mid-rank ties, a
    held-out item that is repeated among its own negatives is counted once) and
    full-ranking HR / NDCG at 10 and 20 with the user's known items masked.

Model classes and loss functions are imported unchanged from graphvit_model.py,
graph_baselines.py and baselines.py; SimGCL and XSimGCL are added here following the
authors' released code (SELFRec).

Examples
  python run_exp.py --model lgn --cl 0.2 --cl_sep 1 --seed 1 --tag ml_cgp_s1 # CGP
  python run_exp.py --model lgn --cl 0.005 --seed 1 --tag ml_cgpp_s1         # CGP with pooled negatives (ablation)
  python run_exp.py --model lgn --cl 0     --seed 1 --tag ml_lgn_s1          # LightGCN
  python run_exp.py --model lgn --layers 0 --seed 1 --tag ml_mf_s1           # matched MF
  python run_exp.py --model xsimgcl --layers 2 --cl 0.2 --eps 0.2 --tau 0.15 --tag ml_xsimgcl
  python run_exp.py --model neumf --loss bce --num_negs 4 --wd 0 --tag ml_neumf
"""
import argparse, hashlib, json, os, socket, subprocess, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from graphvit_model import (read_ratings, load_test, build_norm_adj, LightGViT,
                            bpr, info_nce, seed_all)
import graph_baselines as gb
import baselines as bl

SPLIT_SEED = 2026          # validation split and validation negatives; never varied
GRAPH_MODELS = ["lgn", "lgn_vit", "ngcf", "sgl", "lightgcl", "sccf", "directau", "simgcl", "xsimgcl", "dev"]
# "dev": model variants under development, defined in cgp_dev.py and selected with --dev "key=value,..."
PAIR_MODELS = ["bprmf", "gmf", "mlp", "neumf", "convncf", "vitrec"]
HEAVY_MODELS = ("lgn_vit", "vitrec", "convncf")     # score() builds a d x d interaction map per pair
CL_MODELS = ("sgl", "lightgcl", "simgcl", "xsimgcl")  # baselines whose contrastive weight must be given


# ---------------------------------------------------------------- data
def load_data(prefix, use_val=True, n_val_negs=99, dedup=True):
    """Training pairs, test candidates and (optionally) a held-out validation set.

    dedup: repeated (user, item) rows of the training file are kept once (binary
    interaction matrix, as in the loader of He et al.); the file order is preserved.
    Validation: one distinct item per user, chosen uniformly at random with a fixed seed,
    is removed from training and ranked against n_val_negs items the user never
    interacted with (train, validation or test). The split is written to
    <prefix>.val<SPLIT_SEED>.npz on first use and compared with that file afterwards."""
    tu, ti = read_ratings(prefix + ".train.rating")
    cands = load_test(prefix + ".test.negative")
    n_users = max(int(tu.max()) + 1, max(cands) + 1)
    n_items = int(ti.max()) + 1
    for pos, ng in cands.values():
        n_items = max(n_items, max(ng) + 1, pos + 1)
    n_rows_file = int(len(tu))
    if dedup:
        _, first = np.unique(tu * n_items + ti, return_index=True)
        first.sort()                                       # keep the order of the file
        tu, ti = tu[first], ti[first]

    test_users = np.array(sorted(cands), np.int64)
    test_mat = np.array([[cands[u][0]] + cands[u][1] for u in test_users], np.int64)

    out = dict(n_users=n_users, n_items=n_items, test_users=test_users, test_mat=test_mat,
               n_rows_file=n_rows_file, n_train_rows_full=int(len(tu)))
    if not use_val:
        out.update(tu=tu, ti=ti, val_users=None, val_mat=None, known_u=tu, known_i=ti)
        return out

    rng = np.random.default_rng(SPLIT_SEED)
    key = tu * n_items + ti
    ukey = np.unique(key)                                  # distinct (user, item) pairs, sorted
    du, di = ukey // n_items, ukey % n_items
    n_distinct = np.bincount(du, minlength=n_users)
    assert n_items >= n_val_negs + int(n_distinct.max()) + 2, \
        f"{n_items} items are too few to draw {n_val_negs} unseen validation negatives for every user"
    order = rng.permutation(len(ukey))
    _, first = np.unique(du[order], return_index=True)     # first hit of each user in a random order
    pick = order[first]
    pick = pick[n_distinct[du[pick]] >= 2]                 # never empty a user's training set
    val_u, val_i = du[pick], di[pick]

    keep = ~np.isin(key, val_u * n_items + val_i)
    tr_u, tr_i = tu[keep], ti[keep]

    # validation negatives: items the user has no interaction with (train, validation or test)
    seen = [set() for _ in range(n_users)]
    for u, i in zip(du.tolist(), di.tolist()):
        seen[u].add(i)
    for u, (pos, _) in cands.items():
        seen[u].add(pos)
    val_mat = np.empty((len(val_u), 1 + n_val_negs), np.int64)
    val_mat[:, 0] = val_i
    for r, u in enumerate(val_u.tolist()):
        s = seen[u]; negs = []
        while len(negs) < n_val_negs:
            for x in rng.integers(0, n_items, size=2 * n_val_negs).tolist():
                if x not in s:
                    s.add(x); negs.append(x)               # adding to s keeps negatives distinct
                    if len(negs) == n_val_negs: break
        val_mat[r, 1:] = negs

    sf = f"{prefix}.val{SPLIT_SEED}.npz"                   # one split per dataset, for every run and machine
    if os.path.exists(sf):
        z = np.load(sf)
        assert np.array_equal(z["val_users"], val_u) and np.array_equal(z["val_mat"], val_mat), \
            f"validation split differs from the stored one ({sf})"
    else:
        tmp = f"{sf}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, val_users=val_u, val_mat=val_mat); os.replace(tmp, sf)

    out.update(tu=tr_u, ti=tr_i, val_users=val_u, val_mat=val_mat,
               known_u=np.concatenate([tr_u, val_u]), known_i=np.concatenate([tr_i, val_i]))
    return out


class EpochSampler:
    """Uniform shuffling of the training rows with uniformly sampled negatives that are
    not training positives of the user (same sampling rule as the original BPRData),
    generated once per epoch in NumPy instead of per sample in Python."""
    MASK_MAX_CELLS = 1_500_000_000                         # dense boolean look-up up to 1.5 GB of host memory

    def __init__(self, tu, ti, n_items, num_negs, batch, seed, device):
        self.tu, self.ti, self.n_items, self.k, self.batch = tu, ti, n_items, num_negs, batch
        self.keys = np.unique(tu * n_items + ti)
        nu = int(tu.max()) + 1
        self.mask = None
        if nu * n_items <= self.MASK_MAX_CELLS:
            self.mask = np.zeros((nu, n_items), bool); self.mask[tu, ti] = True
        self.rng = np.random.default_rng(seed)
        self.dev = device
        self.n_batches = len(tu) // batch                  # drop_last, as before

    def epoch(self):
        n = len(self.tu)
        perm = self.rng.permutation(n)
        u, pos = self.tu[perm], self.ti[perm]
        negs = self.rng.integers(0, self.n_items, size=(n, self.k))
        flat = negs.reshape(-1)                            # view on negs
        uu = np.repeat(u, self.k)
        todo = np.arange(flat.size)
        while todo.size:
            if self.mask is not None:
                bad = self.mask[uu[todo], flat[todo]]
            else:
                kk = uu[todo] * self.n_items + flat[todo]
                idx = np.minimum(np.searchsorted(self.keys, kk), len(self.keys) - 1)
                bad = self.keys[idx] == kk
            todo = todo[bad]
            flat[todo] = self.rng.integers(0, self.n_items, size=todo.size)
        t = lambda x: torch.from_numpy(x).to(self.dev)
        return t(u), t(pos), t(negs)


# ---------------------------------------------------------------- fast graph products
# The model classes call torch.sparse.mm(adj, x). On this hardware the COO kernel is the
# bottleneck (about 65 ms per 3-layer forward+backward on MovieLens-1M), so the same
# product is computed with a faster representation: the dense user-item block when it
# fits in memory, CSR otherwise (with the transpose supplied explicitly for the backward
# pass, so that autograd does not rebuild it at every step). The result is the same
# matrix product; check_mm() verifies value and gradient against the COO kernel at
# start-up, on the tensors the model really uses.
_COO_MM = torch.sparse.mm
DENSE_MAX_BYTES = 600e6


class _SpMM(torch.autograd.Function):
    """y = A x for a constant sparse A, with A^T given: dy/dx applied as A^T g."""
    @staticmethod
    def forward(ctx, x, A, At):
        ctx.At = At
        return _COO_MM(A, x)

    @staticmethod
    def backward(ctx, g):
        return _COO_MM(ctx.At, g), None, None


def _fast_mm(A, x):
    blk = getattr(A, "_dense_blocks", None)
    if blk is None:
        return _COO_MM(A, x)
    if blk[0] == "sym":                                    # (U+I)x(U+I) bipartite adjacency, dense user-item block
        R, nu = blk[1], blk[2]
        return torch.cat([R @ x[nu:], R.t() @ x[:nu]], 0)
    if blk[0] == "csr":                                    # (tag, A as CSR, A^T as CSR)
        return _SpMM.apply(x, blk[1], blk[2])
    return blk[1] @ x                                      # dense rectangular block


torch.sparse.mm = _fast_mm


def speed_up_adj(adj, nu, ni, enable=True):
    """adj: coalesced COO normalised adjacency of the bipartite graph, shape (nu+ni, nu+ni).
    The COO tensor is returned as the carrier; the fast representation rides on it."""
    if not enable:
        return adj
    if nu * ni * 4 <= DENSE_MAX_BYTES:
        idx, val = adj.indices(), adj.values(); m = idx[0] < nu
        R = torch.zeros(nu, ni, device=adj.device)
        R[idx[0][m], idx[1][m] - nu] = val[m]
        adj._dense_blocks = ("sym", R, nu)
        return adj
    csr = adj.to_sparse_csr()
    adj._dense_blocks = ("csr", csr, csr)                  # symmetric adjacency: A^T = A
    return adj


def speed_up_rect(rn, enable=True):
    """rn: coalesced COO rectangular block. Returns (rn, rn^T) carrying a faster representation."""
    rnT = rn.t().coalesce()
    if not enable:
        return rn, rnT
    if rn.shape[0] * rn.shape[1] * 4 <= DENSE_MAX_BYTES:
        Rd = rn.to_dense()
        rn._dense_blocks = ("rect", Rd); rnT._dense_blocks = ("rect", Rd.t())
        return rn, rnT
    c, cT = rn.to_sparse_csr(), rnT.to_sparse_csr()
    rn._dense_blocks = ("csr", c, cT); rnT._dense_blocks = ("csr", cT, c)
    return rn, rnT


def check_mm(fast, coo, tol=1e-4):
    """Largest difference between the fast product and the COO kernel, value and gradient.
    Uses a private random stream, so the run's own random numbers are not consumed."""
    g = torch.Generator(device=coo.device).manual_seed(0)
    x = torch.randn(coo.shape[1], 8, device=coo.device, generator=g).requires_grad_(True)
    w = torch.randn(coo.shape[0], 8, device=coo.device, generator=g)
    yf, yc = torch.sparse.mm(fast, x), _COO_MM(coo, x)
    gf, = torch.autograd.grad((yf * w).sum(), x); gc, = torch.autograd.grad((yc * w).sum(), x)
    d = max(float((yf - yc).detach().abs().max()), float((gf - gc).abs().max()))
    assert d < tol, f"fast graph product differs from the COO kernel by {d}"
    return d


def _kind(t):
    return t._dense_blocks[0] if hasattr(t, "_dense_blocks") else str(t.layout).replace("torch.", "")


# ---------------------------------------------------------------- SimGCL / XSimGCL
class NoiseGCL(nn.Module):
    """SimGCL (Yu et al., SIGIR 2022) and XSimGCL (Yu et al., TKDE 2024) encoders as in
    the authors' SELFRec code: LightGCN propagation whose read-out averages layers 1..L
    (layer 0 left out); when perturbed, sign-aligned uniform noise of norm eps is added
    after every layer. layer_cl (1-based) is the layer XSimGCL contrasts with the final
    read-out."""
    def __init__(self, n_users, n_items, adj, d=64, n_layers=3, eps=0.1, layer_cl=1):
        super().__init__()
        assert n_layers >= 1, "SimGCL/XSimGCL read-out excludes layer 0; needs --layers >= 1"
        self.n_users, self.n_items, self.n_layers = n_users, n_items, n_layers
        self.eps, self.layer_cl = eps, layer_cl
        self.register_buffer("adj", adj, persistent=False)
        self.emb = nn.Embedding(n_users + n_items, d)
        nn.init.normal_(self.emb.weight, std=0.1)          # same initialisation as the other graph models
        self._cache = None

    def forward(self, perturbed=False):
        with torch.autocast(device_type="cuda", enabled=False):
            e = self.emb.weight.float(); outs = []; cl = e
            for k in range(self.n_layers):
                e = torch.sparse.mm(self.adj, e)
                if perturbed:
                    e = e + torch.sign(e) * F.normalize(torch.rand_like(e), dim=-1) * self.eps
                outs.append(e)
                if k == self.layer_cl - 1:
                    cl = e
            out = torch.stack(outs, 0).mean(0)
        nu = self.n_users
        return out[:nu], out[nu:], cl[:nu], cl[nu:]

    def refresh(self, perturb=False):
        eu, ei, _, _ = self.forward(False); self._cache = (eu, ei)
    def score(self, u, i, perturb=False):
        eu, ei = self._cache; return (eu[u] * ei[i]).sum(-1)


# ---------------------------------------------------------------- training steps
def ego_reg(model, u, pos, nf):
    """Batch-wise L2 on the layer-0 embeddings of the batch users, positives and
    negatives (LightGCN style). Items live after the users in the joint table."""
    e0 = model.emb.weight; off = model.n_users
    return (e0[u].pow(2).sum(-1).mean() + e0[pos + off].pow(2).sum(-1).mean()
            + e0[nf + off].pow(2).sum(-1).mean()) * 0.5


def ego_reg_orig(model, u, pos, nf):
    """The regulariser exactly as written in graphvit_model.py / graph_baselines.py.
    It indexes the joint table with raw item ids (no user offset), so it penalises
    user rows instead of the item rows. Kept only to reproduce the earlier runs."""
    e0 = model.emb.weight
    return (e0[u].pow(2).sum(-1).mean() + e0[pos].pow(2).sum(-1).mean()
            + e0[nf].pow(2).sum(-1).mean()) * 0.5


def step_lgn(model, a, u, pos, negs, ctx):
    zero = torch.zeros((), device=u.device)
    eu, ei, v1 = model.propagate(perturb=False)
    model._cache = (eu, ei)
    pu = eu[u]; pi = ei[pos]
    ps = (pu * pi).sum(-1)
    ur = u.unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
    nf = negs.reshape(-1)
    ns = (eu[ur] * ei[nf]).sum(-1)
    if model.use_vit:
        ps = ps + model.alpha * model.vit_term(pu, pi)
        ns = ns + model.alpha * model.vit_term(eu[ur], ei[nf])
    ns = ns.view(u.size(0), -1)
    lb = bpr(ps.unsqueeze(1).expand_as(ns).reshape(-1), ns.reshape(-1))
    loss = lb; lc = zero
    if a.reg > 0:
        loss = loss + a.reg * ctx["reg_fn"](model, u, pos, nf)
    if a.cl > 0:
        _, _, v2 = model.propagate(perturb=True)
        with torch.autocast(device_type="cuda", enabled=False):
            if a.cl_sep:                                   # users against users, items against items
                ub = torch.unique(u); ib = torch.unique(pos) + model.n_users
                lc = (info_nce(v1[ub].float(), v2[ub].float(), a.tau)
                      + info_nce(v1[ib].float(), v2[ib].float(), a.tau))
            else:                                          # one pool: a user's own items are among its negatives
                nodes = torch.cat([u, pos + model.n_users]).unique()
                lc = info_nce(v1[nodes].float(), v2[nodes].float(), a.tau)
        loss = loss + a.cl * lc
    return loss, lb, lc


def step_ngcf(model, a, u, pos, negs, ctx):
    eu, ei = model.propagate()
    nf = negs.reshape(-1)
    ur = u.unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
    ps = (eu[u] * ei[pos]).sum(-1).unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
    ns = (eu[ur] * ei[nf]).sum(-1)
    lb = bpr(ps, ns)
    return lb + a.reg * ctx["reg_fn"](model, u, pos, nf), lb, torch.zeros((), device=u.device)


def step_sgl(model, a, u, pos, negs, ctx):
    lc = torch.zeros((), device=u.device)
    eu, ei = model.encode(model.adj)
    nf = negs.reshape(-1)
    ur = u.unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
    ps = (eu[u] * ei[pos]).sum(-1).unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
    ns = (eu[ur] * ei[nf]).sum(-1)
    lb = bpr(ps, ns)
    if a.cl > 0:
        v1 = gb.lightgcn_propagate(model.emb.weight, ctx["adj1"], model.n_layers, "mean")
        v2 = gb.lightgcn_propagate(model.emb.weight, ctx["adj2"], model.n_layers, "mean")
        ub = torch.unique(u); ib = torch.unique(pos) + model.n_users
        nU = model.n_users
        with torch.autocast(device_type="cuda", enabled=False):
            v1f, v2f = v1.float(), v2.float()
            if a.in_batch_neg:
                lc = info_nce(v1f[ub], v2f[ub], a.tau) + info_nce(v1f[ib], v2f[ib], a.tau)
            else:
                lc = (gb.sgl_infonce(v1f[ub], v2f[ub], v2f[:nU], a.tau)
                      + gb.sgl_infonce(v1f[ib], v2f[ib], v2f[nU:], a.tau))
    return lb + a.cl * lc + a.reg * ctx["reg_fn"](model, u, pos, nf), lb, lc


def step_lightgcl(model, a, u, pos, negs, ctx):
    E_u, E_i, G_u, G_i = model.propagate()
    nf = negs.reshape(-1)
    ur = u.unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
    ps = (E_u[u] * E_i[pos]).sum(-1).unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
    ns = (E_u[ur] * E_i[nf]).sum(-1)
    lb = bpr(ps, ns)
    iid = torch.cat([pos, nf])
    with torch.autocast(device_type="cuda", enabled=False):
        E_uf, E_if = E_u.float(), E_i.float(); G_uf, G_if = G_u.float(), G_i.float()
        if a.in_batch_neg:
            lc = (gb.lgcl_infonce(G_uf[u], E_uf[u], E_uf[u], a.tau)
                  + gb.lgcl_infonce(G_if[iid], E_if[iid], E_if[iid], a.tau))
        else:
            lc = (gb.lgcl_infonce(G_uf[u], E_uf[u], E_uf, a.tau)
                  + gb.lgcl_infonce(G_if[iid], E_if[iid], E_if, a.tau))
    return lb + a.cl * lc + a.reg * ctx["reg_fn"](model, u, pos, nf), lb, lc


def step_sccf(model, a, u, pos, negs, ctx):
    with torch.autocast(device_type="cuda", enabled=False):
        eu, ei = model.encode()
        U_all = F.normalize(eu.float(), dim=-1); V_all = F.normalize(ei.float(), dim=-1)
        loss = gb.sccf_loss(U_all, V_all, u, pos, a.tau, chunk=a.loss_chunk)
    return loss, loss, torch.zeros((), device=u.device)


def directau_loss_full(pu, qi, gamma):
    """DirectAU loss on the whole batch, as published (Wang et al., KDD 2022):
    alignment + gamma * mean uniformity of the batch's user and item embeddings.
    graph_baselines.directau_loss estimates the uniformity on a random sub-sample of
    1,024 rows; here every pair of the batch is used. Squared distances of unit vectors
    are read from the Gram matrix (2 - 2 x.x'), which is far faster on the GPU than
    torch.pdist and gives the same value."""
    pu = F.normalize(pu, dim=-1); qi = F.normalize(qi, dim=-1)
    align = (pu - qi).norm(p=2, dim=1).pow(2).mean()
    def uniform(x):
        n = x.size(0)
        e = (2.0 - 2.0 * (x @ x.t())).clamp_min(0.0).mul(-2).exp()
        return ((e.sum() - e.diagonal().sum()) / (n * (n - 1))).add(1e-12).log()   # mean over pairs i != j
    return align + gamma * (uniform(pu) + uniform(qi)) / 2


def step_directau(model, a, u, pos, negs, ctx):
    with torch.autocast(device_type="cuda", enabled=False):
        eu, ei = model.encode()
        if a.unif_max:                                         # sub-sampled uniformity of the original script
            loss = gb.directau_loss(eu[u].float(), ei[pos].float(), a.gamma, unif_max=a.unif_max)
        else:
            loss = directau_loss_full(eu[u].float(), ei[pos].float(), a.gamma)
        if a.reg > 0:
            e0 = model.emb.weight
            ipos = pos + model.n_users if ctx["reg_fn"] is ego_reg else pos
            loss = loss + a.reg * 0.5 * (e0[u].pow(2).sum(-1).mean() + e0[ipos].pow(2).sum(-1).mean())
    return loss, loss, torch.zeros((), device=u.device)


def _bpr_part(model, eu, ei, u, pos, negs):
    nf = negs.reshape(-1)
    ur = u.unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
    ps = (eu[u] * ei[pos]).sum(-1).unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
    ns = (eu[ur] * ei[nf]).sum(-1)
    return bpr(ps, ns), nf


def step_simgcl(model, a, u, pos, negs, ctx):
    """SimGCL: BPR on the clean pass; InfoNCE between two independently perturbed passes,
    computed separately for the batch's unique users and unique positive items."""
    eu, ei, _, _ = model(False)
    lb, nf = _bpr_part(model, eu, ei, u, pos, negs)
    u1, i1, _, _ = model(True); u2, i2, _, _ = model(True)
    ub = torch.unique(u); ib = torch.unique(pos)
    with torch.autocast(device_type="cuda", enabled=False):
        lc = info_nce(u1[ub].float(), u2[ub].float(), a.tau) + info_nce(i1[ib].float(), i2[ib].float(), a.tau)
    return lb + a.cl * lc + a.reg * ego_reg(model, u, pos, nf), lb, lc


def step_xsimgcl(model, a, u, pos, negs, ctx):
    """XSimGCL: a single perturbed pass gives both the ranking embeddings and the two
    contrasted views (final read-out vs layer l*), separately for users and items."""
    eu, ei, cu, ci = model(True)
    lb, nf = _bpr_part(model, eu, ei, u, pos, negs)
    ub = torch.unique(u); ib = torch.unique(pos)
    with torch.autocast(device_type="cuda", enabled=False):
        lc = info_nce(eu[ub].float(), cu[ub].float(), a.tau) + info_nce(ei[ib].float(), ci[ib].float(), a.tau)
    return lb + a.cl * lc + a.reg * ego_reg(model, u, pos, nf), lb, lc


def step_pair(model, a, u, pos, negs, ctx):
    """MF / neural CF models that score a (user, item) pair directly. Their only
    regulariser is the optimiser's weight decay (--wd), as in baselines.py."""
    ps = model.score(u, pos)
    ur = u.unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
    ns = model.score(ur, negs.reshape(-1)).view(u.size(0), -1)
    if a.loss == "bce":                                    # log loss of He et al. (2017)
        lb = (F.binary_cross_entropy_with_logits(ps.float(), torch.ones_like(ps, dtype=torch.float32), reduction="sum")
              + F.binary_cross_entropy_with_logits(ns.float(), torch.zeros_like(ns, dtype=torch.float32), reduction="sum")
              ) / (ps.numel() + ns.numel())
    else:
        lb = bpr(ps.unsqueeze(1).expand_as(ns).reshape(-1), ns.reshape(-1))
    return lb, lb, torch.zeros((), device=u.device)


STEP = {"lgn": step_lgn, "lgn_vit": step_lgn, "ngcf": step_ngcf, "sgl": step_sgl,
        "lightgcl": step_lightgcl, "sccf": step_sccf, "directau": step_directau,
        "simgcl": step_simgcl, "xsimgcl": step_xsimgcl}
for _m in PAIR_MODELS:
    STEP[_m] = step_pair


def step_dev(model, a, u, pos, negs, ctx):
    import cgp_dev
    return cgp_dev.step(model, a, u, pos, negs, ctx)


STEP["dev"] = step_dev


# ---------------------------------------------------------------- evaluation
def _prepare(model):
    model.eval()
    if hasattr(model, "refresh"):
        model.refresh(perturb=False)


@torch.no_grad()
def eval_sampled(model, users, mat, device, k=10, chunk=256, drop_dup=True):
    """Leave-one-out on a candidate matrix whose column 0 is the held-out item.
    rank = #candidates scoring strictly higher + half the number of ties (mid-rank).
    drop_dup: a candidate that repeats the held-out item (156 MovieLens-1M and 559
    Pinterest-20 test rows of the He et al. files) is ignored, as in the reference NCF
    evaluator, whose score dictionary is keyed by item. Returns per-user hit and NDCG."""
    _prepare(model)
    n, C = mat.shape
    hit = np.zeros(n, bool); ndcg = np.zeros(n, np.float64)
    for s0 in range(0, n, chunk):
        m = torch.from_numpy(mat[s0:s0 + chunk]).to(device)
        uu = torch.from_numpy(users[s0:s0 + chunk]).to(device).unsqueeze(1).expand_as(m)
        s = model.score(uu.reshape(-1), m.reshape(-1)).float().view(m.size(0), C)
        if not torch.isfinite(s).all():
            raise FloatingPointError("non-finite scores at evaluation")
        keep = (m[:, 1:] != m[:, :1]) if drop_dup else torch.ones_like(m[:, 1:], dtype=torch.bool)
        gt = ((s[:, 1:] > s[:, :1]) & keep).sum(1).double(); eq = ((s[:, 1:] == s[:, :1]) & keep).sum(1).double()
        rank = (gt + 0.5 * eq).cpu().numpy()
        h = rank < k
        hit[s0:s0 + m.size(0)] = h
        ndcg[s0:s0 + m.size(0)] = np.where(h, 1.0 / np.log2(rank + 2), 0.0)
    return hit, ndcg


def _dot_tables(model, n_items, device):
    """(E_user, E_item) if model.score() is the dot product of two cached tables, else
    None. Checked on random pairs at every call, so any model whose score is something
    else (ViT term, MLP, ...) falls back to score()."""
    c = getattr(model, "_cache", None)
    if not (isinstance(c, (tuple, list)) and len(c) == 2 and all(torch.is_tensor(t) and t.dim() == 2 for t in c)):
        return None
    eu, ei = c[0].float(), c[1].float()
    if ei.size(0) != n_items:
        return None
    g = torch.Generator().manual_seed(0)
    pu = torch.randint(0, eu.size(0), (4096,), generator=g).to(device)
    pi = torch.randint(0, n_items, (4096,), generator=g).to(device)
    ref = model.score(pu, pi).float(); dot = (eu[pu] * ei[pi]).sum(-1)
    return (eu, ei) if torch.allclose(ref, dot, rtol=1e-4, atol=1e-6) else None


@torch.no_grad()
def eval_fullrank(model, users, targets, known_u, known_i, n_items, device, pairs_per_chunk=1_000_000,
                  allow_matmul=True):
    """Rank each user's held-out item against every item, with the user's known items
    masked. Returns the mid-rank per user (0 = top). Dot-product models are scored with
    one matrix product per chunk of users; the others through model.score()."""
    _prepare(model)
    order = np.argsort(known_u, kind="stable")
    ku, ki = known_u[order], known_i[order]
    starts = np.searchsorted(ku, users, side="left"); ends = np.searchsorted(ku, users, side="right")
    tabs = _dot_tables(model, n_items, device) if allow_matmul else None
    B = max(1, (64_000_000 if tabs is not None else pairs_per_chunk) // n_items)
    items = torch.arange(n_items, device=device)
    ranks = np.zeros(len(users), np.float64)
    for s0 in range(0, len(users), B):
        us = users[s0:s0 + B]; b = len(us)
        u_t = torch.from_numpy(us).to(device)
        if tabs is not None:
            s = tabs[0][u_t] @ tabs[1].t()
        else:
            s = model.score(u_t.repeat_interleave(n_items), items.repeat(b)).float().view(b, n_items)
        if not torch.isfinite(s).all():
            raise FloatingPointError("non-finite scores at evaluation")
        tgt = torch.from_numpy(np.ascontiguousarray(targets[s0:s0 + b])).to(device)
        rows = np.repeat(np.arange(b), ends[s0:s0 + b] - starts[s0:s0 + b])
        cols = np.concatenate([ki[starts[j]:ends[j]] for j in range(s0, s0 + b)]) if rows.size else np.zeros(0, np.int64)
        ts = s.gather(1, tgt.unsqueeze(1))                 # target score, read before masking
        if rows.size:
            s[torch.from_numpy(rows).to(device), torch.from_numpy(cols).to(device)] = float("-inf")
        s.scatter_(1, tgt.unsqueeze(1), ts)                # the target itself is never masked
        gt = (s > ts).sum(1).double(); eq = (s == ts).sum(1).double() - 1.0
        ranks[s0:s0 + b] = (gt + 0.5 * eq).cpu().numpy()
    return ranks


def rank_metrics(ranks, ks=(10, 20)):
    out = {}
    for k in ks:
        h = ranks < k
        out[f"hr{k}"] = float(h.mean())
        out[f"ndcg{k}"] = float(np.where(h, 1.0 / np.log2(ranks + 2), 0.0).mean())
    return out


# ---------------------------------------------------------------- main
def build_model(a, D, adj, dev):
    nu, ni = D["n_users"], D["n_items"]
    if a.model in ("lgn", "lgn_vit"):
        return LightGViT(nu, ni, adj, d=a.d, n_layers=a.layers, use_vit=(a.model == "lgn_vit"),
                         patch=a.patch, depth=a.depth, heads=a.heads, dropout=a.dropout,
                         alpha=a.alpha, eps=a.eps, cl_layer=a.cl_layer).to(dev)
    if a.model == "ngcf":
        return gb.NGCF(nu, ni, adj, d=a.d, n_layers=a.layers, dropout=a.dropout).to(dev)
    if a.model in ("sgl", "directau"):
        return gb.LGNEncoder(nu, ni, adj, d=a.d, n_layers=a.layers).to(dev)
    if a.model == "sccf":
        return gb.LGNEncoder(nu, ni, adj, d=a.d, n_layers=a.layers, normalize_score=True).to(dev)
    if a.model == "lightgcl":
        rnorm = gb.build_rnorm(D["tu"], D["ti"], nu, ni, dev)
        st = torch.get_rng_state()                         # the SVD sketch must not shift the run's random streams
        cst = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        U, S, V = torch.svd_lowrank(rnorm, q=a.svd_q, niter=7)
        torch.set_rng_state(st)
        if cst is not None:
            torch.cuda.set_rng_state_all(cst)
        ref, refT = (rnorm.clone(), rnorm.t().coalesce()) if a.fast else (None, None)
        rnorm, rnormT = speed_up_rect(rnorm, bool(a.fast))
        m = gb.LightGCL(nu, ni, rnorm, rnormT, (U * S).contiguous(), (V * S).contiguous(),
                        U.t().contiguous(), V.t().contiguous(), d=a.d, n_layers=a.layers).to(dev)
        for name, src in (("rnorm", rnorm), ("rnormT", rnormT)):
            if hasattr(src, "_dense_blocks"):
                getattr(m, name)._dense_blocks = src._dense_blocks
        if a.fast:
            print(f"graph product: {_kind(m.rnorm)}; max |diff| vs COO kernel (value, gradient) = "
                  f"{check_mm(m.rnorm, ref):.1e} / {check_mm(m.rnormT, refT):.1e}", flush=True)
        return m
    if a.model in ("simgcl", "xsimgcl"):
        return NoiseGCL(nu, ni, adj, d=a.d, n_layers=a.layers, eps=a.eps, layer_cl=a.cl_layer).to(dev)
    if a.model == "dev":
        import cgp_dev
        return cgp_dev.build(a, D, adj, dev)
    return bl.MODELS[a.model](nu, ni, d=a.d, patch=a.patch, depth=a.depth, heads=a.heads,
                              mlp_ratio=2.0, dropout=a.dropout).to(dev)


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


def code_sha1():
    """Hash of the four source files, so results from different code versions cannot be mixed unnoticed."""
    h = hashlib.sha1(); here = os.path.dirname(os.path.abspath(__file__))
    for f in ("run_exp.py", "graphvit_model.py", "graph_baselines.py", "baselines.py"):
        h.update(open(os.path.join(here, f), "rb").read())
    return h.hexdigest()[:12]


def dump_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def save_npz(path, arrays):
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **arrays); os.replace(tmp, path)


def fullrank_pairs(a, n_cands):
    """(user, item) pairs scored per call of model.score() in the full-ranking evaluation."""
    if a.model in HEAVY_MODELS:
        return a.eval_chunk * n_cands                      # the size the sampled evaluation is known to fit
    if a.model in ("ngcf", "mlp", "neumf"):
        return 250_000                                     # wide read-out or MLP activations
    return 1_000_000


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--model", required=True, choices=GRAPH_MODELS + PAIR_MODELS)
    ap.add_argument("--data", default="data/ml-1m")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="exp")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--val", type=int, default=1)           # 0 = legacy: no validation split, select on test
    ap.add_argument("--dedup", type=int, default=1)         # 0 = keep repeated training rows (earlier runs)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=None)       # Adam weight decay; must be given for pair models
    ap.add_argument("--reg", type=float, default=None)      # batch L2 of graph models (default 1e-4); not used by pair models
    ap.add_argument("--orig_reg", type=int, default=0)      # 1 = regulariser indexed as in the original scripts
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--min_epochs", type=int, default=0)    # no early stop before this epoch
    ap.add_argument("--patience", type=int, default=10)     # evaluations without validation gain; 0 = off
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--eval_chunk", type=int, default=256)
    ap.add_argument("--num_negs", type=int, default=1)
    ap.add_argument("--opt", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--cosine", action="store_true")        # cosine learning-rate schedule
    ap.add_argument("--sched_epochs", type=int, default=0)  # length of the cosine schedule; 0 = --epochs
    ap.add_argument("--loss", default="bpr", choices=["bpr", "bce"])   # pair models only
    ap.add_argument("--cl", type=float, default=None)       # contrastive weight; must be given for sgl/lightgcl/simgcl/xsimgcl
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--cl_layer", type=int, default=1)      # lgn: 0-based propagation step; xsimgcl: 1-based layer (SELFRec l*)
    ap.add_argument("--dev", default="")                    # specification of a --model dev variant (see cgp_dev.py)
    ap.add_argument("--cl_sep", type=int, default=0)        # lgn: 1 = separate contrastive terms for users and items; 0 = one pooled term
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--unif_max", type=int, default=0)      # directau: 0 = uniformity on the whole batch (as published); 1024 = original script
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--edge_drop", type=float, default=0.1)
    ap.add_argument("--svd_q", type=int, default=5)
    ap.add_argument("--loss_chunk", type=int, default=0)
    ap.add_argument("--in_batch_neg", action="store_true")
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--fullrank", type=int, default=None)   # default: 1, except 0 for lgn_vit / vitrec / convncf
    ap.add_argument("--fast", type=int, default=1)          # 0 = original COO sparse products
    ap.add_argument("--max_minutes", type=float, default=0)  # wall-clock guard; 0 = off
    a = ap.parse_args()

    # ---- flags that would otherwise be ignored silently
    if a.model in PAIR_MODELS:
        if a.reg is not None:
            ap.error("--reg is not used by pair models (no batch L2 term); regularise them with --wd")
        if a.wd is None:
            ap.error("pair models: pass --wd explicitly (baselines.py used 1e-5; 0 = unregularised)")
        if a.cl not in (None, 0.0):
            ap.error("--cl is not used by pair models")
        a.reg = 0.0; a.cl = 0.0
    else:
        if a.loss != "bpr":
            ap.error("--loss is only used by pair models")
        a.reg = 1e-4 if a.reg is None else a.reg
        a.wd = 0.0 if a.wd is None else a.wd
        if a.cl is None:
            if a.model in CL_MODELS:
                ap.error(f"--model {a.model}: pass --cl explicitly (0 switches its contrastive term off)")
            a.cl = 0.0
    if a.model in ("lgn", "lgn_vit") and a.cl > 0 and not (0 <= a.cl_layer < a.layers):
        ap.error(f"--cl_layer {a.cl_layer} is 0-based for lgn (it contrasts the output of propagation step "
                 f"{a.cl_layer + 1}); needs --layers > {a.cl_layer}")
    if a.cl_sep and a.model not in ("lgn", "lgn_vit"):
        ap.error("--cl_sep is an option of the lgn model (CGP)")
    if a.model in ("simgcl", "xsimgcl") and a.layers < 1:
        ap.error("simgcl / xsimgcl need --layers >= 1")
    if a.model == "xsimgcl" and not (1 <= a.cl_layer <= a.layers):
        ap.error("--cl_layer is 1-based for xsimgcl (SELFRec l*); needs 1 <= cl_layer <= layers")
    if a.model == "convncf":
        a.eval_chunk = min(a.eval_chunk, 64)                # the first convolution keeps 131 KB per scored pair
    if a.fullrank is None:
        a.fullrank = 0 if a.model in HEAVY_MODELS else 1
    if not a.val:
        a.patience = 0                                      # the legacy protocol had no early stopping

    for sub in ("results", "ckpts", "logs"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    f_json = os.path.join(a.out, "results", a.tag + ".json")
    f_npz = os.path.join(a.out, "results", a.tag + ".npz")
    f_ckpt = os.path.join(a.out, "ckpts", a.tag + ".pt")
    f_ckpt_full = os.path.join(a.out, "ckpts", a.tag + ".full.pt")
    for f in (f_json, f_npz, f_ckpt, f_ckpt_full):          # never keep outputs of an earlier run under this tag
        if os.path.exists(f):
            os.remove(f)

    seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = load_data(a.data, use_val=bool(a.val), dedup=bool(a.dedup))
    nu, ni = D["n_users"], D["n_items"]
    adj = ref = None
    if a.model in GRAPH_MODELS and a.model != "lightgcl":   # LightGCL builds and checks its own blocks
        adj = build_norm_adj(D["tu"], D["ti"], nu, ni, dev)
        if a.fast:
            ref = adj.clone()                               # plain COO copy, taken before the fast form is attached
            adj = speed_up_adj(adj, nu, ni)
    model = build_model(a, D, adj, dev)
    graph_product = None
    if adj is not None:
        if hasattr(adj, "_dense_blocks"):
            model.adj._dense_blocks = adj._dense_blocks     # the registered buffer must carry the fast form
        graph_product = _kind(model.adj)
        if ref is not None:
            print(f"graph product: {graph_product}; max |diff| vs COO kernel (value, gradient) = "
                  f"{check_mm(model.adj, ref):.1e}", flush=True)   # checked on the buffer the model really uses
            del ref
    elif a.model == "lightgcl":
        graph_product = _kind(model.rnorm)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = (torch.optim.SGD(params, lr=a.lr) if a.opt == "sgd"
           else torch.optim.Adam(params, lr=a.lr, weight_decay=a.wd))
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.sched_epochs or a.epochs)
             if a.cosine else None)
    amp = (dev.type == "cuda") and not a.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    nP = sum(p.numel() for p in params)
    sampler = EpochSampler(D["tu"], D["ti"], ni, a.num_negs, a.batch, a.seed, dev)
    assert sampler.n_batches > 0, f"--batch {a.batch} is larger than the training set ({len(D['tu'])} rows)"
    ctx = {"reg_fn": ego_reg_orig if a.orig_reg else ego_reg}
    step = STEP[a.model]
    fr_pairs = fullrank_pairs(a, D["test_mat"].shape[1])
    full_sel = bool(a.val and a.fullrank)                   # second checkpoint, chosen on full-ranking validation

    meta = dict(tag=a.tag, model=a.model, args=vars(a), params=nP, git=git_rev(), code=code_sha1(),
                host=socket.gethostname(), torch=torch.__version__, device=str(dev), graph_product=graph_product,
                protocol=dict(selection="validation HR@10 (99 sampled negatives)" if a.val else "test HR@10 (legacy)",
                              selection_fullrank=("validation HR@10 (full ranking)" if full_sel else
                                                  "same checkpoint as the sampled protocol" if a.fullrank else None),
                              split_seed=SPLIT_SEED if a.val else None,
                              patience_epochs=a.patience * a.eval_every,
                              repeated_training_rows="kept once" if a.dedup else "kept",
                              repeated_heldout_candidate="ignored" if a.val else "counted as a tie (legacy)"),
                data=dict(n_users=nu, n_items=ni, n_train_rows=int(len(D["tu"])),
                          n_train_rows_full=D["n_train_rows_full"], n_rows_file=D["n_rows_file"],
                          n_val=int(len(D["val_users"])) if a.val else 0, n_test=int(len(D["test_users"])),
                          val_checksum=int(D["val_mat"].sum()) if a.val else None))
    if a.model == "dev":                                    # the development module is versioned separately
        meta["dev_code"] = hashlib.sha1(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cgp_dev.py"), "rb").read()).hexdigest()[:12]
        meta["dev_spec"] = model.spec
    print(f"[{a.tag}] model={a.model} users={nu} items={ni} train_rows={len(D['tu'])} params={nP/1e6:.3f}M "
          f"seed={a.seed} val={a.val} layers={a.layers} cl={a.cl} cl_sep={a.cl_sep} reg={a.reg} wd={a.wd} lr={a.lr} batch={a.batch} "
          f"code={meta['code']}" + (f" dev={a.dev} dev_code={meta['dev_code']}" if a.model == "dev" else ""), flush=True)
    dump_json(dict(meta, done=False, status="running", best_ep=-1, hist=[]), f_json)

    hist = []; best = dict(sel=-1.0, ep=-1); since = 0; bestf = dict(sel=-1.0, ep=-1); since_f = 0
    status = "completed"; stop = "max_epochs"; t_start = time.time(); ep_secs = []; eval_secs = []; bad_total = 0
    zero = torch.zeros((), device=dev)
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time()
        if a.model == "sgl" and a.cl > 0:
            ctx["adj1"] = speed_up_adj(gb.build_edge_dropped_adj(D["tu"], D["ti"], nu, ni, 1 - a.edge_drop, dev), nu, ni, bool(a.fast))
            ctx["adj2"] = speed_up_adj(gb.build_edge_dropped_adj(D["tu"], D["ti"], nu, ni, 1 - a.edge_drop, dev), nu, ni, bool(a.fast))
        U, P, N = sampler.epoch()
        tot = torch.zeros((), device=dev); tb = torch.zeros((), device=dev); tc = torch.zeros((), device=dev)
        n_bad = torch.zeros((), device=dev)
        for b in range(sampler.n_batches):
            sl = slice(b * a.batch, (b + 1) * a.batch)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=amp):
                loss, lb, lc = step(model, a, U[sl], P[sl], N[sl], ctx)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            ok = torch.isfinite(loss.detach())              # with AMP on, GradScaler skips the step of a non-finite batch
            n_bad += (~ok).float()
            tot += torch.where(ok, loss.detach().float(), zero); tb += torch.where(ok, lb.detach().float(), zero)
            tc += torch.where(ok, lc.detach().float(), zero)
        if sched is not None:
            sched.step()
        n_bad = int(n_bad); nb = max(1, sampler.n_batches - n_bad)
        tot, tb, tc = float(tot) / nb, float(tb) / nb, float(tc) / nb
        ep_secs.append(time.time() - t0)
        line = f"ep {ep:03d} | loss={tot:.4f} main={tb:.4f} cl={tc:.4f} | {ep_secs[-1]:.0f}s"
        if n_bad:
            bad_total += n_bad; line += f" | {n_bad} non-finite batches"
        if n_bad == sampler.n_batches or not all(bool(torch.isfinite(p).all()) for p in params):
            status = "diverged"; print(line + " | non-finite loss or parameters, stopping", flush=True); break
        timed_out = bool(a.max_minutes) and (time.time() - t_start) / 60 > a.max_minutes
        if ep % a.eval_every == 0 or ep == a.epochs or timed_out:
            t1 = time.time()
            try:
                rec = dict(epoch=ep, loss=tot, main=tb, cl=tc)
                if a.val:
                    vh, vn = eval_sampled(model, D["val_users"], D["val_mat"], dev, chunk=a.eval_chunk)
                    rec.update(val_hr=float(vh.mean()), val_ndcg=float(vn.mean()))
                    if full_sel:
                        vm = rank_metrics(eval_fullrank(model, D["val_users"], D["val_mat"][:, 0], D["tu"], D["ti"],
                                                        ni, dev, pairs_per_chunk=fr_pairs))
                        rec.update({f"val_full_{k}": v for k, v in vm.items()})
                th, tn = eval_sampled(model, D["test_users"], D["test_mat"], dev, chunk=a.eval_chunk, drop_dup=bool(a.val))
                rec.update(test_hr=float(th.mean()), test_ndcg=float(tn.mean()))
            except FloatingPointError as e:
                status = "diverged"; print(line + f" | {e}, stopping", flush=True); break
            eval_secs.append(time.time() - t1)
            hist.append(rec)
            sel = rec["val_hr"] if a.val else rec["test_hr"]
            flag = ""
            if sel > best["sel"]:
                best = dict(sel=sel, ep=ep); since = 0; flag += "  *best"
                torch.save(model.state_dict(), f_ckpt)
            else:
                since += 1
            if full_sel:
                if rec["val_full_hr10"] > bestf["sel"]:
                    bestf = dict(sel=rec["val_full_hr10"], ep=ep); since_f = 0; flag += "  *best-full"
                    torch.save(model.state_dict(), f_ckpt_full)
                else:
                    since_f += 1
            if a.val:
                line += f" | val HR={rec['val_hr']:.4f} NDCG={rec['val_ndcg']:.4f}"
                if full_sel:
                    line += f" full HR={rec['val_full_hr10']:.4f}"
            line += f" | test HR={rec['test_hr']:.4f} NDCG={rec['test_ndcg']:.4f}{flag}"
            dump_json(dict(meta, done=False, status="running", best_ep=best["ep"], hist=hist), f_json)
            print(line, flush=True)
            stalled = min(since, since_f) if full_sel else since
            if a.patience and stalled >= a.patience and ep >= a.min_epochs:
                stop = "early_stop"
                print(f"early stop: no validation gain for {a.patience} evaluations", flush=True); break
        else:
            print(line, flush=True)
        if timed_out:
            status = "time_limit"; print("wall-clock limit reached, stopping", flush=True); break

    res = dict(meta, done=True, status=status, stop_reason=stop if status == "completed" else status,
               hit_epoch_cap=bool(status == "completed" and stop == "max_epochs" and a.patience > 0),
               best_is_last=bool(hist) and best["ep"] == hist[-1]["epoch"],
               epochs_run=len(ep_secs), best_ep=best["ep"], best_ep_full=bestf["ep"] if full_sel else None,
               sec_per_epoch=float(np.mean(ep_secs)) if ep_secs else None,
               sec_per_eval=float(np.mean(eval_secs)) if eval_secs else None,
               minutes=(time.time() - t_start) / 60, non_finite_batches=bad_total, hist=hist)
    if best["ep"] > 0:
        model.load_state_dict(torch.load(f_ckpt, map_location=dev, weights_only=True), strict=True)
        th, tn = eval_sampled(model, D["test_users"], D["test_mat"], dev, chunk=a.eval_chunk, drop_dup=bool(a.val))
        res["test"] = dict(hr10=float(th.mean()), ndcg10=float(tn.mean()))
        brec = next(r for r in hist if r["epoch"] == best["ep"])
        res["reload_diff_hr"] = abs(float(th.mean()) - brec["test_hr"])
        if res["reload_diff_hr"] > 5.0 / len(th):
            res["status"] = status = "checkpoint_mismatch"
            print(f"WARNING [{a.tag}] the reloaded checkpoint does not reproduce the best-epoch test HR "
                  f"(tag reused by another run?)", flush=True)
        if a.val:
            res["val"] = dict(hr10=brec["val_hr"], ndcg10=brec["val_ndcg"])
        res["test_last"] = dict(epoch=hist[-1]["epoch"], hr10=hist[-1]["test_hr"], ndcg10=hist[-1]["test_ndcg"])
        o = max(hist, key=lambda r: r["test_hr"])            # optimistic; never use it to choose or report anything
        res["diagnostic_only"] = dict(test_best_on_test=dict(epoch=o["epoch"], hr10=o["test_hr"], ndcg10=o["test_ndcg"]))
        arrays = dict(users=D["test_users"], hit10=th, ndcg10=tn)
        save_npz(f_npz, arrays)                              # the sampled results are on disk before full ranking starts
        dump_json(dict(res, done=False, status="fullrank_pending"), f_json)
        if a.fullrank:
            try:
                fr_args = (D["test_users"], D["test_mat"][:, 0], D["known_u"], D["known_i"], ni, dev)
                r_s = eval_fullrank(model, *fr_args, pairs_per_chunk=fr_pairs)
                if full_sel and bestf["ep"] > 0:
                    r_f = r_s
                    if bestf["ep"] != best["ep"]:
                        model.load_state_dict(torch.load(f_ckpt_full, map_location=dev, weights_only=True), strict=True)
                        r_f = eval_fullrank(model, *fr_args, pairs_per_chunk=fr_pairs)
                    frec = next(r for r in hist if r["epoch"] == bestf["ep"])
                    res["test_fullrank"] = dict(rank_metrics(r_f), epoch=bestf["ep"])
                    res["val_fullrank"] = {k[len("val_full_"):]: v for k, v in frec.items() if k.startswith("val_full_")}
                    res["test_fullrank_at_sampled_ckpt"] = dict(rank_metrics(r_s), epoch=best["ep"])
                    arrays["rank_full"] = r_f.astype(np.float32)
                    arrays["rank_full_at_sampled_ckpt"] = r_s.astype(np.float32)
                else:
                    res["test_fullrank"] = dict(rank_metrics(r_s), epoch=best["ep"])
                    arrays["rank_full"] = r_s.astype(np.float32)
                save_npz(f_npz, arrays)
            except (RuntimeError, FloatingPointError) as e:  # CUDA out-of-memory is a RuntimeError
                res["fullrank_error"] = repr(e)[:300]
                print(f"WARNING [{a.tag}] full-ranking evaluation failed: {res['fullrank_error']}", flush=True)
        fr = res.get("test_fullrank", {})
        print(f"FINAL [{a.tag}] best_ep={best['ep']} sampled HR@10={res['test']['hr10']:.4f} NDCG@10={res['test']['ndcg10']:.4f}"
              + (f" | full-rank (ep {fr['epoch']}) HR@10={fr['hr10']:.4f} NDCG@10={fr['ndcg10']:.4f} "
                 f"HR@20={fr['hr20']:.4f} NDCG@20={fr['ndcg20']:.4f}" if fr else "")
              + f" | {res['sec_per_epoch']:.1f}s/epoch | status={status} stop={res['stop_reason']}", flush=True)
    else:
        print(f"FINAL [{a.tag}] no evaluated epoch | status={status}", flush=True)
    res["ok"] = bool(status == "completed" and best["ep"] > 0 and "fullrank_error" not in res)
    dump_json(res, f_json)


if __name__ == "__main__":
    main()
