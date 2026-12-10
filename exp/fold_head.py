"""Fold-trained re-ranking head on the shortlist of a graph filter (development tool, CPU only).

Model. For a user u the filter g(u, .) of graph_filter.py gives a shortlist: its K best items among those
the user has not interacted with. A small network scores every item of the shortlist from features of the
item-item operator M over the user's history H that neither a sum-type filter nor a dot product can
express (the strongest single link max_j M(j, i), the share of history items linked to i, max over sum),
next to the filter value, the position in the list and the item degree. The list is re-ordered by
    z(head) + w z(encoder)        z = standardisation within the list,
where the encoder is any trained embedding model (optional). Items outside the shortlist keep the filter's
order below it, so every item has a rank and both evaluation settings are defined.

Training without leakage. A training item looks different from a held-out one (it is part of the graph),
so the head is trained on FOLDS of the training data: a fold removes one random training item from every
user, the filter and its operator are rebuilt without these pairs, and the removed item is the label
inside the fold's shortlist (lists that do not contain it are dropped). Validation and test items are
never used for fitting. The encoder weight w is chosen on validation like any hyper-parameter (it cannot
be fitted on the folds: the encoder was trained on those pairs).

    python exp/fold_head.py <data prefix> --filter a,b,c,lam,K [--folds 5] [--K 50] [--heads 3]
                            [--enc name checkpoint layers ro0]... [--test] [--save file.npz]
Prints validation numbers only, unless --test is given (final tables, never for development).
"""
import os, sys, time, argparse, numpy as np, torch, torch.nn.functional as Fn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, graph_filter as gf

FEATS = ("g", "logrank", "logpop", "mmax", "mcount", "mratio")
W_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)


def world(tu, ti, nu, ni, fs, K, users, exclude=None, targets=None, probes=None, chunk=500):
    """The filter built from the pairs (tu, ti). For each of `users`: the K best items outside the user's
    pairs (and other than exclude[u] when given), best first, with their float32 filter values; the filter
    mid-rank of targets[u] among the eligible items; the filter values at probes[name][u, :]."""
    a, b, c, lam, fk = fs
    Rm, du, di, M = gf.operator(tu, ti, nu, ni, a, b, c)
    n = len(users); cand = np.empty((n, K), np.int64); gv = np.empty((n, K), np.float32)
    trank = np.full(n, np.nan); pr = {k: np.empty(v.shape, np.float32) for k, v in (probes or {}).items()}
    for s0 in range(0, n, chunk):
        us = users[s0:s0 + chunk]; m = len(us); ar = np.arange(m); sl = slice(s0, s0 + m)
        G = gf.filter_rows(Rm, M, us, lam, fk)
        for k, mat in (probes or {}).items():
            pr[k][sl] = np.take_along_axis(G, mat[sl], 1)
        lo, hi = Rm.indptr[us], Rm.indptr[us + 1]
        G[np.repeat(ar, hi - lo), np.concatenate([Rm.indices[l:h] for l, h in zip(lo, hi)])] = -np.inf
        if exclude is not None:
            ex = exclude[sl]; ok = ex >= 0; G[ar[ok], ex[ok]] = -np.inf
        if targets is not None:
            ts = G[ar, targets[sl]]; assert np.isfinite(ts).all(), "a target is among the masked items"
            trank[sl] = (G > ts[:, None]).sum(1) + 0.5 * ((G == ts[:, None]).sum(1) - 1)
        part = np.argpartition(-G, K, axis=1)[:, :K]; v = np.take_along_axis(G, part, 1)
        srt = np.argsort(-v, axis=1, kind="stable")
        cand[sl] = np.take_along_axis(part, srt, 1); gv[sl] = np.take_along_axis(v, srt, 1)
    assert np.isfinite(gv).all()
    return dict(users=users, cand=cand, gv=gv, trank=trank, probes=pr, Mc=M.tocsc(), di=di, R=Rm)


def features(W, rows=None):
    """Features of every shortlist item, from the filter and its operator only."""
    cand, gv, users = W["cand"], W["gv"], W["users"]
    if rows is not None:
        cand, gv, users = cand[rows], gv[rows], users[rows]
    m, K = cand.shape; Mc, Rm = W["Mc"], W["R"]
    X = dict(g=gv, logrank=np.tile(np.log1p(np.arange(K, dtype=np.float32)), (m, 1)),
             logpop=np.log1p(W["di"][cand]).astype(np.float32),
             mmax=np.zeros((m, K), np.float32), mcount=np.zeros((m, K), np.float32), mratio=np.zeros((m, K), np.float32))
    for r, u in enumerate(users):
        h = Rm.indices[Rm.indptr[u]:Rm.indptr[u + 1]]
        sub = Mc[:, cand[r]][h].toarray()                    # [history, K] links M(j, i)
        mx = sub.max(0); X["mmax"][r] = mx; X["mcount"][r] = (sub > 0).mean(0); X["mratio"][r] = mx / (sub.sum(0) + 1e-12)
    return X


def design(X, stats=None):
    cols = []
    for k in FEATS:
        x = X[k]; cols.append(x)
        if k != "logrank":                                   # also relative to the other items of the list
            cols.append((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9))
    A = np.stack(cols, 2).astype(np.float32)
    if stats is None:
        flat = A.reshape(-1, A.shape[2]); stats = (flat.mean(0), flat.std(0) + 1e-9)
    return torch.from_numpy((A - stats[0]) / stats[1]), stats


def train_head(Xt, y, seed, hidden=32, epochs=200, lr=0.01, wd=1e-4):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Xt.shape[2], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        loss = Fn.cross_entropy(net(Xt).squeeze(-1), y); opt.zero_grad(); loss.backward(); opt.step()
    return net


def zl(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def evaluate(W, score, targets, mat, drop_dup=True):
    """Full-ranking and sampled mid-ranks of the targets when the shortlist is ordered by `score` and
    everything else follows in the filter's order."""
    cand = W["cand"]; n, K = cand.shape; ar = np.arange(n)
    isin = cand == targets[:, None]; inl = isin.any(1); p = isin.argmax(1); ts = score[ar, p]
    full = np.where(inl, (score > ts[:, None]).sum(1) + 0.5 * ((score == ts[:, None]).sum(1) - 1), W["trank"])
    gm = W["probes"]["mat"]; samp = np.zeros(n)
    for s0 in range(0, n, 2000):
        sl = slice(s0, s0 + 2000); mt = mat[sl]; eq = mt[:, :, None] == cand[sl][:, None, :]
        il = eq.any(2); sc = np.where(il, np.take_along_axis(score[sl], eq.argmax(2), 1), -np.inf); g = gm[sl]
        ti_, ts_, tg_ = il[:, :1], sc[:, :1], g[:, :1]; ni_, ns_, ng_ = il[:, 1:], sc[:, 1:], g[:, 1:]
        better = np.where(ti_, ni_ & (ns_ > ts_), ni_ | (ng_ > tg_))
        tie = np.where(ti_, ni_ & (ns_ == ts_), ~ni_ & (ng_ == tg_))
        keep = (mt[:, 1:] != mt[:, :1]) if drop_dup else np.ones_like(better)
        samp[sl] = (better & keep).sum(1) + 0.5 * (tie & keep).sum(1)
    return full, samp


def met(r, k=10):
    h = r < k; return 100 * h.mean(), 100 * np.where(h, 1 / np.log2(r + 2), 0).mean()


def paired(ra, rb, k=10):
    d = (ra < k).astype(float) - (rb < k).astype(float); return 100 * d.mean(), 100 * d.std(ddof=1) / np.sqrt(len(d))


def enc_tables(ckpt, adj, nu, layers, ro0):
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    emb = [v for v in sd.values() if v.dim() == 2 and v.size(0) == adj.size(0)]; assert len(emb) == 1
    e = emb[0].float(); outs = [e]
    for _ in range(layers):
        e = torch.sparse.mm(adj, e); outs.append(e)
    out = torch.stack(outs[0 if ro0 else 1:], 0).mean(0)
    return out[:nu].numpy(), out[nu:].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--filter", required=True); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--K", type=int, default=50); ap.add_argument("--heads", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enc", nargs=4, action="append", default=[], metavar=("NAME", "CKPT", "LAYERS", "RO0"))
    ap.add_argument("--test", action="store_true"); ap.add_argument("--save", default="")
    a = ap.parse_args(); t0 = time.time(); log = lambda *x: print(*x, flush=True)
    fa, fb, fc, fl, fk = a.filter.split(","); fs = (float(fa), float(fb), float(fc), float(fl), int(fk)); K, NF = a.K, a.folds
    D = R.load_data(a.data); nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
    vu, vt, vm = D["val_users"].astype(np.int64), D["val_mat"][:, 0].astype(np.int64), D["val_mat"].astype(np.int64)
    log(f"{os.path.basename(a.data)}: {nu} users, {ni} items, {len(tu)} training pairs; filter {fs}; shortlist {K}; {NF} folds; fold seed {a.seed}")

    # ---- validation world: the filter of the training pairs
    WV = world(tu, ti, nu, ni, fs, K, vu, targets=vt, probes={"mat": vm}); XV = features(WV)
    log(f"validation lists ready ({time.time() - t0:.0f}s); the target is in the shortlist for {100 * (WV['cand'] == vt[:, None]).any(1).mean():.1f}% of users")

    # ---- folds: remove one random training item per user, rebuild everything, label = the removed item
    rng = np.random.default_rng(a.seed); du = np.bincount(tu, minlength=nu)
    order = np.argsort(tu, kind="stable"); ki = ti[order]; ptr = np.searchsorted(tu[order], np.arange(nu + 1))
    hu = np.where(du >= NF + 2)[0]; perm = {int(u): rng.permutation(int(du[u]))[:NF] for u in hu}
    TR = {k: [] for k in FEATS}; Y = []
    for f in range(NF):
        hq = np.array([ki[ptr[u] + perm[int(u)][f]] for u in hu], np.int64)
        drop = np.isin(tu * ni + ti, hu * ni + hq); assert drop.sum() == len(hu)
        WF = world(tu[~drop], ti[~drop], nu, ni, fs, K, hu, targets=hq)
        isin = WF["cand"] == hq[:, None]; ok = np.where(isin.any(1))[0]
        X = features(WF, ok)
        for k in FEATS:
            TR[k].append(X[k])
        Y.append(isin[ok].argmax(1))
        log(f"fold {f}: {len(ok)} training lists ({100 * len(ok) / len(hu):.1f}% of users have the removed item in the fold's shortlist; "
            f"fold filter HR@10 of the removed item {100 * (WF['trank'] < 10).mean():.2f}); {time.time() - t0:.0f}s")
    TR = {k: np.concatenate(v) for k, v in TR.items()}; y = torch.from_numpy(np.concatenate(Y))
    Xt, st = design(TR); Xv, _ = design(XV, st)
    heads = [train_head(Xt, y, s) for s in range(a.heads)]
    with torch.no_grad():
        SV = [h(Xv).squeeze(-1).numpy() for h in heads]
    log(f"{a.heads} heads trained on {len(y)} lists ({time.time() - t0:.0f}s)")

    # ---- validation
    ranks = {}
    rf = evaluate(WV, WV["gv"], vt, vm); ranks["filter"] = rf
    log("\nVALIDATION (full ranking HR@10 NDCG@10 | sampled HR@10 NDCG@10)")
    show = lambda name, r: log(f"  {name:44s} {met(r[0])[0]:6.2f} {met(r[0])[1]:6.2f} | {met(r[1])[0]:6.2f} {met(r[1])[1]:6.2f}")
    show("filter", rf)
    single = [evaluate(WV, s, vt, vm) for s in SV]
    log("  head, one seed each: full HR@10 " + " ".join(f"{met(r[0])[0]:.2f}" for r in single))
    hs = zl(np.mean([zl(s) for s in SV], 0)); rh = evaluate(WV, hs, vt, vm); ranks["head"] = rh; show(f"head (mean of {a.heads})", rh)
    d, se = paired(rh[0], rf[0]); log(f"      head minus filter: {d:+.2f} (paired SE {se:.2f})")
    chosen = {}
    if a.enc:
        adj = R.build_norm_adj(D["tu"], D["ti"], nu, ni, torch.device("cpu"))
    encs = {}
    for name, ckpt, layers, ro0 in a.enc:
        EU, EI = enc_tables(ckpt, adj, nu, int(layers), ro0 == "1"); encs[name] = (EU, EI)
        ze = zl(np.einsum("nd,nkd->nk", EU[vu], EI[WV["cand"]])); zg = zl(WV["gv"])
        plain = {w: evaluate(WV, ze + w * zg, vt, vm) for w in (0.35, 0.5, 0.7, 1.0, 1.4, 2.0)}
        wp = max(plain, key=lambda w: met(plain[w][0])[0]); ranks[f"{name} + filter"] = plain[wp]; show(f"{name} + {wp:g} filter (inside the shortlist)", plain[wp])
        both = {w: evaluate(WV, hs + w * ze, vt, vm) for w in W_GRID}
        wb = max(both, key=lambda w: met(both[w][0])[0]); chosen[name] = wb; ranks[f"head + {name}"] = both[wb]
        log("      head + w z(" + name + "): " + " ".join(f"w={w:g}: {met(both[w][0])[0]:.2f}" for w in W_GRID))
        show(f"head + {wb:g} z({name})", both[wb])
        for ref in ("filter", "head", f"{name} + filter"):
            d, se = paired(both[wb][0], ranks[ref][0]); log(f"      minus {ref}: {d:+.2f} (paired SE {se:.2f})")
    if a.save:
        np.savez(a.save, **{k.replace(" ", "_"): v[0] for k, v in ranks.items()})

    # ---- test (final tables only): the validation item is known, so it leaves the candidates; nothing is refitted
    if a.test:
        tu_, tt, tm = D["test_users"].astype(np.int64), D["test_mat"][:, 0].astype(np.int64), D["test_mat"].astype(np.int64)
        vitem = np.full(nu, -1, np.int64); vitem[vu] = vt
        WT = world(tu, ti, nu, ni, fs, K, tu_, exclude=vitem[tu_], targets=tt, probes={"mat": tm}); XT, _ = design(features(WT), st)
        with torch.no_grad():
            ht = zl(np.mean([zl(h(XT).squeeze(-1).numpy()) for h in heads], 0))
        log("\nTEST (full ranking HR@10 NDCG@10 | sampled HR@10 NDCG@10)")
        show("filter", evaluate(WT, WT["gv"], tt, tm)); show(f"head (mean of {a.heads})", evaluate(WT, ht, tt, tm))
        for name, (EU, EI) in encs.items():
            ze = zl(np.einsum("nd,nkd->nk", EU[tu_], EI[WT["cand"]])); show(f"head + {chosen[name]:g} z({name})", evaluate(WT, ht + chosen[name] * ze, tt, tm))
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
