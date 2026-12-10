"""Ablations of the frozen model (EASE + fold-trained re-ranking head) on VALIDATION ONLY. CPU.
Written after the design was frozen and after the final test runs; it reads no test item and changes nothing
in the frozen model. Every variant differs from the frozen head in one respect and is compared with EASE on
the validation item (full ranking). Folds are random items with fold seed 0, as in exp/ease_head.py.

    python exp/ease_head_ablate.py <data prefix> <lam> --out <file.json> [--extra]
--extra runs only the frozen variant and three further ones (score and popularity with a linear scorer and with
the network; all features, linear, without folds).

Variants
    frozen            shortlist 50, six features, 32 hidden units, 5 folds, 3 heads (reproduces ease_head.py up to a few users:
                      the lists are rebuilt, and ties at the end of the shortlist can fall differently)
    no folds          the head is trained on lists of EASE fitted on ALL training pairs, the label being a
                      training item that stays in the fit and in the list (five label draws, the folds' items)
    linear            no hidden layer
    hidden 128
    feature subsets   without the popularity feature / without the three link features / score and position only
    shortlist         20 and 100 items
    folds             1 and 2 of the 5 folds
"""
import os, sys, time, json, numpy as np, torch, torch.nn.functional as Fn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, fold_head as FH, ease_head as EH

KMAX, NF, NH = 100, 5, 3
log = lambda *x: print(*x, flush=True)


def lists2(X, B, di, users, targets, K, mat=None, unmask=False, train_rows=False, chunk=1000):
    """EH.lists with the list length as an argument and, for the no-fold control, the target left unmasked."""
    n = len(users); cand = np.empty((n, K), np.int64); gv = np.empty((n, K), np.float32); trank = np.empty(n)
    pm = np.empty(mat.shape, np.float32) if mat is not None else None
    for s0 in range(0, n, chunk):
        us = users[s0:s0 + chunk]; m = len(us); ar = np.arange(m); sl = slice(s0, s0 + m)
        S = np.asarray(X[us] @ B, dtype=np.float32)
        if mat is not None: pm[sl] = np.take_along_axis(S, mat[sl], 1)
        own = S[ar, targets[sl]].copy()
        lo, hi = X.indptr[us], X.indptr[us + 1]
        S[np.repeat(ar, hi - lo), np.concatenate([X.indices[l:h] for l, h in zip(lo, hi)])] = -np.inf
        if unmask: S[ar, targets[sl]] = own
        ts = S[ar, targets[sl]]; assert np.isfinite(ts).all(), "a target is among the masked items"
        trank[sl] = (S > ts[:, None]).sum(1) + 0.5 * ((S == ts[:, None]).sum(1) - 1)
        part = np.argpartition(-S, K, axis=1)[:, :K]; v = np.take_along_axis(S, part, 1); srt = np.argsort(-v, axis=1, kind="stable")
        cand[sl] = np.take_along_axis(part, srt, 1); gv[sl] = np.take_along_axis(v, srt, 1)
    assert np.isfinite(gv).all()
    keep = np.where((cand == targets[:, None]).any(1))[0] if train_rows else np.arange(n)
    m = len(keep); F = dict(g=gv[keep], logrank=np.tile(np.log1p(np.arange(K, dtype=np.float32)), (m, 1)),
                            logpop=np.log1p(di[cand[keep]]).astype(np.float32),
                            mmax=np.zeros((m, K), np.float32), mcount=np.zeros((m, K), np.float32), mratio=np.zeros((m, K), np.float32))
    for r, j in enumerate(keep):
        u = users[j]; h = X.indices[X.indptr[u]:X.indptr[u + 1]]; sub = B[np.ix_(h, cand[j])]
        mx = sub.max(0); pos = np.maximum(sub, 0)
        F["mmax"][r] = mx; F["mcount"][r] = (sub > 0).mean(0); F["mratio"][r] = np.maximum(mx, 0) / (pos.sum(0) + 1e-12)
    W = dict(users=users, cand=cand, gv=gv, trank=trank, probes={"mat": pm})
    y = (cand[keep] == targets[keep, None]).argmax(1) if train_rows else None
    return W, F, y


def design(F, feats, stats=None):
    """FH.design for a subset of the features (identical to it for feats = FH.FEATS)."""
    cols = []
    for k in feats:
        x = F[k]; cols.append(x)
        if k != "logrank": cols.append((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9))
    A = np.stack(cols, 2).astype(np.float32)
    if stats is None:
        flat = A.reshape(-1, A.shape[2]); stats = (flat.mean(0), flat.std(0) + 1e-9)
    return torch.from_numpy((A - stats[0]) / stats[1]), stats


def train(Xt, y, seed, hidden):
    if hidden > 0:
        return FH.train_head(Xt, y, seed, hidden=hidden)
    torch.manual_seed(seed); net = torch.nn.Linear(Xt.shape[2], 1)
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-4)
    for _ in range(200):
        loss = Fn.cross_entropy(net(Xt).squeeze(-1), y); opt.zero_grad(); loss.backward(); opt.step()
    return net


def main():
    a = sys.argv; prefix, lam = a[1], float(a[2]); out = a[a.index("--out") + 1]; t0 = time.time()
    D = R.load_data(prefix); nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
    vu, vt, vm = D["val_users"].astype(np.int64), D["val_mat"][:, 0].astype(np.int64), D["val_mat"].astype(np.int64)
    log(f"{os.path.basename(prefix)}: {nu} users, {ni} items, {len(tu)} training pairs; EASE lam {lam:g}; validation only")

    # the folds of ease_head.py with fold seed 0
    rng = np.random.default_rng(0); du = np.bincount(tu, minlength=nu)
    order = np.argsort(tu, kind="stable"); ki = ti[order]; ptr = np.searchsorted(tu[order], np.arange(nu + 1))
    hu = np.where(du >= NF + 2)[0]; perm = {int(u): rng.permutation(int(du[u]))[:NF] for u in hu}
    HQ = [np.array([ki[ptr[u] + perm[int(u)][f]] for u in hu], np.int64) for f in range(NF)]

    X, B, di = EH.fit(tu, ti, nu, ni, lam)
    WV, FV, _ = lists2(X, B, di, vu, vt, KMAX, mat=vm)
    cover = {K: 100 * (WV["cand"][:, :K] == vt[:, None]).any(1).mean() for K in (10, 20, 50, 100)}
    log("validation item inside the first-stage top K: " + ", ".join(f"K={K}: {v:.2f}%" for K, v in cover.items()) + f"; {time.time() - t0:.0f}s")
    INS = [lists2(X, B, di, hu, HQ[f], KMAX, unmask=True, train_rows=True)[1:] for f in range(NF)]
    log(f"no-fold lists ready: {sum(len(y) for _, y in INS)} lists, label at position 0 in {100 * np.mean(np.concatenate([y for _, y in INS]) == 0):.1f}%; {time.time() - t0:.0f}s")
    del B
    FOLD = []
    for f in range(NF):
        drop = np.isin(tu * ni + ti, hu * ni + HQ[f]); assert drop.sum() == len(hu)
        Xf, Bf, df = EH.fit(tu[~drop], ti[~drop], nu, ni, lam)
        FOLD.append(lists2(Xf, Bf, df, hu, HQ[f], KMAX, train_rows=True)[1:]); del Bf
        log(f"fold {f}: {len(FOLD[-1][1])} lists at K={KMAX}, label at position 0 in {100 * np.mean(FOLD[-1][1] == 0):.1f}%; {time.time() - t0:.0f}s")

    re = FH.evaluate(WV, WV["gv"], vt, vm)[0]
    res = dict(data=os.path.basename(prefix), lam=lam, n_users=int(len(vu)), cover=cover, ease=dict(hr10=FH.met(re)[0], ndcg10=FH.met(re)[1]), variants=[])
    log(f"\nVALIDATION, full ranking\n  {'EASE':34s} HR@10 {FH.met(re)[0]:6.2f} NDCG@10 {FH.met(re)[1]:6.2f}")

    def run(name, src=FOLD, K=50, feats=FH.FEATS, hidden=32, folds=NF):
        TR = {k: [] for k in feats}; Y = []
        for Ff, y in src[:folds]:
            rows = y < K; Y.append(y[rows])
            for k in feats: TR[k].append(Ff[k][rows][:, :K])
        TR = {k: np.concatenate(v) for k, v in TR.items()}; y = torch.from_numpy(np.concatenate(Y))
        Xt, st = design(TR, feats); Xv, _ = design({k: FV[k][:, :K] for k in feats}, feats, st)
        heads = [train(Xt, y, s, hidden) for s in range(NH)]
        with torch.no_grad(): sc = FH.zl(np.mean([FH.zl(h(Xv).squeeze(-1).numpy()) for h in heads], 0))
        Wk = dict(WV, cand=WV["cand"][:, :K], gv=WV["gv"][:, :K])
        rh = FH.evaluate(Wk, sc, vt, vm)[0]; d, se = FH.paired(rh, re)
        dn = np.where(rh < 10, 1 / np.log2(rh + 2), 0.0) - np.where(re < 10, 1 / np.log2(re + 2), 0.0)
        r = dict(name=name, K=K, feats=list(feats), hidden=hidden, folds=folds, lists=int(len(y)), hr10=FH.met(rh)[0], ndcg10=FH.met(rh)[1],
                 d_hr10=d, se_hr10=se, d_ndcg10=100 * dn.mean(), se_ndcg10=100 * dn.std(ddof=1) / np.sqrt(len(dn)))
        res["variants"].append(r); json.dump(res, open(out, "w"), indent=1)
        log(f"  {name:34s} HR@10 {r['hr10']:6.2f} NDCG@10 {r['ndcg10']:6.2f} | minus EASE {d:+.2f} (SE {se:.2f}) | {len(y)} lists; {time.time() - t0:.0f}s")

    if "--extra" in a:                                       # added 2026-12-08 after the review: trivial second stages
        run("frozen")
        run("score and popularity, linear", feats=("g", "logpop"), hidden=0)
        run("score and popularity, network", feats=("g", "logpop"))
        run("all features, linear, no folds", src=INS, hidden=0)
        log(f"done {time.time() - t0:.0f}s"); return
    run("frozen")
    run("no folds (in-sample labels)", src=INS)
    run("linear head", hidden=0)
    run("hidden 128", hidden=128)
    run("without popularity", feats=("g", "logrank", "mmax", "mcount", "mratio"))
    run("without link features", feats=("g", "logrank", "logpop"))
    run("score and position only", feats=("g", "logrank"))
    run("shortlist 20", K=20)
    run("shortlist 100", K=100)
    run("1 fold", folds=1)
    run("2 folds", folds=2)
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
