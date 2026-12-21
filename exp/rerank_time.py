#!/usr/bin/env python
"""Time that re-ranking one shortlist takes, measured one user at a time. No accuracy is computed here.

For a sample of test users the program times every step between the history of one user and the final order of
that user's shortlist:
    shortlist    the EASE scores of all items and the 50 best ones (what a service that runs EASE does already)
    features     the six list features of the 50 candidates (as in exp/ease_head.py)
    design       their scaling (design of exp/fold_head.py)
    Feature-MLP  three heads on the scaled list features, and their average
    tokens       the link tokens, the EASE weights between the candidates and the user numbers (as in
                 exp/link_lists.py), and the scaling of all inputs (prep of exp/lsr.py)
    LST          one network, and three networks with their average (exp/lsr.py), on one CPU thread and, when the
                 machine has one, on the GPU with the list moved to it and the scores moved back
    LambdaMART   its 55 inputs per candidate and three models with their average (exp/rerank_baselines.py), on
                 one CPU thread
The steps call the frozen code where it works on one list (prep, design, the networks, the inputs of LambdaMART).
Where the frozen code loops over many users (the shortlist, the features, the tokens) its lines are repeated here
for one user, and the result is compared, for every sampled user, with the cached test lists of fold seed 0 that
the frozen code wrote.

What the times do not depend on: the values of the weights of a network. The three networks of LST and the three
heads of Feature-MLP have the sizes of the paper but are not trained here. LambdaMART is trained (fold seed 0, as
in exp/rerank_baselines.py), because the number of its trees is learned. The inputs are scaled with the numbers
of the training lists of fold seed 0.

    python exp/rerank_time.py <data prefix> <lambda> <cache dir> [--recent] [--users 1000] [--warm 50]
                              [--no-lgbm] [--save f.json]
"""
import os, sys, time, json, copy, platform, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, fold_head as FH, ease_head as EH, lsr as LS, link_lists as LL, rerank_baselines as RB

K = EH.K; L, LN = LL.L, LL.LN; NF = LS.NF; pc = time.perf_counter; log = LS.log
STEPS = ("shortlist", "features", "design", "ftr", "tokens", "lst1_cpu", "lst23_cpu", "lst1_gpu", "lst23_gpu", "lgbm")
PIPES = {                                                # what one request runs, from the history to the final order
    "EASE": ("shortlist",),
    "EASE + Feature-MLP": ("shortlist", "features", "design", "ftr"),
    "EASE + LambdaMART": ("shortlist", "features", "tokens", "lgbm"),
    "EASE + LST, one network, CPU": ("shortlist", "features", "tokens", "lst1_cpu"),
    "EASE + LST, three networks, CPU": ("shortlist", "features", "tokens", "lst1_cpu", "lst23_cpu"),
    "EASE + LST, one network, GPU": ("shortlist", "features", "tokens", "lst1_gpu"),
    "EASE + LST, three networks, GPU": ("shortlist", "features", "tokens", "lst1_gpu", "lst23_gpu"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("lam", type=float); ap.add_argument("cache"); ap.add_argument("--recent", action="store_true")
    ap.add_argument("--users", type=int, default=1000); ap.add_argument("--warm", type=int, default=50); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-lgbm", action="store_true"); ap.add_argument("--save", default="")
    a = ap.parse_args(); t0 = time.time(); name = os.path.basename(a.data)
    tag = f"{name}_lam{a.lam:g}_{'recent' if a.recent else 'random'}_s0"

    # 1. the training lists of fold seed 0: the scaling of the inputs and, for LambdaMART, the models
    folds = [LS.load(a.cache, tag, f"fold{f}") for f in range(NF)]
    TRw = {k: np.concatenate([w[k] for w in folds]) for k in ["T", "NT", "CC", "U"] + ["F_" + f for f in FH.FEATS]}
    y = torch.from_numpy(np.concatenate([w["y"] for w in folds])); users = np.concatenate([w["users"][w["keep"]] for w in folds])
    g_tr = torch.from_numpy(TRw["F_g"].astype(np.float32)); del folds
    P, st = LS.prep(TRw, None, 16); del TRw; P["g"] = g_tr
    hold = torch.from_numpy((users * 2654435761 % 2**32) / 2**32 < 0.1)               # the same held-out users as lsr.py
    fc, fl, fu = P["xc"].shape[2], P["T"].shape[3], P["xu"].shape[1]; boosters = []
    if not a.no_lgbm:
        Xg = RB.gbdt_inputs(P, st); boosters = [RB.train_lgbm(Xg, y, hold, s) for s in range(3)]; nin = Xg.shape[2]; del Xg
        log(f"{tag}: LambdaMART trained on {len(y)} lists, {nin} inputs per candidate, trees per model {[b.best_iteration for b in boosters]}; {time.time() - t0:.0f}s")
    del P

    # 2. EASE on the training data, as for the test lists, and what a service would hold in memory
    D = R.load_data(a.data); nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
    X, B, di = EH.fit(tu, ti, nu, ni, a.lam); Xc = X.tocsc(); lp = np.log1p(di).astype(np.float32); sq = np.sqrt(np.maximum(di, 1.0)).astype(np.float32)
    xu = D["test_users"].astype(np.int64); vitem = np.full(nu, -1, np.int64); vitem[D["val_users"].astype(np.int64)] = D["val_mat"][:, 0].astype(np.int64)
    We = LS.load(a.cache, tag, "test"); assert np.array_equal(We["users"], xu) and (We["keep"] == np.arange(len(xu))).all()
    logrank = np.log1p(np.arange(K, dtype=np.float32))[None]
    log(f"{name}: {nu} users, {ni} items; EASE fitted; {time.time() - t0:.0f}s")

    # 3. the models: sizes of the paper, weights not trained (see the top of the file)
    torch.set_num_threads(1); torch.manual_seed(a.seed)
    heads = [torch.nn.Sequential(torch.nn.Linear(fc, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)).eval() for _ in range(3)]
    nets = [LS.LSR(fc, fl, fu, 32, 4, 2, 0.1, "full").eval() for _ in range(3)]
    gpu = torch.cuda.is_available(); nets_g = [copy.deepcopy(n).to("cuda").eval() for n in nets] if gpu else []
    npar = sum(p.numel() for p in nets[0].parameters())

    def one(u):
        """All steps for the user u: the times between the steps, and the inputs (for the check against the cache)."""
        t = {}; s = pc()
        S = np.asarray(X[u] @ B, dtype=np.float32).ravel()
        h = X.indices[X.indptr[u]:X.indptr[u + 1]]; S[h] = -np.inf
        if vitem[u] >= 0: S[vitem[u]] = -np.inf                # the validation item is not ranked, as in the test lists
        part = np.argpartition(-S, K)[:K]; v = S[part]; srt = np.argsort(-v, kind="stable"); c = part[srt]; g = v[srt]
        t["shortlist"] = pc() - s; s = pc()
        fwd = B[np.ix_(h, c)]; mx = fwd.max(0); pos = np.maximum(fwd, 0)
        F = dict(g=g[None], logrank=logrank, logpop=np.log1p(di[c]).astype(np.float32)[None], mmax=mx[None],
                 mcount=(fwd > 0).mean(0).astype(np.float32)[None], mratio=(np.maximum(mx, 0) / (pos.sum(0) + 1e-12)).astype(np.float32)[None])
        t["features"] = pc() - s; s = pc()
        xc, _ = FH.design(F, st["fh"])
        t["design"] = pc() - s; s = pc()
        with torch.no_grad(): hs = FH.zl(np.mean([FH.zl(hd(xc).squeeze(-1).numpy()) for hd in heads], 0))
        np.argsort(-hs[0], kind="stable")
        t["ftr"] = pc() - s; s = pc()
        m = len(h); rev = B[np.ix_(c, h)].T
        co = np.asarray((Xc[:, h].T @ Xc[:, c]).todense(), dtype=np.float32)
        cos = co / (sq[h][:, None] * sq[c][None, :]); pj = np.broadcast_to(lp[h][:, None], (m, K))
        order = np.argsort(-fwd, axis=0, kind="stable")                      # per candidate: strongest link first
        if m > L: order = np.concatenate([order[:L - LN], order[m - LN:]], 0)
        k = order.shape[0]; T = np.zeros((1, K, L, len(LL.LINK)), np.float16)
        for f, A in enumerate((fwd, rev, np.log1p(co), cos, pj)): T[0, :, :k, f] = np.take_along_axis(A, order, 0).T
        NT = np.full((1, K), k, np.int16); blk = B[np.ix_(c, c)]; CC = np.empty((1, K, K, 2), np.float16); CC[0, :, :, 0] = blk; CC[0, :, :, 1] = blk.T
        U = np.array([[np.log1p(m), lp[h].mean(), lp[h].std(), np.log1p(m) - np.log1p(K)]], np.float32)
        Wd = dict(T=T, NT=NT, CC=CC, U=U, **{"F_" + q: x for q, x in F.items()})
        PE, _ = LS.prep(Wd, st, 16)
        t["tokens"] = pc() - s; s = pc()
        S1 = LS.run_model(nets[0], PE).numpy(); np.argsort(-S1[0], kind="stable")
        t["lst1_cpu"] = pc() - s; s = pc()
        S3 = [S1] + [LS.run_model(n, PE).numpy() for n in nets[1:]]; np.argsort(-FH.zl(np.mean([FH.zl(x) for x in S3], 0))[0], kind="stable")
        t["lst23_cpu"] = pc() - s
        if gpu:
            s = pc(); G1 = LS.run_model(nets_g[0], PE, dev="cuda").numpy(); np.argsort(-G1[0], kind="stable")
            t["lst1_gpu"] = pc() - s; s = pc()
            G3 = [G1] + [LS.run_model(n, PE, dev="cuda").numpy() for n in nets_g[1:]]; np.argsort(-FH.zl(np.mean([FH.zl(x) for x in G3], 0))[0], kind="stable")
            t["lst23_gpu"] = pc() - s
        if boosters:
            s = pc(); PE["g"] = torch.from_numpy(F["g"]); Xg = RB.gbdt_inputs(PE, st); f = Xg.shape[2]
            Sl = [b.predict(Xg.reshape(-1, f), num_iteration=b.best_iteration, num_threads=1).reshape(1, K) for b in boosters]
            np.argsort(-FH.zl(np.mean([FH.zl(x) for x in Sl], 0))[0], kind="stable")
            t["lgbm"] = pc() - s
        return t, dict(cand=c, T=T[0], NT=NT[0], CC=CC[0], U=U[0], **{"F_" + q: x[0] for q, x in F.items()}), m

    # 4. the sample of test users: a first pass that is not counted, then the measured pass
    rng = np.random.default_rng(a.seed); rows = rng.choice(len(xu), size=min(a.users, len(xu)), replace=False)
    for r in rows[:a.warm]: one(xu[r])
    TM = {k: [] for k in STEPS}; hist = []; same = 0; same_cand = 0
    for r in rows:
        t, inp, m = one(xu[r]); hist.append(m)
        for k in STEPS:
            if k in t: TM[k].append(t[k])
        sc = bool(np.array_equal(inp["cand"], We["cand"][r])); same_cand += sc
        same += sc and all(np.array_equal(inp[k], We[k][r]) for k in ["T", "NT", "CC", "U"] + ["F_" + f for f in FH.FEATS])
    TM = {k: 1000 * np.array(v) for k, v in TM.items() if v}                 # milliseconds

    def q(x): return dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), mean=float(np.mean(x)))
    out = dict(dataset=name, tag=tag, users=len(rows), items=int(ni), history_median=float(np.median(hist)), history_p95=float(np.percentile(hist, 95)),
               same_shortlist=int(same_cand), same_inputs=int(same), parameters_lst=int(npar), trees=[int(b.best_iteration) for b in boosters],
               machine=platform.processor() or platform.machine(), gpu=torch.cuda.get_device_name(0) if gpu else "", torch=torch.__version__, cpu_threads=1,
               steps={k: q(v) for k, v in TM.items()}, pipelines={p: q(sum(TM[k] for k in ks)) for p, ks in PIPES.items() if all(k in TM for k in ks)})
    log(f"{name}: {len(rows)} test users, one at a time; items in the history: median {out['history_median']:.0f}, 95th percentile {out['history_p95']:.0f}")
    log(f"  check against the cached test lists of fold seed 0: the same shortlist for {same_cand} of {len(rows)} users, the same shortlist and inputs for {same}")
    log(f"  one network of LST: {npar} parameters; milliseconds per user, median (95th percentile)")
    for k, v in out["steps"].items(): log(f"    step {k:10s} {v['median']:8.3f} ({v['p95']:8.3f})")
    for k, v in out["pipelines"].items(): log(f"    {k:34s} {v['median']:8.3f} ({v['p95']:8.3f})")
    if a.save:
        json.dump(out, open(a.save, "w"), indent=1)
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
