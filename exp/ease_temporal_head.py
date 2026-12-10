"""Training data only (CPU). base = training pairs minus L (each user's latest item) minus Q (a random other
item). EASE and the re-ranking head are fitted on base; the head once with random folds and once with folds of
the most recent items. Reported: HR@10 on L and on Q for EASE and for EASE + head.

    python exp/ease_temporal_head.py <data prefix> <lam> [split seed]
"""
import os, sys, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, fold_head as FH, ease_head as EH
log = EH.log; prefix, lam = sys.argv[1], float(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 99; t0 = time.time()
D = R.load_data(prefix); nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
tt = EH.pair_times(prefix, tu, ti, ni); rng = np.random.default_rng(seed); du = np.bincount(tu, minlength=nu)
users = np.where(du >= EH.NF + 4)[0]; L = np.empty(len(users), np.int64); Q = np.empty(len(users), np.int64)
order = np.argsort(tu, kind="stable"); ptr = np.searchsorted(tu[order], np.arange(nu + 1))
for j, u in enumerate(users):
    idx = order[ptr[u]:ptr[u + 1]]; t = tt[idx]; l = rng.choice(idx[t == t.max()]); L[j] = ti[l]; Q[j] = ti[rng.choice(idx[idx != l])]
drop = np.isin(tu * ni + ti, np.concatenate([users * ni + L, users * ni + Q])); assert drop.sum() == 2 * len(users)
bu, bi, bt = tu[~drop], ti[~drop], tt[~drop]
worlds = {}
for nm, tgt, oth in (("random item Q", Q, L), ("latest item L", L, Q)):
    dummy = np.stack([tgt, tgt], 1); worlds[nm] = (EH.world(bu, bi, nu, ni, lam, users, tgt, mat=dummy, exclude=oth), tgt, dummy)
for recent in (False, True):
    log(f"=== head trained on folds of the {'most recent' if recent else 'random'} remaining items")
    heads, st = EH.fit_heads(bu, bi, nu, ni, lam, 0, bt if recent else None, t0)
    for nm, ((W, XF, _), tgt, dummy) in worlds.items():
        Xd, _ = FH.design(XF, st)
        with torch.no_grad(): hs = FH.zl(np.mean([FH.zl(h(Xd).squeeze(-1).numpy()) for h in heads], 0))
        re = FH.evaluate(W, W["gv"], tgt, dummy)[0]; rh = FH.evaluate(W, hs, tgt, dummy)[0]; d, se = FH.paired(rh, re)
        log(f"{nm}: EASE HR@10 {FH.met(re)[0]:.2f}; EASE + head {FH.met(rh)[0]:.2f}; head - EASE {d:+.2f} (SE {se:.2f}); {time.time() - t0:.0f}s")
