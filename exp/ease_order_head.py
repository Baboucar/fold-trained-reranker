"""POST HOC CHECK, TRAINING DATA ONLY (CPU). Written on 2026-12-08, after the test sets had been read; it reads
no test and no validation item and changes nothing in the frozen model.

Same design as exp/ease_temporal_head.py, with the order of a user's training items taken either from the
timestamps (--order time) or from the row order of the training file (--order rows: an earlier row counts as
more recent; repeated rows count at their first position). base = training pairs minus L (each user's most
recent item in that order) minus Q (a random other item). EASE and the re-ranking head are fitted on base; the
head once with random folds and once with folds of the most recent remaining items. Reported: HR@10 on L and on
Q for EASE and for EASE + head. With --lams a,b,c it reports instead EASE alone on L and Q for each lambda.

    python exp/ease_order_head.py <data prefix> <lam> [split seed] --order time|rows [--lams 10,30,...]
"""
import os, sys, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, fold_head as FH, ease_head as EH
log = EH.log; a = sys.argv; prefix, lam = a[1], float(a[2]); t0 = time.time()
seed = int(a[3]) if len(a) > 3 and not a[3].startswith("--") else 99; order_by = a[a.index("--order") + 1]
D = R.load_data(prefix); nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
if order_by == "time":
    tt = EH.pair_times(prefix, tu, ti, ni)
else:
    raw = np.loadtxt(prefix + ".train.rating", dtype=np.int64, usecols=(0, 1)); first = {}
    for r, (u, i) in enumerate(raw.tolist()): first.setdefault(u * ni + i, r)
    tt = -np.array([first[k] for k in (tu * ni + ti).tolist()], np.int64)
rng = np.random.default_rng(seed); du = np.bincount(tu, minlength=nu)
users = np.where(du >= EH.NF + 4)[0]; L = np.empty(len(users), np.int64); Q = np.empty(len(users), np.int64)
order = np.argsort(tu, kind="stable"); ptr = np.searchsorted(tu[order], np.arange(nu + 1))
for j, u in enumerate(users):
    idx = order[ptr[u]:ptr[u + 1]]; t = tt[idx]; l = rng.choice(idx[t == t.max()]); L[j] = ti[l]; Q[j] = ti[rng.choice(idx[idx != l])]
drop = np.isin(tu * ni + ti, np.concatenate([users * ni + L, users * ni + Q])); assert drop.sum() == 2 * len(users)
bu, bi, bt = tu[~drop], ti[~drop], tt[~drop]
log(f"{os.path.basename(prefix)}: order by {order_by}; split seed {seed}; {len(users)} users; training data only")
if "--lams" in a:
    for lm in [float(x) for x in a[a.index("--lams") + 1].split(",")]:
        out = []
        for nm, tgt, oth in (("random item Q", Q, L), ("most recent item L", L, Q)):
            W, _, _ = EH.world(bu, bi, nu, ni, lm, users, tgt, mat=np.stack([tgt, tgt], 1), exclude=oth)
            out.append(f"{nm}: EASE HR@10 {100 * (W['trank'] < 10).mean():.2f}")
        log(f"lam {lm:<6g} " + "; ".join(out) + f"; {time.time() - t0:.0f}s")
    sys.exit()
worlds = {}
for nm, tgt, oth in (("random item Q", Q, L), ("most recent item L", L, Q)):
    dummy = np.stack([tgt, tgt], 1); worlds[nm] = (EH.world(bu, bi, nu, ni, lam, users, tgt, mat=dummy, exclude=oth), tgt, dummy)
for recent in (False, True):
    log(f"=== head trained on folds of the {'most recent' if recent else 'random'} remaining items")
    heads, st = EH.fit_heads(bu, bi, nu, ni, lam, 0, bt if recent else None, t0)
    for nm, ((W, XF, _), tgt, dummy) in worlds.items():
        Xd, _ = FH.design(XF, st)
        with torch.no_grad(): hs = FH.zl(np.mean([FH.zl(h(Xd).squeeze(-1).numpy()) for h in heads], 0))
        re = FH.evaluate(W, W["gv"], tgt, dummy)[0]; rh = FH.evaluate(W, hs, tgt, dummy)[0]; d, se = FH.paired(rh, re)
        log(f"{nm}: EASE HR@10 {FH.met(re)[0]:.2f}; EASE + head {FH.met(rh)[0]:.2f}; head - EASE {d:+.2f} (SE {se:.2f}); {time.time() - t0:.0f}s")
