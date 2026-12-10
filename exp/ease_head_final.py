"""Final run of the frozen model: EASE + fold-trained re-ranking head (design frozen on 2026-12-07).
CPU only. Everything is fixed before this script reads a test item:
    first stage   EASE with lam chosen on validation (exp/ease.py)
    re-ranker     exp/ease_head.py at its defaults: shortlist 50, 5 folds, 3 heads, 32 hidden units, 200 epochs
    fold rule     --recent (most recent training items) where the test item is the user's latest interaction
                  (MovieLens-1M), random items elsewhere; fixed from the data definition, not from a score
    test protocol as for every model of the study: fitted on the training pairs without the validation item;
                  at test time the validation item is masked and is not part of the user's input; nothing is refitted

    python exp/ease_head_final.py <data prefix> <lam> --out <file.npz> [--recent] [--seeds 0,1,2,3,4]
    python exp/ease_head_final.py <data prefix> <lam> --selfcheck      prints no metric: checks that the test
                  targets cannot reach the lists, the features or the scores
"""
import os, sys, time, hashlib, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, fold_head as FH, ease as E, ease_head as EH
log = EH.log


def scores(heads, st, XF):
    Xd, _ = FH.design(XF, st)
    with torch.no_grad():
        return FH.zl(np.mean([FH.zl(h(Xd).squeeze(-1).numpy()) for h in heads], 0))


def line(name, r):
    f, s = r; return (f"  {name:26s} full HR@10 {FH.met(f)[0]:6.2f} NDCG@10 {FH.met(f)[1]:6.2f} HR@20 {FH.met(f, 20)[0]:6.2f} NDCG@20 {FH.met(f, 20)[1]:6.2f}"
                      f" | sampled HR@10 {FH.met(s)[0]:6.2f} NDCG@10 {FH.met(s)[1]:6.2f}")


def main():
    a = sys.argv; prefix, lam = a[1], float(a[2]); t0 = time.time(); recent = "--recent" in a
    seeds = [int(x) for x in a[a.index("--seeds") + 1].split(",")] if "--seeds" in a else [0, 1, 2, 3, 4]
    D = R.load_data(prefix); nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
    vu, vt, vm = D["val_users"].astype(np.int64), D["val_mat"][:, 0].astype(np.int64), D["val_mat"].astype(np.int64)
    xu, xt, xm = D["test_users"].astype(np.int64), D["test_mat"][:, 0].astype(np.int64), D["test_mat"].astype(np.int64)
    vitem = np.full(nu, -1, np.int64); vitem[vu] = vt
    train_keys = tu * ni + ti
    n_tt = int(np.isin(xu * ni + xt, train_keys).sum()); n_vt = int(np.isin(vu * ni + vt, train_keys).sum()); n_same = int((vitem[xu] == xt).sum())
    log(f"{os.path.basename(prefix)}: {nu} users, {ni} items, {len(tu)} training pairs; EASE lam {lam:g}; folds: {'most recent items' if recent else 'random items'}; fold seeds {seeds}")
    log(f"checks: test pairs inside the training pairs {n_tt}; validation pairs inside the training pairs {n_vt}; test item equal to the validation item {n_same}")
    assert n_tt == 0 and n_vt == 0 and n_same == 0

    X, B, di = EH.fit(tu, ti, nu, ni, lam)
    if "--selfcheck" in a:
        fake = xm[:, 1].copy()                               # another item the user never interacted with
        W1, F1, _ = EH.lists(X, B, di, xu, xt, mat=xm, exclude=vitem[xu]); W2, F2, _ = EH.lists(X, B, di, xu, fake, mat=xm, exclude=vitem[xu])
        same = (W1["cand"] == W2["cand"]).all() and (W1["gv"] == W2["gv"]).all() and all((F1[k] == F2[k]).all() for k in FH.FEATS)
        Xa, st = FH.design(F1); Xb, _ = FH.design(F2, st); net = FH.train_head(Xa[:200], torch.zeros(200, dtype=torch.long), 0, epochs=2)
        with torch.no_grad(): same = same and bool((net(Xa) == net(Xb)).all())
        log(f"selfcheck: lists, features and head scores identical under different test targets: {bool(same)}; "
            f"validation item absent from every test shortlist: {bool((W1['cand'] != vitem[xu][:, None]).all())}; "
            f"training items absent from the test shortlists: {not np.isin(xu[:, None] * ni + W1['cand'], train_keys).any()}")
        return
    WV, XV, _ = EH.lists(X, B, di, vu, vt, mat=vm)
    WT, XT, _ = EH.lists(X, B, di, xu, xt, mat=xm, exclude=vitem[xu])
    del B
    times = EH.pair_times(prefix, tu, ti, ni) if recent else None
    out = dict(val_users=vu, test_users=xu, lam=lam, recent=recent, seeds=np.array(seeds))
    ev = FH.evaluate(WV, WV["gv"], vt, vm); et = FH.evaluate(WT, WT["gv"], xt, xm)
    out.update(val_ease_full=ev[0], val_ease_samp=ev[1], test_ease_full=et[0], test_ease_samp=et[1])
    hv, ht = [], []
    for sd in seeds:
        heads, st = EH.fit_heads(tu, ti, nu, ni, lam, sd, times, t0)
        rv = FH.evaluate(WV, scores(heads, st, XV), vt, vm); rt = FH.evaluate(WT, scores(heads, st, XT), xt, xm)
        hv.append(rv); ht.append(rt)
        out.update({f"val_head_full_s{sd}": rv[0], f"val_head_samp_s{sd}": rv[1], f"test_head_full_s{sd}": rt[0], f"test_head_samp_s{sd}": rt[1]})
        log(f"fold seed {sd} done ({time.time() - t0:.0f}s)")
    for name, e, hs in (("VALIDATION", ev, hv), ("TEST", et, ht)):
        log(f"\n{name}"); log(line("EASE", e))
        for sd, r in zip(seeds, hs): log(line(f"EASE + head, fold seed {sd}", r))
        for k in (10, 20):
            hr = np.array([FH.met(r[0], k)[0] for r in hs]); nd = np.array([FH.met(r[0], k)[1] for r in hs])
            log(f"  EASE + head over {len(seeds)} fold seeds: full HR@{k} {hr.mean():.2f} (sd {hr.std(ddof=1) if len(hr) > 1 else 0:.2f})  NDCG@{k} {nd.mean():.2f} (sd {nd.std(ddof=1) if len(nd) > 1 else 0:.2f})")
            # paired over users: the user's hit (or gain) averaged over the fold seeds, minus EASE's
            for what, fn in (("HR", lambda r: (r < k).astype(float)), ("NDCG", lambda r: np.where(r < k, 1 / np.log2(r + 2), 0.0))):
                d = np.mean([fn(r[0]) for r in hs], 0) - fn(e[0]); m, se = 100 * d.mean(), 100 * d.std(ddof=1) / np.sqrt(len(d))
                log(f"      {what}@{k} head minus EASE: {m:+.2f} (paired SE {se:.2f}, z = {m / se:+.1f})")
    if "--out" in a:
        code = {f: hashlib.md5(open(os.path.join(HERE, f), "rb").read()).hexdigest()[:12] for f in ("ease.py", "ease_head.py", "ease_head_final.py", "fold_head.py")}
        code["run_exp.py"] = hashlib.md5(open(R.__file__, "rb").read()).hexdigest()[:12]      # the data split
        np.savez(a[a.index("--out") + 1], code=str(code), **out); log(f"code {code}")
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
