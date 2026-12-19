#!/usr/bin/env python
"""Comparison re-rankers on the cached lists of exp/link_lists.py.

Every model here gets the same shortlists, the same fold-trained labels, the same list features and user
numbers as the link-set re-ranker (LSR, exp/lsr.py) and the same training recipe as LSR (AdamW, one-cycle
learning rate of at most 0.002, weight decay 0.01, 15 epochs, batches of 256 lists, the epoch with the lowest
loss on a tenth of the fold users, three seeds averaged after standardisation within the list). Only the
architecture differs. None of the models was tuned, as LSR was not.

    python exp/rerank_baselines.py <cache dir> <tag> <data prefix> [--models agg,prm,din,mir,lgbm]
                                   [--part eval[,test]] [--lsr f.npz] [--save f.npz]

agg   MLP on the list features, the user numbers and fixed statistics (mean, maximum, minimum, standard
      deviation) of the same link tokens that LSR reads, plus their number: hand-made pooling in place of
      the learned set encoder, and no interaction between the candidates.
prm   listwise transformer in the style of PRM (Pei et al., RecSys 2019): list features plus a learned
      position embedding plus the user numbers, self-attention across the shortlist; no link tokens and no
      attention bias.
din   target attention in the style of DIN (Zhou et al., KDD 2018): learned item embeddings, and every
      candidate attends to the user's history items (the 32 most recent ones where the training file has
      times, else 32 at random); the attention-pooled history and the candidate embedding are added to the
      list features. No link tokens.
mir   din plus self-attention across the shortlist: interaction with the history and between the candidates,
      in the spirit of MIR (Xi et al., SIGIR 2022).
lgbm  LightGBM LambdaMART (Burges 2010; Ke et al. 2017), the usual second stage of two-stage competition
      systems, given the same information as LSR in hand-made form: the inputs of agg, plus the sums of the
      forward and reverse EASE weights of the link tokens, their numbers of negative weights, the mean of the
      three strongest forward weights, and for the weights between the candidates (what LSR's attention bias
      reads) the sum, maximum, minimum and number of negative weights in both directions and the EASE scores of
      the other candidates weighted by them. The number of trees is chosen by NDCG@10 on the held-out fold users.
smooth  no training: the EASE score plus alpha times the EASE scores of the other candidates weighted by their
      EASE weights to the candidate (one step of smoothing over the shortlist's graph), both standardised within
      the list; alpha is chosen on the fold lists (training data only) by the share of fold items in the top 10.

The history of a list is the user's training items as the EASE model of that list saw them: for a fold list,
without the fold item; with --dev latest caches (tag ending in _devlatest), also without the latest item.
--lsr names an LSR result file of the same cache (lsr.py --save) to print paired differences against it.
"""
import os, sys, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import lsr as LS, fold_head as FH, ease_head as EH, run_exp as R

log = LS.log; NF = LS.NF; LH = 32


# ---------------------------------------------------------------- histories (for din and mir)
def histories(D, prefix, tag, worlds, seed=0):
    """[rows, LH] history items (padded with 0) and mask, for the kept rows of every world, in order."""
    nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
    timed = "_recent_" in tag or tag.endswith("_devlatest")
    tm = EH.pair_times(prefix, tu, ti, ni) if timed else np.zeros(len(tu), np.int64)
    if tag.endswith("_devlatest"):                     # the evaluation world of a --dev latest cache removed the latest item
        ev = worlds["eval"]; drop = np.isin(tu * ni + ti, ev["users"] * ni + ev["targets"]); tu, ti, tm = tu[~drop], ti[~drop], tm[~drop]
    order = np.lexsort((-tm, tu)); tu, ti, tm = tu[order], ti[order], tm[order]      # by user, latest first
    ptr = np.searchsorted(tu, np.arange(nu + 1)); rng = np.random.default_rng(seed); out = {}
    for name, w in worlds.items():
        keep = w["keep"]; us = w["users"][keep]
        rem = w["targets"][keep] if name.startswith("fold") else np.full(len(us), -1)
        H = np.zeros((len(us), LH), np.int64); M = np.zeros((len(us), LH), bool)
        for r, (u, q) in enumerate(zip(us, rem)):
            h = ti[ptr[u]:ptr[u + 1]]; h = h[h != q]
            if not timed and len(h) > LH:
                h = h[rng.permutation(len(h))[:LH]]
            h = h[:LH]; H[r, :len(h)] = h; M[r, :len(h)] = True
        out[name] = (H, M)
    return out


# ---------------------------------------------------------------- models
def link_stats(T, mask):
    """Fixed statistics of the link tokens of every candidate: mean, max, min, std of each token feature, and log count."""
    m = mask.unsqueeze(-1); cnt = m.sum(2).clamp(min=1)
    mean = (T * m).sum(2) / cnt
    mx = T.masked_fill(~m, -1e4).max(2).values; mn = T.masked_fill(~m, 1e4).min(2).values
    sd = ((((T - mean.unsqueeze(2)) ** 2) * m).sum(2) / cnt).sqrt()
    return torch.cat([mean, mx, mn, sd, torch.log(cnt)], -1)


class Agg(nn.Module):
    needs = ("xc", "T", "mask", "xu")

    def __init__(s, fc, fl, fu, ni, a):
        super().__init__(); d = a.d
        s.mlp = nn.Sequential(nn.Linear(fc + 4 * fl + 1 + fu, 2 * d), nn.ReLU(), nn.Dropout(a.drop), nn.Linear(2 * d, 2 * d), nn.ReLU(), nn.Linear(2 * d, 1))
        s.skip = nn.Linear(fc, 1)

    def forward(s, b):
        xc = b["xc"]; x = torch.cat([xc, link_stats(b["T"], b["mask"]), b["xu"][:, None].expand(-1, xc.shape[1], -1)], -1)
        return s.mlp(x).squeeze(-1) + s.skip(xc).squeeze(-1)


class PRM(nn.Module):
    needs = ("xc", "xu")

    def __init__(s, fc, fl, fu, ni, a):
        super().__init__(); d = a.d
        s.cand = nn.Linear(fc, d); s.pos = nn.Embedding(EH.K, d); s.user = nn.Linear(fu, d); s.drop = nn.Dropout(a.drop)
        s.blocks = nn.ModuleList([LS.Block(d, 4, a.drop) for _ in range(a.layers)])
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1)); s.skip = nn.Linear(fc, 1)

    def forward(s, b):
        xc = b["xc"]; K = xc.shape[1]
        h = s.drop(s.cand(xc) + s.pos.weight[:K][None] + s.user(b["xu"])[:, None])
        for blk in s.blocks: h = blk(h, None)
        return s.out(h).squeeze(-1) + s.skip(xc).squeeze(-1)


class DIN(nn.Module):
    needs = ("xc", "xu", "H", "Hm", "C")

    def __init__(s, fc, fl, fu, ni, a, layers=0):
        super().__init__(); d = a.d
        s.emb = nn.Embedding(ni, d); nn.init.normal_(s.emb.weight, std=0.05)
        s.act = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.ReLU(), nn.Linear(2 * d, 1))       # DIN's activation unit
        s.cand = nn.Linear(fc, d); s.user = nn.Linear(fu, d); s.mix = nn.Linear(2 * d, d); s.drop = nn.Dropout(a.drop)
        s.blocks = nn.ModuleList([LS.Block(d, 4, a.drop) for _ in range(layers)])
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1)); s.skip = nn.Linear(fc, 1)

    def forward(s, b):
        xc = b["xc"]; c = s.emb(b["C"]); hh = s.emb(b["H"]); n, K, d = c.shape; L = hh.shape[1]
        he = hh[:, None].expand(n, K, L, d); ce = c[:, :, None].expand(n, K, L, d)
        w = s.act(torch.cat([he, ce, he - ce, he * ce], -1)).squeeze(-1) * b["Hm"][:, None].float()   # no softmax, as in DIN
        pooled = (w.unsqueeze(-1) * he).sum(2)
        h = s.drop(s.cand(xc) + s.user(b["xu"])[:, None] + s.mix(torch.cat([pooled, c], -1)))
        for blk in s.blocks: h = blk(h, None)
        return s.out(h).squeeze(-1) + s.skip(xc).squeeze(-1)


class MIR(DIN):
    def __init__(s, fc, fl, fu, ni, a):
        super().__init__(fc, fl, fu, ni, a, layers=a.layers)


MODELS = dict(agg=Agg, prm=PRM, din=DIN, mir=MIR)


# ---------------------------------------------------------------- training (the recipe of lsr.train)
def batch(P, j, dev, needs):
    return {k: (P[k][j].to(dev).float() if k in ("T", "CC") else P[k][j].to(dev)) for k in needs}


def run(net, P, idx=None, bs=512, dev="cpu"):
    net.eval(); idx = torch.arange(len(P["xc"])) if idx is None else idx; out = []
    with torch.no_grad():
        for s0 in range(0, len(idx), bs):
            out.append(net(batch(P, idx[s0:s0 + bs], dev, net.needs)).cpu())
    return torch.cat(out)


def train(make, P, y, hold, seed, a, dev):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); net = make().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    tr = torch.where(~hold)[0]; ho = torch.where(hold)[0]; steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1); best = (1e9, None, -1)
    for ep in range(a.epochs):
        net.train(); perm = tr[torch.randperm(len(tr), generator=g)]
        for s0 in range(0, len(perm), a.bs):
            j = perm[s0:s0 + a.bs]; loss = Fn.cross_entropy(net(batch(P, j, dev, net.needs)), y[j].to(dev))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        hl = Fn.cross_entropy(run(net, P, ho, dev=dev), y[ho]).item()
        if hl < best[0]: best = (hl, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep)
    net.load_state_dict(best[1]); return net, best[0], best[2]


def zrow(x):
    return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-9)


def extra_inputs(T, mask, CC, g, st):
    """The hand-made same-information features of lgbm (see the top of the file) for one chunk of lists."""
    m = mask; raw = (T * torch.from_numpy(st["ts"]).float() + torch.from_numpy(st["tm"]).float()) * m.unsqueeze(-1)   # undo the scaling
    fwd, rev = raw[..., 0], raw[..., 1]; m3 = m[..., :3].float()
    tok = [fwd.sum(2), rev.sum(2), ((fwd < 0) & m).sum(2).float(), ((rev < 0) & m).sum(2).float(),
           (fwd[..., :3] * m3).sum(2) / m3.sum(2).clamp(min=1)]
    K = CC.shape[1]; eye = torch.eye(K, dtype=torch.bool)[None]; zg = zrow(g); gr = []
    for ch in (0, 1):                                  # 0: B[c_i, c_k], 1: B[c_k, c_i]
        c = CC[..., ch].masked_fill(eye, 0.0)
        gr += [c.sum(2), c.masked_fill(eye, -1e4).max(2).values, c.masked_fill(eye, 1e4).min(2).values, (c < 0).sum(2).float(), (c * zg[:, None, :]).sum(2)]
    return torch.stack(tok + gr, -1)


def gbdt_inputs(P, st):
    out = []
    for s0 in range(0, len(P["xc"]), 4096):
        sl = slice(s0, s0 + 4096); xc = P["xc"][sl]; T = P["T"][sl].float(); mk = P["mask"][sl]
        out.append(torch.cat([xc, link_stats(T, mk), extra_inputs(T, mk, P["CC"][sl].float(), P["g"][sl], st),
                              P["xu"][sl][:, None].expand(-1, xc.shape[1], -1)], -1).numpy())
    return np.concatenate(out)


def smooth_parts(P):
    """Standardised EASE score and standardised sum of the other candidates' scores weighted by B[c_k, c_i]."""
    zs, zp = [], []
    for s0 in range(0, len(P["xc"]), 4096):
        sl = slice(s0, s0 + 4096); zg = zrow(P["g"][sl]); c = P["CC"][sl][..., 1].float()
        c = c.masked_fill(torch.eye(c.shape[1], dtype=torch.bool)[None], 0.0)
        zs.append(zg); zp.append(zrow((c * zg[:, None, :]).sum(2)))
    return torch.cat(zs), torch.cat(zp)


ALPHAS = (0.0, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2, 0.5, -0.5, 1.0, -1.0)


def choose_alpha(P, y):
    zs, zp = smooth_parts(P); best = (-1.0, 0.0)
    for al in ALPHAS:                                  # ordered by size, so a tie keeps the smaller alpha
        s = zs + al * zp; hit = ((s > s.gather(1, y[:, None])).sum(1) < 10).float().mean().item()
        if hit > best[0] + 1e-12: best = (hit, al)
    return best[1], best[0]


def train_lgbm(X, y, hold, seed):
    import lightgbm as lgb
    n, K, f = X.shape; lab = np.zeros((n, K), np.float32); lab[np.arange(n), y.numpy()] = 1
    tr = np.where(~hold.numpy())[0]; ho = np.where(hold.numpy())[0]
    dtr = lgb.Dataset(X[tr].reshape(-1, f), lab[tr].reshape(-1), group=[K] * len(tr))
    dho = lgb.Dataset(X[ho].reshape(-1, f), lab[ho].reshape(-1), group=[K] * len(ho), reference=dtr)
    params = dict(objective="lambdarank", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, bagging_fraction=0.8, bagging_freq=1,
                  feature_fraction=0.8, metric="ndcg", eval_at=[10], seed=seed, verbose=-1, num_threads=os.cpu_count())
    return lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dho], callbacks=[lgb.early_stopping(100, verbose=False)])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache"); ap.add_argument("tag"); ap.add_argument("data"); ap.add_argument("--models", default="agg,prm,din,mir,lgbm")
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--d", type=int, default=32); ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--drop", type=float, default=0.1); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--part", default="eval"); ap.add_argument("--lsr", default=""); ap.add_argument("--save", default="")
    a = ap.parse_args(); t0 = time.time(); dev = a.device; models = a.models.split(",")
    D = R.load_data(a.data); ni = D["n_items"]
    folds = {f"fold{f}": LS.load(a.cache, a.tag, f"fold{f}") for f in range(NF)}
    parts = {p: LS.load(a.cache, a.tag, p) for p in a.part.split(",")}
    for p, w in parts.items(): assert (w["keep"] == np.arange(len(w["users"]))).all(), "an evaluation world must keep every row"   # keep holds row indices
    need_h = any(m in ("din", "mir") for m in models)
    HS = histories(D, a.data, a.tag, {**folds, **({"eval": parts["eval"]} if "eval" in parts else {}), **{p: w for p, w in parts.items()}}) if need_h else {}
    TRw = {k: np.concatenate([w[k] for w in folds.values()]) for k in ["T", "NT", "CC", "U"] + ["F_" + f for f in FH.FEATS]}
    y = torch.from_numpy(np.concatenate([w["y"] for w in folds.values()])); users = np.concatenate([w["users"][w["keep"]] for w in folds.values()])
    C = np.concatenate([w["cand"][w["keep"]] for w in folds.values()]); g_tr = torch.from_numpy(TRw["F_g"].astype(np.float32))
    P, st = LS.prep(TRw, None, a.L); del TRw
    P["C"] = torch.from_numpy(C); P["g"] = g_tr
    if need_h:
        P["H"] = torch.from_numpy(np.concatenate([HS[f][0] for f in folds])); P["Hm"] = torch.from_numpy(np.concatenate([HS[f][1] for f in folds]))
    del folds
    hold = torch.from_numpy((users * 2654435761 % 2**32) / 2**32 < 0.1)               # the same held-out users as lsr.py
    log(f"{a.tag}: {len(y)} training lists ({int(hold.sum())} held out); models {models}; device {dev}; {time.time() - t0:.0f}s")
    fc, fl, fu = P["xc"].shape[2], P["T"].shape[3], P["xu"].shape[1]
    heads = [FH.train_head(P["xc"], y, s) for s in range(3)]
    trained = {}
    for m in models:
        if m == "lgbm":
            X = gbdt_inputs(P, st); nf = X.shape[2]; trained[m] = [train_lgbm(X, y, hold, s) for s in range(a.seeds)]; del X
            log(f"  lgbm: {nf} inputs per candidate; trees per seed {[t.best_iteration for t in trained[m]]}; {time.time() - t0:.0f}s")
        elif m == "smooth":
            al, hit = choose_alpha(P, y); trained[m] = al
            log(f"  smooth: alpha {al:+.2f} chosen on the fold lists (fold items in the top 10 of their lists: {100 * hit:.2f}%)")
        else:
            nets = []
            for s in range(a.seeds):
                net, hl, ep = train(lambda: MODELS[m](fc, fl, fu, ni, a), P, y, hold, s, a, dev); nets.append(net)
                log(f"  {m} seed {s}: best epoch {ep + 1}/{a.epochs}, held-out loss {hl:.4f}; {time.time() - t0:.0f}s")
            trained[m] = nets
    del P
    L0 = np.load(a.lsr) if a.lsr else None; out = {}
    for part, We in parts.items():
        PE, _ = LS.prep(We, st, a.L); PE["C"] = torch.from_numpy(We["cand"]); PE["g"] = torch.from_numpy(We["F_g"].astype(np.float32))
        if need_h: PE["H"], PE["Hm"] = (torch.from_numpy(x) for x in HS[part])
        tg, mat = We["targets"], We["mat"]; W = dict(cand=We["cand"], trank=We["trank"], probes={"mat": We["pm"]})
        R0 = {"EASE": FH.evaluate(W, We["gv"], tg, mat)}
        with torch.no_grad(): R0["FTR"] = FH.evaluate(W, FH.zl(np.mean([FH.zl(h(PE["xc"]).squeeze(-1).numpy()) for h in heads], 0)), tg, mat)
        if L0 is not None:
            key = f"{part}_lsr" if f"{part}_lsr" in L0.files else "lsr"
            if key in L0.files: R0["LSR"] = (L0[key], None)
        for m, obj in trained.items():
            if m == "lgbm":
                X = gbdt_inputs(PE, st); n, K, f = X.shape; S = [t.predict(X.reshape(-1, f), num_iteration=t.best_iteration).reshape(n, K) for t in obj]
            elif m == "smooth":
                zs, zp = smooth_parts(PE); S = [(zs + obj * zp).numpy()]
            else:
                S = [run(net, PE, dev=dev).numpy() for net in obj]
            R0[m] = FH.evaluate(W, FH.zl(np.mean([FH.zl(x) for x in S], 0)), tg, mat)
            log(f"  {m} alone per seed, HR@10: " + " ".join(f"{FH.met(FH.evaluate(W, x, tg, mat)[0])[0]:.2f}" for x in S))
        log(f"{'TEST' if part == 'test' else 'DEVELOPMENT'} target ({len(tg)} users), full ranking")
        for nm, r in R0.items():
            log(f"  {nm:6s} HR@10 {FH.met(r[0])[0]:6.2f} NDCG@10 {FH.met(r[0])[1]:6.2f} HR@20 {FH.met(r[0], 20)[0]:6.2f} NDCG@20 {FH.met(r[0], 20)[1]:6.2f}")
        for nm, r in R0.items():
            if nm == "EASE": continue
            refs = [x for x in ("EASE", "FTR", "LSR") if x in R0 and x != nm]
            txt = "; ".join(f"minus {x} {FH.paired(r[0], R0[x][0])[0]:+.2f} (SE {FH.paired(r[0], R0[x][0])[1]:.2f})" for x in refs)
            log(f"  {nm:6s} HR@10 {txt}")
        out.update({f"{part}_{k}": v[0] for k, v in R0.items() if k != "LSR"}); out[f"{part}_users"] = We["users"]
    if a.save:
        np.savez(a.save, args=str(vars(a)), **out)
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
