"""Link-set re-ranker (LSR): development runs on cached lists (exp/link_lists.py). No test item is read here
unless a cached test world is named with --test (final runs only).

Model. A shortlist item i of a user is described by
    its six list features (exp/fold_head.py: score, position, popularity, three link statistics),
    the SET of its link tokens to the user's history (EASE weights in both directions, co-occurrence, cosine,
    popularity of the history item), and
    its EASE weights to and from the other items of the shortlist.
A small network encodes every link token, pools the tokens of an item (attention, maximum and mean), adds
the item's list features and a few numbers of the user, and passes the K item vectors through self-attention
layers whose attention scores are shifted by the EASE weights between the items. One score per item comes
out; the loss is the cross-entropy over the list, as for the six-feature head. Training lists come from folds
of the training data only. A tenth of the fold users is held out to choose the epoch.

    python exp/lsr.py <cache dir> <tag> [--seeds 3] [--d 32] [--L 16] [--layers 2] [--epochs 15] [--variant full]
variants: full | nolinks (no link tokens) | nolist (no self-attention) | nocc (no weights between candidates)
          | plain (no link tokens and no weights between candidates: a plain listwise transformer on the six features)
"""
import os, sys, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import fold_head as FH

log = lambda *x: print(*x, flush=True)
NF = 5


def load(cache, tag, part):
    z = np.load(os.path.join(cache, f"{tag}_{part}.npz"))
    return {k: z[k] for k in z.files}


def prep(Wd, stats=None, Lk=16, Lneg=4):
    """Tensors of one world (rows = kept lists). stats: scaling fitted on the training lists.
    Of the cached tokens of an item (strongest link first) the first Lk - Lneg and the last Lneg are used."""
    F = {k: Wd["F_" + k] for k in FH.FEATS}
    T = Wd["T"]; NT = Wd["NT"].astype(np.int64); n, K, L0, nf = T.shape
    if Lk < L0:
        T2 = np.zeros((n, K, Lk, nf), np.float32); kk = NT[:, 0]; assert (NT == kk[:, None]).all()
        for k in np.unique(kk):
            rows = np.where(kk == k)[0]; idx = np.arange(k) if k <= Lk else np.concatenate([np.arange(Lk - Lneg), np.arange(k - Lneg, k)])
            T2[rows[:, None], :, np.arange(len(idx))[None, :]] = T[rows][:, :, idx].transpose(0, 2, 1, 3)
        T = T2; NT = np.minimum(NT, Lk)
    T = T.astype(np.float32); L = T.shape[2]
    mask = np.arange(L)[None, None, :] < NT[:, :, None]
    fmax = np.maximum(np.abs(T[..., 0]).max((1, 2)), 1e-6)                           # largest link of the list, in size
    T = np.concatenate([T, (T[..., 0] / fmax[:, None, None])[..., None]], -1)
    CC = Wd["CC"]; U = Wd["U"].astype(np.float32)
    if stats is None:
        tm = T[mask]; stats = dict(tm=tm.mean(0), ts=tm.std(0) + 1e-9, cs=np.float32(CC[:20000].astype(np.float32).std() + 1e-9), um=U.mean(0), us=U.std(0) + 1e-9, fh=None)
    Xc, fh = FH.design(F, stats["fh"]); stats["fh"] = fh
    T = (T - stats["tm"]) / stats["ts"] * mask[..., None]
    # the two large arrays stay in half precision in memory and become float32 batch by batch (batch())
    return dict(xc=Xc, T=torch.from_numpy(T.astype(np.float16)), mask=torch.from_numpy(mask), CC=torch.from_numpy(np.concatenate([(CC[i:i + 5000].astype(np.float32) / stats["cs"]).astype(np.float16) for i in range(0, n, 5000)])),
                xu=torch.from_numpy((U - stats["um"]) / stats["us"])), stats


def batch(P, j, dev):
    return [P[k][j].to(dev).float() if k in ("T", "CC") else P[k][j].to(dev) for k in ("xc", "T", "mask", "CC", "xu")]


class Block(nn.Module):
    def __init__(s, d, nh, p):
        super().__init__(); s.nh = nh; s.n1 = nn.LayerNorm(d); s.n2 = nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d); s.proj = nn.Linear(d, d); s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d)); s.drop = nn.Dropout(p)

    def forward(s, h, bias):
        n, K, d = h.shape; q, k, v = s.qkv(s.n1(h)).view(n, K, 3, s.nh, d // s.nh).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)) / (d // s.nh) ** 0.5
        if bias is not None: a = a + bias
        h = h + s.drop(s.proj((s.drop(a.softmax(-1)) @ v).transpose(1, 2).reshape(n, K, d)))
        return h + s.drop(s.ff(s.n2(h)))


class LSR(nn.Module):
    def __init__(s, fc, fl, fu, d=48, nh=4, layers=2, p=0.1, variant="full"):
        super().__init__(); s.variant = variant
        s.link = nn.Sequential(nn.Linear(fl, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU()); s.att = nn.Linear(d, 1); s.pool = nn.Linear(3 * d, d)
        s.cand = nn.Linear(fc, d); s.user = nn.Linear(fu, d); s.drop = nn.Dropout(p)
        s.blocks = nn.ModuleList([Block(d, nh, p) for _ in range(0 if variant == "nolist" else layers)])
        s.bias = nn.Linear(2, nh); s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1)); s.skip = nn.Linear(fc, 1)

    def forward(s, xc, T, mask, CC, xu):
        h = s.cand(xc) + s.user(xu)[:, None]
        if s.variant not in ("nolinks", "plain"):
            e = s.link(T); m = mask.unsqueeze(-1)
            w = s.att(e).squeeze(-1).masked_fill(~mask, -1e9).softmax(-1)
            pooled = torch.cat([(w.unsqueeze(-1) * e).sum(2), e.masked_fill(~m, -1e9).max(2).values, (e * m).sum(2) / m.sum(2).clamp(min=1)], -1)
            h = h + s.pool(pooled)
        h = s.drop(h)
        bias = None if s.variant in ("nocc", "plain") else s.bias(CC).permute(0, 3, 1, 2)
        for b in s.blocks: h = b(h, bias)
        return s.out(h).squeeze(-1) + s.skip(xc).squeeze(-1)


def run_model(net, P, idx=None, bs=1024, dev="cpu"):
    net.eval(); out = []
    n = len(P["xc"]); idx = torch.arange(n) if idx is None else idx
    with torch.no_grad():
        for s0 in range(0, len(idx), bs):
            j = idx[s0:s0 + bs]; out.append(net(*batch(P, j, dev)).cpu())
    return torch.cat(out)


def train(P, y, hold, seed, a, dev):
    """One network; the epoch with the lowest loss on the held-out fold users is returned."""
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    net = LSR(P["xc"].shape[2], P["T"].shape[3], P["xu"].shape[1], a.d, 4, a.layers, a.drop, a.variant).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    tr = torch.where(~hold)[0]; ho = torch.where(hold)[0]; steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    best = (1e9, None, -1)
    for ep in range(a.epochs):
        net.train(); perm = tr[torch.randperm(len(tr), generator=g)]
        for s0 in range(0, len(perm), a.bs):
            j = perm[s0:s0 + a.bs]
            loss = Fn.cross_entropy(net(*batch(P, j, dev)), y[j].to(dev))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        hl = Fn.cross_entropy(run_model(net, P, ho, dev=dev), y[ho]).item()
        if hl < best[0]: best = (hl, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep)
    net.load_state_dict(best[1]); return net, best[0], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache"); ap.add_argument("tag"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--d", type=int, default=32); ap.add_argument("--L", type=int, default=16); ap.add_argument("--layers", type=int, default=2); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--variant", default="full"); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--part", default="eval"); ap.add_argument("--save", default="")
    a = ap.parse_args(); t0 = time.time(); dev = a.device
    folds = [load(a.cache, a.tag, f"fold{f}") for f in range(NF)]
    TRw = {k: np.concatenate([w[k] for w in folds]) for k in ["T", "NT", "CC", "U"] + ["F_" + f for f in FH.FEATS]}
    y = torch.from_numpy(np.concatenate([w["y"] for w in folds])); users = np.concatenate([w["users"][w["keep"]] for w in folds]); del folds
    P, st = prep(TRw, None, a.L); del TRw
    hold = torch.from_numpy((users * 2654435761 % 2**32) / 2**32 < 0.1)              # a tenth of the fold users, by a hash of the id
    log(f"{a.tag}: {len(y)} training lists ({int(hold.sum())} held out to choose the epoch); variant {a.variant}; d {a.d}; layers {a.layers}; {time.time() - t0:.0f}s")

    # the six-feature head of the frozen model, on the same lists (all fold lists, as in exp/ease_head.py)
    heads = [FH.train_head(P["xc"], y, s) for s in range(3)]
    nets = []
    for s in range(a.seeds):
        net, hl, ep = train(P, y, hold, s, a, dev); nets.append(net)
        log(f"  network seed {s}: best epoch {ep + 1}/{a.epochs}, held-out loss {hl:.4f}; {time.time() - t0:.0f}s")
    out = {}
    for part in a.part.split(","):                                           # one training, every requested target
        We = load(a.cache, a.tag, part); PE, _ = prep(We, st, a.L); tg, mat = We["targets"], We["mat"]
        W = dict(cand=We["cand"], trank=We["trank"], probes={"mat": We["pm"]})
        re = FH.evaluate(W, We["gv"], tg, mat)
        with torch.no_grad(): hs = FH.zl(np.mean([FH.zl(h(PE["xc"]).squeeze(-1).numpy()) for h in heads], 0))
        rh = FH.evaluate(W, hs, tg, mat)
        S = [run_model(net, PE, dev=dev).numpy() for net in nets]
        ls = FH.zl(np.mean([FH.zl(x) for x in S], 0)); rl = FH.evaluate(W, ls, tg, mat)
        log(f"{'TEST' if part == 'test' else 'DEVELOPMENT'} target, full ranking ({len(tg)} users)")
        for nm, r in (("EASE", re), ("EASE + six-feature head (FTR)", rh), (f"EASE + LSR ({a.variant}, mean of {a.seeds})", rl)):
            log(f"  {nm:40s} HR@10 {FH.met(r[0])[0]:6.2f} NDCG@10 {FH.met(r[0])[1]:6.2f} HR@20 {FH.met(r[0], 20)[0]:6.2f} NDCG@20 {FH.met(r[0], 20)[1]:6.2f}")
        log("  each network alone, HR@10: " + " ".join(f"{FH.met(FH.evaluate(W, x, tg, mat)[0])[0]:.2f}" for x in S))
        for nm, ra, rb in (("FTR - EASE", rh, re), ("LSR - EASE", rl, re), ("LSR - FTR ", rl, rh)):
            d, se = FH.paired(ra[0], rb[0]); log(f"  {nm}: HR@10 {d:+.2f} (paired SE {se:.2f}, z = {d / se:+.1f})")
        out.update({f"{part}_ease": re[0], f"{part}_ftr": rh[0], f"{part}_lsr": rl[0], f"{part}_ease_samp": re[1], f"{part}_ftr_samp": rh[1],
                    f"{part}_lsr_samp": rl[1], f"{part}_users": We["users"]})
        del We, PE
    if a.save:
        np.savez(a.save, args=str(vars(a)), **out)
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
