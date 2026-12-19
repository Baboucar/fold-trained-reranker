#!/usr/bin/env python
"""Transfer of the link-set transformer (LST, exp/lsr.py) across datasets. The protocol is in NOTES.md and
was written down before the first run.

LST reads no item or user identities, only numbers derived from EASE and the interaction counts. Networks
trained on the fold lists of some datasets can therefore re-rank the shortlists of another dataset without
retraining and without refitting EASE on folds of that dataset.

    python exp/lst_transfer.py train <models.pt> <cache>:<tag> [<cache>:<tag> ...]
        trains the frozen recipe of LST (3 networks) and the FTR-MLP heads (3 seeds) on the fold lists of the
        sources, pooled, each source scaled by the statistics of its own fold lists, and saves them. Each source
        gives at most CAP fold lists, drawn at random with seed 0.
    python exp/lst_transfer.py apply <cache> <tag> <models.pt> [<models.pt> ...] [--part eval,test] [--save f.npz]
        re-ranks the lists of the target <tag> with every saved model set. The input statistics come from the
        target lists that are re-ranked (no labels are used). A model set trained on the target alone is also
        applied with its own training statistics, which is the procedure of the final runs.
"""
import os, sys, time, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import lsr as LS, fold_head as FH

log = LS.log; NF = LS.NF
FROZEN = dict(seeds=3, d=32, L=16, layers=2, epochs=15, lr=2e-3, wd=1e-2, drop=0.1, bs=256, variant="full")
CAP = 40000                                           # fold lists per source at most (memory), drawn with seed 0
if os.environ.get("LST_SMOKE"):                       # code check only: one short network on few lists
    FROZEN.update(seeds=1, epochs=1); CAP = 5000


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def train(out, sources, dev):
    a = argparse.Namespace(**FROZEN); t0 = time.time(); Ps, ys, holds, stats = [], [], [], {}
    for src in sources:
        cache, tag = src.split(":", 1)
        folds = [LS.load(cache, tag, f"fold{f}") for f in range(NF)]
        TRw = {k: np.concatenate([w[k] for w in folds]) for k in ["T", "NT", "CC", "U"] + ["F_" + f for f in FH.FEATS]}
        y = torch.from_numpy(np.concatenate([w["y"] for w in folds])); users = np.concatenate([w["users"][w["keep"]] for w in folds]); del folds
        n0 = len(y)
        if n0 > CAP:
            idx = np.sort(np.random.default_rng(0).choice(n0, CAP, replace=False))
            TRw = {k: v[idx] for k, v in TRw.items()}; y = y[torch.from_numpy(idx)]; users = users[idx]
        P, st = LS.prep(TRw, None, a.L); del TRw
        Ps.append(P); ys.append(y); stats[tag] = st
        holds.append(torch.from_numpy((users * 2654435761 % 2**32) / 2**32 < 0.1))     # the held-out users of lsr.py
        log(f"source {tag}: {len(y)} of {n0} fold lists; {time.time() - t0:.0f}s")
    P = {k: torch.cat([p[k] for p in Ps]) for k in Ps[0]}; y = torch.cat(ys); hold = torch.cat(holds); del Ps
    log(f"{len(y)} training lists from {len(sources)} source(s), {int(hold.sum())} held out to choose the epoch; device {dev}")
    heads = [FH.train_head(P["xc"], y, s) for s in range(3)]
    nets = []
    for s in range(a.seeds):
        net, hl, ep = LS.train(P, y, hold, s, a, dev); nets.append(net)
        log(f"  network seed {s}: best epoch {ep + 1}/{a.epochs}, held-out loss {hl:.4f}; {time.time() - t0:.0f}s")
    torch.save(dict(sources=[s.split(":", 1)[1] for s in sources], frozen=FROZEN, stats=stats, n_lists=len(y),
                    lst=[{k: v.detach().cpu() for k, v in n.state_dict().items()} for n in nets],
                    ftr=[{k: v.detach().cpu() for k, v in h.state_dict().items()} for h in heads]), out)
    log(f"saved {out}; {time.time() - t0:.0f}s")


def scores(M, PE, dev):
    fc, fl, fu = PE["xc"].shape[2], PE["T"].shape[3], PE["xu"].shape[1]; S = []
    for sd in M["lst"]:
        net = LS.LSR(fc, fl, fu, M["frozen"]["d"], 4, M["frozen"]["layers"], M["frozen"]["drop"], M["frozen"]["variant"])
        net.load_state_dict(sd); net.to(dev); S.append(LS.run_model(net, PE, dev=dev).numpy())
    H = []
    with torch.no_grad():
        for sd in M["ftr"]:
            h = torch.nn.Sequential(torch.nn.Linear(fc, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)); h.load_state_dict(sd)
            H.append(FH.zl(h(PE["xc"]).squeeze(-1).numpy()))
    return FH.zl(np.mean([FH.zl(x) for x in S], 0)), FH.zl(np.mean(H, 0))


def apply(cache, tag, files, parts, save, dev):
    t0 = time.time(); Ms = {}
    for f in files:
        M = torch.load(f, map_location="cpu", weights_only=False); name = "+".join(s.split("_lam")[0] for s in M["sources"])
        Ms[name] = M
    out = {}
    for part in parts:
        We = LS.load(cache, tag, part); tg, mat = We["targets"], We["mat"]
        W = dict(cand=We["cand"], trank=We["trank"], probes={"mat": We["pm"]})
        R0 = {"EASE": FH.evaluate(W, We["gv"], tg, mat)}
        PE, _ = LS.prep(We, None, FROZEN["L"])                                       # statistics of the target lists, no labels
        for name, M in Ms.items():
            lst, ftr = scores(M, PE, dev)
            R0[f"LST from {name}"] = FH.evaluate(W, lst, tg, mat); R0[f"FTR-MLP from {name}"] = FH.evaluate(W, ftr, tg, mat)
            if M["sources"] == [tag]:                                                 # the target's own model, as in the final runs
                PS, _ = LS.prep(We, M["stats"][tag], FROZEN["L"]); lst, ftr = scores(M, PS, dev); del PS
                R0[f"LST from {name}, own training statistics"] = FH.evaluate(W, lst, tg, mat)
                R0[f"FTR-MLP from {name}, own training statistics"] = FH.evaluate(W, ftr, tg, mat)
        del PE
        log(f"\n{tag}: {'TEST' if part == 'test' else 'VALIDATION or DEVELOPMENT'} target ({len(tg)} users), full ranking; {time.time() - t0:.0f}s")
        for nm, r in R0.items():
            line = f"  {nm:58s} HR@10 {FH.met(r[0])[0]:6.2f} NDCG@10 {FH.met(r[0])[1]:6.2f} HR@20 {FH.met(r[0], 20)[0]:6.2f} NDCG@20 {FH.met(r[0], 20)[1]:6.2f}"
            if nm != "EASE":
                d, se = FH.paired(r[0], R0["EASE"][0]); line += f" | HR@10 minus EASE {d:+.2f} (SE {se:.2f})"
            log(line)
        out.update({f"{part}|{k}": v[0] for k, v in R0.items()}); out[f"{part}|users"] = We["users"]
        del We
    if save:
        np.savez(save, **out)
    log(f"done {time.time() - t0:.0f}s")


def main():
    a = sys.argv
    if len(a) < 4 or a[1] not in ("train", "apply"):
        sys.exit(__doc__)
    dev = os.environ.get("LST_DEVICE") or device()
    if a[1] == "train":
        train(a[2], a[3:], dev)
    else:
        ap = argparse.ArgumentParser(); ap.add_argument("cache"); ap.add_argument("tag"); ap.add_argument("models", nargs="+")
        ap.add_argument("--part", default="eval,test"); ap.add_argument("--save", default="")
        x = ap.parse_args(a[2:]); apply(x.cache, x.tag, x.models, x.part.split(","), x.save, dev)


if __name__ == "__main__":
    main()
