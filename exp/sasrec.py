#!/usr/bin/env python
"""SASRec trained with cross-entropy over all items (SASRec+ of Klenitskiy and Vasilev, RecSys 2023), as a
reference on the datasets whose test item is the user's latest interaction (MovieLens-1M, Amazon Beauty).
SASRec reads the ORDER of the training interactions, which EASE, FTR-MLP, LST and the graph baselines of this
study do not use.

Protocol, the usual one of sequential models (not the one of the other models of the study): the validation
item is each user's latest training interaction; the network is trained on the training sequences without it,
and the epoch and the dropout are chosen by full-ranking HR@10 on it. The test item is then predicted from the
whole training sequence. Ranking as in run_exp.eval_fullrank: all items, the user's training items masked
(the target never), ties at mid-rank. Test items are read only with --test.

    python exp/sasrec.py <data prefix> --out f.json [--maxlen 200] [--dropouts 0.1,0.3,0.5] [--seeds 1,2,3] [--test]

The dropout is chosen with the first seed; the other seeds are run with the chosen dropout. Per-user ranks of
the chosen setting go to <out>.npz (keys val_s<seed>, test_s<seed>, val_users, test_users).
"""
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, ease_head as EH

log = lambda *x: print(*x, flush=True)


def sequences(prefix):
    """Training items of every user in time order (ties in file order), and the test item of every test user."""
    D = R.load_data(prefix, use_val=False)
    nu, ni = D["n_users"], D["n_items"]; tu, ti = D["tu"].astype(np.int64), D["ti"].astype(np.int64)
    tm = EH.pair_times(prefix, tu, ti, ni)
    order = np.lexsort((np.arange(len(tu)), tm, tu)); tu, ti = tu[order], ti[order]
    ptr = np.searchsorted(tu, np.arange(nu + 1))
    seqs = [ti[ptr[u]:ptr[u + 1]] for u in range(nu)]
    return seqs, D["test_users"].astype(np.int64), D["test_mat"][:, 0].astype(np.int64), nu, ni


def pad_left(xs, L):
    out = np.zeros((len(xs), L), np.int64)
    for r, x in enumerate(xs):
        x = x[-L:]
        if len(x): out[r, L - len(x):] = x + 1                     # 0 is padding, item i is i + 1
    return out


class SASRec(nn.Module):
    def __init__(s, ni, d, L, blocks, heads, p):
        super().__init__(); s.L, s.heads = L, heads
        s.item = nn.Embedding(ni + 1, d, padding_idx=0); s.pos = nn.Embedding(L, d); s.drop = nn.Dropout(p)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=d, dropout=p, activation="relu", batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False); s.ln = nn.LayerNorm(d)
        nn.init.normal_(s.item.weight, std=0.02); nn.init.normal_(s.pos.weight, std=0.02)

    def forward(s, seq):                                            # seq [B, L] -> hidden states [B, L, d]
        B, L = seq.shape; d = s.item.embedding_dim
        x = s.item(seq) * d ** 0.5 + s.pos.weight[None, :L]
        x = s.drop(x) * (seq > 0).unsqueeze(-1)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=seq.device), 1)
        m = (causal[None] | (seq == 0)[:, None, :]) & ~torch.eye(L, dtype=torch.bool, device=seq.device)[None]   # never an empty row
        return s.ln(s.enc(x, mask=m.repeat_interleave(s.heads, 0)))

    def scores(s, seq):                                             # next-item scores from the last position
        return s(seq)[:, -1] @ s.item.weight[1:].t()


def ranks(net, inp, targets, known, ni, dev, bs=512):
    """Mid-rank of each target among all items, known items masked (the target never)."""
    net.eval(); out = np.zeros(len(targets))
    with torch.no_grad():
        for s0 in range(0, len(targets), bs):
            sl = slice(s0, s0 + bs); s = net.scores(torch.from_numpy(inp[sl]).to(dev)).float(); n = s.shape[0]
            mk = np.zeros((n, ni), bool); tg = targets[sl]                  # dense mask: shapes fixed per batch size
            for r, k in enumerate(known[sl]): mk[r, k] = True
            mk[np.arange(n), tg] = False                                    # the target is never masked
            s = s.masked_fill(torch.from_numpy(mk).to(dev), float("-inf"))
            ts = s.gather(1, torch.from_numpy(tg).to(dev)[:, None])
            gt, eq = (s > ts).sum(1).cpu().double(), (s == ts).sum(1).cpu().double()      # counts; MPS has no float64
            out[sl] = (gt + 0.5 * (eq - 1.0)).numpy()
    return out


def metrics(r):
    return {f"{m}{k}": float(np.mean(np.where(r < k, 1.0 if m == "hr" else 1.0 / np.log2(r + 2), 0.0))) for k in (10, 20) for m in ("hr", "ndcg")}


def run(seqs, test_users, test_items, ni, a, p, seed, dev, do_test):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); L = a.maxlen; t0 = time.time()
    tr = [s[:-1] for s in seqs]                                     # training sequences without the validation item
    users = np.array([u for u, s in enumerate(tr) if len(s) >= 2])
    X = pad_left([tr[u][:-1] for u in users], L); Y = pad_left([tr[u][1:] for u in users], L)
    vu = np.array([u for u, s in enumerate(seqs) if len(s) >= 2]); vin = pad_left([seqs[u][:-1] for u in vu], L)
    vt = np.array([seqs[u][-1] for u in vu]); vk = [seqs[u][:-1] for u in vu]
    net = SASRec(ni, a.d, L, a.blocks, a.heads, p).to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr, betas=(0.9, 0.98))
    best, bad, hist = (-1.0, None, -1), 0, []
    for ep in range(a.epochs):
        net.train(); perm = rng.permutation(len(users))
        for s0 in range(0, len(perm), a.bs):
            j = perm[s0:s0 + a.bs]; x = torch.from_numpy(X[j]).to(dev); y = torch.from_numpy(Y[j]).to(dev)
            h = net(x)                                              # padding positions (y = 0) are ignored; same loss as
            loss = Fn.cross_entropy((h @ net.item.weight[1:].t()).reshape(-1, ni), (y - 1).reshape(-1), ignore_index=-1)   # selecting them, but fixed shapes (MPS)
            opt.zero_grad(); loss.backward(); opt.step()
        hr = metrics(ranks(net, vin, vt, vk, ni, dev))["hr10"]; hist.append(round(100 * hr, 2))
        if hr > best[0]: best, bad = (hr, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep), 0
        else: bad += 1
        if bad >= a.patience: break
    net.load_state_dict(best[1]); rv = ranks(net, vin, vt, vk, ni, dev)
    res = dict(dropout=p, seed=seed, best_epoch=best[2] + 1, epochs_run=len(hist), val=metrics(rv), val_curve=hist, seconds=round(time.time() - t0))
    rt = None
    if do_test:
        rt = ranks(net, pad_left([seqs[u] for u in test_users], L), test_items, [seqs[u] for u in test_users], ni, dev); res["test"] = metrics(rt)
    return res, rv, rt, vu


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--out", required=True)
    ap.add_argument("--maxlen", type=int, default=200); ap.add_argument("--dropouts", default="0.1,0.3,0.5"); ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--d", type=int, default=64); ap.add_argument("--blocks", type=int, default=2); ap.add_argument("--heads", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=128); ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10); ap.add_argument("--test", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args(); dev = a.device
    seqs, tu, tt, nu, ni = sequences(a.data); lens = np.array([len(s) for s in seqs])
    log(f"{a.data}: {nu} users, {ni} items, training sequence length median {int(np.median(lens))}, max {lens.max()}; device {dev}")
    seeds = [int(x) for x in a.seeds.split(",")]; runs = []; keep = {}
    for p in [float(x) for x in a.dropouts.split(",")]:
        res, rv, rt, vu = run(seqs, tu, tt, ni, a, p, seeds[0], dev, a.test); runs.append(res); keep[p] = (rv, rt)
        log(f"  dropout {p} seed {seeds[0]}: validation HR@10 {100 * res['val']['hr10']:.2f} (epoch {res['best_epoch']} of {res['epochs_run']}); {res['seconds']}s")
    pbest = max(runs, key=lambda r: r["val"]["hr10"])["dropout"]
    arrays = {f"val_s{seeds[0]}": keep[pbest][0], "val_users": vu, "test_users": tu}
    if a.test: arrays[f"test_s{seeds[0]}"] = keep[pbest][1]
    for sd in seeds[1:]:
        res, rv, rt, _ = run(seqs, tu, tt, ni, a, pbest, sd, dev, a.test); runs.append(res); arrays[f"val_s{sd}"] = rv
        if a.test: arrays[f"test_s{sd}"] = rt
        log(f"  dropout {pbest} seed {sd}: validation HR@10 {100 * res['val']['hr10']:.2f} (epoch {res['best_epoch']} of {res['epochs_run']}); {res['seconds']}s")
    sel = [r for r in runs if r["dropout"] == pbest]
    summ = {part: {k: [float(np.mean([r[part][k] for r in sel])), float(np.std([r[part][k] for r in sel]))] for k in sel[0][part]} for part in (["val", "test"] if a.test else ["val"])}
    json.dump(dict(args=vars(a), selected_dropout=pbest, runs=runs, summary=summ), open(a.out, "w"), indent=1)
    np.savez(a.out.replace(".json", ".npz"), **arrays)
    for part, s in summ.items():
        log(f"{part.upper()} (dropout {pbest}, {len(sel)} seeds): " + "  ".join(f"{k} {100 * m:.2f} (sd {100 * sd:.2f})" for k, (m, sd) in s.items()))


if __name__ == "__main__":
    main()
