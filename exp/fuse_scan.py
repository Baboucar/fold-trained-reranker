"""Post-hoc fusion of a trained encoder with the graph filter: VALIDATION numbers only (development tool).

    python exp/fuse_scan.py <data prefix> <checkpoint> <layers> <ro0: 1|0> [<checkpoint> <layers> <ro0> ...]

For every checkpoint (a LightGCN-type model: one embedding table, propagation, mean read-out) it prints the
full-ranking validation HR@10 / NDCG@10 of the encoder alone, of the filter alone, and of two ways of adding
them:  z(encoder) + w g   (both standardised over the items of a user)   and   encoder + beta g   (raw dot
product, the score a model with the filter channel uses).
"""
import os, sys, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("REPO", os.path.dirname(HERE)))
import run_exp as R, graph_filter as gf

W_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
B_GRID = (0.05, 0.1, 0.2, 0.5, 1.0)


def tables(ckpt, adj, nu, layers, ro0):
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    emb = [v for k, v in sd.items() if v.dim() == 2 and v.size(0) == adj.size(0)]
    assert len(emb) == 1, [(k, tuple(v.shape)) for k, v in sd.items()]
    e = emb[0].float(); outs = [e]
    for _ in range(layers):
        e = torch.sparse.mm(adj, e); outs.append(e)
    out = torch.stack(outs[0 if ro0 else 1:], 0).mean(0)
    return out[:nu].numpy(), out[nu:].numpy()


def main():
    prefix = sys.argv[1]; specs = [sys.argv[i:i + 3] for i in range(2, len(sys.argv), 3)]
    D = R.load_data(prefix); nu, ni = D["n_users"], D["n_items"]
    adj = R.build_norm_adj(D["tu"], D["ti"], nu, ni, torch.device("cpu"))
    kw = {}
    if os.environ.get("FILTER"):                            # FILTER="a,b,c,lam,K" (default: the settings found on Gowalla)
        fa, fb, fc, fl, fk = os.environ["FILTER"].split(","); kw = dict(a=float(fa), b=float(fb), c=float(fc), lam=float(fl), K=int(fk))
    g = gf.cached(prefix, D["tu"], D["ti"], nu, ni, cache_dir=os.environ.get("FILTER_CACHE", "exp/cache"), log=print, **kw)[0]
    users, tg = D["val_users"], D["val_mat"][:, 0]
    order = np.argsort(D["tu"], kind="stable"); ku, ki = D["tu"][order], D["ti"][order]
    st = np.searchsorted(ku, users, side="left"); en = np.searchsorted(ku, users, side="right")
    names = ["encoder", "filter"] + [f"z(enc)+{w:g}g" for w in W_GRID] + [f"enc+{b:g}g" for b in B_GRID]
    for ckpt, layers, ro0 in specs:
        t0 = time.time(); EU, EI = tables(ckpt, adj, nu, int(layers), ro0 == "1")
        ranks = np.zeros((len(names), len(users)))
        for s0 in range(0, len(users), 1000):
            us = users[s0:s0 + 1000]; b = len(us); ar = np.arange(b); t = tg[s0:s0 + b]
            S = EU[us] @ EI.T; G = np.asarray(g[us], dtype=np.float32)
            Z = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)
            rows = np.repeat(ar, en[s0:s0 + b] - st[s0:s0 + b])
            cols = np.concatenate([ki[st[j]:en[j]] for j in range(s0, s0 + b)])
            def rank(X):
                ts = X[ar, t].copy(); X[rows, cols] = -np.inf; X[ar, t] = ts
                return (X > ts[:, None]).sum(1) + 0.5 * ((X == ts[:, None]).sum(1) - 1)
            k = 0
            ranks[k, s0:s0 + b] = rank(S.copy()); k += 1
            ranks[k, s0:s0 + b] = rank(G.copy()); k += 1
            for w in W_GRID:
                ranks[k, s0:s0 + b] = rank(Z + w * G); k += 1
            for be in B_GRID:
                ranks[k, s0:s0 + b] = rank(S + be * G); k += 1
        print(f"\n{os.path.basename(ckpt)} (layers {layers}, layer 0 in the read-out: {ro0}); validation, full ranking; {time.time() - t0:.0f}s")
        for n, r in zip(names, ranks):
            h = r < 10
            print(f"  {n:14s} HR@10 {100 * h.mean():6.2f}   NDCG@10 {100 * np.where(h, 1 / np.log2(r + 2), 0).mean():6.2f}")


if __name__ == "__main__":
    main()
