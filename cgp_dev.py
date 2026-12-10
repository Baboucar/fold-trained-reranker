"""Development module for new model variants (CGP study).

Used through   python run_exp.py --model dev --dev "key=value,key=value,..."   with the usual
arguments (--layers, --cl, --eps, --tau, --reg, --num_negs ...). It is not one of the four files
whose hash identifies the reported runs, so it can change while variants are explored; every dev
run stores the hash of this file as `dev_code`.

One LightGCN encoder (propagation over the normalised adjacency, optional noise after every layer)
and one training step whose pieces are chosen by the specification, so that the published models
and new variants are points of one design space:

  rank   clean | noisy         pass whose read-out enters the ranking loss
  ro0    1 | 0                 layer 0 in the read-out (LightGCN and CGP: 1; SimGCL and XSimGCL: 0)
  cl     none | same | cross | two
           same    layer `lc` of the clean pass against layer `lc` of a noisy pass      (CGP)
           cross   read-out of a noisy pass against layer `lc` of the same pass          (XSimGCL)
           two     read-outs of two independent noisy passes                             (SimGCL)
  lc     contrasted layer, 1-based
  sep    1 | 0                 separate InfoNCE terms for users and items, or one pooled term
  loss   bpr                   ranking loss (further losses are added below as they are tried)

Graph-filter channel (graph_filter.py): a parameter-free, full-rank score g(u, i) obtained by
propagating the user's interaction row; the model's score becomes  e_u . e_i + beta g(u, i).
  filt   0 | 1                 use the channel
  fa, fb, fc, flam, fk         settings of the filter (degree exponents, sharpening weight, top-K)
  beta                         weight of the channel in the score
  resid  1 | 0                 1: the channel is inside the ranking loss, so the embeddings are trained
                               on what the filter gets wrong; 0: it is only added at evaluation
  loo    1 | 0                 leave-one-out value of g for training positives (only with resid=1)
  hn     0 .. 1                probability that a negative is drawn from the filter's own top list of the
                               user (its best `hk` non-training items, the first `hs` skipped) instead of
                               uniformly: the encoder is then trained to reorder the top of the filter's list

Reference points (checked to reproduce the corresponding models of run_exp.py run for run):
  XSimGCL          rank=noisy,cl=cross,lc=1,ro0=0,sep=1
  SimGCL           rank=clean,cl=two,ro0=0,sep=1
  CGP (pooled)     rank=clean,cl=same,lc=2,ro0=1,sep=0
  CGP (separate)   rank=clean,cl=same,lc=2,ro0=1,sep=1
"""
import os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from graphvit_model import bpr, info_nce

DEFAULTS = dict(rank="clean", ro0="1", cl="none", lc="1", sep="1", loss="bpr",
                filt="0", fa="0.5", fb="1", fc="0.25", flam="-0.5", fk="200", beta="0.2", resid="1", loo="1",
                hn="0", hk="100", hs="0")
GPU_TABLE_MAX_BYTES = 3.2e9                                 # the filter table lives on the GPU when it fits


def parse_spec(text):
    spec = dict(DEFAULTS)
    for part in filter(None, (p.strip() for p in text.split(","))):
        k, _, v = part.partition("=")
        assert k in spec, f"unknown key in --dev: {k!r} (known: {sorted(spec)})"
        spec[k] = v
    assert spec["rank"] in ("clean", "noisy") and spec["cl"] in ("none", "same", "cross", "two")
    return spec


class DevGCL(nn.Module):
    def __init__(self, n_users, n_items, adj, d, n_layers, eps, spec):
        super().__init__()
        self.n_users, self.n_items, self.n_layers, self.eps, self.spec = n_users, n_items, n_layers, eps, spec
        self.ro0 = spec["ro0"] == "1"
        assert n_layers >= 1 or self.ro0, "a read-out without layer 0 needs at least one layer"
        self.register_buffer("adj", adj, persistent=False)
        self.emb = nn.Embedding(n_users + n_items, d)
        nn.init.normal_(self.emb.weight, std=0.1)          # same initialisation as the other graph models
        self._cache = None
        self.beta = 0.0; self.g = None                      # graph-filter channel, attached by build()

    # ---- graph-filter channel (plain attributes, not buffers: they must not enter the checkpoints)
    def attach_filter(self, g, keys, delta, top, spec, device):
        on_gpu = device.type == "cuda" and g.nbytes <= GPU_TABLE_MAX_BYTES
        self.g = torch.from_numpy(np.array(g)).to(device if on_gpu else "cpu")
        self.loo_keys = torch.from_numpy(keys).to(device); self.loo_delta = torch.from_numpy(delta).to(device)
        self.beta, self.resid, self.loo = float(spec["beta"]), spec["resid"] == "1", spec["loo"] == "1"
        self.hn, self.hs, self.hk = float(spec["hn"]), int(spec["hs"]), min(int(spec["hk"]), top.shape[1])
        assert 0 <= self.hn <= 1 and 0 <= self.hs < self.hk
        self.top = torch.from_numpy(np.ascontiguousarray(top[:, :self.hk]).astype(np.int64)).to(device) if self.hn > 0 else None

    def hard_negatives(self, u, negs):
        """Replaces each uniform negative, with probability hn, by a random item among ranks hs..hk-1
        of the filter's list for that user (never a training item of the user)."""
        pick = torch.rand(negs.shape, device=negs.device) < self.hn
        col = torch.randint(self.hs, self.hk, negs.shape, device=negs.device)
        return torch.where(pick, self.top[u.unsqueeze(1).expand_as(negs), col], negs)

    def g_at(self, u, i):
        if self.g.device == u.device:
            return self.g[u, i].float()
        return self.g[u.cpu(), i.cpu()].float().to(u.device)

    def g_loo_delta(self, u, p):
        """Inflation of g(u, p) for a training pair (0 for any other pair)."""
        key = u * self.n_items + p
        idx = torch.searchsorted(self.loo_keys, key).clamp_(max=self.loo_keys.numel() - 1)
        return torch.where(self.loo_keys[idx] == key, self.loo_delta[idx], torch.zeros_like(self.loo_delta[idx]))

    def propagate(self, noisy):
        """Layer outputs [e0, e1, ..., eL]; with noisy=True, sign-aligned uniform noise of norm eps
        is added to every layer output and carried into the next layer (as in SimGCL)."""
        with torch.autocast(device_type="cuda", enabled=False):
            e = self.emb.weight.float(); outs = [e]
            for _ in range(self.n_layers):
                e = torch.sparse.mm(self.adj, e)
                if noisy:
                    e = e + torch.sign(e) * F.normalize(torch.rand_like(e), dim=-1) * self.eps
                outs.append(e)
        return outs

    def readout(self, outs):
        with torch.autocast(device_type="cuda", enabled=False):
            return torch.stack(outs[0 if self.ro0 else 1:], 0).mean(0)

    def refresh(self, perturb=False):
        out = self.readout(self.propagate(False)); self._cache = (out[:self.n_users], out[self.n_users:])

    def score(self, u, i, perturb=False):
        eu, ei = self._cache; s = (eu[u] * ei[i]).sum(-1)
        return s + self.beta * self.g_at(u, i) if self.beta else s


def build(a, D, adj, dev):
    spec = parse_spec(a.dev)
    m = DevGCL(D["n_users"], D["n_items"], adj, a.d, a.layers, a.eps, spec).to(dev)
    if spec["filt"] == "1":
        import graph_filter
        g, keys, delta, top = graph_filter.cached(a.data, D["tu"], D["ti"], D["n_users"], D["n_items"],
                                             cache_dir=os.path.join(a.out, "cache"), log=lambda t: print(t, flush=True),
                                             a=float(spec["fa"]), b=float(spec["fb"]), c=float(spec["fc"]),
                                             lam=float(spec["flam"]), K=int(spec["fk"]))
        m.attach_filter(g, keys, delta, top, spec, dev)
        import hashlib
        print(f"filter channel: beta={m.beta} in the loss={m.resid} leave-one-out={m.loo} table on {m.g.device} "
              f"hard negatives: share {m.hn} from ranks {m.hs}..{m.hk - 1} "
              f"filter_code={hashlib.sha1(open(graph_filter.__file__, 'rb').read()).hexdigest()[:12]}", flush=True)
    return m


def ego_reg(model, u, pos, nf):
    """Batch-wise L2 on the layer-0 embeddings of the batch users, positives and negatives."""
    e0 = model.emb.weight; off = model.n_users
    return (e0[u].pow(2).sum(-1).mean() + e0[pos + off].pow(2).sum(-1).mean()
            + e0[nf + off].pow(2).sum(-1).mean()) * 0.5


def _rank_loss(model, a, r, u, pos, negs):
    S = model.spec; nU = model.n_users
    eu, ei = r[:nU], r[nU:]
    if model.g is not None and model.hn > 0:
        negs = model.hard_negatives(u, negs)
    nf = negs.reshape(-1)
    if S["loss"] == "bpr":
        ur = u.unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
        ps = (eu[u] * ei[pos]).sum(-1)
        ns = (eu[ur] * ei[nf]).sum(-1)
        if model.beta and model.resid:                      # the fixed filter score is an offset of both logits
            gp = model.g_at(u, pos)
            if model.loo:
                gp = gp - model.g_loo_delta(u, pos)         # what the filter would say if the pair were held out
            ps = ps + model.beta * gp
            ns = ns + model.beta * model.g_at(ur, nf)
        ps = ps.unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
        return bpr(ps, ns), nf
    raise ValueError(f"unknown ranking loss {S['loss']!r}")


def _contrast(model, a, v1, v2, u, pos):
    nU = model.n_users
    with torch.autocast(device_type="cuda", enabled=False):
        if model.spec["sep"] == "1":
            ub = torch.unique(u); ib = torch.unique(pos) + nU
            return info_nce(v1[ub].float(), v2[ub].float(), a.tau) + info_nce(v1[ib].float(), v2[ib].float(), a.tau)
        nodes = torch.cat([u, pos + nU]).unique()
        return info_nce(v1[nodes].float(), v2[nodes].float(), a.tau)


def step(model, a, u, pos, negs, ctx):
    S = model.spec; zero = torch.zeros((), device=u.device)
    use_cl = a.cl > 0 and S["cl"] != "none"
    # passes, in the order of the reference implementations: clean first, then the noisy ones
    clean = model.propagate(False) if (S["rank"] == "clean" or (use_cl and S["cl"] == "same")) else None
    noisy = model.propagate(True) if (S["rank"] == "noisy" or (use_cl and S["cl"] in ("same", "cross", "two"))) else None
    r = model.readout(clean if S["rank"] == "clean" else noisy)
    lb, nf = _rank_loss(model, a, r, u, pos, negs)
    loss = lb; lc = zero
    if a.reg > 0:
        loss = loss + a.reg * ego_reg(model, u, pos, nf)
    if use_cl:
        k = int(S["lc"])
        if S["cl"] == "same":
            v1, v2 = clean[k], noisy[k]
        elif S["cl"] == "cross":
            v1, v2 = model.readout(noisy), noisy[k]
        else:                                               # two independent noisy passes
            v1, v2 = model.readout(noisy), model.readout(model.propagate(True))
        lc = _contrast(model, a, v1, v2, u, pos)
        loss = loss + a.cl * lc
    return loss, lb, lc
