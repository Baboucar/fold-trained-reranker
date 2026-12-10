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

Reference points (checked to reproduce the corresponding models of run_exp.py run for run):
  XSimGCL          rank=noisy,cl=cross,lc=1,ro0=0,sep=1
  SimGCL           rank=clean,cl=two,ro0=0,sep=1
  CGP (pooled)     rank=clean,cl=same,lc=2,ro0=1,sep=0
  CGP (separate)   rank=clean,cl=same,lc=2,ro0=1,sep=1
"""
import torch, torch.nn as nn, torch.nn.functional as F

from graphvit_model import bpr, info_nce

DEFAULTS = dict(rank="clean", ro0="1", cl="none", lc="1", sep="1", loss="bpr")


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
        eu, ei = self._cache; return (eu[u] * ei[i]).sum(-1)


def build(a, D, adj, dev):
    return DevGCL(D["n_users"], D["n_items"], adj, a.d, a.layers, a.eps, parse_spec(a.dev)).to(dev)


def ego_reg(model, u, pos, nf):
    """Batch-wise L2 on the layer-0 embeddings of the batch users, positives and negatives."""
    e0 = model.emb.weight; off = model.n_users
    return (e0[u].pow(2).sum(-1).mean() + e0[pos + off].pow(2).sum(-1).mean()
            + e0[nf + off].pow(2).sum(-1).mean()) * 0.5


def _rank_loss(model, a, r, u, pos, negs):
    S = model.spec; nU = model.n_users
    eu, ei = r[:nU], r[nU:]
    nf = negs.reshape(-1)
    if S["loss"] == "bpr":
        ur = u.unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
        ps = (eu[u] * ei[pos]).sum(-1).unsqueeze(1).expand(-1, negs.size(1)).reshape(-1)
        ns = (eu[ur] * ei[nf]).sum(-1)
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
