#!/usr/bin/env python3
"""Run plan of the CGP study.

Lists every training run of the study in priority order and writes exp/queue.txt, which
exp/worker.sh executes one job at a time. No hyper-parameter is chosen by hand:

  * each method has a small grid (methods() below);
  * every grid point is trained once with seed 1;
  * the grid point with the highest full-ranking validation HR@10 (SELECT_BY below) is kept
    and trained with the remaining seeds (the seed-1 run of that grid point is one of the
    reported seeds).

The test set plays no part in any choice. Tuning budgets: CGP (key "cgps") has five grid points
on MovieLens-1M and three on the two larger datasets; SGL, SimGCL and XSimGCL have five and
four; LightGCN has four values of its L2 weight and MF five; NeuMF three values of its
weight decay (two on the larger datasets). Every LightGCN-based model (CGP, SGL, SimGCL,
XSimGCL) uses the L2 weight selected for LightGCN on the same dataset; that value is part
of its tag, so a changed LightGCN selection leads to new runs instead of reusing old ones.

A tuning run holds the selection of its method, until someone decides, when it crashed
twice, ended with a status other than "completed" or "diverged" (for example time_limit),
or reached the epoch cap. To run it again delete results/<tag>.failed (or the .json of a
finished run); to accept the selection without it create results/<tag>.waived with the
reason inside. The worker calls this script before every job, so the queue grows by itself
as selections become possible. Every change of the study's definition is logged in
exp/plan_history.txt with the number of runs finished at that moment.

  python exp/plan.py --write          rewrite exp/queue.txt from the results on disk
  python exp/plan.py --report         print what has been run and selected so far
  python exp/plan.py --milestone X    exit code 0 once that part of the plan is finished
"""
import argparse, itertools, json, os

EXP = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(EXP, "results")

# every method on one dataset shares these: evaluation every 5 epochs, stop after 10
# evaluations (50 epochs) without validation gain; --epochs and --max_minutes are only caps, set
# high enough that early stopping ends every run (a run that reaches one holds its selection)
COMMON = "--eval_every 5 --patience 10"
DATA = {
    "ml":  "--data data/ml-1m --epochs 1500 --max_minutes 900",
    "pin": "--data data/pinterest-20 --eval_chunk 128 --epochs 1500 --max_minutes 900",
    "gow": "--data data/gowalla --eval_chunk 128 --epochs 2000 --max_minutes 900",
    # added on 2026-12-17 for the study of the link-set re-ranker: two datasets that no method of this repository
    # was developed on. Same grids, seeds and selection rule as Gowalla and Pinterest-20; CGP is not run on them.
    "yelp": "--data data/yelp2018 --eval_chunk 128 --epochs 2000 --max_minutes 900",
    "bty": "--data data/amazon-beauty --epochs 1500 --max_minutes 900",
}
NEW_DS = ("yelp", "bty")


# Baselines of the paper (decided on 2026-12-06, before any baseline had been trained under this
# protocol): MF (no graph), NeuMF (learned interaction function), LightGCN (CGP without its
# contrastive term), SGL (contrast through graph augmentation), SimGCL and XSimGCL (the two
# noise-based relatives of CGP). The four methods below are not run: NGCF is superseded by
# LightGCN, LightGCL is a further graph-contrastive method left out to keep the comparison
# small, and DirectAU and SCCF use other training objectives. Their definitions are kept: set INCLUDE_OPTIONAL = True to add them, for
# example if a referee asks.
# Validation metric that selects a method's grid point: "full" = HR@10 when the held-out item is ranked
# against all items, "sampled" = HR@10 against 99 sampled negatives. The first Gowalla runs (2026-12-07)
# showed that the two disagree strongly: for LightGCN the L2 weight with the best sampled validation
# score (1e-3) loses a fifth of the full-ranking HR@10 of the best one (1e-5). Full ranking is what a
# recommender is used for (Krichene and Rendle, 2020), so it selects; the sampled metrics of the selected
# models are reported next to it. Runs made for the sampled selection stay on disk under their own tags.
SELECT_BY = "full"

OPTIONAL = ("ngcf", "lightgcl", "sccf", "directau")
INCLUDE_OPTIONAL = False


def G(**kw):
    """Cartesian grid: G(a=[1, 2], b=[3]) -> [{a: 1, b: 3}, {a: 2, b: 3}]."""
    return [dict(zip(kw, v)) for v in itertools.product(*kw.values())]


def methods(ds):
    """Method -> base arguments, grid, seeds. `inherit` lists (method, argument) pairs taken
    from the selection of another method; `first` is the seed of the tuning run (1 unless
    stated)."""
    ml = ds == "ml"
    M = {}
    beta = [("lgn", "reg")]                                # the L2 weight selected for LightGCN on this dataset
    # ---- the comparison the paper is about
    M["lgn"] = dict(base="--model lgn --cl 0", grid=G(reg=[1e-5, 1e-4, 1e-3, 1e-2]), seeds=5 if ml else 3)
    # CGP as proposed: the contrastive term is computed separately for users and for items (--cl_sep 1).
    # Its weight grid is the one SimGCL gets with three layers. Tags use the key "cgps".
    M["cgps"] = dict(base="--model lgn --cl_sep 1", inherit=beta, seeds=5 if ml else 3,
                     grid=G(cl=[0.02, 0.05, 0.1, 0.2, 0.5] if ml else [0.2, 0.05, 0.5]))
    # First design of CGP: users and items pooled in one contrastive term, so that a user's own items are
    # among its negatives. It did not improve on LightGCN (2026-12-07, first seed) and is kept as an
    # ablation on Gowalla, where its three runs at LightGCN's L2 weight exist. Tags use the key "cgp".
    if ds == "gow":
        M["cgp"] = dict(base="--model lgn", inherit=beta, seeds=1, grid=G(cl=[0.2, 0.05, 0.005]))
    # ---- baselines
    nb = 3 if ml else 1                                    # seeds for baselines
    M["mf"] = dict(base="--model lgn --layers 0 --cl 0", grid=G(reg=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1]), seeds=nb)
    # NeuMF without pre-training (the default of its released code): log loss, 4 negatives, no dropout.
    # --batch 256 is 256 positives with 4 negatives each (1,280 instances per step; the release counts
    # 256 instances). It peaks within a few epochs, hence its own evaluation schedule.
    M["neumf"] = dict(base="--model neumf --loss bce --num_negs 4 --batch 256 --dropout 0 --epochs 60 --eval_every 1 --patience 10",
                      grid=G(wd=[0, 1e-6, 1e-5] if ml else [0, 1e-5]), seeds=nb)
    M["ngcf"] = dict(base="--model ngcf", grid=G(reg=[1e-5, 1e-4, 1e-3] if ml else [1e-5, 1e-4]), seeds=nb)
    M["sgl"] = dict(base="--model sgl --in_batch_neg --edge_drop 0.1 --tau 0.2", inherit=beta,
                    grid=G(cl=[0.005, 0.02, 0.05, 0.1, 0.5] if ml else [0.005, 0.02, 0.1, 0.5]), seeds=nb)
    # SimGCL / XSimGCL: three layers like the other LightGCN-based models, plus the released
    # setting itself (two layers; SimGCL lambda 0.5, eps 0.1; XSimGCL lambda 0.2, eps 0.2, tau 0.15, l* 1)
    M["simgcl"] = dict(base="--model simgcl --layers 3 --eps 0.1 --tau 0.2", inherit=beta, seeds=nb,
                       grid=G(cl=[0.05, 0.1, 0.2, 0.5] if ml else [0.05, 0.2, 0.5]) + [dict(layers=2, cl=0.5)])
    xs = [dict(cl=0.2, eps=0.2, tau=0.15), dict(cl=0.05, eps=0.2, tau=0.15),
          dict(cl=0.2, eps=0.1, tau=0.2), dict(cl=0.05, eps=0.1, tau=0.2)]
    rel = dict(layers=2, cl=0.2, eps=0.2, tau=0.15)
    M["xsimgcl"] = dict(base="--model xsimgcl --layers 3 --cl_layer 1", inherit=beta, seeds=nb,
                        grid=(xs + [rel]) if ml else [xs[0], xs[2], xs[3], rel])
    M["lightgcl"] = dict(base="--model lightgcl --layers 2 --batch 4096" + ("" if ml else " --in_batch_neg"), inherit=beta,
                         grid=G(cl=[0.005, 0.02, 0.05, 0.1, 0.2] if ml else [0.005, 0.05, 0.2]), seeds=nb)
    # SCCF's loss holds a (batch users x batch items) matrix: batch 40,000 fits the 6 GB GPU on
    # MovieLens-1M and Pinterest-20 but not on Gowalla (41k items), which uses 20,000
    sccf_batch = {"ml": "--batch 40000", "pin": "--batch 40000 --loss_chunk 2048", "gow": "--batch 20000 --loss_chunk 2048",
                  "yelp": "--batch 20000 --loss_chunk 2048", "bty": "--batch 40000 --loss_chunk 2048"}[ds]
    M["sccf"] = dict(base=f"--model sccf --lr 1e-2 {sccf_batch} --no_amp --epochs 1000", seeds=nb,
                     grid=([dict(layers=0, tau=0.1), dict(layers=0, tau=0.2), dict(layers=3, tau=0.05),
                            dict(layers=3, tau=0.1), dict(layers=3, tau=0.2)] if ml else
                           [dict(layers=0, tau=0.1), dict(layers=3, tau=0.1), dict(layers=3, tau=0.2)]))
    # DirectAU: MF encoder as in its paper, and the LightGCN encoder
    M["directau"] = dict(base="--model directau --reg 0", seeds=nb,
                         grid=[dict(layers=0, gamma=g) for g in ((0.5, 1, 2, 5) if ml else (0.5, 2))] + [dict(layers=3, gamma=1)])
    # ---- ablations (MovieLens-1M): depth, and the interaction-map encoder. One run each, with
    # seed 2, so that every row of the ablation is compared with the seed-2 runs of LightGCN
    # and CGP at L = 3, none of which was involved in a selection.
    if ml:
        for L in (1, 2, 4):
            M[f"lgnL{L}"] = dict(base=f"--model lgn --cl 0 --layers {L}", inherit=beta, grid=[{}], seeds=1, first=2)
            M[f"cgpL{L}"] = dict(base=f"--model lgn --cl_sep 1 --layers {L} --cl_layer {min(1, L - 1)}",
                                 inherit=beta + [("cgps", "cl")], grid=[{}], seeds=1, first=2)
        M["vit"] = dict(base="--model lgn_vit --cl_sep 1 --fullrank 0 --epochs 800", inherit=beta + [("cgps", "cl")], grid=[{}], seeds=1, first=2)
    if not INCLUDE_OPTIONAL:
        for m in OPTIONAL:
            M.pop(m, None)
    if ds in NEW_DS:                                       # the contrastive design of the earlier study is not run there
        M.pop("cgps", None); M.pop("cgp", None)
    return M


def seeds_of(ds, m):
    """Seeds of a method: the tuning seed first."""
    spec = methods(ds)[m]; f = spec.get("first", 1)
    return list(range(f, f + spec["seeds"]))


# priority order: (dataset, methods, phase). "tune" = every grid point with seed 1,
# "seeds" = the selected grid point with seeds 2.., interleaved over the methods listed
STAGES = [
    # run first, finished on 2026-12-07: Gowalla LightGCN, the two CGP designs and XSimGCL; LightGCN on MovieLens-1M
    ("gow", ["lgn"], "tune"), ("gow", ["cgp"], "tune"), ("gow", ["cgps"], "tune"), ("gow", ["xsimgcl"], "tune"),
    ("ml", ["lgn"], "tune"), ("pin", ["lgn"], "tune"),
    # 2026-12-07: neither CGP design beat LightGCN on validation, so the baselines that every version of the
    # paper needs come next, the strongest first; the remaining CGP runs moved to the end of the plan
    ("ml", ["xsimgcl"], "tune"), ("pin", ["xsimgcl"], "tune"),
    ("gow", ["simgcl"], "tune"), ("ml", ["simgcl"], "tune"), ("pin", ["simgcl"], "tune"),
    ("ml", ["mf"], "tune"), ("gow", ["mf"], "tune"), ("pin", ["mf"], "tune"),
    ("ml", ["neumf"], "tune"), ("gow", ["neumf"], "tune"), ("pin", ["neumf"], "tune"),
    ("gow", ["lgn"], "seeds"), ("pin", ["lgn"], "seeds"), ("ml", ["lgn"], "seeds"),
    ("ml", ["xsimgcl", "simgcl", "mf", "neumf"], "seeds"),
    ("gow", ["sgl"], "tune"), ("pin", ["sgl"], "tune"), ("ml", ["sgl"], "tune"), ("ml", ["sgl"], "seeds"),
    # the earlier CGP design on the other datasets, its seeds and its ablations (lowest priority)
    ("pin", ["cgps"], "tune"), ("ml", ["cgps"], "tune"),
    ("gow", ["cgps"], "seeds"), ("pin", ["cgps"], "seeds"), ("ml", ["cgps"], "seeds"),
    ("ml", ["lgnL1", "cgpL1", "lgnL2", "cgpL2", "lgnL4", "cgpL4"], "tune"),
    ("ml", ["vit"], "tune"),
    # 2026-12-17: the two new datasets, Amazon Beauty first (small), strongest baselines first
    ("bty", ["lgn"], "tune"), ("yelp", ["lgn"], "tune"),
    ("bty", ["xsimgcl"], "tune"), ("bty", ["simgcl"], "tune"), ("bty", ["sgl"], "tune"), ("bty", ["mf"], "tune"), ("bty", ["neumf"], "tune"),
    ("bty", ["lgn"], "seeds"),
    ("yelp", ["xsimgcl"], "tune"), ("yelp", ["simgcl"], "tune"), ("yelp", ["sgl"], "tune"), ("yelp", ["mf"], "tune"), ("yelp", ["neumf"], "tune"),
    ("yelp", ["lgn"], "seeds"),
]
if INCLUDE_OPTIONAL:
    STAGES += [(d, [m for m in OPTIONAL], "tune") for d in ("ml", "gow", "pin")] + [("ml", [m for m in OPTIONAL], "seeds")]

for _ds in ("ml", "pin", "gow") + NEW_DS:                 # every method is scheduled exactly once
    for _m, _s in methods(_ds).items():
        assert sum(d == _ds and _m in ms and ph == "tune" for d, ms, ph in STAGES) == 1, f"{_ds} {_m}: not in exactly one tune stage"
        assert sum(d == _ds and _m in ms and ph == "seeds" for d, ms, ph in STAGES) == (_s["seeds"] > 1), f"{_ds} {_m}: seeds stage missing or superfluous"


def key_of(cfg):
    return "-".join(f"{k}{v:g}" for k, v in cfg.items()) or "base"


def tag_of(ds, m, cfg, seed):
    # inherited values are part of the tag: if the selection they come from changes, the
    # runs made with the old value are different runs and are not reused
    return f"{ds}_{m}_{key_of({**(inh_cfg(ds, m) or {}), **cfg})}_s{seed}"


def state(tag):
    """('pending' | 'ok' | 'bad' | 'failed', result or None)."""
    if os.path.exists(os.path.join(RES, tag + ".failed")):
        return "failed", None
    try:
        r = json.load(open(os.path.join(RES, tag + ".json")))
    except Exception:
        return "pending", None
    if not r.get("done"):
        return "pending", None
    return ("ok" if r.get("ok") else "bad"), r


_sel = {}


def inh_cfg(ds, m):
    """{argument: value} a method takes from the selection of other methods, or None while one of them is open."""
    out = {}
    for src, arg in methods(ds)[m].get("inherit", []):
        s = select(ds, src)
        if not isinstance(s, dict):
            return None
        out[arg] = s[arg]
    return out


def inherited(ds, m):
    c = inh_cfg(ds, m)
    return None if c is None else " ".join(f"--{k} {v:g}" for k, v in c.items())


def waived(tag):
    """A crashed grid point holds the selection until it is re-run (delete <tag>.failed) or
    given up on purpose (create <tag>.waived, with the reason inside)."""
    return os.path.exists(os.path.join(RES, tag + ".waived"))


def planned(args):
    """{name: value} of an argument string; a later argument overrides an earlier one, as in argparse."""
    out = {}; tk = args.split(); i = 0
    while i < len(tk):
        if i + 1 < len(tk) and not tk[i + 1].startswith("--"):
            out[tk[i][2:]] = tk[i + 1]; i += 2
        else:
            out[tk[i][2:]] = True; i += 1
    return out


def stale(r, args):
    """Arguments a stored result was run with that differ from the planned line (plan edited after the run)."""
    rec = (r or {}).get("args")
    if not rec:
        return []
    diff = []
    bounded = r.get("hit_epoch_cap") or r.get("status") == "time_limit"
    for k, v in planned(args).items():
        if k in ("epochs", "max_minutes") and not bounded:
            continue                                       # a cap that did not bind changes nothing
        x = rec.get(k)
        try:
            same = (x is True) if v is True else float(x) == float(v)
        except (TypeError, ValueError):
            same = str(x) == str(v)
        if not same:
            diff.append(f"--{k}: run with {x}, plan says {v}")
    return diff


def val_of(r):
    """Validation HR@10 that decides between grid points (see SELECT_BY). A run without a full-ranking
    validation (the vision-transformer ablation) falls back to the sampled one."""
    if SELECT_BY == "full" and (r.get("val_fullrank") or {}).get("hr10") is not None:
        return r["val_fullrank"]["hr10"]
    return r["val"]["hr10"]


def holds(st, r, tag):
    """True while a tuning run keeps the selection of its method open: not run yet, crashed twice,
    cut short (any status other than completed or diverged), or stopped by the epoch cap."""
    if st == "pending":
        return True
    if waived(tag):
        return False
    return st == "failed" or (st == "bad" and r.get("status") != "diverged") or (st == "ok" and bool(r.get("hit_epoch_cap")))


def select(ds, m):
    """Grid point with the best validation HR@10 among the finished tuning runs.
    None while a grid point is still to run or holds the selection; 'none' if no grid point is usable."""
    if (ds, m) in _sel:
        return _sel[(ds, m)]
    spec = methods(ds)[m]; out = None
    if inherited(ds, m) is not None:
        f = seeds_of(ds, m)[0]
        runs = [(cfg, state(tag_of(ds, m, cfg, f)), tag_of(ds, m, cfg, f)) for cfg in spec["grid"]]
        if not any(holds(st, r, t) for _, (st, r), t in runs):
            ok = [(cfg, r) for cfg, (st, r), _ in runs if st == "ok"]
            out = max(ok, key=lambda x: val_of(x[1]))[0] if ok else "none"          # first maximum in grid order
    _sel[(ds, m)] = out
    return out


def args_of(ds, m, cfg, seed):
    spec = methods(ds)[m]
    parts = [DATA[ds], COMMON, spec["base"], inherited(ds, m), " ".join(f"--{k} {v:g}" for k, v in cfg.items()),
             f"--seed {seed}"]
    return " ".join(p for p in parts if p)                 # later arguments override earlier ones


def queue_lines():
    lines = []
    for ds, ms, phase in STAGES:
        M = methods(ds)
        if phase == "tune":
            for m in ms:
                if inherited(ds, m) is None:
                    continue                               # waits for another method's selection
                f = seeds_of(ds, m)[0]
                lines += [(tag_of(ds, m, cfg, f), args_of(ds, m, cfg, f)) for cfg in M[m]["grid"]]
        else:
            for i in range(1, max(M[m]["seeds"] for m in ms)):
                for m in ms:
                    cfg = select(ds, m)
                    if isinstance(cfg, dict) and i < M[m]["seeds"]:
                        seed = seeds_of(ds, m)[i]
                        lines.append((tag_of(ds, m, cfg, seed), args_of(ds, m, cfg, seed)))
    return lines


# milestones: stages that must be finished (used to know when to refresh the paper)
def _stages(pred):
    return [i for i, st in enumerate(STAGES) if pred(*st)]


MILESTONES = {
    "gow_look": _stages(lambda d, ms, ph: d == "gow" and ph == "tune" and set(ms) <= {"lgn", "cgp", "cgps"}),
    "ml_tune": _stages(lambda d, ms, ph: d == "ml" and ph == "tune" and set(ms) <= {"lgn", "cgps"}),
    "first_look": _stages(lambda d, ms, ph: ph == "tune" and set(ms) <= {"lgn", "cgp", "cgps"}),
    "core": _stages(lambda d, ms, ph: set(ms) <= {"lgn", "cgp", "cgps"}),
    "ml_all": _stages(lambda d, ms, ph: d == "ml"),
    "all": list(range(len(STAGES))),
}


def dead(ds, m):
    """True if m can never run: a selection it inherits from ended without a usable grid point."""
    return any(select(ds, s) == "none" or dead(ds, s) for s, _ in methods(ds)[m].get("inherit", []))


def stage_done(ds, ms, phase):
    M = methods(ds)
    for m in ms:
        if inherited(ds, m) is None:
            if dead(ds, m):
                continue                                   # nothing will ever run for it; the report says why
            return False
        if phase == "tune":
            if select(ds, m) is None:                      # a grid point is still to run, or holds the selection
                return False
        else:
            sel = select(ds, m)
            if sel is None:
                return False
            if isinstance(sel, dict) and any(state(tag_of(ds, m, sel, sd))[0] == "pending" for sd in seeds_of(ds, m)[1:]):
                return False
    return True


# Versions of the four source files (hash stored in every result as "code") that were checked to give
# identical outputs for the options they share, so their results can be reported together.
CODE_VERSIONS = {
    "b54b34d4770b": "version of 2026-12-06",
    "efdd1728aaa2": "2026-12-07: adds the option --cl_sep (off by default); checked on CPU and GPU to leave all other runs unchanged",
    "c2ac76da5c75": "2026-12-07: adds --model dev (variants defined in cgp_dev.py); checked on CPU and GPU to leave all other runs unchanged",
}


def dev_lines():
    """Runs of model variants under development (exp/dev_queue.txt, lines `dev_<name> <arguments>`). They
    are not part of the study defined above; the worker runs them before everything else."""
    f = os.path.join(EXP, "dev_queue.txt"); out = []
    if os.path.exists(f):
        for line in open(f):
            line = line.split("#")[0].strip()
            if line:
                tag, _, args = line.partition(" ")
                assert tag.startswith("dev_") and args.strip(), f"bad line in dev_queue.txt: {line!r}"
                out.append((tag, args.strip()))
    return out


def fingerprint():
    """Hash of everything that defines the study: data and common arguments, every method's base, grid and seeds, the order."""
    import hashlib
    spec = {ds: {m: [v["base"], v["grid"], v["seeds"], v.get("inherit", []), v.get("first", 1)] for m, v in methods(ds).items()}
            for ds in DATA}
    return hashlib.sha1(json.dumps([DATA, COMMON, spec, STAGES, SELECT_BY], sort_keys=True).encode()).hexdigest()[:12]


def report():
    import statistics as st
    done = pend = 0; codes = set()
    for ds in DATA:
        print(f"\n=== {ds}")
        for m, spec in methods(ds).items():
            sel = select(ds, m); rows = []
            for cfg in spec["grid"]:
                f1 = seeds_of(ds, m)[0]
                s, r = state(tag_of(ds, m, cfg, f1))
                codes.update([r["code"]] if r and r.get("code") else [])
                t1 = tag_of(ds, m, cfg, f1) if inherited(ds, m) is not None else ""
                hold = s != "pending" and bool(t1) and holds(s, r, t1)
                if s == "ok":
                    vf = (r.get("val_fullrank") or {}).get("hr10")
                    txt = f"val {r['val']['hr10']:.4f}" + (f" full {vf:.4f}" if vf is not None else "") \
                          + f" (ep {r['best_ep']}" + (", CAP" if r.get("hit_epoch_cap") else "") + ")" \
                          + (" HOLDS THE SELECTION (epoch cap)" if hold else "")
                elif s == "bad":                           # finished, but not usable: say why, and what it had reached
                    v = (r.get("val") or {}).get("hr10")
                    txt = ("HOLDS THE SELECTION: " if hold else "EXCLUDED ") + f"{r.get('status')}" \
                          + (f" {r['fullrank_error'][:40]}" if r.get("fullrank_error") else "") \
                          + (f" (val {v:.4f} at ep {r.get('best_ep')}, {r.get('minutes', 0):.0f} min)" if v is not None else "")
                elif s == "failed":
                    txt = "FAILED" + (", HOLDS THE SELECTION" if hold else ", waived")
                else:
                    txt = s
                if r and inherited(ds, m) is not None and stale(r, args_of(ds, m, cfg, f1)):
                    txt += " STALE[" + "; ".join(stale(r, args_of(ds, m, cfg, f1))) + "]"
                rows.append(f"{key_of(cfg)}: " + txt)
            line = f"{m:9s} " + " | ".join(rows)
            wait = [src for src, _ in spec.get("inherit", []) if not isinstance(select(ds, src), dict)]
            if wait:
                line += f"\n{'':9s} -> NOT RUN: waits for the selection of " + ", ".join(wait)
            if isinstance(sel, dict):
                rs = [state(tag_of(ds, m, sel, sd)) for sd in seeds_of(ds, m)]
                ok = [r for s, r in rs if s == "ok"]
                codes.update(r["code"] for r in ok if r.get("code"))
                lost = [f"s{sd}:{s}" + (f"/{r.get('status')}" if s == "bad" else "") for sd, (s, r) in zip(seeds_of(ds, m), rs) if s in ("bad", "failed")]
                done += len(ok); pend += len(rs) - len(ok)
                h = [r["test"]["hr10"] for r in ok]; n = [r["test"]["ndcg10"] for r in ok]
                sd = lambda x: f"±{st.stdev(x):.4f}" if len(x) > 1 else ""
                line += (f"\n{'':9s} -> selected {key_of(sel)}; {len(ok)}/{spec['seeds']} seeds; "
                         f"test HR@10 {st.mean(h):.4f}{sd(h)} NDCG@10 {st.mean(n):.4f}{sd(n)}")
                fr = [r["test_fullrank"] for r in ok if r.get("test_fullrank")]
                if fr:
                    line += f"; full-rank HR@10 {st.mean(x['hr10'] for x in fr):.4f} NDCG@10 {st.mean(x['ndcg10'] for x in fr):.4f}"
                if lost:
                    line += f"\n{'':9s}    SEEDS LOST: " + ", ".join(lost)
            elif sel == "none":
                line += f"\n{'':9s} -> every grid point failed"
            print(line)
    q = queue_lines()
    left = [t for t, _ in q if state(t)[0] == "pending"]
    print(f"\nqueue: {len(q)} runs listed so far, {len(left)} still to run" + (f"; next: {left[0]}" if left else ""))
    unknown = sorted(c for c in codes if c not in CODE_VERSIONS)
    if len(codes) > 1:
        print("code versions among the results: " + "; ".join(f"{c} ({CODE_VERSIONS.get(c, 'UNKNOWN')})" for c in sorted(codes)))
    if unknown:
        print(f"WARNING: results from code versions that have not been checked against the others: {unknown}")
    open_sel = [f"{ds}/{m}" for ds in DATA for m in methods(ds) if select(ds, m) is None and not dead(ds, m)]
    if open_sel and not left:
        print(f"ATTENTION: nothing left to run, but {len(open_sel)} selections are still open (held or waiting): " + " ".join(open_sel))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--milestone", choices=sorted(MILESTONES) + ["dev"])   # exit code 0 once that part of the plan has finished
    a = ap.parse_args()
    if a.milestone == "dev":                               # every development run has finished (or failed)
        raise SystemExit(0 if all(state(t)[0] != "pending" for t, _ in dev_lines()) else 1)
    if a.milestone:
        raise SystemExit(0 if all(stage_done(*STAGES[i]) for i in MILESTONES[a.milestone]) else 1)
    if a.write:
        q = dev_lines() + queue_lines()
        assert len({t for t, _ in q}) == len(q), "duplicate tags in the plan"
        tmp = os.path.join(EXP, "queue.txt.tmp")
        with open(tmp, "w") as f:
            f.write("# written by exp/plan.py; do not edit by hand\n" + "".join(f"{t} {x}\n" for t, x in q))
        os.replace(tmp, os.path.join(EXP, "queue.txt"))
        fp = fingerprint(); hist = os.path.join(EXP, "plan_history.txt")     # one line whenever the study's definition changes
        if not os.path.exists(hist) or open(hist).read().split()[-1:] != [f"plan={fp}"]:
            import time
            n_done = sum(1 for f in os.listdir(RES) if f.endswith(".json") and state(f[:-5])[0] in ("ok", "bad")) if os.path.isdir(RES) else 0
            with open(hist, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} finished_runs={n_done} plan={fp}\n")
        print(f"{len(q)} runs in the queue")
    if a.report or not a.write:
        report()
