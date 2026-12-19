#!/usr/bin/env python3
"""Which runs of the trained recommenders (MF, NeuMF, LightGCN, SGL, SimGCL, XSimGCL) the comparisons read.

    python exp/trained_runs.py            prints, for every dataset and model, the selected setting and its runs

Two selections exist, both made on the validation item only:

  original   the grid of exp/plan.py; run files in exp/results
  final      the grid plus the values that exp/grid_extension.py added beyond its edges (rule in NOTES.md,
             18 December 2026); the added runs are in exp_ext/results. Where no value was added, or none was
             better, the final selection is the original one.

selected(final=True) returns {dataset key: {model: dict(cfg, tags, files, changed, val)}}; `files` are the .npz
files with the full-ranking rank of every user's test item (arrays users and rank_full), one per seed. While the
extension has unfinished runs, the final selection is not defined and selected() stops with a message.
"""
import os, sys

EXP = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(EXP)
sys.path.insert(0, EXP)
try:
    import fcntl                                           # noqa: F401
except ImportError:                                        # Windows: exp/grid_extension.py needs it only to run jobs
    import types; sys.modules["fcntl"] = types.ModuleType("fcntl")
import plan
import grid_extension as GE

MODELS = ("mf", "neumf", "lgn", "sgl", "simgcl", "xsimgcl")
LABEL = dict(mf="MF", neumf="NeuMF", lgn="LightGCN", sgl="SGL", simgcl="SimGCL", xsimgcl="XSimGCL")


def extension_present():
    d = GE.res_dir()
    return os.path.isdir(d) and any(f.endswith(".json") for f in os.listdir(d))


def original(ds, m):
    cfg = plan.select(ds, m); assert isinstance(cfg, dict), f"{ds} {m}: no selection in exp/results ({cfg})"
    tags = [plan.tag_of(ds, m, cfg, s) for s in plan.seeds_of(ds, m)]
    assert all(plan.state(t)[0] == "ok" for t in tags), f"{ds} {m}: a run of the selected setting is missing in exp/results"
    return dict(cfg=cfg, tags=tags, files=[os.path.join(plan.RES, t + ".npz") for t in tags], changed=False,
                val=plan.val_of(plan.state(tags[0])[1]))


def selected(final=True):
    S = {ds: {m: original(ds, m) for m in MODELS} for ds in GE.DATASETS}
    if not final or not extension_present():
        return S
    GE.check_cases()
    for m, ds, direction in GE.CASES:
        w = GE.walk(m, ds, direction)
        if w["closed"] is None:
            raise SystemExit(f"the extension of {m} on {ds} is not finished (python exp/grid_extension.py --plan)")
        if w["new"]["added"]:
            tags = w["new"]["tags"]; st = [GE.ext_state(t)[0] for t in tags]
            if any(s != "ok" for s in st):
                raise SystemExit(f"{m} on {ds}: the new selection has unfinished seeds {dict(zip(tags, st))}")
            S[ds][m] = dict(cfg=w["new"]["cfg"], tags=tags, files=[os.path.join(GE.res_dir(), t + ".npz") for t in tags],
                            changed=True, val=w["new"]["val"], original=S[ds][m])
    return S


if __name__ == "__main__":
    S = selected()
    print("selection: " + ("grid of exp/plan.py and the values added at its edges" if extension_present() else "grid of exp/plan.py (no run of the extension here)"))
    for ds in GE.DATASETS:
        for m in MODELS:
            s = S[ds][m]
            print(f"{ds:5s} {LABEL[m]:9s} {plan.key_of(s['cfg']):42s} validation HR@10 {100 * s['val']:.2f}, {len(s['tags'])} seed(s)"
                  + (f"  [changed from {plan.key_of(s['original']['cfg'])}, {100 * s['original']['val']:.2f}]" if s["changed"] else ""))
