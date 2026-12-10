#!/usr/bin/env python3
"""Validation results of the development runs (exp/results/dev_*.json) on one dataset.

Only validation metrics are printed: variants are compared and chosen on validation, and the
test set is read once, for the design that is finally kept.

  python exp/dev_report.py gowalla          # or ml-1m, pinterest-20
"""
import glob, json, os, sys

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import plan

name = sys.argv[1] if len(sys.argv) > 1 else "gowalla"
ds = {"gowalla": "gow", "ml-1m": "ml", "pinterest-20": "pin"}[name]
rows = []
for f in glob.glob(os.path.join(EXP, "results", "dev_*.json")):
    r = json.load(open(f))
    if name not in r["args"]["data"]:
        continue
    if not r.get("done"):
        h = r.get("hist") or []
        rows.append((-1, f"{r['tag']:34s} running, epoch {h[-1]['epoch'] if h else 0}" + (f", validation full HR@10 so far {100*max(x.get('val_full_hr10', 0) for x in h):.2f}" if h else "")))
        continue
    v = r.get("val_fullrank") or {}; a = r["args"]
    line = (f"{r['tag']:34s} {100*v.get('hr10', 0):6.2f} {100*v.get('ndcg10', 0):6.2f} {100*(r.get('val') or {}).get('hr10', 0):7.2f} "
            f"{r.get('best_ep_full') or 0:5d} {r['epochs_run']:5d} {r['sec_per_epoch']:5.1f}  {r['status']:10s} "
            f"cl={a['cl']:g} eps={a['eps']:g} tau={a['tau']:g} L={a['layers']} reg={a['reg']:g} negs={a['num_negs']}  {a.get('dev', '')}")
    rows.append((v.get("hr10", 0), line))
print(f"{name}: development runs, VALIDATION only (full-ranking HR@10 and NDCG@10, sampled HR@10)")
print(f"{'run':34s} {'HR_F':>6s} {'NDCG_F':>6s} {'HR_S':>7s} {'ep_F':>5s} {'eps':>5s} {'s/ep':>5s}  status")
for m, label in (("lgn", "LightGCN (selected)"), ("xsimgcl", "XSimGCL (selected)"), ("simgcl", "SimGCL (selected)")):
    sel = plan.select(ds, m)
    if isinstance(sel, dict):
        st, r = plan.state(plan.tag_of(ds, m, sel, 1)); v = r.get("val_fullrank") or {}
        print(f"{label:34s} {100*v.get('hr10', 0):6.2f} {100*v.get('ndcg10', 0):6.2f} {100*r['val']['hr10']:7.2f} {r.get('best_ep_full') or 0:5d} {r['epochs_run']:5d} {r['sec_per_epoch']:5.1f}  reference")
for _, line in sorted(rows, key=lambda x: -x[0]):
    print(line)
