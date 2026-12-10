#!/usr/bin/env python3
"""Tables and significance tests of the CGP study, computed from the saved run files.

Reads exp/results/<tag>.json (metrics, history) and <tag>.npz (per-user test outcomes)
for the configurations selected by exp/plan.py and writes to exp/report/:

  summary.txt   everything in plain text
  stats.json    the same numbers, machine readable
  tables.tex    LaTeX rows for the tables of the paper

Only finished runs with ok = true are used; a method with no finished run is left blank.

Paired comparison of two methods on one dataset. For every test user the outcome (hit or
NDCG at 10) is averaged over the seeds available for BOTH methods, and the per-user
differences d_u are analysed: mean, 95% bootstrap confidence interval over users
(percentile, 10,000 resamples) and a two-sided paired randomisation test (random sign
flips of d_u, 10,000 draws). Users are the sampling unit; the variation between seeds
is reported separately as the standard deviation over seeds. p-values of the comparisons
of CGP with the baselines on one dataset and metric are Holm-adjusted.
"""
import json, os, sys
import numpy as np

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import plan

RES = os.path.join(EXP, "results"); OUT = os.path.join(EXP, "report")
DS_NAME = {"ml": "MovieLens-1M", "pin": "Pinterest-20", "gow": "Gowalla"}
ROWS = [("mf", "MF"), ("neumf", "NeuMF"), ("ngcf", "NGCF"), ("lgn", "LightGCN"), ("sgl", "SGL"),
        ("simgcl", "SimGCL"), ("xsimgcl", "XSimGCL"), ("lightgcl", "LightGCL"), ("directau", "DirectAU"),
        ("sccf", "SCCF"), ("cgps", "CGP")]
OURS = "cgps"                                              # the proposed model; "cgp" is its pooled first design (ablation)
METRICS = ["f_hr", "f_ndcg", "s_hr", "s_ndcg"]            # full ranking (primary) / sampled, HR@10 / NDCG@10
N_RESAMPLE = 10_000


def runs_of(ds, m):
    """Finished runs (seed -> (json, npz)) of the configuration selected for a method."""
    sel = plan.select(ds, m)
    if not isinstance(sel, dict):
        return sel, {}
    out = {}
    for seed in plan.seeds_of(ds, m):
        tag = plan.tag_of(ds, m, sel, seed)
        st, r = plan.state(tag)
        f = os.path.join(RES, tag + ".npz")
        if st == "ok" and os.path.exists(f):
            out[seed] = (r, np.load(f))
    return sel, out


def per_user(z, metric):
    if metric == "s_hr":
        return z["hit10"].astype(np.float64)
    if metric == "s_ndcg":
        return z["ndcg10"].astype(np.float64)
    if "rank_full" not in z.files:
        return None
    r = z["rank_full"].astype(np.float64); h = r < 10
    return h.astype(np.float64) if metric == "f_hr" else np.where(h, 1.0 / np.log2(r + 2), 0.0)


def seed_values(runs, metric):
    v = [per_user(z, metric) for _, z in runs.values()]
    return [float(x.mean()) for x in v if x is not None]


def paired(runs_a, runs_b, metric, rng_seed=0, skip=()):
    """Method b minus method a on the seeds both have (without those in `skip`). None if nothing to compare."""
    seeds = sorted((set(runs_a) & set(runs_b)) - set(skip))
    A = [per_user(runs_a[s][1], metric) for s in seeds]; B = [per_user(runs_b[s][1], metric) for s in seeds]
    if not seeds or any(x is None for x in A + B):
        return None
    for s in seeds:
        assert np.array_equal(runs_a[s][1]["users"], runs_b[s][1]["users"]), "runs do not cover the same test users"
    d = np.mean(B, 0) - np.mean(A, 0); n = len(d); obs = float(d.mean())
    rng = np.random.default_rng(rng_seed); boot = np.empty(N_RESAMPLE); ge = 0; step = max(1, 20_000_000 // n)
    for s0 in range(0, N_RESAMPLE, step):
        k = min(step, N_RESAMPLE - s0)
        boot[s0:s0 + k] = d[rng.integers(0, n, size=(k, n))].mean(1)
        flips = rng.integers(0, 2, size=(k, n), dtype=np.int8) * 2 - 1
        ge += int((np.abs((flips * d).mean(1)) >= abs(obs) - 1e-15).sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    per_seed = [float(b.mean() - a.mean()) for a, b in zip(A, B)]
    return dict(diff=obs, ci=[float(lo), float(hi)], p=(ge + 1) / (N_RESAMPLE + 1), seeds=seeds, per_seed_diff=per_seed,
                n_users=n)


def holm(ps):
    """Holm step-down adjustment of a dict name -> p."""
    names = sorted(ps, key=ps.get); m = len(names); adj = {}; run = 0.0
    for i, k in enumerate(names):
        run = max(run, min(1.0, (m - i) * ps[k])); adj[k] = run
    return adj


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    S = {}; lines = []; tex = []
    P = lambda s="": lines.append(s)
    for ds in plan.DATA:
        S[ds] = {"methods": {}, "cgp_vs_lgn": {}, "cgp_vs_baselines": {}}
        R = {}
        P(f"\n================ {DS_NAME[ds]}")
        P(f"{'method':9s} {'selected':24s} seeds  " + "  ".join(f"{m:>14s}" for m in METRICS))
        for m, name in ROWS:
            if m not in plan.methods(ds):
                continue
            sel, runs = runs_of(ds, m); R[m] = runs
            e = dict(selected=plan.key_of(sel) if isinstance(sel, dict) else None, seeds=sorted(runs),
                     best_ep=[r["best_ep"] for r, _ in runs.values()],
                     hit_epoch_cap=[bool(r.get("hit_epoch_cap")) for r, _ in runs.values()],
                     sec_per_epoch=[r.get("sec_per_epoch") for r, _ in runs.values()],
                     params=next((r["params"] for r, _ in runs.values()), None))
            cells = []
            for k in METRICS:
                v = seed_values(runs, k)
                e[k] = dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else None, values=v) if v else None
                cells.append((f"{pct(e[k]['mean'])}" + (f"±{pct(e[k]['std'])}" if e[k]["std"] is not None else "")) if v else "--")
            S[ds]["methods"][m] = e
            flag = " CAP" if any(e["hit_epoch_cap"]) else ""
            P(f"{name:9s} {str(e['selected']):24s} {len(runs):5d}  " + "  ".join(f"{c:>14s}" for c in cells) + flag)
        # ---- the central comparison
        if R.get("lgn") and R.get(OURS):
            P("\nCGP minus LightGCN (percentage points; 95% bootstrap CI over users; randomisation p)")
            for k in METRICS:
                c = paired(R["lgn"], R[OURS], k)
                if c:
                    S[ds]["cgp_vs_lgn"][k] = c
                    P(f"  {k:7s} {100*c['diff']:+.2f} [{100*c['ci'][0]:+.2f}, {100*c['ci'][1]:+.2f}]  p={c['p']:.4f}  "
                      f"seeds {c['seeds']}  per seed: " + " ".join(f"{100*x:+.2f}" for x in c["per_seed_diff"]))
            # the tuning seed won a selection on validation; the same comparison without it involves no selection
            fresh = {k: paired(R["lgn"], R[OURS], k, skip=(1,)) for k in METRICS}
            if any(fresh.values()):
                S[ds]["cgp_vs_lgn_without_tuning_seed"] = {k: c for k, c in fresh.items() if c}
                P("  without the tuning seed: " + "  ".join(f"{k} {100*c['diff']:+.2f} [{100*c['ci'][0]:+.2f}, {100*c['ci'][1]:+.2f}] p={c['p']:.4f}"
                                                         for k, c in fresh.items() if c))
        # ---- CGP against every baseline
        if R.get(OURS):
            for k in METRICS:
                cmp = {m: paired(R[m], R[OURS], k) for m, _ in ROWS if m not in (OURS, "lgn") and R.get(m)}
                cmp = {m: c for m, c in cmp.items() if c}
                if cmp:
                    adj = holm({m: c["p"] for m, c in cmp.items()})
                    for m, c in cmp.items():
                        c["p_holm"] = adj[m]
                    S[ds]["cgp_vs_baselines"][k] = cmp
            if S[ds]["cgp_vs_baselines"]:
                P("\nCGP minus baseline (percentage points, Holm-adjusted p)")
                for m, name in ROWS:
                    row = [S[ds]["cgp_vs_baselines"].get(k, {}).get(m) for k in METRICS]
                    if any(row):
                        P(f"  {name:9s} " + "  ".join((f"{100*c['diff']:+6.2f} (p={c['p_holm']:.3f})" if c else f"{'--':>16s}") for c in row))

    # ---- LaTeX: main table (mean over seeds, per cent; best in bold, second underlined)
    col = {(ds, k): sorted({round(100 * S[ds]["methods"][m][k]["mean"], 2) for m, _ in ROWS
                            if S[ds]["methods"].get(m, {}).get(k)}, reverse=True) for ds in plan.DATA for k in METRICS}
    tex.append("% ---- Table: all methods (rows of the tabular)")
    for m, name in ROWS:
        cells = []
        for ds in plan.DATA:
            for k in METRICS:
                e = S[ds]["methods"].get(m, {}).get(k)
                if not e:
                    cells.append("--"); continue
                v = round(100 * e["mean"], 2); s = f"{v:.2f}"; rank = col[(ds, k)].index(v)
                cells.append(f"\\textbf{{{s}}}" if rank == 0 else f"\\underline{{{s}}}" if rank == 1 else s)
        tex.append(("\\midrule\n" if m == "cgp" else "") + f"{name:9s} & " + " & ".join(cells) + "\\\\")
    tex.append("\n% ---- Table: LightGCN against CGP (mean +- std over seeds; difference with 95% CI)")
    for ds in plan.DATA:
        for k, label in (("s_hr", "HR@10"), ("s_ndcg", "NDCG@10"), ("f_hr", "HR@10 (full)"), ("f_ndcg", "NDCG@10 (full)")):
            a = S[ds]["methods"].get("lgn", {}).get(k); b = S[ds]["methods"].get("cgp", {}).get(k); c = S[ds]["cgp_vs_lgn"].get(k)
            if not (a and b and c):
                continue
            f = lambda e: pct(e["mean"]) + (f"$\\pm${pct(e['std'])}" if e["std"] is not None else "")
            tex.append(f"{DS_NAME[ds] if k == 's_hr' else '':12s} & {label:14s} & {f(a)} & {f(b)} & "
                       f"${100*c['diff']:+.2f}$ [${100*c['ci'][0]:+.2f}$, ${100*c['ci'][1]:+.2f}$] & "
                       + ("$<$0.001" if c["p"] < 0.001 else f"{c['p']:.3f}") + "\\\\")
    # ---- sensitivity to the contrastive weight and ablations (seed 1 runs)
    P("\n================ grid points with seed 1 (validation and test, per cent)")
    S["grid"] = {}
    for ds in plan.DATA:
        for m, spec in plan.methods(ds).items():
            if plan.inherited(ds, m) is None:
                continue                                   # its tags are not known before the selection it waits for
            for cfg in spec["grid"]:
                tag = plan.tag_of(ds, m, cfg, plan.seeds_of(ds, m)[0]); st, r = plan.state(tag)
                if st == "ok":
                    fr = r.get("test_fullrank") or {}
                    S["grid"][tag] = dict(val_hr=r["val"]["hr10"], test_hr=r["test"]["hr10"], test_ndcg=r["test"]["ndcg10"],
                                          full_hr=fr.get("hr10"), full_ndcg=fr.get("ndcg10"), best_ep=r["best_ep"],
                                          epochs=r["epochs_run"], sec_per_epoch=r["sec_per_epoch"], params=r["params"],
                                          cap=bool(r.get("hit_epoch_cap")))
                    g = S["grid"][tag]
                    P(f"  {tag:40s} val {pct(g['val_hr'])}  test HR {pct(g['test_hr'])} NDCG {pct(g['test_ndcg'])}"
                      + (f"  full HR {pct(g['full_hr'])} NDCG {pct(g['full_ndcg'])}" if g["full_hr"] is not None else "")
                      + f"  best ep {g['best_ep']}/{g['epochs']}  {g['sec_per_epoch']:.1f} s/ep" + ("  CAP" if g["cap"] else ""))
    write_paper_tables(S, col)
    codes = set()
    for f in os.listdir(RES):
        if f.endswith(".json"):
            try:
                r = json.load(open(os.path.join(RES, f)))
                if r.get("done"):
                    codes.add(r.get("code"))
            except Exception:
                pass
    unchecked = sorted(str(c) for c in codes if c not in plan.CODE_VERSIONS)   # versions not compared with the others
    P(f"\ncode versions among finished runs: {sorted(str(c) for c in codes)}"
      + (f"   <-- NOT CHECKED against the others: {unchecked}, do not report together" if unchecked
         else "   (checked to give the same runs, see CODE_VERSIONS in exp/plan.py)" if len(codes) > 1 else ""))
    S["code_versions"] = sorted(str(c) for c in codes)
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(OUT, "tables.tex"), "w").write("\n".join(tex) + "\n")
    json.dump(S, open(os.path.join(OUT, "stats.json"), "w"), indent=1)
    print("\n".join(lines))


def write_paper_tables(S, col):
    """Table bodies that the manuscript reads with \input (exp/report/paper/*.tex).
    A cell whose runs have not finished is printed as an en dash, so the files are valid
    at any time and fill up as the queue advances."""
    D = os.path.join(OUT, "paper"); os.makedirs(D, exist_ok=True)
    dash = "--"
    # ---- all methods: 4 metrics x 3 datasets, mean over seeds, best bold, second underlined
    rows = []
    for m, name in ROWS:
        if m not in plan.methods("ml"):
            continue                                       # not in the paper's baseline set
        cells = []
        for ds in plan.DATA:
            for k in METRICS:
                e = S[ds]["methods"].get(m, {}).get(k)
                if not e:
                    cells.append(dash); continue
                v = round(100 * e["mean"], 2); t = f"{v:.2f}"; rank = col[(ds, k)].index(v)
                t = f"\\textbf{{{t}}}" if rank == 0 else f"\\underline{{{t}}}" if rank == 1 else t
                part = len(S[ds]["methods"][m]["seeds"]) < plan.methods(ds)[m]["seeds"]
                capped = any(S[ds]["methods"][m]["hit_epoch_cap"])
                mark = ("*" if part else "") + ("\\dagger" if capped else "")   # fewer seeds than planned / a run ended at the epoch cap
                cells.append(t + (f"\\rlap{{$^{{{mark}}}$}}" if mark else ""))
        rows.append(("\\midrule\n" if m == OURS else "") + f"{name:9s} & " + " & ".join(cells) + "\\\\")
    open(os.path.join(D, "tab_main.tex"), "w").write("\n".join(rows) + "\n")
    # ---- LightGCN against CGP
    rows = []
    lab = {"s_hr": "HR\\textsubscript{S}", "s_ndcg": "NDCG\\textsubscript{S}", "f_hr": "HR\\textsubscript{F}", "f_ndcg": "NDCG\\textsubscript{F}"}
    f = lambda e: dash if not e else pct(e["mean"]) + (f"$\\pm${pct(e['std'])}" if e["std"] is not None else "")
    for i, ds in enumerate(plan.DATA):
        ns = len(S[ds]["cgp_vs_lgn"].get("f_hr", {}).get("seeds", [])); nplan = plan.methods(ds)[OURS]["seeds"]
        note = "" if not ns else f" ({ns} seeds)" if ns == nplan else f" ({ns} of {nplan} seeds so far)"
        rows.append(("\\addlinespace\n" if i else "") + f"\\multicolumn{{5}}{{l}}{{\\emph{{{DS_NAME[ds]}}}" + note + "}\\\\")
        for k in METRICS:
            a = S[ds]["methods"].get("lgn", {}).get(k); b = S[ds]["methods"].get(OURS, {}).get(k); c = S[ds]["cgp_vs_lgn"].get(k)
            d = dash if not c else f"${100*c['diff']:+.2f}$ [${100*c['ci'][0]:+.2f}$, ${100*c['ci'][1]:+.2f}$]"
            pv = dash if not c else ("$<$0.001" if c["p"] < 0.001 else f"{c['p']:.3f}")
            rows.append(f"{lab[k]} & {f(a)} & {f(b)} & {d} & {pv}\\\\")
    open(os.path.join(D, "tab_effect.tex"), "w").write("\n".join(rows) + "\n")
    # ---- ablation on MovieLens-1M, seed 1: contrastive weight, depth, interaction encoder
    def cells_of(tag):
        st, r = plan.state(tag)
        if st != "ok":
            return [dash] * 4
        fr = r.get("test_fullrank") or {}
        return [pct(fr["hr10"]) if "hr10" in fr else dash, pct(fr["ndcg10"]) if "ndcg10" in fr else dash,
                pct(r["test"]["hr10"]), pct(r["test"]["ndcg10"])]
    def sel_tag(m, seed=1):
        c = plan.select("ml", m)
        return plan.tag_of("ml", m, c, seed) if isinstance(c, dict) else None
    def abl_tag(m):                                        # ablation runs exist only once their inherited values are known
        return plan.tag_of("ml", m, {}, plan.seeds_of("ml", m)[0]) if plan.inherited("ml", m) is not None else None
    M = plan.methods("ml"); rows = []; row = lambda label, tag: f"{label} & " + " & ".join(cells_of(tag) if tag else [dash] * 4) + "\\\\"
    # top: contrastive weight, the grid runs of seed 1 (lambda = 0 is the selected LightGCN run of that seed)
    rows.append(row("$\\lambda=0$ (LightGCN)", sel_tag("lgn")))
    for cfg in M[OURS]["grid"]:
        rows.append(row(f"$\\lambda={cfg['cl']:g}$", plan.tag_of("ml", OURS, cfg, 1) if plan.inherited("ml", OURS) is not None else None))
    rows.append("\\midrule")
    # middle and bottom: depth and interaction encoder, all with seed 2 (no run of that seed took part in a selection)
    for L in (1, 2, 3, 4):
        for m, name in (("lgn", "LightGCN"), (OURS, "CGP")):
            rows.append(row(f"{name}, $L={L}$", sel_tag(m, 2) if L == 3 else abl_tag(("cgp" if m == OURS else m) + f"L{L}")))
    rows.append("\\midrule")
    rows.append(row("CGP + vision transformer", abl_tag("vit")))
    open(os.path.join(D, "tab_ablation.tex"), "w").write("\n".join(rows) + "\n")
    rows = []
    def gow_tag(m, cfg):
        return plan.tag_of("gow", m, cfg, 1) if plan.inherited("gow", m) is not None else None
    def cells_gow(tag):
        st, r = plan.state(tag) if tag else ("pending", None)
        if st != "ok":
            return [dash] * 4
        fr = r.get("test_fullrank") or {}
        return [pct(fr["hr10"]) if "hr10" in fr else dash, pct(fr["ndcg10"]) if "ndcg10" in fr else dash, pct(r["test"]["hr10"]), pct(r["test"]["ndcg10"])]
    lg = plan.select("gow", "lgn")
    rows.append("LightGCN ($\\lambda=0$) & " + " & ".join(cells_gow(plan.tag_of("gow", "lgn", lg, 1) if isinstance(lg, dict) else None)) + "\\\\")
    for m, name in (("cgp", "pooled"), (OURS, "separate")):
        rows.append("\\midrule")
        for cfg in sorted(plan.methods("gow").get(m, {}).get("grid", []), key=lambda c: c["cl"]):
            rows.append(f"{name}, $\\lambda={cfg['cl']:g}$ & " + " & ".join(cells_gow(gow_tag(m, cfg))) + "\\\\")
    open(os.path.join(D, "tab_pool.tex"), "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
