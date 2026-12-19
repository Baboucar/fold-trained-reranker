#!/usr/bin/env python3
"""Checks every run of the extension of the grids against the selected run of the original grid.

The rule of the extension (NOTES.md, 18 December 2026) says that an added value is trained by run_exp.py with
exactly the arguments exp/plan.py gives a grid point. This script reads the result files and checks, for each run
in exp_ext/results, against the selected run of the same model and dataset in exp/results (seed 1):

  1. the tag is one the rule can produce: an added value beyond the edge of a case, with a seed of the design;
  2. the stored arguments are the ones exp/plan.py gives for that value and seed;
  3. the machine, the device, the version of PyTorch and the graph product are the same, and the version of the
     code is one of those that exp/plan.py lists as checked to give the same outputs;
  4. the data are the same (sizes and the checksum of the validation items) and so is the protocol;
  5. the stored arguments differ from those of the original run only in the searched hyperparameter, the seed, the
     tag and the output folder. Two kinds of further difference are reported and accepted: an option that a later
     version of the code added and that is at its default, and the upper limits of epochs and minutes, when
     neither of the two runs reached a limit;
  6. the run is finished, no batch was non-finite, and the result did not change when the stored network was
     loaded again;
  7. the file with the results per user holds the same users as the original run, and its full-ranking ranks give
     the HR@10 and NDCG@10 that the .json file reports.

    python exp/check_extension_runs.py                 the runs in exp_ext/results
    python exp/check_extension_runs.py --dir FOLDER    result files in another folder

It prints one line per run and ends with exit code 1 if a check fails. No model is trained.
"""
import argparse, glob, json, math, os, re, sys

import numpy as np

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import plan
import grid_extension as GE

LIMITS = ("epochs", "max_minutes")                         # upper limits of a run: no effect unless one is reached
LATER_OPTIONS = {"cl_sep": 0, "dev": ""}                   # options added by later versions of the code, with their defaults


def same(a, b):
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0)
    except (TypeError, ValueError):
        return str(a) == str(b)


def plan_args(line):
    """'--name value --flag ...' -> {name: value or True}"""
    out = {}; tok = line.split(); i = 0
    while i < len(tok):
        assert tok[i].startswith("--"), line
        if i + 1 < len(tok) and not tok[i + 1].startswith("--"):
            out[tok[i][2:]] = tok[i + 1]; i += 2
        else:
            out[tok[i][2:]] = True; i += 1
    return out


def reached_limit(r):
    a = r.get("args") or {}
    return bool(r.get("stop_reason") != "early_stop" or r.get("hit_epoch_cap") or r.get("epochs_run", 0) >= a.get("epochs", 0)
                or (a.get("max_minutes") and r.get("minutes", 0) >= a["max_minutes"]))


def check_run(path):
    """(state, problems, notes) of one result file; state is 'unfinished', 'ok' or 'bad'."""
    tag = os.path.basename(path)[:-5]; bad = []; notes = []
    r = json.load(open(path))
    if not r.get("done"):
        return "unfinished", [], ["the run has not ended"]
    ds, m = tag.split("_")[:2]
    case = [c for c in GE.CASES if c[0] == m and c[1] == ds]
    if not case:
        return "bad", [f"{m} on {ds} is not a case of the rule"], []
    direction = case[0][2]; hp = GE.HP[m]; sel = plan.select(ds, m)
    known = {plan.tag_of(ds, m, {**sel, hp: v}, s): ({**sel, hp: v}, s)
             for v in GE.beyond(m, sel[hp], direction) for s in plan.seeds_of(ds, m)}
    if tag not in known:                                                              # 1
        return "bad", ["the tag is not an added value of the rule with a seed of the design"], []
    cfg, seed = known[tag]
    a = r.get("args") or {}
    for k, v in plan_args(plan.args_of(ds, m, cfg, seed)).items():                    # 2
        if not (a.get(k) is True if v is True else same(a.get(k), v)):
            bad.append(f"argument {k}: {a.get(k)} (exp/plan.py gives {v})")
    st, ref = plan.state(plan.tag_of(ds, m, sel, 1))
    if st != "ok":
        return "bad", bad + ["the selected run of the original grid has no finished result"], []
    bad += GE.setup_diff(r, ref)                                                      # 3
    if r.get("code") != ref.get("code"):
        notes.append(f"code {r.get('code')}, original run {ref.get('code')} (both checked versions)")
    if r.get("data") != ref.get("data"):                                              # 4
        bad.append("the data differ from those of the original run")
    if r.get("protocol") != ref.get("protocol"):
        bad.append("the protocol differs from that of the original run")
    b = ref.get("args") or {}                                                         # 5
    for k in sorted(set(a) | set(b)):
        if k in ("tag", "out", "seed", hp) or a.get(k) == b.get(k):
            continue
        if k in LATER_OPTIONS and k not in b and a[k] == LATER_OPTIONS[k]:
            notes.append(f"--{k} is an option of a later version of the code, at its default")
        elif k in LIMITS and not reached_limit(r) and not reached_limit(ref):
            notes.append(f"limit {k} {a.get(k):g} (original run {b.get(k):g}); neither run reached a limit "
                         f"({r['epochs_run']} and {ref['epochs_run']} epochs, {r['minutes']:.0f} and {ref['minutes']:.0f} minutes)")
        else:
            bad.append(f"argument {k}: {a.get(k)} (original run: {b.get(k)})")
    if not r.get("ok"):                                                               # 6
        notes.append(f"status {r.get('status')}: no usable result" if GE.usable_val("bad", r) is None
                     else f"status {r.get('status')}: counts with the result it reached")
    if r.get("hit_epoch_cap"):
        notes.append("ended at its upper limit of epochs")
    if r.get("non_finite_batches"):
        bad.append(f"{r['non_finite_batches']} non-finite batches")
    if r.get("ok") and abs(r.get("reload_diff_hr") or 0.0) > 1e-9:
        bad.append(f"the result changed by {r['reload_diff_hr']} when the stored network was loaded again")
    npz = path[:-5] + ".npz"                                                          # 7
    if r.get("ok"):
        if not os.path.exists(npz):
            bad.append("no file with the results per user")
        else:
            z = np.load(npz); z0 = np.load(os.path.join(plan.RES, plan.tag_of(ds, m, sel, 1) + ".npz"))
            rk = z["rank_full"].astype(np.float64)
            if not np.array_equal(z["users"], z0["users"]) or len(rk) != r["data"]["n_test"]:
                bad.append("the users are not those of the original run")
            if not np.isfinite(rk).all():
                bad.append("a full-ranking rank is not finite")
            hr = float((rk < 10).mean()); nd = float(np.where(rk < 10, 1.0 / np.log2(rk + 2.0), 0.0).mean())
            if abs(hr - r["test_fullrank"]["hr10"]) > 1e-9 or abs(nd - r["test_fullrank"]["ndcg10"]) > 1e-6:
                bad.append(f"the ranks per user give HR@10 {hr:.6f} and NDCG@10 {nd:.6f}, the .json file "
                           f"{r['test_fullrank']['hr10']:.6f} and {r['test_fullrank']['ndcg10']:.6f}")
    return ("bad" if bad else "ok"), bad, notes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=GE.res_dir())
    a = ap.parse_args()
    GE.check_cases()
    files = sorted(glob.glob(os.path.join(a.dir, "*.json")),
                   key=lambda f: (re.sub(r"^[a-z0-9]+_", "", os.path.basename(f)).split("_")[0], os.path.basename(f)))
    count = {"ok": 0, "bad": 0, "unfinished": 0}; noted = 0
    for f in files:
        st, bad, notes = check_run(f); count[st] += 1; noted += bool(notes) and st == "ok"
        print(f"{'FAIL' if st == 'bad' else 'ok  ' if st == 'ok' else '... '} {os.path.basename(f)[:-5]}")
        for x in bad:
            print(f"       PROBLEM: {x}")
        for x in notes:
            print(f"       note: {x}")
    print(f"\n{len(files)} result files: {count['ok']} passed every check ({noted} of them with a note), "
          f"{count['bad']} failed, {count['unfinished']} unfinished")
    raise SystemExit(1 if count["bad"] else 0)
