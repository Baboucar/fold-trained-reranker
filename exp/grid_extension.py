#!/usr/bin/env python3
"""Extension of the trained baselines' grids at their edges.

The rule is in NOTES.md ("Trained baselines: extension of the grids at their edges", 18 December 2026) and was
written before any of these runs. In short: where the setting that exp/plan.py selected on validation has its
searched hyperparameter at the smallest or the largest value of the grid, values beyond that edge are added one at
a time (at most three). Each is trained once with seed 1 by run_exp.py, with exactly the arguments exp/plan.py gives
a grid point. A case continues while the newest value has a higher full-ranking validation HR@10 than every value
tried before. If the selection changes, the new setting gets the remaining seeds of the design. The test item
plays no part in any step.

    python exp/grid_extension.py --plan          the cases, the values of each, and what has been run
    python exp/grid_extension.py --run           run what the rule asks for, one job at a time (GPU)
    python exp/grid_extension.py --summary FILE  write the outcome as JSON
    python exp/grid_extension.py --check ds:m    train the selected grid point of a model again and compare it
                                                 with the stored run (a check of the set-up, in exp_ext_check/)

Files of the extension: exp_ext/results, exp_ext/logs, exp_ext/ckpts; the original grid stays untouched in exp/.
--run exits when nothing is left (it then writes exp_ext/DONE), after the current job when exp_ext/STOP exists, or
when something is wrong (exp_ext/HALTED holds the reason). It can be started again at any time: finished runs are
kept. A job that crashes is tried once more before it is marked failed, as in exp/worker.sh.
"""
import argparse, fcntl, json, math, os, shutil, subprocess, sys, time

EXP = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(EXP)
sys.path.insert(0, EXP)
import plan                                                # grids, selections, arguments and tags of the study

OUT = "exp_ext"                                            # folder of the extension's runs, next to exp/
HP = {"mf": "reg", "lgn": "reg", "neumf": "wd", "sgl": "cl", "simgcl": "cl", "xsimgcl": "cl"}   # searched in order by each grid
DATASETS = ("ml", "bty", "pin", "gow", "yelp")
MAX_ADDED = 3
# The cases listed in NOTES.md, in the order of the runs: (method, dataset, direction beyond the edge).
CASES = [("simgcl", "ml", "down"),
         ("xsimgcl", "ml", "up"), ("xsimgcl", "bty", "up"), ("xsimgcl", "pin", "up"), ("xsimgcl", "gow", "up"), ("xsimgcl", "yelp", "up"),
         ("simgcl", "bty", "down"), ("simgcl", "pin", "up"), ("simgcl", "yelp", "up"),
         ("lgn", "gow", "down"),
         ("neumf", "pin", "up"), ("neumf", "yelp", "up"),
         ("sgl", "bty", "down"), ("sgl", "pin", "down"), ("sgl", "gow", "down"), ("sgl", "yelp", "down"), ("sgl", "ml", "down")]
SAME_SETUP = ("torch", "device", "graph_product", "host")              # must agree with the original runs


def say(msg):
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def res_dir(out=OUT):
    return os.path.join(ROOT, out, "results")


def beyond(m, edge, direction):
    """The values added beyond an edge, nearest first: factors of ten for the L2 weight and the weight decay,
    the values 1, 2, 5 of each decade for the contrastive weight."""
    if HP[m] in ("reg", "wd"):
        f = 0.1 if direction == "down" else 10.0
        return [float(f"{edge * f ** k:.6g}") for k in range(1, MAX_ADDED + 1)]
    seq = sorted(float(f"{b}e{e}") for e in range(-8, 4) for b in (1, 2, 5))
    i = min(range(len(seq)), key=lambda j: abs(seq[j] - edge))
    assert math.isclose(seq[i], edge), f"{edge} is not a 1-2-5 value"
    return seq[i - MAX_ADDED:i][::-1] if direction == "down" else seq[i + 1:i + 1 + MAX_ADDED]


def derived_cases():
    """Cases read from the grid files: the selected value of the searched hyperparameter is the smallest or the
    largest of its grid. A smallest value of zero is the end of the range and no case."""
    out = []
    for ds in DATASETS:
        M = plan.methods(ds)
        for m, hp in HP.items():
            sel = plan.select(ds, m)
            assert isinstance(sel, dict), f"{ds} {m}: exp/plan.py has no selection ({sel})"
            vals = sorted({cfg[hp] for cfg in M[m]["grid"]})
            if len(vals) > 1 and sel[hp] == vals[0] and sel[hp] > 0:
                out.append((m, ds, "down"))
            elif len(vals) > 1 and sel[hp] == vals[-1]:
                out.append((m, ds, "up"))
    return out


def check_cases():
    d = derived_cases()
    assert sorted(d) == sorted(CASES) and len(set(CASES)) == len(CASES), \
        f"cases in the grid files differ from the list in NOTES.md: only in files {sorted(set(d) - set(CASES))}, only in list {sorted(set(CASES) - set(d))}"


def ext_state(tag, out=OUT):
    """('pending' | 'ok' | 'bad' | 'failed', result or None) of a run of the extension; as plan.state for the grid."""
    if os.path.exists(os.path.join(res_dir(out), tag + ".failed")):
        return "failed", None
    try:
        r = json.load(open(os.path.join(res_dir(out), tag + ".json")))
    except Exception:
        return "pending", None
    if not r.get("done"):
        return "pending", None
    return ("ok" if r.get("ok") else "bad"), r


def usable_val(st, r):
    """Validation HR@10 that counts for the rule: a completed run (also one that ended at its epoch cap), or a run
    stopped by the time limit, with the result it reached. A diverged or failed run has none."""
    if st == "ok" or (st == "bad" and r.get("status") == "time_limit" and (r.get("val_fullrank") or {}).get("hr10") is not None):
        return plan.val_of(r)
    return None


def walk(m, ds, direction):
    """Follow one case as far as the results on disk allow."""
    spec = plan.methods(ds)[m]; sel = plan.select(ds, m); hp = HP[m]
    orig = []
    for cfg in spec["grid"]:
        tag = plan.tag_of(ds, m, cfg, 1); st, r = plan.state(tag)
        orig.append(dict(cfg=cfg, tag=tag, state=st, val=plan.val_of(r) if st == "ok" else None))
    sel_val = next(o["val"] for o in orig if o["cfg"] == sel)
    best = max(o["val"] for o in orig if o["val"] is not None)
    assert sel_val == best, f"{ds} {m}: the selected grid point is not the best one"
    added = []; nxt = None; closed = None
    for v in beyond(m, sel[hp], direction):
        cfg = {**sel, hp: v}; tag = plan.tag_of(ds, m, cfg, 1); st, r = ext_state(tag)
        if st == "pending":
            nxt = dict(cfg=cfg, tag=tag, seed=1); break
        val = usable_val(st, r) if r else None
        added.append(dict(cfg=cfg, tag=tag, state=st, val=val, status=(r or {}).get("status"),
                          hit_epoch_cap=bool((r or {}).get("hit_epoch_cap")), minutes=(r or {}).get("minutes"),
                          epochs_run=(r or {}).get("epochs_run"), best_ep_full=(r or {}).get("best_ep_full"),
                          higher=bool(val is not None and val > best)))
        if not added[-1]["higher"]:
            closed = "the newest value is not higher than the best before it"; break
        best = val
    else:
        closed = f"{MAX_ADDED} values added and the best one is still at the edge"
    new = dict(cfg=sel, val=sel_val, added=False)          # selection over grid and added values; a tie keeps the earlier one
    for a in added:
        if a["val"] is not None and a["val"] > new["val"]:
            new = dict(cfg=a["cfg"], val=a["val"], added=True)
    seeds = plan.seeds_of(ds, m)
    new["tags"] = [plan.tag_of(ds, m, new["cfg"], s) for s in seeds]
    return dict(m=m, ds=ds, direction=direction, hp=hp, sel=sel, sel_val=sel_val, sel_tags=[plan.tag_of(ds, m, sel, s) for s in seeds],
                orig=orig, added=added, next=nxt, closed=closed, new=new, seeds=seeds)


def seed_jobs(w):
    """Runs with the remaining seeds of the design, once a case is closed with a changed selection."""
    if w["closed"] is None or not w["new"]["added"]:
        return []
    return [dict(cfg=w["new"]["cfg"], tag=plan.tag_of(w["ds"], w["m"], w["new"]["cfg"], s), seed=s) for s in w["seeds"][1:]]


def next_job():
    W = [walk(*c) for c in CASES]
    for w in W:                                            # the search of every case first, in the order of CASES
        if w["next"]:
            return w, w["next"], "search"
    for w in W:                                            # then the seeds of changed selections
        for j in seed_jobs(w):
            if ext_state(j["tag"])[0] == "pending":
                return w, j, "seed"
    return None


def cascade_needed():
    """Rule 7: another L2 weight selected for LightGCN, more than two standard errors above the original selection."""
    out = []
    for m, ds, direction in CASES:
        if m != "lgn":
            continue
        w = walk(m, ds, direction)
        if w["closed"] and w["new"]["added"]:
            n = plan.state(w["sel_tags"][0])[1]["data"]["n_val"]; p = w["sel_val"]
            se = math.sqrt(p * (1 - p) / n)
            if w["new"]["val"] - p > 2 * se:
                out.append(f"{ds}: LightGCN validation HR@10 {p:.4f} -> {w['new']['val']:.4f} (2 SE = {2 * se:.4f}) with "
                           f"L2 weight {w['new']['cfg']['reg']:g}")
    return out


def run_once(ds, m, cfg, seed, tag, out):
    args = plan.args_of(ds, m, cfg, seed)                  # the same line exp/plan.py writes to the queue for a grid point
    cmd = [sys.executable, "run_exp.py", "--tag", tag, "--out", out] + args.split()
    os.makedirs(os.path.join(ROOT, out, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, out, "logs", tag + ".log"), "w") as f:
        return subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT), args


def setup_diff(r, ref):
    """Differences in machine, library and code between a new run and a run of the original grid. The code may be
    any of the versions that exp/plan.py lists as checked to give the same outputs."""
    d = [f"{k}: {r.get(k)} (original runs: {ref.get(k)})" for k in SAME_SETUP if r.get(k) != ref.get(k)]
    if r.get("code") not in plan.CODE_VERSIONS:
        d.append(f"code: {r.get('code')} is not a checked version (original run: {ref.get('code')})")
    return d


def arg_diff(r, ref, allowed):
    """Arguments of a new run that differ from those stored with a run of the original grid."""
    a, b = r.get("args") or {}, ref.get("args") or {}
    return [f"{k}: {a.get(k)} (original: {b.get(k)})" for k in sorted(set(a) | set(b)) if k not in allowed and a.get(k) != b.get(k)]


def halt(reason):
    say("HALT: " + reason)
    with open(os.path.join(ROOT, OUT, "HALTED"), "w") as f:
        f.write(f"{time.strftime('%F %T')} {reason}\n")
    return 1


def run():
    os.makedirs(res_dir(), exist_ok=True)
    locks = []
    for path, mode, what in ((os.path.join(ROOT, OUT, ".lock"), "w", "another grid_extension.py"),
                             (os.path.join(EXP, ".worker.lock"), "a", "the worker of the study (exp/worker.sh)")):
        lk = open(path, mode)
        for attempt in range(5):
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB); break
            except OSError:
                time.sleep(2)
        else:
            say(f"{what} is running, exiting"); return 0
        locks.append(lk)
    for f in ("HALTED", "DONE"):
        if os.path.exists(os.path.join(ROOT, OUT, f)):
            os.remove(os.path.join(ROOT, OUT, f))
    check_cases()
    say(f"extension started: {len(CASES)} cases, at most {MAX_ADDED} added values each; python {sys.executable}")
    fails = 0
    while True:
        if os.path.exists(os.path.join(ROOT, OUT, "STOP")):
            say("exp_ext/STOP found, exiting"); return 0
        nj = next_job()
        if nj is None:
            break
        w, job, phase = nj; tag = job["tag"]; ds, m = w["ds"], w["m"]
        before = max([w["sel_val"]] + [x["val"] for x in w["added"] if x["val"] is not None])   # best validation HR@10 so far
        if subprocess.call([sys.executable, "-c", "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"]) != 0:
            return halt(f"no CUDA device before {tag} (run_exp.py would train on the CPU)")
        say(f"START {tag} ({phase}; {m} on {ds}, {w['hp']} {job['cfg'][w['hp']]:g}, seed {job['seed']})")
        rc, args = run_once(ds, m, job["cfg"], job["seed"], tag, OUT)
        st, r = ext_state(tag); retry = os.path.join(res_dir(), tag + ".retry")
        if st == "pending":                                # crashed: once more, then failed (as exp/worker.sh)
            log = os.path.join(ROOT, OUT, "logs", tag + ".log")
            last = (open(log).read().strip().splitlines() or [""])[-1][:300] if os.path.exists(log) else ""
            if not os.path.exists(retry):
                say(f"CRASH {tag} (exit {rc}), will try once more: {last}")
                open(retry, "w").write(f"exit {rc} at {time.strftime('%F %T')}\n")
                shutil.copy(log, log[:-4] + ".attempt1.log"); time.sleep(30)
            else:
                say(f"FAILED {tag} (exit {rc}): {last}")
                open(os.path.join(res_dir(), tag + ".failed"), "w").write(f"exit {rc} at {time.strftime('%F %T')}\n")
                os.remove(retry); fails += 1
                if fails >= 2:
                    return halt("two jobs in a row failed twice (GPU, disk or data problem?)")
            continue
        fails = 0
        if os.path.exists(retry):
            os.remove(retry)
        ref = plan.state(w["sel_tags"][0])[1]              # the selected run of the original grid, seed 1
        bad = setup_diff(r, ref)
        if bad:
            return halt(f"{tag} was not run with the set-up of the original grid: " + "; ".join(bad))
        diff = arg_diff(r, ref, allowed={"tag", "out", "seed", w["hp"]})
        v = usable_val(st, r)
        if v is not None:
            say(f"DONE  {tag}: validation HR@10 (full ranking) {100 * v:.2f}, best epoch {r.get('best_ep_full')}, "
                f"{r.get('epochs_run')} epochs, {r.get('minutes', 0):.0f} min, stop {r.get('stop_reason')}"
                + (", EPOCH CAP" if r.get("hit_epoch_cap") else ""))
        else:
            say(f"DONE  {tag}: not usable, status {r.get('status')}")
        if diff:
            say(f"      arguments that differ from the selected run of the original grid, besides {w['hp']}: " + "; ".join(diff))
        if phase == "search":
            w2 = walk(m, ds, w["direction"])
            say(f"      {m} on {ds}: best before this run {100 * before:.2f}; "
                + (f"case closed ({w2['closed']}), selection " + (f"changes to {w2['hp']} {w2['new']['cfg'][w2['hp']]:g}" if w2["new"]["added"] else "unchanged")
                   if w2["closed"] else "higher, the case continues"))
    summary(os.path.join(ROOT, OUT, "summary.json"))
    casc = cascade_needed()
    if casc:
        return halt("rule 7 applies, the grids of SGL, SimGCL and XSimGCL must be run again with the new L2 weight: " + "; ".join(casc))
    with open(os.path.join(ROOT, OUT, "DONE"), "w") as f:
        f.write(time.strftime("%F %T") + "\n")
    say("nothing left to do, exiting"); return 0


def describe(w, out=print):
    hp = w["hp"]
    out(f"{w['m']} on {w['ds']}: {hp} selected {w['sel'][hp]:g} (validation HR@10 {100 * w['sel_val']:.2f}), extension {w['direction']}")
    out("   grid:  " + " | ".join(f"{plan.key_of(o['cfg'])}: " + (f"{100 * o['val']:.2f}" if o["val"] is not None else o["state"]) for o in w["orig"]))
    vals = beyond(w["m"], w["sel"][hp], w["direction"])
    txt = []
    for i, v in enumerate(vals):
        if i < len(w["added"]):
            a = w["added"][i]
            txt.append(f"{v:g}: " + (f"{100 * a['val']:.2f}" + (" (epoch cap)" if a["hit_epoch_cap"] else "") if a["val"] is not None
                                     else f"{a['state']}/{a['status']}"))
        elif w["next"] and w["next"]["cfg"][hp] == v:
            txt.append(f"{v:g}: to run")
        else:
            txt.append(f"{v:g}: " + ("not needed" if w["closed"] else "later"))
    out("   added: " + " | ".join(txt))
    if w["closed"]:
        sj = seed_jobs(w); st = [ext_state(j["tag"])[0] for j in sj]
        out(f"   closed: {w['closed']}; selection " + (f"changes to {plan.key_of(w['new']['cfg'])} ({100 * w['new']['val']:.2f})"
            + (f"; seeds {[j['seed'] for j in sj]}: {st}" if sj else "; no further seed in the design") if w["new"]["added"] else "unchanged"))


def summary(path):
    S = []
    for c in CASES:
        w = walk(*c)
        S.append(dict(method=w["m"], dataset=w["ds"], direction=w["direction"], hyperparameter=w["hp"],
                      original=dict(cfg=w["sel"], val_fullrank_hr10=w["sel_val"], tags=w["sel_tags"]),
                      grid=[dict(cfg=o["cfg"], tag=o["tag"], val_fullrank_hr10=o["val"]) for o in w["orig"]],
                      added=[dict(cfg=a["cfg"], tag=a["tag"], state=a["state"], status=a["status"], val_fullrank_hr10=a["val"],
                                  higher=a["higher"], hit_epoch_cap=a["hit_epoch_cap"], minutes=a["minutes"],
                                  epochs_run=a["epochs_run"], best_ep_full=a["best_ep_full"]) for a in w["added"]],
                      open=w["closed"] is None, closed=w["closed"],
                      selection=dict(cfg=w["new"]["cfg"], val_fullrank_hr10=w["new"]["val"], changed=w["new"]["added"], tags=w["new"]["tags"],
                                     seeds_done=[t for t in w["new"]["tags"] if (ext_state(t)[0] == "ok" if w["new"]["added"] else plan.state(t)[0] == "ok")])))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(rule="NOTES.md, 18 December 2026", max_added=MAX_ADDED, written=time.strftime("%F %T"), cases=S), f, indent=1)
    os.replace(tmp, path)


def check(spec):
    """Train the selected grid point of one model again (seed 1) and compare with the stored run of the grid."""
    ds, m = spec.split(":"); sel = plan.select(ds, m); tag = plan.tag_of(ds, m, sel, 1); out = "exp_ext_check"
    st0, ref = plan.state(tag); assert st0 == "ok", f"{tag}: no finished run in exp/results"
    for ext in (".json", ".npz"):
        f = os.path.join(res_dir(out), tag + ext)
        if os.path.exists(f):
            os.remove(f)
    t = time.time(); rc, args = run_once(ds, m, sel, 1, tag, out); st, r = ext_state(tag, out)
    print(f"{tag}: exit {rc}, state {st}, {(time.time() - t) / 60:.1f} min\narguments: {args}")
    if st != "ok":
        return 1
    for k in ("val_fullrank", "test_fullrank", "val", "test"):
        a, b = r.get(k) or {}, ref.get(k) or {}
        print(f"  {k:14s} " + ", ".join(f"{x} {a.get(x)} (stored {b.get(x)})" + ("" if a.get(x) == b.get(x) else " DIFFERS") for x in ("hr10", "ndcg10")))
    for k in ("epochs_run", "best_ep", "best_ep_full", "status", "stop_reason") + SAME_SETUP:
        print(f"  {k:14s} {r.get(k)} (stored {ref.get(k)})" + ("" if r.get(k) == ref.get(k) else " DIFFERS"))
    d = arg_diff(r, ref, allowed={"out"})
    print("  arguments: " + ("identical except --out" if not d else "DIFFER: " + "; ".join(d)))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--summary"); ap.add_argument("--check")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(check(a.check))
    if a.run:
        raise SystemExit(run())
    check_cases()
    if a.summary:
        summary(a.summary); print("written", a.summary)
    if a.plan or not a.summary:
        for c in CASES:
            describe(walk(*c))
        nj = next_job()
        print("next job: " + (f"{nj[1]['tag']} ({nj[2]})" if nj else "none, the extension is complete"))
        for line in cascade_needed():
            print("RULE 7 APPLIES: " + line)
