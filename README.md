# Fold-trained re-ranking of a linear recommender: code, data and results

Code, data splits and result files of the study *"Fold-trained re-ranking of a linear recommender for
top-k collaborative filtering"*.

The study adds a small network, the fold-trained re-ranker (FTR), to the linear recommender EASE:

1. EASE is fitted on the training interactions and gives every user a shortlist of its 50 best items.
2. A small network re-orders this shortlist from six features of each item. Three copies of the network
   are trained from different starting values, and their outputs are averaged.
3. The network is trained on five folds. Each fold removes one training item per user (a different one in
   each fold) and refits EASE without these items. A shortlist of the refitted model is used for training
   only if it contains the removed item, which is then its label. No validation or test item is used to fit
   anything.

The design of the re-ranker was developed on the validation data. It was fixed before the re-ranker was run
on any test set. After that, each test set was read once for EASE and EASE + FTR. The runs of the trained baselines print
test values (see "Notes"). No choice in the design of FTR or of the baselines was based on these values.

In the code, the file names and the logs, the re-ranker is called the "head".

## Main result

Test sets, full ranking, in percent. EASE + FTR is the mean over five runs with fold seeds 0 to 4. On
Gowalla and Pinterest-20 the fold seed draws the items that the folds remove. On MovieLens-1M it only
orders training items with equal timestamps. The starting values of the networks are the same in every run.

| Dataset      | Metric  | EASE  | EASE + FTR | Gain (95% interval)       | p       |
|--------------|---------|-------|------------|---------------------------|---------|
| MovieLens-1M | HR@10   | 10.73 | 11.49      | +0.76 (+0.19 to +1.35)    | 0.010   |
| MovieLens-1M | NDCG@10 | 5.36  | 5.91       | +0.55 (+0.24 to +0.87)    | < 0.001 |
| Pinterest-20 | HR@10   | 7.80  | 7.88       | +0.08 (-0.02 to +0.19)    | 0.110   |
| Pinterest-20 | NDCG@10 | 3.967 | 4.007      | +0.040 (-0.004 to +0.085) | 0.075   |
| Gowalla      | HR@10   | 18.37 | 19.47      | +1.11 (+0.88 to +1.33)    | < 0.001 |
| Gowalla      | NDCG@10 | 10.92 | 11.51      | +0.59 (+0.48 to +0.70)    | < 0.001 |

- HR@10 is the share of users whose held-out item is among the 10 best items. NDCG@10 also gives weight to
  the position of the item in these 10.
- Full ranking: the held-out item is ranked among all items that the user has not interacted with in the
  training or validation data.
  Sampled setting: it is ranked against 99 sampled items only.
- Gain: mean difference per user, with a 95% bootstrap interval over users. p: paired randomization test,
  not adjusted. With the Holm correction over the three datasets, p for HR@10 is 0.020 on MovieLens-1M,
  0.110 on Pinterest-20 and below 0.001 on Gowalla.

In the full ranking, the re-ranker raises HR@10 and NDCG@10 of EASE on Gowalla and MovieLens-1M, by about
one point or less. On Pinterest-20 the change is small and not significant. In the sampled setting the
re-ranker changes almost nothing. In that setting, on Pinterest-20 and Gowalla, most baselines have a much
higher HR@10 than EASE (Gowalla: 91.10 to 95.42 against 79.38). On MovieLens-1M, EASE has a higher sampled HR@10 than all baselines.
One reason is that the only hyper-parameter of EASE was chosen for the full ranking.
The values of all methods, including the baselines MF, NeuMF, LightGCN, SGL, SimGCL, XSimGCL and GF-CF, are
in `tables/numbers.txt`. For each method the four numbers there are HR@10 and NDCG@10 in the full ranking,
then HR@10 and NDCG@10 in the sampled setting.

## Layout

```
run_exp.py             Trainer and evaluator of the trained baselines (MF, NeuMF, LightGCN, SGL, SimGCL, XSimGCL).
graphvit_model.py      Data readers and the LightGCN model class used by run_exp.py.
graph_baselines.py     SGL encoder and losses used by run_exp.py.
baselines.py           NeuMF used by run_exp.py.
graph_filter.py        Full-ranking evaluation helper, and the co-occurrence graph filter of the development phase.
cgp_dev.py             Model variants of the development phase (not reported in the paper).
make_loo_split.py      Builds the Gowalla leave-one-out split from data/gowalla_raw.
make_tables.py         Builds the three tables of the main text, and the numbers quoted from them, from the saved result files.
requirements.txt       numpy, scipy, torch.

exp/ease.py                EASE, with the grid of its only hyper-parameter (lambda) on the validation data.
exp/gfcf.py                GF-CF with its released settings.
exp/fold_head.py           The re-ranking network, the scaling of its inputs, its training step and the evaluation.
exp/ease_head.py           Shortlists and features of EASE, and the training on folds. Run alone: EASE + FTR on the validation data.
exp/ease_head_final.py     Final run of the frozen model: validation and test, five fold seeds.
exp/ease_head_ablate.py    Ablations on the validation data.
exp/pop_breakdown.py       Validation accuracy by popularity of the held-out item.
exp/ease_temporal_head.py  Check of the fold rule on the MovieLens-1M training data.
exp/ease_order_head.py     Checks on the training data that were made after the test runs.
exp/tie_demo.py            Shows that a top-k rule on tied scores depends on the device and the library.
exp/data_checks.py         Counts on the data files that the paper quotes.
exp/plan.py                Plan of the GPU study: hyper-parameter grids, seeds and the selection rule.
exp/worker.sh              Runs the jobs of exp/queue.txt one at a time.
exp/aggregate.py           Statistics of the GPU study (writes exp/report).
exp/queue.txt              The job list of the final plan, with the arguments of its 132 runs.
exp/plan_history.txt       One line for every change of the plan, with the number of runs finished at that time.
exp/dev_queue.txt          Job lines of the twelve development runs (read by exp/plan.py).
exp/dev_report.py          Prints the validation results of the development runs.
exp/fuse_scan.py           Development tool: a trained encoder added to the graph filter. It needs a model
                           checkpoint written by run_exp.py; checkpoints are not published.
exp/results/               One .json (settings, history, metrics) and one .npz (per-user test outcomes) per run.
exp/logs/                  The printed output of every run, and worker.out, the log of the worker.
exp/report/                stats.json, summary.txt and plan_report.txt of the GPU study.
exp/old_versions/          Earlier versions of run_exp.py, cgp_dev.py and graph_filter.py (see "Code versions").

results/final/         Final test runs: EASE and EASE + FTR (.npz with per-user ranks, .log), GF-CF (.log).
results/ablation/      Ablations and popularity breakdown (validation only).
results/selection/     Lambda grids of EASE, and EASE + FTR on the Gowalla validation data.
results/checks/        Checks on the training data (fold rule, row order, lambda on the latest item), tie
                       demonstration and data counts.
results/development/   Logs of the development phase (designs that were tried and dropped).
tables/numbers.txt     The numbers of the three tables and the numbers of the text that derive from them,
                       written by make_tables.py.

data/                  The three datasets in the leave-one-out format of He et al. (2017), with the validation splits.
```

"GPU study" means all runs of `run_exp.py`: the trained baselines and the development runs (see "Notes").

## Requirements

Python 3.10 or later with `numpy`, `scipy` and `torch`. The runs of the paper used PyTorch 2.5.1 and
PyTorch 2.11.0.

- EASE, FTR, GF-CF and all checks run on the CPU. EASE on Gowalla needs about 6.7 GB for its item-to-item
  matrix (its log prints 6.3, counted in units of 2^30 bytes). The Gowalla runs were made on a laptop with
  15 GB of memory.
- The trained baselines were run on one laptop GPU with 6 GB of memory.

All commands below are started from the repository folder.

## Data

| Files | Content |
|-------|---------|
| `data/ml-1m.*`, `data/pinterest-20.*` | Leave-one-out files released with NCF (He et al., 2017): `train.rating`, `test.rating`, `test.negative`. |
| `data/gowalla.*` | Leave-one-out split of Gowalla in the same format, made by `make_loo_split.py` with seed 2026. |
| `data/gowalla_raw/` | The interaction lists of Gowalla released with LightGCN, the input of `make_loo_split.py`. |
| `data/<name>.val2026.npz` | Validation split: one training item per user with 99 negatives. |

The validation split is the same for every method and every run. `run_exp.py` draws it again with seed 2026
on every run and stops if it differs from the file. Every model is fitted on the training data without the
validation item, and it is not fitted again for the test.

The Gowalla split is rebuilt with:

```
python make_loo_split.py --train data/gowalla_raw/train.txt --test data/gowalla_raw/test.txt --out data/gowalla
```

`python exp/data_checks.py` prints the counts that the paper quotes (users, items, interactions, repeated
rows of the Pinterest-20 training file, users whose held-out item is also among its own 99 negatives in
the test files, and the MovieLens-1M users for whom the fold seed matters). Its output is in `results/checks/data_checks.txt`.

## How to repeat the runs

Replace `<name>` by `ml-1m`, `pinterest-20` or `gowalla`. The value of lambda is 1000 for MovieLens-1M,
300 for Pinterest-20 and 30 for Gowalla.

The `.log` files in `results/final`, `results/ablation` and `results/checks`, and the `ease_val_grid` logs,
are the printed output of the commands below. The first three lines of `final_ease_head_gowalla.log` come
from `python exp/ease_head_final.py data/gowalla 30 --selfcheck`, which checks that the test items cannot
reach the shortlists, the features or the scores, and prints no metric.

`results/selection/ease_head_val_gowalla.log` is the output of `exp/ease_head.py` (EASE + FTR on the Gowalla
validation data, lambda 30), which also wrote the `.npz` next to it with `--save`. The logs in
`results/development/` come from `exp/fuse_scan.py`, from `exp/fold_head.py` (`filter_head_ml-1m.log`) and
from an analysis script of the development phase that is not included (`filter_head_gowalla.log`). The first
line of that log (filter 18.20, re-ranker 19.26) is repeated by
`python exp/fold_head.py data/gowalla --filter 0.5,1.0,0.25,-0.5,200` (15 to 30 minutes on the CPU; with
PyTorch 2.11 the re-ranker gives 19.27). The filter settings were chosen on the Gowalla validation data
during development; that search was not kept.

The final runs, the ablations and the popularity breakdown below write over the published files of
`results/`. To keep them, run `mkdir rerun` and give a file in that folder after `--out` (for example
`--out rerun/final_ease_head_ml-1m.npz`). These scripts do not create the folder. `make_tables.py` also
writes `tables/numbers.txt` again, and `exp/aggregate.py` writes `exp/report/stats.json` and
`exp/report/summary.txt` again. `git checkout -- results tables exp/report` restores the published files.

**Tables from the saved files (about two minutes).**

```
python make_tables.py
```

It reads `exp/report/stats.json`, `results/final/` and `results/ablation/`, and writes `tables/numbers.txt`
again, with the LaTeX rows of the three tables next to it. No model is trained. The other numbers of the paper
are in the files listed under "Where each result comes from".

**EASE: choice of lambda on the validation data.**

```
python exp/ease.py data/<name>
```

**GF-CF.**

```
python exp/gfcf.py data/<name> --test
```

**Final runs of EASE and EASE + FTR (validation and test, five fold seeds).**

```
python exp/ease_head_final.py data/ml-1m 1000 --out results/final/final_ease_head_ml-1m.npz --recent
python exp/ease_head_final.py data/pinterest-20 300 --out results/final/final_ease_head_pinterest-20.npz
python exp/ease_head_final.py data/gowalla 30 --out results/final/final_ease_head_gowalla.npz
```

`--recent` makes the folds remove the most recent training items of a user. It is used for MovieLens-1M,
where the test item is the latest interaction of the user. One training of the re-ranker took about
1 minute on MovieLens-1M, 7 minutes on Pinterest-20 and 23 minutes on Gowalla. With five fold seeds, a whole
command took about 6 minutes, 36 minutes and 2 hours.

**Ablations and popularity breakdown (validation only).**

```
python exp/ease_head_ablate.py data/<name> <lambda> --out results/ablation/ablate_<name>.json
python exp/ease_head_ablate.py data/<name> <lambda> --out results/ablation/ablate_extra_<name>.json --extra
python exp/pop_breakdown.py data/<name> results/final/final_ease_head_<name>.npz --out results/ablation/pop_breakdown_<name>.json
```

**Checks on the training data.** Each check was run twice, with split seed 99 and with split seed 7. The
split seed is the number after lambda.

```
python exp/ease_temporal_head.py data/ml-1m 1000 99
python exp/ease_order_head.py data/pinterest-20 300 99 --order rows
python exp/ease_order_head.py data/ml-1m 1000 99 --order time --lams 10,30,100,300,1000,3000
```

**Tie demonstration.**

```
python exp/tie_demo.py
```

**Trained baselines (GPU).** `exp/plan.py` holds the grid of every method. Every grid point is trained
once with seed 1. The grid point with the highest full-ranking validation HR@10 is kept and trained with the
other seeds. The test set plays no part in this choice. LightGCN has seeds 1 to 5 on MovieLens-1M and 1 to 3
on the other two datasets. The other methods have seeds 1 to 3 on MovieLens-1M and seed 1 on the other two
datasets.

```
python exp/plan.py --report        # what was run and what was selected (saved as exp/report/plan_report.txt)
python exp/aggregate.py            # statistics of the selected runs, written to exp/report (5 to 30 minutes)
bash exp/worker.sh                 # runs the jobs of exp/queue.txt that have no result file yet
```

One run can be repeated by hand with the arguments of its line in `exp/queue.txt`:

```
python run_exp.py --tag <tag> --out rerun <arguments>
```

`run_exp.py` creates the folder given after `--out` if needed, and first deletes the files of the same tag in
its subfolders `results/` and `ckpts/`. With `--out exp` it would delete the published files of that run. The 91 baseline runs took about 59 hours on
the GPU. `make_tables.py` and `exp/aggregate.py` also write LaTeX rows (`.tex` files), which are not kept in
the repository.

With the result files of this repository in place, the worker finds nothing left to do. `exp/worker.sh`
needs Linux (it uses `flock`) and a CUDA device. Without `flock` it stops with a message that says so.

## Where each result comes from

| Result in the paper | Files |
|---------------------|-------|
| EASE with and without FTR on the test sets (gains, intervals, p-values), and the rows EASE and EASE + FTR of the test table | `results/final/final_ease_head_<name>.npz` |
| Test table, row GF-CF | `results/final/gfcf_test_<name>.log` |
| Test table, rows MF, NeuMF, LightGCN, SGL, SimGCL, XSimGCL | `exp/results/*.json` and `*.npz`, summarized in `exp/report/stats.json` |
| Ablation table | `results/ablation/ablate_<name>.json`, `ablate_extra_<name>.json` |
| Popularity breakdown | `results/ablation/pop_breakdown_<name>.json` |
| Choice of lambda | `results/selection/ease_val_grid_<name>.log` |
| Hyper-parameter grids and selected values of the baselines | `exp/plan.py`, `exp/report/plan_report.txt` |
| Fold-rule check on MovieLens-1M | `results/checks/temporal_ml-1m_seed*.log` |
| Row-order check on Pinterest-20 | `results/checks/posthoc_roworder_pinterest-20_seed*.log` |
| Lambda on the latest training item | `results/checks/posthoc_ease_lam_latest_ml-1m_seed*.log` |
| Tie demonstration | `results/checks/tie_demo_machine1.log`, `tie_demo_machine2.log` |
| Training times | The lines "fold seed ... done" and "done" of `results/final/final_ease_head_<name>.log` |
| Data counts | `results/checks/data_checks.txt` |
| Epoch of the best full-ranking validation value of a baseline run | field `best_ep_full` of `exp/results/<tag>.json` |
| Development phase: the earlier design on Gowalla (-0.8 and +0.2 points) | field `val_fullrank` of `gow_cgps_reg1e-05-cl0.05_s1.json` and `gow_cgp_reg1e-05-cl0.005_s1.json`, against `gow_lgn_reg1e-05_s1.json`, in `exp/results/` |
| Development phase: re-ranker on the Gowalla validation data with EASE (19.33%) and with the filter (19.26%) | `results/selection/ease_head_val_gowalla.log`, `results/development/filter_head_gowalla.log` |
| Development phase: filter, GF-CF and EASE on the Gowalla validation data (18.2%, 15.6%, 18.5%) | `results/development/fuse_scan_gowalla.log`, validation line of `results/final/gfcf_test_gowalla.log`, `results/selection/ease_val_grid_gowalla.log` |
| Other runs of the development phase | `results/development/`, and the `dev_gow_*`, `*_cgp*`, `*_lgnL*` and `*_vit*` runs in `exp/results/` |

## Notes

**Code versions.** The result files of the final runs (`results/final/*.npz`) and of the GPU study
(`exp/results/*.json`) store a short hash of the code that made them. For the final runs, this is the first
12 hexadecimal digits of the MD5 of each of `exp/ease.py`, `exp/ease_head.py`, `exp/ease_head_final.py`,
`exp/fold_head.py` and `run_exp.py`. For the GPU study, it is the first 12 hexadecimal digits of one SHA-1 of
the four files `run_exp.py`, `graphvit_model.py`, `graph_baselines.py` and `baselines.py`, read in this
order. These files are published unchanged, so the hashes can be checked. The ablation files store no hash.
The field `git` of the run files (`aa283bc`) names the last commit of the working copy when the runs were
made; the code of the runs was not committed there. Use the field `code` and the files of this repository
instead.

The GPU study used three versions of `run_exp.py`. The two earlier ones are in `exp/old_versions/`, named by
the hash of the four files. To check such a hash, put the old file in the place of `run_exp.py`; the other
three files did not change. The later versions only add options that are off by default, and they were
checked to give the same runs (`CODE_VERSIONS` in `exp/plan.py`). The development runs also store the
SHA-1 of `cgp_dev.py` (`dev_code`), and the logs of the ten runs with the graph filter the SHA-1 of `graph_filter.py` (`filter_code`). The
earlier versions of these two files are in `exp/old_versions/`, named by their own hash.

**Name of the project in the code.** The code and the repository carry the name CGP. This was the name of an
earlier design, a contrastive variant of LightGCN, with which the study began. Some comments in the code
still call that variant "the proposed model". The paper does not propose it. The model of the paper is
EASE + FTR. The header comments of `graphvit_model.py` and `baselines.py` describe a still earlier model and
name the scripts `graphvit.py` and `rec.py`, which do not exist, and a comment in `graph_baselines.py`
refers to a "Table 1" of that earlier work. Only the parts listed under "Layout" are used.
`exp/aggregate.py` compares the earlier CGP design with the baselines (10,000 resampling draws). The paper
does not use these comparisons: only the means of the baselines are taken from `exp/report/stats.json`, and
the intervals and p-values of the paper are computed by `make_tables.py` (100,000 draws).

**Runs that the paper does not report.** `exp/results/` holds all 140 finished runs of the GPU study. 91 of
them are the baselines of the paper. The other 49 are development runs. 37 belong to the study of the
earlier design (tags with `cgp`, `cgps`, `cgpL`, `lgnL` and `vit`). It gave no clear improvement over
LightGCN on the validation data of Gowalla and was dropped. On MovieLens-1M one of its variants (`cgps`)
failed to train: its full-ranking validation HR@10 stayed below 0.25%. The twelve `dev_gow_*` runs start from the selected XSimGCL
setting on Gowalla. Two of them are reference runs without the graph filter (`dev_gow_x0`,
`dev_gow_rankclean`), and ten combine the trained encoder with the co-occurrence graph filter. These
combinations were also dropped. All 49 runs are kept because the plan and the report of the study refer to
them.

Two further development runs were stopped by hand before they ended and have no result file, one run was
started twice, and two runs were renamed after they ended (field `renamed_from`; their logs show the old
tag). `exp/logs/worker.out` records this.

**Test values in the run files.** `run_exp.py` evaluates the sampled test set at every evaluation and the
full-ranking test set at the end of a run, so the logs and the `.json` files of all runs also hold test
values. The field `diagnostic_only` holds the epoch with the best sampled test HR@10, with the sampled HR@10 and
NDCG@10 of that epoch; no script reads it. No choice
was based on these values. Within a run, the sampled values come from the epoch with the best sampled
validation HR@10, and the full-ranking values from the epoch with the best full-ranking validation HR@10
(fields `selection` and `selection_fullrank` under `protocol`).

**Epoch limits.** Five LightGCN runs of the first seed (`ml_lgn_reg{1e-05,0.0001,0.001}_s1` and
`gow_lgn_reg{1e-05,0.0001}_s1`) were made with an upper limit of 600 or 1,000 epochs and a time limit of 0
(none) or 600 minutes. `exp/queue.txt` now lists 1,500 or 2,000 epochs and 900 minutes for them. Eight runs
of the earlier design (`ml_cgp_reg0.0001-*` and `gow_cgp_reg0.001-*`) are not part of the final plan and have
no line in `exp/queue.txt`; the five on MovieLens-1M also had a limit of 600 epochs and no time limit. The `args` field of each
`.json` file holds the arguments that were used. No run reached its limit: every run ended by early stopping.

**Lambda grids of MovieLens-1M and Pinterest-20.** The logs `ease_val_grid_ml-1m.log` and
`ease_val_grid_pinterest-20.log` are repeat runs of the grid, made on the day after the final runs. They
select the same values.

**Fold-rule check on MovieLens-1M.** The logs `temporal_ml-1m_seed*.log` come from a second run of the check,
made after the test runs with the same seeds. The first run was made before the test runs, but its log was
not kept, and the notes of that run are not published.

**Logs.** Warning lines in the logs of the GPU study and in `results/development/filter_head_ml-1m.log`
contained folder names of the machines. These were shortened, and nothing else in the logs was changed. A
few logs have no header line. Their dataset and split seed are in the file name.

**Random numbers.** The EASE and GF-CF results are deterministic. The re-ranker depends on its fold seed
and on the library version, so a repeated run can differ in the last digit.

## License

The code is under the MIT license (`LICENSE`). The datasets remain under their original terms. See the note
at the end of `LICENSE`.
