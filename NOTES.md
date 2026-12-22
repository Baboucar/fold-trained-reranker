# Notes: the files, the commands, and where each result comes from

This file holds the details that the short [README](README.md) leaves out. It has three parts.

**Part 1. The study of the Link-Set Transformer (LST).**

- [Files of the LST study](#files-of-the-lst-study)
- [Requirements and machines](#requirements-and-machines)
- [The five datasets](#the-five-datasets)
- [Commands of the LST study](#commands-of-the-lst-study)
- [Where each result of the LST study comes from](#where-each-result-of-the-lst-study-comes-from)

**Part 2. The first phase**: the six-feature re-ranker on three datasets, and the trained baselines on them.

- [The files](#layout)
- [Requirements](#requirements)
- [Data](#data)
- [How to repeat the runs](#how-to-repeat-the-runs)
- [Where each result comes from](#where-each-result-comes-from)
- [Notes on code versions, development runs and logs](#notes)

**Part 3. [The log of the LST study](#link-set-re-ranker-added-on-17-december-2026)**: its rules, decisions and
results in the order in which they were written, with their dates. The paper refers to this log for the rules
that were fixed before the runs they govern.

The names of the code differ from the names of the paper. The table "Names in the code" of the README lists
them. In short: `lsr` is LST, and `ftr`, FTR-MLP or "head" is Feature-MLP, the six-feature re-ranker.

# Part 1. The study of the Link-Set Transformer

## Files of the LST study

```
exp/link_lists.py           Shortlists of EASE with the link tokens. It caches one file per "world": the validation
                            item ("eval"), the test item, and the folds that give the training lists.
exp/lsr.py                  LST (class LSR) and its variants nolinks, nocc, nolist and plain. It trains on the fold
                            lists and scores the validation and the test item. It also trains Feature-MLP on the same
                            lists, with the code of exp/fold_head.py.
exp/lsr_final.sh            Final runs with the frozen settings: lists, training and scoring for fold seeds 0 to 4.
exp/lsr_report.py           Summary of the final runs of one dataset.
exp/rerank_baselines.py     The comparison re-rankers on the same lists (agg, prm, din, mir, lgbm) and the control
                            smooth, which has no training.
exp/lsr_compare.sh          The four variants and the comparison re-rankers with fold seed 0.
exp/lsr_compare_report.py   Table of the comparison runs of one dataset.
exp/lsr_bar_check.py        Judges the decision rule of 17 December 2026 on the test item (Part 3).
exp/lsr_seeds.sh            The variants, the comparison re-rankers and the controls for another fold seed, in parts:
                            the commands of exp/lsr_compare.sh with the fold seed as an argument.
exp/check_seed_runs.py      Checks the runs of fold seeds 1 to 4 and computes section U of the ledger again.
exp/lsr_tokens.py           LST with part of the six numbers of a token left out (exp/lsr_tokens.sh runs four
                            variants on one dataset, fold seed 0).
exp/link_roles.py           For the same shortlists: links chosen by cosine or at random, and the cosine between the
                            candidates in place of their EASE weights.
exp/lsr_roles.py            LST trained on these inputs (exp/lsr_roles.sh runs four variants on one dataset, fold
                            seed 0).
exp/rerank_time.py          Time of one request, step by step and one user at a time. No accuracy is computed.
exp/lsr_sens.sh             LST with one of three settings changed: hidden units, blocks, link tokens per candidate.
exp/check_sens_runs.py      Checks the sensitivity runs and computes section X of the ledger again.
exp/lsr_summary.py          LST with a perceptron on 25 fixed statistics of the link tokens in place of the branch that
                            encodes and pools them (exp/lsr_summary.sh runs it for one dataset and one fold seed).
exp/check_summary_runs.py   Checks these runs and computes section AA of the ledger again.
exp/check_same_runs.py      Checks the runs of the frozen model on the graphics card (exp/lsr_summary.sh with
                            BRANCH=tokens and OUT=results/lsr/same) and computes section AB of the ledger again.
exp/link_lists_first.py     Builds the lists with another first stage: calls exp/link_lists.py with the fit of EASE
                            exchanged for that of DEQL (with the word ease it exchanges nothing).
exp/lsr_first.sh            The frozen model on the lists of DEQL, one dataset and one fold seed: builds the lists in
                            a cache folder of its own, trains with exp/lsr.py, removes the lists.
exp/check_first_runs.py     Checks these runs and computes section AC of the ledger again.
exp/diag_history.py         Diagnostic on development data: the DIN-style and MIR-style models with a shuffled history.
exp/lst_transfer.py         Transfer across datasets: trains on the lists of some datasets, re-ranks those of another.
exp/lst_transfer.sh         Runs the whole transfer experiment. exp/lst_transfer_report.py prints its summary.
exp/recent_baselines.py     EDLAE, DEQL and Turbo-CF in closed form: search on the validation item, test with --test.
exp/recent_deql_more.py     The continued search for DEQL (Part 3, 18 December 2026).
exp/recent_run.sh           Runs exp/recent_baselines.py for a list of dataset:model jobs.
exp/recent_compare.py       LST against the closed-form recommenders.
exp/sasrec.py               SASRec, the sequential reference on the two datasets with time stamps.
exp/plan.py                 Grids, seeds and selection rule of the trained recommenders, now for five datasets
                            (exp/worker.sh and run_exp.py run them, as in Part 2).
exp/grid_extension.py       Extension of these grids where the selected value lay at an edge (rule in Part 3).
exp/grid_extension.sh       Starts it as one low-priority job.
exp/check_extension_runs.py Checks every run of the extension against the selected run of its grid.
exp/trained_runs.py         Lists the runs of the trained recommenders that the comparisons read: the selection on
                            the grid of exp/plan.py, and the selection after the extension.
exp/trained_compare.py      LST against the trained recommenders.
exp/clean_paths.py          Shortens the folder names of the machines in logs and in the text fields of result files.
make_loo_split_time.py      Builds the leave-one-out split of Amazon Beauty by time.
lst_tables.py               Every number of the paper, computed from the saved result files (tables/lst/numbers.txt).
lst_params.py               Number of parameters of every re-ranker (tables/lst/params.txt).

results/lsr/final/          Final runs: lsr_final_<name>_s<seed>.npz and .log, lists_<name>_s<seed>.log (the lists of
                            each fold), selfcheck_<name>.log, summary_<name>.log.
results/lsr/compare/        Fold seed 0: lsr_<variant>_<name>.npz and baselines_<name>.npz, with their logs.
results/lsr/seeds/          Fold seeds 1 to 4: lsr_<variant>_<name>_s<seed>.npz, closest_<name>_s<seed>.npz (agg and
                            lgbm), others_<name>_s<seed>.npz (smooth, prm, din and mir) and lists_<name>_s<seed>.log,
                            with their logs.
results/lsr/tokens/         Fold seed 0: lsr_tok-<variant>_<name>.npz and .log, the variants of the token.
results/lsr/roles/          Fold seed 0: lsr_role-<variant>_<name>.npz and .log, the variants with another choice of
                            the links or another source of the bias, and hist_<name>.npz.
results/lsr/time/           time_<name>.json and .log: the time of every step of a request.
results/lsr/sens/           lsr_<setting>_<name>_s<seed>.npz and .log for the settings d16, d64, b1, b3, t8 and t32
                            (16 and 64 hidden units, 1 and 3 blocks, 8 and 32 link tokens), fold seeds 0 to 4.
results/lsr/transfer/       apply_<target>.npz, logs and report_test.txt. The trained networks (models_*.pt) are
                            not published; exp/lst_transfer.sh trains them again.
results/lsr/recent/         <model>_<name>.json (every setting of the search) and .npz (ranks of the test item);
                            deql_cont_* is the continued search; logs/; compare_report.txt.
results/lsr/sasrec/         sasrec_<name>.json, .npz and .log.
results/lsr/trained/        compare_report.txt, the output of exp/trained_compare.py.
results/lsr/development/    Logs of the runs on development data. No test item was read in them.
results/lsr/ease_val_grid_<name>.log   The lambda grid of EASE on Amazon Beauty and Yelp2018.
exp/results/, exp/logs/     One .json, one .npz and one log per run of the trained recommenders (all five datasets).
exp_ext/                    The runs of the grid extension: results/, logs/, the rule (RULE.md) and summary.json.
tables/lst/                 numbers.txt and params.txt, written by lst_tables.py and lst_params.py.
```

**What the result files hold.** A rank is counted from zero, among all items that the user has not interacted
with in the training or validation data, with the mid-rank rule for ties. The hit at 10 is 1 if the rank is
below 10, and the gain is 1 / log2(rank + 2) for such a rank.

| File | Arrays |
|------|--------|
| `results/lsr/final/lsr_final_<name>_s<seed>.npz` | `test_users`, and the rank of the test item under EASE (`test_ease`), Feature-MLP (`test_ftr`) and LST (`test_lsr`); the same with `eval_` for the validation item; with `_samp`, the rank among the 99 sampled negatives; `args` |
| `results/lsr/compare/lsr_<variant>_<name>.npz` | As above; `test_lsr` is the variant |
| `results/lsr/compare/baselines_<name>.npz` | `test_EASE`, `test_FTR`, `test_smooth`, `test_agg`, `test_prm`, `test_din`, `test_mir`, `test_lgbm`, and the same with `eval_` |
| `results/lsr/seeds/lsr_<variant>_<name>_s<seed>.npz` | As the files of `results/lsr/compare/`; `test_lsr` is the variant |
| `results/lsr/sens/lsr_<setting>_<name>_s<seed>.npz` | As the files of `results/lsr/final/`; `test_lsr` is LST with the setting of the name |
| `results/lsr/first/lsr_deql_<name>_s<seed>.npz` | As the files of `results/lsr/final/`, with the same array names: here `test_ease` and `eval_ease` (also with `_samp`) hold the rank under DEQL, the first stage of these runs, and `test_ftr` and `test_lsr` the rank under Feature-MLP and LST trained on the lists of DEQL |
| `results/lsr/seeds/closest_<name>_s<seed>.npz`, `others_<name>_s<seed>.npz` | `test_EASE`, `test_FTR` and the models of the file (`test_agg`, `test_lgbm`; `test_smooth`, `test_prm`, `test_din`, `test_mir`), and the same with `eval_` |
| `results/lsr/transfer/apply_<target>.npz` | One array of ranks per model set, named `test\|LST from <source>` or `test\|FTR-MLP from <source>` |
| `results/lsr/recent/<model>_<name>.npz` | `test_users`, `test_ranks` |
| `results/lsr/sasrec/sasrec_<name>.npz` | `test_s<seed>` and `val_s<seed>` for each seed |
| `exp/results/<tag>.npz`, `exp_ext/results/<tag>.npz` | `users` and `rank_full`, the rank of the test item |

## Requirements and machines

Python 3.10 or later with `numpy`, `scipy` and `torch`. `lightgbm` is needed only for the model `lgbm` of
`exp/rerank_baselines.py`. The runs were made on two laptops, which Part 3 calls by these names:

- "the Mac": Apple M3 with 16 GB of memory, Python 3.11, numpy 2.4.2, scipy 1.17.1, PyTorch 2.11.0 (CPU and MPS),
  lightgbm 4.7.0.
- "the Dell": Linux, 15 GB of memory and a GPU with 6 GB (Quadro RTX 3000), Python 3.10, numpy 2.0.1, scipy 1.15.3,
  PyTorch 2.5.1 (CUDA), lightgbm 4.7.0. All runs of the trained recommenders were made on it.

LST depends on the device and on the library version through its random numbers: a second training of LST on
the other machine moved HR@10 by up to 0.20 points (Part 3, "Transfer result"). The `args` of every result
file name the device. LightGBM and PyTorch crashed when loaded in the same process on the Mac, so the comparison
runs were made on the Dell (Part 3, "Where the comparison runs are made").

## The five datasets

| Files | Source and split |
|-------|------------------|
| `data/ml-1m.*`, `data/pinterest-20.*` | Leave-one-out files released with NCF (He et al., 2017). On MovieLens-1M the test item is the latest interaction of the user and the training file has time stamps. The Pinterest-20 files have no time stamps. |
| `data/gowalla.*` | Interaction lists released with LightGCN (`data/gowalla_raw/`). One interaction per user, drawn at random, is the test item (`make_loo_split.py`, seed 2026). |
| `data/yelp2018.*` | Interaction lists released with LightGCN, split like Gowalla. |
| `data/amazon-beauty.*` | The 5-core review file of the category Beauty of the Amazon product data (McAuley et al., 2015). The test item is the latest review of the user (`make_loo_split_time.py`), and the training file keeps the time of every pair. |
| `data/<name>.val2026.npz` | Validation split: one training item per user with 99 negatives, drawn with seed 2026 by `run_exp.py`. |

Each dataset has `train.rating`, `test.rating` and `test.negative`. The raw files of Yelp2018 and Amazon Beauty
are not part of the repository; the Amazon file holds the names of reviewers and the text of their reviews. They
were downloaded on 17 December 2026 from

```
https://raw.githubusercontent.com/kuandeng/LightGCN/master/Data/yelp2018/train.txt   (and test.txt)
https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz
```

and the three splits that this repository makes are rebuilt, byte for byte, by

```
python make_loo_split.py --train data/gowalla_raw/train.txt --test data/gowalla_raw/test.txt --out data/gowalla
python make_loo_split.py --train data/yelp2018_raw/train.txt --test data/yelp2018_raw/test.txt --out data/yelp2018
python make_loo_split_time.py --reviews data/amazon-beauty_raw/reviews_Beauty_5.json.gz --out data/amazon-beauty
```

(checked on 18 December 2026). The SHA-256 of the three raw files starts with `1e956872` (Yelp2018 train.txt),
`9cd9b379` (Yelp2018 test.txt) and `e5925ec9` (Amazon Beauty). On Amazon Beauty 9,719 of the 22,363 users have
more than one interaction at their latest time; the script then draws the test item among them at random.

## Commands of the LST study

All commands are started from the repository folder. `PY=/path/to/python` in front of a shell script chooses
the interpreter. `<name>` is `ml-1m`, `amazon-beauty`, `pinterest-20`, `gowalla` or `yelp2018`. Lambda of EASE
is 1000, 100, 300, 30 and 300 for these five, chosen on the validation item, and `--recent` is given for
`ml-1m` and `amazon-beauty` only (folds from the most recent training items).

The shell scripts write into `results/lsr/` and skip a run whose result file exists. To repeat a run, work in
a copy of the repository and delete the files that you want to build again.

**Numbers from the saved files (no training).**

```
python lst_tables.py                                      # tables/lst/numbers.txt, under a minute
python lst_params.py                                      # tables/lst/params.txt
python exp/lsr_report.py results/lsr/final <name>
python exp/lsr_compare_report.py results/lsr <name>
python exp/lsr_bar_check.py results/lsr
python exp/trained_compare.py
python exp/recent_compare.py
python exp/lst_transfer_report.py results/lsr/transfer
```

`lst_tables.py` and `lst_params.py` also write the rows of the tables as `.tex` files, which are not kept in the
repository.

**Lambda of EASE on the validation item.**

```
python exp/ease.py data/<name>
```

**Final runs of EASE, Feature-MLP and LST (validation and test item, five fold seeds).** The third argument is
a folder for the cached lists; the script empties it of each fold seed's files when that seed is done.

```
bash exp/lsr_final.sh data/<name> <lambda> <cache dir> [--recent]
```

It first runs the self-check of `exp/link_lists.py`, which confirms that the test item cannot reach the
shortlists or the features, and stops if the check fails (`results/lsr/final/selfcheck_<name>.log`).

**Variants and comparison re-rankers (fold seed 0), and the decision rule.**

```
bash exp/lsr_compare.sh data/<name> <lambda> <cache dir> [--recent]
python exp/lsr_bar_check.py results/lsr
```

**The same models on another fold seed (fold seeds 1 to 4).** The part `lists` builds the lists of the fold seed;
part 1 is the plain list transformer with `agg` and `lgbm`, part 2 the variants `nolinks`, `nolist` and `nocc`,
part 3 `prm`, `din`, `mir` and `smooth`. The check takes `--runlog` once for each log of a launcher.

```
bash exp/lsr_seeds.sh data/<name> <lambda> <cache dir> <fold seed> <lists|1|2|3> [--recent]
python exp/check_seed_runs.py --all [--runlog <file>] [--runlog <file>]
```

**Variants of the token, and other choices of the links and of the bias (fold seed 0).**

```
bash exp/lsr_tokens.sh data/<name> <lambda> <cache dir> [--recent]
bash exp/lsr_roles.sh data/<name> <lambda> <cache dir> <dir for the new arrays> [--recent]
```

**Sensitivity to three settings (all five fold seeds).** Needs the cached lists of the fold seed. The check takes
`--runlog` once for each log of a launcher.

```
bash exp/lsr_sens.sh data/<name> <lambda> <cache dir> <fold seed> [--recent]
python exp/check_sens_runs.py --all [--runlog <file>]
```

**Fixed summaries in place of the set of tokens (all five fold seeds).** Needs the cached lists of the fold seed.

```
bash exp/lsr_summary.sh data/<name> <lambda> <cache dir> <fold seed> [--recent]
python exp/check_summary_runs.py --all [--runlog <file>]
```

**The frozen model on the device of the comparison runs.** The same script with two variables set trains the frozen
model (nothing is exchanged) and writes `lsr_same_<name>_s<seed>`. It was run on a graphics card (CUDA) for the fold
seeds whose final run was made on another device.

```
BRANCH=tokens OUT=results/lsr/same bash exp/lsr_summary.sh data/<name> <lambda> <cache dir> <fold seed> [--recent]
python exp/check_same_runs.py --all [--runlog <file>]
```

**The frozen model on the shortlists of DEQL (all five fold seeds).** Needs the saved search of DEQL
(`results/lsr/recent/deql_<name>.json`) and an empty cache folder of its own, because the lists of DEQL and of EASE
can carry the same name. `--recent` for MovieLens-1M and Amazon Beauty, as in the final runs.

```
bash exp/lsr_first.sh data/<name> <cache dir> <fold seed> [--recent]
python exp/check_first_runs.py --all [--runlog <file>]
```

**Time of one request.** Needs the cached lists of fold seed 0.

```
python exp/rerank_time.py data/<name> <lambda> <cache dir> [--recent]
```

**Transfer across datasets.** Needs the final runs of all five datasets.

```
bash exp/lst_transfer.sh <cache dir>
```

**Closed-form recommenders.** The job `deql` runs the search of EDLAE first and then that of DEQL around the
selected setting of EDLAE, and writes the files of both.

```
bash exp/recent_run.sh <name>:deql <name>:turbocf
python exp/recent_deql_more.py data/<name>
```

**SASRec.**

```
python exp/sasrec.py data/ml-1m --out results/lsr/sasrec/sasrec_ml-1m.json --test
python exp/sasrec.py data/amazon-beauty --out results/lsr/sasrec/sasrec_amazon-beauty.json --maxlen 50 --test
```

**Trained recommenders (GPU, Linux).** The grid runs are described in Part 2 ("Trained baselines"). The plan
now covers five datasets. `exp/queue.txt` has 182 job lines: 141 runs of the six baselines (41 on MovieLens-1M
and 25 on each of the other four datasets) and 41 of the 49 development runs that Part 2 describes. All 190
finished runs are in `exp/results/`.

```
python exp/plan.py --report                               # what was run and what was selected
bash exp/worker.sh                                        # runs the jobs of exp/queue.txt that have no result yet
python exp/grid_extension.py --plan                       # the edge cases, the added values and their results
bash exp/grid_extension.sh                                # runs what the rule of the extension asks for
python exp/check_extension_runs.py                        # checks every run of the extension against its grid
python exp/trained_runs.py                                # the selected setting of every model and its runs
```

## Where each result of the LST study comes from

`tables/lst/numbers.txt` is the ledger of the paper: every number of its text, tables and supplement is in it,
and `lst_tables.py` writes it from the files below. Its sections:

| Section of `tables/lst/numbers.txt` | Content | Files |
|-------------------------------------|---------|-------|
| A | Datasets: users, items, interactions, density | `data/` |
| B | EASE, Feature-MLP and LST on the test and the validation item: both cutoffs, every fold seed, the randomization test, the sampled protocol | `results/lsr/final/lsr_final_<name>_s<seed>.npz` |
| C | Recommenders that rank the whole catalog, against LST: the trained recommenders, the closed-form recommenders, SASRec | `exp/results/`, `exp_ext/results/` (runs listed by `exp/trained_runs.py`), `results/lsr/recent/`, `results/lsr/sasrec/` |
| D | Re-rankers and controls on the same shortlists | `results/lsr/compare/baselines_<name>.npz` |
| E | Ablation: the four variants | `results/lsr/compare/lsr_<variant>_<name>.npz` |
| F | Gain by the popularity of the test item | `results/lsr/final/`, `data/` |
| G | Transfer | `results/lsr/transfer/apply_<target>.npz` |
| H | Run times | logs in `results/lsr/final/` |
| I | Lambda grid of EASE | `results/selection/ease_val_grid_<name>.log`, `results/lsr/ease_val_grid_<name>.log` |
| J | Search of the closed-form recommenders | `results/lsr/recent/<model>_<name>.json` |
| K | Counts of wins, ties and losses | computed from the sections above |
| L | Runs on development data | `results/lsr/development/` |
| M | Other facts of the text | named on each line |
| N | Every grid point of the trained recommenders on the validation item | `exp/results/<tag>_s1.json` |
| O | The extension of the grids at their edges: every added value, and both selections on the test item where one changed | `exp_ext/results/<tag>.json` and `.npz` |
| P | One network of LST against the average of three | logs in `results/lsr/final/` |
| Q | Sampled protocol: users whose test item is among its own sampled items | `data/<name>.test.negative` |
| R | The two new inputs alone and together, fold seed 0 | `results/lsr/compare/`, `results/lsr/final/` |
| S | Variants of the token, fold seed 0 | `results/lsr/tokens/lsr_tok-<variant>_<name>.npz` |
| T | Other choices of the links and another source of the bias, fold seed 0 | `results/lsr/roles/lsr_role-<variant>_<name>.npz` |
| U | Re-rankers, controls and ablation variants over five fold seeds | `results/lsr/compare/` (fold seed 0), `results/lsr/seeds/` (fold seeds 1 to 4), `results/lsr/final/` |
| V | Time of one request | `results/lsr/time/time_<name>.json` |
| W | Recommenders that rank the whole catalog against LST of five fold seeds | the files of section C |
| X | Sensitivity of LST to three settings, five fold seeds | `results/lsr/sens/lsr_<setting>_<name>_s<seed>.npz`, `results/lsr/final/` |
| Y | Exact randomization tests of HR@10 with the Holm adjustment, five fold seeds: LST against the re-rankers, the controls and the ablation variants | the files of section U |
| Z | Sampled protocol, user by user: users whose sampled hit or rank differs between EASE and a re-ranker, five fold seeds | the files of section B |
| AA | Fixed summaries in place of the set of tokens: LST against the same network with a perceptron on 25 fixed statistics of the link tokens, five fold seeds | `results/lsr/summary/lsr_summary_<name>_s<seed>.npz`, `results/lsr/final/`, the files of section U |
| AB | LST trained again on the device of the comparison runs (17 fold seeds whose final run was made elsewhere), and every comparison of LST on these four datasets computed again with it | `results/lsr/same/lsr_same_<name>_s<seed>.npz`, `results/lsr/final/`, the files of sections C, U, X and AA |
| AC | LST on the shortlists of DEQL: the frozen model trained on lists built from the weights of DEQL in place of those of EASE, against DEQL alone, five fold seeds | `results/lsr/first/lsr_deql_<name>_s<seed>.npz`, `results/lsr/recent/deql_<name>.json` and `.npz`, `results/lsr/final/`, `results/lsr/same/` |

The figures of the paper are drawn from the same result files by scripts that are kept with the manuscript; a
check compares every plotted number with the ledger.

# Part 2. The first phase: the six-feature re-ranker on three datasets

Part 2 was written for the first release of this repository (10 and 11 December 2026) and is kept as it was.
It describes the first phase of the work: EASE with the six-feature re-ranker (FTR, the Feature-MLP of the LST
study) on MovieLens-1M, Pinterest-20 and Gowalla, and the trained baselines on these three datasets. In Part 2,
"the paper" means the report of that phase alone, which was not published, and statements such as "the model of
the paper is EASE + FTR" and the numbers of runs describe the state at that time. LST was designed after the
test results of this phase were known (Part 3).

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
exp/ease_temporal_head.py  Check of the fold rule on the MovieLens-1M training data (the kept logs were made after the test runs).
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
python exp/ease_temporal_head.py data/ml-1m 300 99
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
| The same check with lambda 300 | `results/checks/temporal_ml-1m_lam300_seed*.log` |
| Row-order check on Pinterest-20 | `results/checks/posthoc_roworder_pinterest-20_seed*.log` |
| Lambda on the latest training item | `results/checks/posthoc_ease_lam_latest_ml-1m_seed*.log` |
| Tie demonstration | `results/checks/tie_demo_machine1.log`, `tie_demo_machine2.log` |
| Training times | The lines "fold seed ... done" and "done" of `results/final/final_ease_head_<name>.log` |
| Data counts | `results/checks/data_checks.txt` |
| Training shortlists kept per fold | lines "fold ...: ... lists" of `results/final/final_ease_head_<name>.log` |
| Share of users whose held-out item is inside the shortlist | test item: lines "target inside the test shortlist" of `tables/numbers.txt`; validation item: line 2 of `results/ablation/ablate_<name>.log` |
| The three networks used one at a time (Gowalla validation data) | line "head, one seed each" of `results/selection/ease_head_val_gowalla.log` |
| Baseline runs on MovieLens-1M in which the model did not learn (best epoch 5, stopped at epoch 55) | fields `best_ep`, `best_ep_full` and `epochs_run` of `exp/results/ml_simgcl_*_s1.json` and `ml_xsimgcl_*_s1.json` |
| Epoch of the best full-ranking validation value of a baseline run | field `best_ep_full` of `exp/results/<tag>.json` |
| Development phase: the earlier design on Gowalla (-0.8 and +0.2 points) | field `val_fullrank` of `gow_cgps_reg1e-05-cl0.05_s1.json` and `gow_cgp_reg1e-05-cl0.005_s1.json`, against `gow_lgn_reg1e-05_s1.json`, in `exp/results/` |
| Development phase: re-ranker on the Gowalla validation data with EASE (19.33%) and with the filter (19.26%) | `results/selection/ease_head_val_gowalla.log`, `results/development/filter_head_gowalla.log` |
| Development phase: filter, GF-CF and EASE on the Gowalla validation data (18.2%, 15.6%, 18.5%) | `results/development/fuse_scan_gowalla.log`, validation line of `results/final/gfcf_test_gowalla.log`, `results/selection/ease_val_grid_gowalla.log` |
| Other runs of the development phase | `results/development/`, and the `dev_gow_*`, `*_cgp*`, `*_lgnL*` and `*_vit*` runs in `exp/results/` |

## Notes

**Fold seeds and the result table.** In the result table of the README, EASE + FTR is the mean over five
runs with fold seeds 0 to 4. On Gowalla and Pinterest-20 the fold seed draws the items that the folds
remove. On MovieLens-1M it only orders training items with equal timestamps. The starting values of the
networks are the same in every run.

**Sampled setting.** In the sampled setting, the held-out item is ranked against 99 sampled items only. The
re-ranker changes almost nothing there. On Pinterest-20 and Gowalla, most baselines have a much higher
sampled HR@10 than EASE (Gowalla: 91.10 to 95.42 against 79.38). On MovieLens-1M, EASE has a higher sampled
HR@10 than all baselines. One reason is that the only hyper-parameter of EASE was chosen for the full ranking.
In `tables/numbers.txt`, the four numbers of a method are HR@10 and NDCG@10 in the full ranking, then HR@10
and NDCG@10 in the sampled setting.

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

**Name of the project in the code.** The code carries the name CGP, and the repository had this name until
December 2026. It was the name of an earlier design, a contrastive variant of LightGCN, with which the study
began. Some comments in the code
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

**Ablations and popularity breakdown.** The files in `results/ablation` were made after the test runs. The
design of the re-ranker was not changed after them.

**Lambda grids of MovieLens-1M and Pinterest-20.** The logs `ease_val_grid_ml-1m.log` and
`ease_val_grid_pinterest-20.log` are repeat runs of the grid, made on the day after the final runs. They
select the same values.

**Fold-rule check on MovieLens-1M.** The logs `temporal_ml-1m_seed*.log` come from a second run of the check,
made after the test runs with the same seeds. The first run was made before the test runs, but its log was
not kept, and the notes of that run are not published. The logs `temporal_ml-1m_lam300_seed*.log` repeat the
check with lambda 300 in place of 1000. They were made last, after the test runs, after the other checks and after a review of a draft of the paper,
and use the training data only. The frozen model uses lambda 1000 and was not changed.

**Logs.** Warning lines in the logs of the GPU study and in `results/development/filter_head_ml-1m.log`
contained folder names of the machines. These were shortened, and nothing else in the logs was changed. A
few logs have no header line. Their dataset and split seed are in the file name.

**Random numbers.** The EASE and GF-CF results are deterministic. The re-ranker depends on its fold seed
and on the library version, so a repeated run can differ in the last digit.

# Part 3. The log of the LST study

## Link-set re-ranker (added on 17 December 2026)

The link-set re-ranker (LSR, `exp/link_lists.py` and `exp/lsr.py`) is a second re-ranker for the EASE shortlist.
It was designed after the test results of the six-feature re-ranker on MovieLens-1M, Pinterest-20 and Gowalla
were known. The paper says so.

**Development.** Only these data were used: on Pinterest-20 and Gowalla the validation item with random folds,
and on MovieLens-1M the training data only (each user's latest training item is removed and predicted, with
folds from the most recent of the remaining items). The logs are in `results/lsr/development`. One first run
with a larger network (48 units, 32 link tokens, 20 epochs) was stopped because it was too slow on the laptop. It
printed no result (`lsr_ml-1m_try1.log`). The settings below were then chosen for speed, before any result
was seen, and were not changed afterwards.

**Frozen settings (17 December 2026, before any test item was read for this model and before any run on
Yelp2018 or Amazon Beauty).** Shortlist of 50; for each candidate 16 link tokens (the 12 strongest and the 4
weakest links by EASE weight); 32 units; 4 attention heads; 2 blocks; dropout 0.1; 15 epochs of AdamW with a
one-cycle learning rate of at most 0.002, weight decay 0.01 and batches of 256 lists; the epoch with the
lowest loss on a tenth of the fold users is kept; 3 networks with seeds 0, 1 and 2 are averaged; 5 folds; fold
seeds 0 to 4. Lambda and the fold rule follow the rules of the six-feature re-ranker: lambda by full-ranking
HR@10 on validation, folds from the most recent items where the test item is the user's latest interaction
(MovieLens-1M, Amazon Beauty) and random folds elsewhere. The metrics are full-ranking HR@10, NDCG@10, HR@20
and NDCG@20.

**New datasets.** Yelp2018 comes from the LightGCN release and is split by `make_loo_split.py`, like Gowalla.
Amazon Beauty (5-core reviews) is split by `make_loo_split_time.py`: the test item is the user's latest
review. The raw downloads are not part of this repository.

**Names.** From here on, the six-feature re-ranker is called FTR-MLP and the link-set re-ranker is called LST
(Link-Set Transformer). The scripts keep their names (`ease_head*.py`, `lsr.py`).

**Comparison re-rankers and ablation (added on 17 December 2026, after the test results of LST on
MovieLens-1M, Amazon Beauty and the first fold seed of Gowalla were known).** `exp/rerank_baselines.py` trains
re-rankers in the style of PRM, DIN and MIR, an MLP on fixed statistics of the link tokens, and LightGBM
LambdaMART on the same lists, with the training recipe of LST and no tuning. `exp/lsr_compare.sh` runs them
and the LST variants with fold seed 0 on validation and test. LST itself is not changed.

**Transfer across datasets (planned on 17 December 2026, before any transfer run).** LST reads no item or
user identities, so a network trained on one dataset can re-rank another without retraining and without
refitting EASE on folds of the target. Protocol, fixed before the first run:
- Sources: the fold lists of fold seed 0 of each of the five datasets, built as in the final runs (same
  lambda and fold rule as each dataset's own model). Two kinds of source: each single other dataset, and
  the four other datasets pooled (leave one dataset out), each source scaled by its own statistics.
- Training: the frozen recipe of LST (3 networks, seeds 0 to 2), and the FTR-MLP heads (3 seeds) on the
  same lists, for comparison. Nothing is tuned on the target. To fit the memory of the machine, each source
  gives at most 40,000 fold lists, drawn at random with seed 0 (this affects Pinterest-20, Gowalla and
  Yelp2018); the same cap applies to the single-source models, so every model of the experiment sees the
  same lists of a source.
- Target: EASE of the target with its own lambda (chosen on validation as before) gives the shortlists. All
  input statistics (means and standard deviations of the inputs) come from the target lists that are re-ranked,
  which uses no labels. The validation lists and the test lists are scaled separately in this way.
- Outcomes: full-ranking HR@10, NDCG@10, HR@20 and NDCG@20 on the test item and the validation item. Primary
  outcome: test HR@10 of the leave-one-dataset-out LST minus EASE on each of the five targets, with the
  Holm correction over the five. Secondary outcomes: the leave-one-dataset-out LST minus the target's own
  FTR-MLP (which needs the five fold refits on the target) and minus the target's own LST (the price of not
  training on the target). All source and target pairs are reported, also those that lose.
- References on each target: EASE, the target's own LST and FTR-MLP (fold seed 0), and the target's own LST
  scaled with target-list statistics, which separates the effect of the scaling from the effect of the source.

**Controls added after an internal review of the novelty of the design (17 December 2026, before any test run of
these controls).**
`exp/rerank_baselines.py` gained `smooth`, a control with no training (one step of smoothing of the EASE scores
over the EASE weights between the candidates, one weight chosen on the fold lists), and LambdaMART now gets the
same information as LST in hand-made form (55 inputs per candidate: sums, the three strongest weights and the
number of negative weights of the link tokens, and sums, extremes, negative counts and score-weighted sums of
the weights between the candidates). On the MovieLens-1M development data `smooth` chose alpha -0.20 and gave
HR@10 10.02 against 9.98 for EASE (+0.03, SE 0.16), while LST gave 11.64.

**Sequential reference (added on 17 December 2026).** The same internal review pointed out that on MovieLens-1M with
the latest-item split, SASRec trained with cross-entropy over all items reaches full-ranking HR@10 0.3152
(Klenitskiy and Vasilev, RecSys 2023, Table 2, their own preprocessing with 3,416 items). None of the models of
this study reads the order of the interactions. `exp/sasrec.py` runs that model on our two datasets whose test
item is the user's latest interaction (checked: 100% of users on MovieLens-1M and Amazon Beauty), with the
usual protocol of sequential models: validation item = each user's latest training interaction, epoch and
dropout (0.1, 0.3, 0.5) chosen on it by full-ranking HR@10 with seed 1, then seeds 2 and 3; 64 dimensions,
2 blocks, 1 head, maximum length 200 (MovieLens-1M) or 50 (Amazon Beauty), Adam 0.001, batches of 128 users,
at most 200 epochs, stop after 10 epochs without gain. Ranking as in `run_exp.eval_fullrank`. Results:
`results/lsr/sasrec/`. It is a reference, not a baseline the paper claims to beat.

**Where the comparison runs are made.** LightGBM crashes in the same process as PyTorch on the Mac (exit 139,
two OpenMP runtimes), so every comparison and ablation run (`exp/lsr_compare.sh`) and the transfer experiment
(`exp/lst_transfer.sh`) run on the Dell, with the lists of fold seed 0 rebuilt there. The full model's row of
each comparison is read from the final run of fold seed 0.

**Run log, 17 December 2026 (morning).** Fold seed 4 of the Gowalla final ran out of GPU memory because the
SASRec reference had been started on the same 6 GB card; `exp/lsr_final.sh` then removed that seed's lists and
wrote a summary over seeds 0 to 3. SASRec was stopped on the Dell and moved to the Mac. The Dell queue
(`~/dev_v4/run_queue.sh`, replacing `run_after.sh` and `run_after2.sh`) re-runs Gowalla fold seed 4 after the
Yelp2018 final, then the comparisons and ablation on all five datasets, then the transfer experiment
(comparisons first, because they decide whether the claim about the network holds). Nothing in the protocol
changed. To check later: the comparison lists of MovieLens-1M, Amazon Beauty and Pinterest-20 are built on the
Dell while their final runs were made on the Mac; confirm that the shortlists are identical on both machines.

**Prior work on transfer (checked on 17 December 2026).** Transfer between datasets without item IDs or item
text is not new on its own: a 2023 paper on pre-trained neural recommenders (arXiv 2309.01188) pre-trains on
implicit feedback with dataset-agnostic features and applies the model to new datasets without retraining, and
OpenGraph (Xia, Kao and Huang, Findings of EMNLP 2024) aims at zero-shot prediction on unseen graphs, including
recommendation. The transfer result can support the paper but cannot be its main claim of novelty.

**Decision rule for the claim about the network (written on 17 December 2026, before any comparison result on
the test item existed).** The paper claims that the design of LST (the link tokens and the EASE bias) does better
than known re-rankers only if both conditions hold on the test item with fold seed 0:
1. LST's HR@10 is higher than that of each comparison re-ranker (the DIN-style, MIR-style and PRM-style models
   and LambdaMART) on at least three of the five datasets, and on each of the three datasets whose files carry
   no time information (Pinterest-20, Gowalla, Yelp2018).
2. Removing the link tokens or the EASE bias (variants nolinks and nocc) lowers HR@10 on at least three of the
   five datasets, and the plain list transformer (variant plain) is below LST on at least three.
In the text, a difference is called a win only when the paired difference is at least twice its standard error;
smaller differences are reported as ties. If condition 1 or 2 fails, the network is not presented as better
than these re-rankers, and work goes back to design on development data before any writing.

**Diagnostic on development data (17 December 2026, after the first test results; no test item read).** Why do
the DIN-style and MIR-style re-rankers keep up with LST on the MovieLens-1M development target? `exp/diag_history.py`
gives them 32 random history items instead of the 32 most recent ones (CPU, three network seeds each; LST from
`dev_v4/logs/lsr_ml-1m_full_b.npz`). HR@10 / NDCG@10: LST 11.64 / 5.62; DIN 11.79 / 6.19 with recent history and
11.90 / 6.16 with random history; MIR 12.52 / 6.52 and 12.09 / 6.22. The order of the history is not their
advantage; their learned item vectors are. Split by the training popularity of the target item (fifths of the
users), MIR minus LST in HR@10 is +0.00 (SE 0.31) on the rarest fifth (1 to 217 interactions), +1.08, +1.17 and
+2.30 on the middle fifths, and -0.17 (SE 0.96) on the most popular fifth, where EASE alone is best (29.94 against
26.14 for LST). Item vectors help where items have hundreds of interactions; on rare items LST ties MIR and beats
DIN. Noise: the same MIR configuration gave 11.97 on the Mac GPU and 12.52 on the CPU, so on MovieLens-1M
differences of about half a point between single runs are within training noise. Logs:
`results/lsr/development/diag_history_{recent,random}_ml-1m_devlatest.log`.
SASRec runs: both datasets on the Mac GPU (MPS). The first MovieLens-1M attempt stopped at the first ranking
because MPS has no float64; the counts of better and tied items are now cast on the CPU (`exp/sasrec.py`,
`ranks`), which changes no number. A CPU run started in its place was stopped because it would have taken
more than half a day.

**SASRec on Amazon Beauty (test item, full ranking, 22,363 users).** Dropout 0.3 chosen on SASRec's own
validation item (each user's latest training interaction), three seeds: HR@10 8.02 (sd 0.08), NDCG@10 4.52,
HR@20 11.33, NDCG@20 5.35. Against the final runs (five fold seeds): EASE 7.85 / 4.55 / 10.76 / 5.28, FTR-MLP
8.25 / 4.76 / 11.22 / 5.51, LST 8.46 / 4.98 / 11.48 / 5.74. Paired over users: LST minus SASRec HR@10 +0.44
(SE 0.17), NDCG@10 +0.45 (SE 0.11), HR@20 +0.14 (SE 0.19), NDCG@20 +0.38 (SE 0.11); SASRec minus EASE HR@10
+0.17 (SE 0.18). The comparison leans toward SASRec: it reads every training interaction, including the one
item per user that EASE, FTR-MLP and LST hold out for validation and never see; the items ranked are the same
for all models (every item outside the user's training file). Beauty histories are short (median 5 items).
For MovieLens-1M, MPS ran out of memory twice because the loss selected the non-padding positions (a new array
size in every batch). The loss now ignores the padding positions instead, and the ranking mask is built on the
CPU; on the same inputs both give exactly the same ranks and the same loss as before (checked on the CPU). The
Beauty run used the earlier form.

**Yelp2018 final, five fold seeds (test, 31,668 users).** EASE 7.26 / 3.80 / 11.45 / 4.85; FTR-MLP 7.70 / 4.05 /
11.99 / 5.13; LST 7.99 / 4.19 / 12.46 / 5.32 (HR@10 / NDCG@10 / HR@20 / NDCG@20). Paired: LST minus EASE HR@10
+0.73 (SE 0.10), LST minus FTR-MLP +0.28 (SE 0.07). Copied from the Dell with the four Gowalla seeds done so far.

**MovieLens-1M test item is each user's latest interaction** (checked: for 100% of users it is at or after the
last training timestamp). That is the next-item task a sequence model is built for. SASRec's own validation
HR@10 on MovieLens-1M is about 30 (dropout 0.1, seed 1: 30.40), against LST's test HR@10 of 12.36; its test run
was still going when this was written. If the test number confirms it, the paper must say plainly that LST does
not read the order of the history and that, where the target is the latest item and order is strong (MovieLens),
a sequence model is far better; LST's scope is top-k recommendation without order, which covers three of the
five datasets (their files have no time information).

**Figures.** The figures of the paper are drawn by scripts that are kept with the manuscript, outside this
repository: the diagram of the network (every label follows exp/link_lists.py, exp/lsr.py and exp/fold_head.py) and
the chart of the main results (gain over EASE, +-2 SE, same calculation as exp/lsr_report.py). Rebuild the second
one after Gowalla fold seed 4.

**SASRec on MovieLens-1M (test item = latest interaction, full ranking, 6,040 users).** Dropout chosen on
SASRec's own validation item at seed 1: 0.1 gave 30.40, 0.3 gave 28.56, 0.5 gave 24.93. Dropout 0.1, three seeds:
validation HR@10 30.46 (sd 0.22); test HR@10 28.71 (sd 0.12), NDCG@10 16.08, HR@20 40.14, NDCG@20 18.96. Paired over
users against LST (five fold seeds averaged per user): LST minus SASRec HR@10 -16.36 (SE 0.57), NDCG@10 -9.58
(SE 0.36), HR@20 -20.87 (SE 0.63), NDCG@20 -10.72 (SE 0.35); SASRec minus EASE HR@10 +17.99 (SE 0.59). This agrees
with the published SASRec with cross-entropy on a MovieLens-1M latest-item split (HR@10 0.3152, Klenitskiy and
Vasilev, RecSys 2023; their preprocessing differs). On MovieLens the order of the ratings carries most of the
signal, and neither EASE nor LST reads order. The paper keeps MovieLens-1M (dropping it after this result would be
choosing datasets by outcome) and states the result in its scope and limitations: LST is for top-k recommendation
without order; where the target is the latest item and order is strong, a sequence model is far better; on Amazon
Beauty LST is better than SASRec (HR@10 +0.44, SE 0.17; NDCG@10 +0.45, SE 0.11); three of the five datasets have no
time information, so a sequence model cannot be used there.

**Gowalla final, five fold seeds (test, 29,858 users).** EASE 18.37 / 10.92; FTR-MLP 19.47 / 11.51; LST 20.66 / 12.47
(HR@10 / NDCG@10). Paired: LST minus EASE HR@10 +2.29 (SE 0.13), LST minus FTR-MLP +1.19 (SE 0.11). All five
datasets now have five fold seeds.

**Where the gains come from, by the popularity of the test item (an analysis made after the test runs; it
changes nothing in the models or the protocol).** Definitions fixed before any number was looked at: popularity of
an item = distinct users with it in the training file; test users sorted by the popularity of their test item and
cut into five equal groups, rarest first; per group, the seed-averaged hit minus EASE's, with its standard error;
reach = share of the group whose test item is in EASE's top 50. The numbers are section F of
`tables/lst/numbers.txt` (`lst_tables.py`).
LST minus EASE, HR@10 by group 1 to 5 (SE):
  MovieLens-1M   +1.59 (0.35)  +3.34 (0.55)  +3.51 (0.64)  +0.18 (0.85)  -0.48 (0.94)
  Amazon Beauty  +0.65 (0.12)  +0.85 (0.15)  +0.67 (0.16)  +0.56 (0.20)  +0.33 (0.28)
  Pinterest      +1.02 (0.12)  +0.61 (0.12)  +0.84 (0.12)  +0.19 (0.14)  -1.18 (0.20)
  Gowalla        +3.86 (0.25)  +3.03 (0.25)  +1.46 (0.26)  +1.82 (0.31)  +1.30 (0.39)
  Yelp2018       +0.57 (0.09)  +1.75 (0.16)  +2.22 (0.20)  +1.54 (0.23)  -2.44 (0.31)
Most popular group, FTR-MLP minus EASE: -2.60 (0.90), -0.06 (0.26), -1.64 (0.15), -0.56 (0.33), -3.16 (0.28);
LST minus FTR-MLP: +2.12 (0.77), +0.39 (0.23), +0.46 (0.16), +1.86 (0.33), +0.73 (0.24) (same dataset order).
Reading, by the 2 SE rule: LST beats EASE in all 15 cells of groups 1 to 3. On the most popular group LST loses
to EASE on Pinterest and Yelp2018, ties on MovieLens-1M and Amazon Beauty, and wins on Gowalla; FTR-MLP gives up
more there, and LST is above FTR-MLP on that group on every dataset (by 2 SE on four, not Beauty). On four
datasets (not Beauty) the two most popular groups give 60 to 82 percent of LST's overall edge over FTR-MLP.
Example of the ceiling: on MovieLens-1M's rarest group only 3.6 percent of test items are in EASE's top 50;
EASE hits 0.83 percent, LST 2.42. The groups' shares add up to each dataset's overall gain (checked). The paper
words this as a description; the design was not made for it.

**Comparison on Gowalla (test item, fold seed 0, 29,858 users; first dataset of the queue, 17 Dec 14:15).**
HR@10: EASE 18.37, FTR-MLP 19.48, smoothing 18.42, MLP on link statistics 19.82, LambdaMART 20.26, PRM-style 19.38,
DIN-style 19.03, MIR-style 19.15, plain list transformer 19.56, LST without link tokens 19.88, without attention
across the list 20.17, without the EASE bias 20.44, LST 20.57. LST minus each (SE): LambdaMART +0.31 (0.12), PRM
+1.19 (0.12), DIN +1.54 (0.13), MIR +1.42 (0.13), plain +1.01 (0.12), nolinks +0.69 (0.11), nolist +0.40 (0.10),
nocc +0.12 (0.09). Against the decision rule: condition 1 holds on Gowalla (each of the four is a win, at least
2 SE); for condition 2, removing the link tokens lowers HR@10 clearly, removing the EASE bias lowers it by 0.12,
which the text must call a tie. EASE rows of all runs equal the final run (check printed +0.00).

**Names in the paper (17 December 2026).** The paper presents LST as its method and stands on its own. The
six-feature head (`ftr` in the code, FTR-MLP in the notes above) is one of its baselines and is called
Feature-MLP there: a fold-trained MLP on six hand-made features of each candidate (EASE score, rank, popularity,
strongest link, share of positive links, strongest link over their sum). The code keeps its names (`lsr`, `ftr`).
The paper keeps one sentence on the order of work, because a reader needs it to judge the test results: LST was
designed on development data after the test results of Feature-MLP on MovieLens-1M, Pinterest-20 and Gowalla were
known; Amazon Beauty and Yelp2018 were added afterwards, and their test items were read once, after the design of
LST was fixed.

**Comparison on all five datasets, and the decision rule (test item, fold seed 0; judged 17 December 2026,
17:40).** The queue finished at 17:09 (Yelp2018 15:11, Pinterest-20 16:41, MovieLens-1M 16:55, Amazon Beauty
17:09). Strict check of the shortlists: every run's EASE rank of the test item equals the final run's for every
user (0 users differ, in every run on every dataset), so the Dell built the same lists as the Mac.
`exp/lsr_bar_check.py` judges the rule as written; it prints each model minus LST with its SE and their ratio.
HR@10 minus LST (SE), in the order LambdaMART, PRM-style, DIN-style, MIR-style:
- MovieLens-1M: -0.28 (0.31), -1.89 (0.28), +0.70 (0.33), +1.01 (0.32).
- Amazon Beauty: +0.27 (0.09), -0.37 (0.08), -0.03 (0.10), -0.03 (0.08).
- Pinterest-20: -0.30 (0.07), -0.20 (0.06), -0.30 (0.06), -0.26 (0.06).
- Gowalla: -0.31 (0.12), -1.19 (0.12), -1.54 (0.13), -1.42 (0.13).
- Yelp2018: -0.25 (0.09), -0.39 (0.09), -0.36 (0.09), -0.44 (0.09).
Ablation, variant minus LST in HR@10 (SE), in the order MovieLens-1M, Beauty, Pinterest-20, Gowalla, Yelp2018:
- nolinks: -0.68 (0.24), -0.13 (0.07), -0.18 (0.05), -0.69 (0.11), -0.21 (0.08).
- nocc: -0.50 (0.19), -0.04 (0.05), -0.10 (0.05), -0.12 (0.09), -0.14 (0.06).
- plain: -1.08 (0.26), -0.19 (0.07), -0.18 (0.06), -1.01 (0.12), -0.26 (0.08).
- nolist: -0.89 (0.23), -0.05 (0.06), -0.14 (0.05), -0.40 (0.10), -0.13 (0.06).
Verdict. Condition 1 holds on three of five datasets, Pinterest-20, Gowalla and Yelp2018 (LST above all four,
each by at least 2 SE), which are the three without time information. It does not hold on MovieLens-1M (DIN-style
and MIR-style are above LST, by 2.1 and 3.2 SE) or on Amazon Beauty (LambdaMART is above LST by 3.2 SE; DIN-style
and MIR-style are ties). Condition 2 holds on the strict reading: nolinks, nocc and plain are each below LST on all
five datasets, by at least 2 SE on four, three and five datasets. So both conditions hold, at the minimum for
condition 1. The paper may claim that LST beats these re-rankers on the three datasets without time information,
and must report the losses on MovieLens-1M and Amazon Beauty in the same place. NDCG@10 gives the same picture;
removing the EASE bias lowers NDCG@10 by at least 2 SE on all five datasets (ratios 4.1, 2.3, 2.3, 3.8, 3.5).
Trained baselines against LST (full ranking, HR@10, test; Yelp2018 baselines still running): MovieLens-1M best
SGL 9.33 against LST 12.36; Pinterest-20 best XSimGCL 7.91 (one seed) against 8.09, a margin still to be tested per
user; Gowalla best XSimGCL 15.82 against 20.66; Amazon Beauty best SimGCL 7.21 against 8.46. Every pipeline
(baselines, EASE, Feature-MLP, LST) trains without the same random validation item per user (one split file), so
the training data are the same; only SASRec saw one item more.

**Recent baselines, decided before any result (17 December 2026, about 18:00).** The newest trained baseline so
far is XSimGCL (2023). Three closed-form baselines are added: DEQL (Guo, Li, Zhou, Zhou and Jin, ICLR 2026,
"Generalizing Linear Autoencoder Recommenders with Decoupled Expected Quadratic Loss"), EDLAE (Steck, NeurIPS 2020,
the special case DEQL generalizes) and Turbo-CF (Park et al., SIGIR 2024, training-free graph filtering). The
author decided, before any run, that the paper reports all three with their results on every dataset, whether or
not they beat LST, and that the claims are limited to what holds. They are fit on the same training data as every
other model (training file minus the same validation item per user), their hyperparameters are chosen on the
validation item like EASE's, and they are evaluated with the same full ranking of the test item.
Search rules for the three, fixed before any run (selection by full-ranking validation HR@10, as for EASE; a grid
value at the edge is extended by one more step in that direction, at most twice):
- EDLAE (Steck 2020, zero diagonal): B = I - P diag(1 / diag P), P = (X^T X + diag(p / (1 - p) g + lam))^-1, g the
  item counts. Grid p in {0.1, 0.2, 0.33, 0.5, 0.8} times lam in {10, 30, 100, 300, 1000, 3000} (30 settings).
- DEQL (b > 0, a = 1 as in its paper; versions "L2" and "L2 + zero diagonal"). Its official code inverts
  H0 = c1 (X^T X + diag(p / (1 - p) g + L / c1)) with c1 = (1 - p)^2 p + (1 - p)^3 b^2, so the search uses
  lam = L / c1 on the same grid as EDLAE. Stage 1: at EDLAE's selected (p, lam), b in {0.25, 0.5, 0.75, 1, 1.5, 2}
  times the two versions (12 settings). Stage 2: at the selected (b, version), the neighbouring grid values of p and
  of lam (up to 8 more settings).
- Turbo-CF (official code: R normalised by user degree^-alpha and item degree^(alpha - 1), P = R^T R raised
  elementwise to the power s; filter 1: R P, filter 2: R (2P - P^2), filter 3: R (P + 0.01 (-P^3 + 10 P^2 - 29 P))).
  Grid alpha in {0.4, 0.5, 0.6, 0.7} times s in {0.6, 0.8, 1.0, 1.2, 1.4} times the three filters (60 settings).
  One change from the official code: an item or user without training interactions gets weight 0 instead of the
  infinite value the official code would produce.

Checks of exp/recent_baselines.py, made before any run of the grids (17 December 2026, about 20:35), on MovieLens-1M:
- DEQL: the item weights equal those of the official classes (models/model.py at commit 7d4a990ebc5b, run with
  stand-ins for world.py, sparsesvd and utils.compute_helper, which the file imports but these classes do not use)
  to within 1.3e-13 of the largest weight, for five settings that cover both versions (p 0.1 to 0.5, b 0 to 2,
  L2const 10 to 300).
- EDLAE: with b = 0 and a zero diagonal, the official DEQL code gives 1 / (1 - p) times the EDLAE closed form
  (difference 8.5e-15 of the largest weight after that rescaling). A constant factor leaves every ranking unchanged.
- Turbo-CF: the scores of the three filters equal those of the official normalisation (utils.py at commit
  233f7f4d62c3) and filters (main.py) to within 6.4e-6 of the largest score (float32), on the 3702 of 3706 items
  that have a training interaction. With the other 4 items included, the official code gives not-a-number for every
  score (it raises a zero item count to a negative power), which is why those items get weight 0 here.
- Ranking: the batched ranking of the runner equals graph_filter.full_ranks on the validation item, and EASE run
  through it (lambda 1000) gives the final runs' test rank for all 6040 users (HR@10 10.73).

**Transfer result (test item, fold seed 0; run on the Dell, report `results/lsr/transfer/report_test.txt`, made by
`exp/lst_transfer_report.py` on 17 December 2026, about 20:45).** Primary outcome, LST trained on the four other
datasets pooled minus EASE, HR@10 (SE; Holm-adjusted p over the five targets): MovieLens-1M -0.75 (0.38; 0.14),
Amazon Beauty -0.13 (0.10; 0.43), Pinterest-20 -0.10 (0.08; 0.43), Gowalla +0.85 (0.13; 1.3e-9), Yelp2018 +0.46
(0.10; 3.3e-5). So LST trained without any data of the target beats EASE on Gowalla and Yelp2018 and does not
differ from it after the correction on the other three (MovieLens-1M is lower, unadjusted p 0.048). Secondary:
the pooled LST is below the target's own LST on all five (-2.32, -0.76, -0.32, -1.33, -0.27; SE 0.07 to 0.37),
so training on the target always pays. Pooled LST minus the target's own FTR-MLP: -1.69 (0.35), -0.51 (0.11),
-0.19 (0.07), -0.20 (0.13), +0.01 (0.10). Pooled LST minus pooled FTR-MLP: -0.93 (0.29), +0.50 (0.09),
-0.09 (0.06), +0.34 (0.12), +0.16 (0.09). Single sources vary: Pinterest-20 to Yelp2018 gives +0.63 (0.10)
over EASE, close to Yelp2018's own LST (+0.71); MovieLens-1M is the weakest source on every target.
Correction to the protocol text above: the cap of 40,000 fold lists binds on Pinterest-20 and Gowalla (52,251
lists) but not on Yelp2018 (30,109 lists).
Two checks from the same files: Yelp2018's own LST, trained again in this experiment on the same machine and the
same lists, gives exactly the ranks of its final run (difference 0.00, SE 0.00). MovieLens-1M and Amazon Beauty,
whose final runs were made on the Mac, give -0.20 (0.11) and +0.03 (0.03) when trained again on the Dell, which
is the size of the machine-to-machine change.

**Recent baselines, first results (17 December 2026, 20:45 to 20:55).** Runs: Mac (`exp/recent_run.sh`, CPU)
MovieLens-1M, Pinterest-20, Amazon Beauty; Dell (CPU, nice 15, 5 threads) Gowalla then Yelp2018 for EDLAE and
DEQL, then Turbo-CF for both (`~/dev_v4/run_recent_turbo.sh` waits for the first chain). Report:
`exp/recent_compare.py` (paired per user against LST of fold seed 0, 2-SE rule, and per fold seed of LST).
- One property seen in the search and then checked: with a zero diagonal, DEQL's weights equal EDLAE's times
  1 / (1 - p) for every b (MovieLens-1M, p 0.5, lam 100, b 0.25, 1 and 2: ratio 2.000000000000 on every
  off-diagonal weight), when the L2 weight is held as lam = L2const / c1, as in this search. So the
  zero-diagonal DEQL ranks exactly like EDLAE, and b matters only in the version without the zero diagonal. (In
  the DEQL paper's own grid, L2const is fixed while b changes c1, so there b acts through the effective L2 weight.)
- MovieLens-1M (test item, HR@10 / NDCG@10): EDLAE 10.78 / 5.38 (p 0.5, lam 100), DEQL 10.79 / 5.40 (p 0.5,
  lam 100, b 0.25, no zero diagonal), Turbo-CF 8.31 / 4.29 (alpha 0.7, s 1.0, filter 2), EASE 10.73 / 5.36.
  LST minus each, HR@10: EDLAE +1.72 (SE 0.33), DEQL +1.71 (0.33), Turbo-CF +4.19 (0.39), all wins, also on
  NDCG@10 and for every fold seed of LST (+1.47 to +1.77 against DEQL).

**Continuation of the DEQL search (written on 18 December 2026, about 11:13, AFTER the test results of the
search above had been read; the paper labels it as a change made after the test runs).** The search fixed in
advance ended with DEQL's selected (p, lam) at a corner of the stage-2 neighbourhood on Pinterest-20 (p 0.33,
lam 300) and on Yelp2018 (lam 300), so DEQL's best setting may lie outside what was tried, and a reader could fairly
say it was under-tuned. EDLAE and Turbo-CF ended inside their grids on all five datasets. Rule, applied to all five
datasets in the same way: from DEQL's selected setting, repeat (a) b over the grid of b (with the edge rule) times
the two versions at the selected (p, lam), then (b) the neighbouring values of p and of lam, on the grids widened by
the edge values, at the selected (b, version); stop when a round does not change the selection, after at most
three rounds. Selection by validation HR@10 as before; the test item is read once for the final selection (or the
earlier result is kept if the selection does not change). Both results are kept: the search fixed in advance and
this continuation. Script `exp/recent_deql_more.py`; files `deql_cont_<name>`.

**Outcome of the continuation (runs ended 18 December 2026, 12:02; logs
`results/lsr/recent/logs/deql_cont_<name>.log`).** The selection did not change on any dataset, and the rule stopped
after its first round everywhere. Settings added: MovieLens-1M 0, Amazon Beauty 0, Pinterest-20 16, Gowalla 0,
Yelp2018 14; on the three datasets with 0, every setting of the round had already been tried in the search fixed
in advance. The test results of DEQL are therefore those of the search fixed in advance (the test item was not
read again), and the paper reports one result for DEQL and says that the search was continued after the test runs.

**Recent baselines, search fixed in advance: all five datasets (runs ended 18 December 2026, 08:04; report
`results/lsr/recent/compare_report.txt` by `exp/recent_compare.py`).** Test item, full ranking; LST of fold seed 0
minus each model, HR@10 (SE), in the order MovieLens-1M, Amazon Beauty, Pinterest-20, Gowalla, Yelp2018:
- EDLAE: +1.72 (0.33), +0.52 (0.09), +0.29 (0.07), +1.83 (0.14), +0.67 (0.10).
- DEQL: +1.71 (0.33), +0.52 (0.09), +0.28 (0.07), +1.66 (0.14), +0.33 (0.09).
- Turbo-CF: +4.19 (0.39), +1.62 (0.13), +0.59 (0.08), +3.87 (0.18), +0.72 (0.12).
Every difference is a win at 2 SE (the smallest is DEQL on Yelp2018, 3.7 SE), on NDCG@10 as well, and LST of every
fold seed is above each model on every dataset. Test HR@10 of the baselines: EDLAE 10.78, 7.93, 7.80, 18.74, 7.31;
DEQL 10.79, 7.93, 7.81, 18.91, 7.65; Turbo-CF 8.31, 6.83, 7.50, 16.70, 7.26 (EASE 10.73, 7.85, 7.80, 18.37, 7.26).
DEQL improves on EDLAE clearly only on Yelp2018 (+0.34); on Amazon Beauty its selected version is the zero-diagonal
one, which ranks exactly like EDLAE (see above). Turbo-CF is below EASE on four datasets and equal on Yelp2018 (same
number of hits, 2,298, but 1,380 users differ). Every selected setting of EDLAE and Turbo-CF lies inside the values
tried; for DEQL see the continuation above.

**Trained baselines, all runs finished (worker queue empty on 18 December 2026, 10:04), compared per user
(`exp/trained_compare.py`, report `results/lsr/trained/compare_report.txt`).** The trained baselines' result files
hold each test user's full-ranking rank (`rank_full`, from `run_exp.eval_fullrank`: training and validation items
masked, the target never masked, mid-rank ties, the same rules as `graph_filter.full_ranks`), for the configuration
`exp/plan.py` selects on validation (copied with the selection list to `results/lsr/trained/`). One selection was
blocked: MF on Amazon Beauty with L2 weight 1e-4 had stopped at the epoch cap. Its full-ranking validation HR@10, the
selection metric, peaked at 7.28 at epoch 1340 and was flat or falling at the cap, far below the best grid point
(L2 weight 0.01, 9.73), so it was waived on 18 December 2026 (`exp/results/bty_mf_reg0.0001_s1.waived`,
reason inside, logged in `exp/plan_history.txt`); no run was added. LST of fold seed 0 minus each (per-user outcome
averaged over the method's seeds), HR@10 (SE), in the order MovieLens-1M, Amazon Beauty, Pinterest-20, Gowalla,
Yelp2018:
- MF: +3.39 (0.39), +1.86 (0.16), +1.92 (0.12), +8.41 (0.22), +2.66 (0.15).
- NeuMF: +4.06 (0.38), +3.92 (0.17), +2.95 (0.12), +11.17 (0.23), +4.14 (0.16).
- LightGCN: +3.52 (0.40), +1.66 (0.15), +0.92 (0.10), +5.85 (0.19), +1.43 (0.13).
- SGL: +3.17 (0.39), +1.56 (0.16), +0.95 (0.11), +5.77 (0.21), +1.63 (0.15).
- SimGCL: +5.15 (0.42), +1.24 (0.16), +0.26 (0.10), +4.79 (0.20), +0.57 (0.14).
- XSimGCL: +3.33 (0.39), +1.31 (0.15), +0.17 (0.10), +4.75 (0.20), +0.43 (0.14).
All wins at 2 SE except XSimGCL on Pinterest-20: +0.17 (1.8 SE), a tie, also on NDCG@10 (+0.09, SE 0.05) and with
LST averaged over its five fold seeds (+0.18, SE 0.10). The paper must call it a tie. Yelp2018 test HR@10: MF 5.32,
NeuMF 3.84, LightGCN 6.55 (3 seeds), SGL 6.35, SimGCL 7.41, XSimGCL 7.55, against LST 7.98 (fold seed 0).

**Trained baselines: extension of the grids at their edges (rule written on 18 December 2026 at 14:08 GMT, before any
of these runs; the test results of every model of the study were known at that time).** A check of the finished
draft found that the grids of the trained baselines (`exp/plan.py`) were not extended where the selected value is
the smallest or the largest value tried, unlike those of the closed-form baselines. The validation results of all
119 grid runs are in `results/lsr/trained/grid/`. The cases:
- SGL: the weight of the contrastive term is at its smallest value (0.005) on all five datasets.
- SimGCL: smallest value (0.05) on MovieLens-1M and Amazon Beauty; largest value (0.5) on Pinterest-20 and on
  Yelp2018 (there in the two-layer setting).
- XSimGCL: the larger of its two values (0.2) on all five datasets.
- LightGCN: smallest L2 weight (1e-5) on Gowalla.
- NeuMF: larger of its two weight decays (1e-5) on Pinterest-20 and Yelp2018.

Not cases: MF (every selection inside its grid), LightGCN on the other four datasets, SimGCL on Gowalla, NeuMF on
MovieLens-1M, and NeuMF with weight decay 0 on Amazon Beauty and Gowalla (zero is the end of the range, nothing
lies beyond it). The one case where the validation results are clearly not flat at the edge is SimGCL on
MovieLens-1M (19.65 at weight 0.05 against 9.39 to 9.97 at the other settings).

The rule:
1. One hyperparameter per model is extended, the one its grid varies in order: the L2 weight (MF, LightGCN), the
   weight decay (NeuMF), the weight of the contrastive term (SGL, SimGCL, XSimGCL). Everything else stays as in
   the selected setting: the number of layers, the noise size and the temperature (which were set by two released
   settings, not searched), and the L2 weight that SGL, SimGCL and XSimGCL take from LightGCN.
2. Values are added beyond the edge one at a time, on the scale of the grid. L2 weight and weight decay: factors
   of ten (1e-6, 1e-7, 1e-8 below 1e-5; 1e-4, 1e-3, 1e-2 above 1e-5). Contrastive weight: the values 1, 2, 5 of
   each decade (0.002, 0.001, 0.0005 below 0.005; 0.02, 0.01, 0.005 below 0.05; 1, 2, 5 above 0.5; 0.5, 1, 2
   above 0.2).
3. Each added value is trained once with seed 1 by the unchanged runner (`run_exp.py`) on the same machine, with
   exactly the arguments that `exp/plan.py` gives a grid point of that model and dataset (data arguments, caps,
   early stopping). The files go to `exp_ext/` on the Dell, so the files of the original grid stay as they are.
4. A case continues while the newest value has a higher full-ranking validation HR@10 than every value tried
   before for that model and dataset (original grid and added values). It stops at the first value that does
   not (the maximum then lies inside the values tried), or after three added values. A run that diverges, ends
   with an error, or fails twice counts as not higher. A run that ends at its epoch cap or time limit counts with
   the validation result it reached and is named in the report.
5. Selection: the highest validation HR@10 over the original grid and the added values; a tie keeps the earlier
   setting, as in `exp/plan.py`. The test item plays no part in any step.
6. If a selection changes, the new setting is trained with the remaining seeds of the original design (three
   seeds for a baseline on MovieLens-1M and one elsewhere; LightGCN five and three), and the paper compares LST
   with the new selection. The result of the original selection is reported next to it. If a selection does not
   change, the reported result stays and the paper says that the extension changed nothing for that case.
7. SGL, SimGCL and XSimGCL keep the L2 weight of LightGCN's original selection in all runs of this extension. If
   the extension selects another L2 weight for LightGCN on Gowalla and its validation HR@10 is above that of the
   original selection by more than two standard errors of a validation hit rate (about 0.44 points there), the
   grids of the three models on Gowalla are run again with the new weight; otherwise the weight stays and the
   paper says so.
8. The paper reports every added value with its validation result, the selections that changed, both test
   results where one changed, and that the extension was made after the test runs. All counts of wins, ties and
   losses against the trained baselines are computed again with the new selections, whatever the outcome. LST
   and Feature-MLP are not touched.
9. Order (one run at a time on the Dell's GPU): SimGCL on MovieLens-1M; XSimGCL on the five datasets; the other
   three cases of SimGCL; LightGCN; NeuMF; SGL; then the seeds of changed selections.

Script `exp/grid_extension.py` (it takes the arguments and tags from `exp/plan.py` and checks that the cases it
derives from the grid files are the ones listed above). Expectation, written down before the runs: SimGCL on
MovieLens-1M should improve, because LightGCN, which SimGCL becomes at weight zero, reaches 22.85 on validation
there; in the other cases the validation results near the edge differ by about one standard error or less, so
few selections should change. Smallest margins that the outcome could change (LST of fold seed 0 minus the
baseline, test HR@10): XSimGCL on Pinterest-20 +0.17 (SE 0.10, a tie already), SimGCL on Pinterest-20 +0.26 (0.10),
XSimGCL on Yelp2018 +0.43 (0.14), SimGCL on Yelp2018 +0.57 (0.14).

**Preparation of the files of the LST study for this repository (18 December 2026, while the runs of the
extension were going on; no model was run for it).**
1. The logs, and the `args` field of some result files, held the folder names of the two machines. They were
   shortened with `exp/clean_paths.py` (71 logs and 50 `.npz` files). The script checks that every numeric array
   of a result file is unchanged before it replaces the file, and the ledger of the paper's numbers was identical
   before and after.
2. The run files of the trained recommenders on Amazon Beauty and Yelp2018 were copied from the Dell into
   `exp/results/` and `exp/logs/`, next to those of the first three datasets. Working copies of the selected runs
   and of the grid runs, kept until then under `results/lsr/trained/`, were byte-identical to these files (223
   files) and were removed. The scripts now find the runs through `exp/trained_runs.py`.
3. `exp/plan.py` of this repository was brought in line with the plan file on the Dell, which had the two
   added datasets. Its fingerprint, e56fd48b1ec0, equals the last plan line of `exp/plan_history.txt`, and it
   writes the same 182 job lines as `exp/queue.txt`.
4. The script that computes the numbers of the paper was moved into the repository as `lst_tables.py`. Its
   output, `tables/lst/numbers.txt`, did not change, apart from two lines that name where files are.

**Extension of the grids: the first case is closed (18 December 2026, 15:40 GMT).** SimGCL on MovieLens-1M with the
added weight 0.02 reached a validation HR@10 of 18.13 (best epoch 190, 270 epochs, early stop, 84 minutes), below
the 19.65 of the grid's smallest weight, 0.05. By point 4 of the rule the case is closed after this one value and
the selection stays at 0.05. The expectation written with the rule, that SimGCL on MovieLens-1M would improve, was
wrong. No further value is tried in this case, because the rule fixed the stopping point before the runs. The run
was checked against the selected run of the grid: its arguments differ only in the weight, the output folder and
the tag, and the machine, the versions of the code and of PyTorch, the graph product and the data (with the
checksum of the validation items) are the same.

**Extension of the grids: the first added value that does better (19 December 2026, 01:00 GMT).** Thirteen of the
17 cases are closed, each after one added value, and no selection has changed in them (the values are in
`exp_ext/logs/driver.out`). The fourteenth, SGL on Pinterest-20, is the first where an added value did better: the
weight 0.002 reached a validation HR@10 of 10.60 against the 10.46 of the grid's smallest weight, 0.005 (best
epoch 210, 260 epochs, early stop, 125 minutes). By point 4 of the rule the case continues with 0.001, which is
running, so the selection for SGL on Pinterest-20 will change to 0.002 or to a smaller weight. The run was checked
against the selected run of the grid in the same way as the first one: its arguments differ only in the weight,
the output folder and the tag, and the machine, the versions of the code and of PyTorch, the graph product and the
data are the same. I also read its result on the test item before the case was closed: HR@10 7.23 against 7.14
for the selected run of the grid. This reading cannot change the selection, which the rule fixes by the validation
item alone. The difference of LST from SGL on Pinterest-20, +0.95 with a standard error of 0.10 in the ledger,
would shrink by about 0.09 points with this weight. The design has one seed for SGL on Pinterest-20, so no run
with further seeds follows for this case. Runs with the smaller weights take longer than the runs of the grid
(125 minutes against 82 on Pinterest-20), so the queue will end later than first estimated.

**Extension of the grids: the outcome (19 December 2026; the queue ended at 08:24 GMT).** All 17 cases are closed
(`python exp/grid_extension.py --plan`, `exp_ext/summary.json`, section O of `tables/lst/numbers.txt`). The
extension took 18 runs and 18.1 hours on the graphics card of the Dell, from 18 December 14:16 to 19 December
08:24 GMT. Every run ended by early stopping. No run crashed or diverged, and the driver did not halt. The driver
made every decision of the rule by itself from the validation results; no value was chosen by hand.

| Model | Dataset | Selected on the grid (validation HR@10) | Added values (validation HR@10) | Selection |
|-------|---------|------------------------------------------|----------------------------------|-----------|
| SimGCL | MovieLens-1M | 0.05 (19.65) | 0.02 (18.13) | unchanged |
| XSimGCL | MovieLens-1M | 0.2 (23.87) | 0.5 (10.91) | unchanged |
| XSimGCL | Amazon Beauty | 0.2 (10.42) | 0.5 (9.79) | unchanged |
| XSimGCL | Pinterest-20 | 0.2 (11.77) | 0.5 (11.50) | unchanged |
| XSimGCL | Gowalla | 0.2 (16.08) | 0.5 (15.61) | unchanged |
| XSimGCL | Yelp2018 | 0.2 (7.25) | 0.5 (7.14) | unchanged |
| SimGCL | Amazon Beauty | 0.05 (10.49) | 0.02 (10.31) | unchanged |
| SimGCL | Pinterest-20 | 0.5 (11.69) | 1 (11.24) | unchanged |
| SimGCL | Yelp2018 | 0.5 (7.12) | 1 (6.85) | unchanged |
| LightGCN | Gowalla | 1e-5 (14.93) | 1e-6 (14.85) | unchanged |
| NeuMF | Pinterest-20 | 1e-5 (7.38) | 1e-4 (5.76) | unchanged |
| NeuMF | Yelp2018 | 1e-5 (3.96) | 1e-4 (2.77) | unchanged |
| SGL | Amazon Beauty | 0.005 (10.23) | 0.002 (10.20) | unchanged |
| SGL | Pinterest-20 | 0.005 (10.46) | 0.002 (10.60), 0.001 (10.59) | changed to 0.002 |
| SGL | Gowalla | 0.005 (15.05) | 0.002 (15.03) | unchanged |
| SGL | Yelp2018 | 0.005 (6.32) | 0.002 (6.26) | unchanged |
| SGL | MovieLens-1M | 0.005 (23.89) | 0.002 (23.41) | unchanged |

1. Sixteen cases closed after one added value, with the selection unchanged. In the seventeenth, SGL on
   Pinterest-20, the weight 0.002 was higher than the grid's best by 0.14 points, which is about one standard
   error of a validation HR@10 there (0.13). The next weight, 0.001, was not higher, so the case closed with the
   selection changed to 0.002. The design has one seed for SGL on Pinterest-20, so no run with further seeds
   followed (point 6).
2. Point 7 does not apply: the L2 weight of LightGCN on Gowalla stays at 1e-5, so SGL, SimGCL and XSimGCL keep
   the L2 weight they took from LightGCN on every dataset.
3. Test item. SGL on Pinterest-20 goes from HR@10 7.14 and NDCG@10 3.58 (weight 0.005) to 7.23 and 3.64 (weight
   0.002). LST of fold seed 0 minus SGL goes from +0.95 to +0.86 points of HR@10 (standard error 0.11 both), and
   SGL minus EASE from -0.66 to -0.57. All three stay a win for LST and a loss for SGL against EASE. The counts of
   LST against the six trained recommenders are 29 wins, 1 tie and 0 losses in HR@10, in NDCG@10 and with LST of
   five fold seeds, the same with the selections of the grids alone and with the selections after the extension.
   No verdict changed. The four smallest margins named with the rule belong to SimGCL and XSimGCL, whose
   selections did not change. The paper compares LST with the new selection of SGL on Pinterest-20 and reports
   the result of the grid's selection next to it (point 6).
4. The expectations written with the rule. That SimGCL on MovieLens-1M would improve was wrong (entry of 15:40
   GMT above). That few selections would change held: one did. One phrase of that paragraph was not exact,
   "LightGCN, which SimGCL becomes at weight zero". The read-out of SimGCL and XSimGCL in `run_exp.py` (class
   `NoiseGCL`, as in the authors' SELFRec code) averages the layers 1 to L and leaves out the embeddings before
   the first layer, while LightGCN averages all of them. SimGCL without its contrastive term is therefore LightGCN
   with another read-out. The supplement of the paper had the same phrase and now states the difference. It also
   says that the result of SimGCL on MovieLens-1M may still be too low: the validation result is 9.97 at weight
   0.1, 19.65 at 0.05 and 18.13 at 0.02, LightGCN reaches 22.85, and the rule ended the search after one value.
5. Checks of the files.
   - The 57 files of the extension (18 `.json`, 18 `.npz`, 18 run logs, `driver.out`, `RULE.md`, `summary.json`)
     were copied from the Dell into `exp_ext/`. The SHA-256 of every file was the same on both machines. The text
     of `RULE.md`, written on the Dell before the runs, is the rule entry above.
   - `exp/clean_paths.py` then shortened the folder names of the Dell in 14 logs: the first line of 13 run logs
     (a warning of PyTorch that names the folder of the script) and the first line of `driver.out`. The 36 result
     files, `RULE.md` and `summary.json` still have the checksums of the Dell.
   - `python exp/check_extension_runs.py` passes for 18 of 18 runs. For each run it checks: the tag is an added
     value of the rule; the stored arguments are those `exp/plan.py` gives for that value; machine, device,
     PyTorch and graph product equal those of the selected run of the grid, and the code is a checked version;
     the data (with the checksum of the validation items) and the protocol are the same; the arguments differ
     from the selected run of the grid only in the extended hyperparameter, the tag and the output folder; no
     batch was non-finite and the result did not change when the stored network was loaded again; the file with
     the results per user holds the same users, and its ranks give the HR@10 and NDCG@10 of the `.json` file.
   - Two runs pass with a note, both on Gowalla, and they are the two lines "arguments that differ" in
     `exp_ext/logs/driver.out`. The selected run of the grid for LightGCN, `gow_lgn_reg1e-05_s1`, was made with
     the first version of the code and with limits of 1,000 epochs and 600 minutes ("Epoch limits" in Part 2).
     The added run `gow_lgn_reg1e-06_s1` has the limits `exp/plan.py` gives now (2,000 epochs, 900 minutes) and
     the two options that later versions of the code added, at their defaults (`--cl_sep 0`, no `--dev`). Both
     runs ended by early stopping after 385 epochs and 42 minutes, so no limit played a part. The selected run of
     the grid for XSimGCL on Gowalla was made before the option `--dev` existed; the added run has it at its
     default. The three versions of the code are the ones `exp/plan.py` lists as checked to give the same outputs.
   - `python exp/grid_extension.py --summary` in this repository gives the content of `exp_ext/summary.json`,
     which the driver wrote on the Dell, apart from the time of writing. `exp/grid_extension.py` here has the same
     SHA-256 as the copy that ran on the Dell.
6. The ledger. `lst_tables.py` reads the selections after the extension through `exp/trained_runs.py`. Against the
   ledger before the extension, two lines changed (SGL on Pinterest-20 in section C, and the line of SGL minus
   EASE in section K) and the rest was added: the line "selection on the grid alone" under SGL on Pinterest-20,
   the counts with the selections of the grids alone, and section O. Every other line is identical. Section N
   still marks the selection on the grid.

**Token channels: the plan, written before any run (19 December 2026, 14:48 GMT).** A reader of the draft pointed
out that the variant "without link tokens" removes six numbers per token at once: three that hold an EASE weight
(the forward weight, the reverse weight and the relative size of the forward weight) and three that are ordinary
statistics of the interaction matrix (co-occurrence, cosine and the popularity of the history item). The runs so
far therefore do not say whether the gain of the tokens needs the EASE weights in them. The analysis below is made
after all test results of LST were known. LST is not changed by it.

1. What is run. `exp/lsr_tokens.py` trains the frozen network with the code of `exp/lsr.py`, unchanged, on the
   cached lists of fold seed 0 (the lists of the comparison runs). It only sets the numbers of a token that a
   variant leaves out to zero after standardization, which is their mean over the training tokens, in the training
   lists and in the scored lists. Four variants: `full` (all six numbers; the frozen model, trained again on the
   same machine as the reference of this analysis), `weights` (forward weight, reverse weight, relative size),
   `terms` (forward weight and relative size, the terms of the EASE sum alone) and `stats` (co-occurrence, cosine,
   popularity). Everything else is equal in the four: the shortlists, the tokens that are kept for a candidate
   (the 12 largest and the 4 smallest forward weights), the list features, the user numbers, the weights between
   the candidates, the size of the network, the loss, the recipe and the three network seeds. All five datasets,
   on the Dell (CUDA), validation item and test item: `bash exp/lsr_tokens.sh data/<name> <lambda> <cache dir>
   [--recent]`, results in `results/lsr/tokens/`.
2. What the variants do not separate. The variant `stats` still depends on EASE in four ways: the shortlist, the
   list features (the score, the position and three statistics of the links), the choice of the tokens that are
   kept, and the attention bias. The analysis is about the numbers inside the tokens only.
3. How the result will be read (fixed now). Differences are paired over the test users, in HR@10 and NDCG@10,
   with standard errors as in the paper. The main comparison is `full` minus `stats`.
   - "The EASE weights in the tokens add to the statistics" is claimed only if `stats` is below `full` in HR@10
     on at least four of the five datasets and the difference is at least two standard errors in at least five
     of the ten cases (five datasets, two metrics).
   - "The gain of the tokens does not need the EASE weights in them" is stated if `stats` is within two standard
     errors of `full` in at least eight of the ten cases and below `full` in HR@10 on fewer than four datasets.
     The paper then describes the tokens as statistics of the links and no longer says that the gain comes from
     reading the weights.
   - Any other outcome is reported as undecided, and the paper claims only that the tokens as a whole help.
   For the main comparison in HR@10, a paired randomization test (100,000 sign changes) with the Holm adjustment
   over the five datasets is given as well. `full` minus `weights`, `full` minus `terms`, `weights` minus `stats`
   and each variant minus the variant without link tokens of 17 December (same machine) are described with the
   same rule of two standard errors. The difference between `full` of this analysis and the final run of fold
   seed 0 is reported too: it is the effect of a second training, on another device for four of the datasets.
   All results are reported, whichever way they go.
4. Expected run time: about 35 minutes per variant for the five datasets together.
5. Times. This entry was saved at 14:48 GMT. Before the runs, each of the variants `stats` and `terms` was tried
   once on Amazon Beauty with one network, one epoch and the validation item only, to see that the numbers left
   out are zero in the training lists and in the scored lists; no accuracy was printed or read. The runs started
   on the Dell at 14:50 GMT (`exp/lsr_tokens.py` with SHA-256 `37e39b59`, `exp/lsr.py` with `1e2d392e`).

**Additions to the tables program after a reader's review of the draft (19 December 2026, 16:00 GMT).** `lst_tables.py`
gained three blocks that train nothing and read only files that were already there. Block P reads the line "each
network alone" of the 25 final-run logs: one network of LST alone is on average 0.03 to 0.09 points of HR@10 below
the average of three networks, and each of the 75 single networks is above the five-seed mean of Feature-MLP of its
dataset (the logs print two decimals, and the ranks of the single networks were not saved, so there is no standard
error). Block Q counts, in the files of the sampled protocol, the users whose test item is also among its own 99
sampled items: 156 on MovieLens-1M and 559 on Pinterest-20 (the released files), none on the other three; the
evaluation does not count this copy (`exp/fold_head.py`, `evaluate`, `drop_dup`). Block R forms, from the saved ranks
of the ablation variants, the gain from each of the two new inputs alone and together: added alone to the plain list
transformer, the link tokens raise HR@10 by at least two standard errors on three datasets and the attention bias on
two; the two together do on all five; no interaction is larger than twice its standard error. The rows of the main
table now carry a mark for "fold seed 0" or "mean over five fold seeds". All of this was computed after the test
runs. No earlier line of `tables/lst/numbers.txt` changed.

**Token channels: the result (19 December 2026, 16:40 GMT).** The runs ended at 16:11 GMT, every dataset with exit
code 0. The 20 result files and their logs were copied to `results/lsr/tokens/`; the SHA-256 sums of the 20 files
are equal on both machines. The numbers are block S of `tables/lst/numbers.txt`, and `lst_tables.py` applies the
rule of the plan above and prints its outcome.

Main comparison, `full` minus `stats`, on MovieLens-1M, Amazon Beauty, Pinterest-20, Gowalla and Yelp2018: HR@10
+0.03 (SE 0.18), +0.03 (0.05), -0.03 (0.04), +0.07 (0.08), +0.02 (0.06); NDCG@10 +0.08 (0.09), +0.00 (0.02), +0.00
(0.01), +0.03 (0.04), +0.01 (0.02). None of the ten differences reaches one standard error (the largest is 0.96 of
its standard error). Randomization test in HR@10: p 0.93, 0.57, 0.52, 0.42 and 0.74, each 1 after the Holm
adjustment.

Outcome by the rule: the third one, undecided. The first statement needs five cases of at least two standard errors,
and there is none. The second statement needs `stats` below `full` in HR@10 on fewer than four datasets; it is below
on four, each time by less than its standard error (0.02 to 0.07 points). The paper therefore claims only that the
tokens as a whole help.

Descriptions. `full` minus `weights` is positive on all five datasets in HR@10 (+0.05 to +0.49; at least two
standard errors in six of the ten cases). `weights` minus `stats` is negative on all five (-0.04 to -0.43; four of
the ten cases). Against the variant without link tokens of 17 December: `terms` -0.01 to +0.13 (no case of two
standard errors in either metric), `weights` +0.07 to +0.28 (four cases), `stats` +0.12 to +0.71 (eight cases),
`full` +0.15 to +0.78 (ten cases). `full` minus the final run of fold seed 0: -0.20, +0.03, -0.02, +0.09 and, on
Yelp2018, the same rank of the test item for every user.

What follows for the text. The idea from which the design started, that the network gains by reading the single
weights that the EASE sum adds up, is not supported: tokens with the weights alone are below tokens with the
statistics alone on every dataset, and tokens with the terms alone do not differ from no tokens. The opposite
statement, that the weights are not needed, is not made either, because the rule does not allow it. Every sentence
of the paper and of the README that said or implied that the gain comes from reading the weights was reworded on
the same day. LST itself was not changed. The analysis does not separate the other roles of EASE: the shortlist,
the list features, the choice of the links that become tokens and the attention bias.

A note on the record: the plan above was saved in the working copy at 14:48 GMT, before the runs, but it was not
committed then. Plan and result enter the repository together, in a commit made after the runs, so the history of
the repository does not show their order.

**Roles of the EASE weights: the plan, written before any run (19 December 2026, 17:33 GMT).** The token analysis
above left three places in which LST still uses single EASE weights or their sums: the choice of the links that
become tokens (for a candidate, the history items with the 12 largest and the 4 smallest forward weights), the
attention bias (the EASE weights between two candidates), and the list features. The analysis below asks whether
the first two need the EASE weights. It is made after all test results of LST were known. LST is not changed by it.

1. What is run. Two new programs, and no change in any earlier file.
   - `exp/link_roles.py` forms every world of fold seed 0 again (validation item, test item, five folds) with the
     functions of `exp/link_lists.py` and `exp/ease_head.py`: same pairs, same EASE fit, and the shortlists of the
     cache. For these shortlists it writes what other rules would give: `Tcos`, the tokens of the 16 history items
     with the largest cosine to the candidate (ties in the order of the history); `Trand`, the tokens of 16 history
     items drawn at random, separately for every candidate; and `CCcos`, the cosine between two candidates, zero on
     the diagonal, in place of their EASE weights. A token holds the same numbers as before; only the choice of the
     history items differs. A history of at most 16 items gives the same links under every rule.
   - `exp/lsr_roles.py` trains the frozen network with the code of `exp/lsr.py`, unchanged, and only exchanges
     these arrays when a world is loaded. Four variants:
     `sel-cos` (links chosen by cosine, all six numbers in a token, EASE bias),
     `sel-rand` (links chosen at random, all six numbers, EASE bias),
     `bias-cos` (links chosen by the EASE weights as in LST, bias from the cosine, in both of its two channels),
     `noweights` (tokens with the three statistics only, as in `stats` of the token analysis, links chosen by
     cosine, bias from the cosine: no single EASE weight is left in the tokens, in the choice of the links or in
     the bias).
     Everything else is equal: the shortlists, the list features, the user numbers, the size of the network, the
     loss, the recipe and the three network seeds. All five datasets, on the Dell (CUDA), validation item and test
     item: `bash exp/lsr_roles.sh data/<name> <lambda> <cache dir> <dir for the new arrays> [--recent]`, results in
     `results/lsr/roles/`.
   - The reference is `full` of the token analysis (`results/lsr/tokens/lsr_tok-full_<name>.npz`): the frozen
     model trained on the same lists, by the same code, on the same machine. It is not trained again.
2. What the variants do not separate. In every variant EASE still forms the shortlist and gives the list features
   (its score, the position, the popularity and three summaries of the weights of the links). Only one other
   similarity, the cosine, and one other choice by a similarity are tried. One fold seed, one training per variant.
3. How the result will be read (fixed now). Differences are paired over the test users, in HR@10 and NDCG@10, with
   standard errors as in the paper. For each of the four variants V the comparison is `full` minus V, and the rule
   of the token analysis is applied to it without change:
   - "The EASE weights add in this role" is claimed only if V is below `full` in HR@10 on at least four of the five
     datasets and the difference is at least two standard errors in at least five of the ten cases (five datasets,
     two metrics).
   - "This role does not need the EASE weights" is stated if V is within two standard errors of `full` in at least
     eight of the ten cases and below `full` in HR@10 on fewer than four datasets.
   - Any other outcome is reported as undecided for that role, and the paper makes no claim for it either way.
   What each statement means: for `bias-cos`, that the EASE weights between the candidates add to their cosine as
   attention bias, or that the bias does not need them; for `sel-cos`, that the choice of the links by the EASE
   weights adds to a choice by cosine, or that it does not need them; for `sel-rand`, that it matters which links
   are read, or that links drawn at random do as well; for `noweights`, that LST needs single EASE weights in at
   least one of the three places, or that it needs them in none. If the second statement holds for `noweights`,
   the paper describes LST as a re-ranker of the shortlist of EASE that reads co-occurrence links, and neither the
   title nor the text may say that it re-ranks from the weights.
   For each of the four comparisons in HR@10, a paired randomization test (100,000 sign changes) with the Holm
   adjustment over the five datasets is given as well. Described with the same rule of two standard errors, without
   a statement attached: `bias-cos` minus the variant without the bias of 17 December; `sel-cos` and `sel-rand`
   minus the variant without link tokens; `noweights` minus `stats` of the token analysis, minus the plain list
   transformer, minus Feature-MLP and minus EASE; and the comparisons of `sel-cos` and `sel-rand` among the test
   users with more than 16 training items, the only users for whom a choice is made. Also given: the share of
   these users, and how many of the 16 links of the frozen rule each other rule keeps on average.
   All results are reported, whichever way they go.
4. Checks that read no accuracy. `exp/link_roles.py` computes the tokens of the frozen rule and the weights between
   the candidates again in the same loop and compares them with the cache, and it compares the removed fold items
   with the cached ones; a difference stops the program. A variant `same` of `exp/lsr_roles.py`, which exchanges
   nothing, is run on MovieLens-1M and must give the ranks of `full` of the token analysis for every user.
5. Expected run time on the Dell: about one hour for the arrays and about 20 minutes per variant, three hours in
   all.
6. Times. Points 1 to 5 were saved at 17:33 GMT. Before the runs, three trials that read no accuracy:
   `link_roles.build` was run on a small made-up world and compared with a slow second computation (every token is
   a link of the history, no history item twice, the 16 largest cosines, the cosine between the candidates, and for
   lists with at most 16 history items the input of the frozen model is the same under the three rules);
   `exp/link_roles.py` was run on the Mac on lists of MovieLens-1M built there with `exp/link_lists.py`, and all
   seven worlds gave zero entries that differ from these lists; each variant was tried once on them with one
   network and one epoch on the validation item only (the lines with HR and NDCG were filtered out and not read; the
   line with the held-out loss of that one epoch was visible, and nothing was decided from it), and the variant
   `same` gave the ranks of `exp/lsr_tokens.py --tokens full` for every user. The runs started on the Dell at 17:53
   GMT in two parts, the arrays and, as the arrays of a dataset are complete, its trainings (`exp/link_roles.py`
   with SHA-256 `cf86eb58`, `exp/lsr_roles.py` `aa02936e`, `exp/lsr_roles.sh` `6e2536fa`, `exp/lsr.py` `1e2d392e`,
   `exp/link_lists.py` `7ba77997`).

**Roles of the EASE weights: the result (19 December 2026, 20:50 GMT).** The arrays were built from 17:52:57 to
18:51:05 GMT and the trainings ran from 17:52:58 to 19:50:43 GMT, every dataset of both parts with exit code 0. The
21 result files (four variants on five datasets, and `same` on MovieLens-1M), their logs, the five logs of
`exp/link_roles.py` and the five files with the length of each test user's history were copied to
`results/lsr/roles/` at 20:33 GMT; the SHA-256 sums of all 52 files are equal on both machines. No program and no
line of the plan was changed after the start of the runs. The numbers are block T of `tables/lst/numbers.txt`
(100 new lines; the 618 earlier lines are unchanged), and `lst_tables.py` applies the rule of the plan and prints
its outcome. A second small program, written apart from `lst_tables.py`, gave the same levels, differences,
standard errors, counts and outcomes.

Checks that read no accuracy. All 35 worlds (seven per dataset) were formed again with zero entries that differ
from the cached lists in the tokens, the numbers of tokens, the weights between the candidates and the user
numbers. The variant `same`, which exchanges nothing, gave the rank of `full` of the token analysis for every one
of the 6,040 users of MovieLens-1M, on the validation item and on the test item. The logs of the trainings show
for every variant the arrays that it was meant to read: in `noweights` the three numbers with a weight have mean
size 0.000, and the bias from the cosine is symmetric. The cosine of two candidates without a common user is zero;
in the first training lists this holds for 2.0% of the pairs on MovieLens-1M (the diagonal alone), 44.2% on Amazon
Beauty, 4.7% on Pinterest-20, 23.1% on Gowalla and 3.7% on Yelp2018.

How many users have a choice. A choice of links is made only for a user with more than 16 training items: 100.0%
of the test users on MovieLens-1M, 6.1% on Amazon Beauty, 98.3% on Pinterest-20, 55.3% on Gowalla and 100.0% on
Yelp2018 (all but two users). For these users the cosine rule keeps 9.42, 12.30, 12.68, 11.22 and 11.75 of the 16
links of the frozen rule on average, and the random rule 4.12, 10.16, 11.08, 8.16 and 8.28.

Outcomes by the rule, on `full` minus the variant, datasets in the order MovieLens-1M, Amazon Beauty, Pinterest-20,
Gowalla, Yelp2018, with the standard error in brackets.
- `sel-cos`, links chosen by cosine: HR@10 -0.25 (0.21), +0.01 (0.03), +0.00 (0.04), +0.08 (0.07), -0.01 (0.05);
  NDCG@10 -0.20 (0.10), -0.01 (0.01), +0.02 (0.01), +0.03 (0.03), +0.00 (0.02). The variant is below `full` in
  HR@10 on two datasets (on Pinterest-20 the two have the same number of hits). Nine of the ten differences are
  within two standard errors, and the tenth, NDCG@10 on MovieLens-1M, is in favor of the variant (2.04 standard
  errors). Randomization test in HR@10: p 0.27, 0.87, 1, 0.26 and 0.90, each 1 after the Holm adjustment.
  Outcome: the second statement, the choice of the links does not need the EASE weights.
- `sel-rand`, links drawn at random: HR@10 +0.22 (0.22), +0.04 (0.03), +0.07 (0.04), +0.18 (0.08), -0.00 (0.07);
  NDCG@10 +0.26 (0.11), +0.03 (0.02), +0.02 (0.02), +0.12 (0.04), +0.04 (0.03). The variant is below `full` in
  HR@10 on four datasets, and four of the ten differences are at least two standard errors (both metrics on
  Gowalla, NDCG@10 on MovieLens-1M and on Amazon Beauty); six are within two. Randomization test in HR@10: p 0.36,
  0.21, 0.12, 0.021 and 1; after the Holm adjustment 0.72, 0.64, 0.48, 0.11 and 1. The first statement needs five
  cases of at least two standard errors and there are four; the second needs eight cases within two standard
  errors and there are six. Outcome: undecided.
- `bias-cos`, bias from the cosine: HR@10 +0.07 (0.21), +0.03 (0.05), -0.02 (0.04), -0.01 (0.08), -0.06 (0.05);
  NDCG@10 -0.00 (0.10), +0.02 (0.02), +0.00 (0.02), -0.02 (0.04), -0.01 (0.02). The variant is below `full` in
  HR@10 on two datasets, and all ten differences are within two standard errors (the largest is 1.12 of its
  standard error). Randomization test in HR@10: p 0.81, 0.63, 0.64, 0.94 and 0.30, each 1 after the Holm
  adjustment. Outcome: the second statement, the attention bias does not need the EASE weights.
- `noweights`, statistics-only tokens, links chosen by cosine, bias from the cosine: HR@10 +0.30 (0.24), +0.06
  (0.05), +0.02 (0.05), +0.04 (0.09), -0.03 (0.07); NDCG@10 +0.09 (0.12), +0.02 (0.02), +0.02 (0.02), +0.03 (0.04),
  -0.00 (0.03). All ten differences are within two standard errors (the largest is 1.34 of its standard error), but
  the variant is below `full` in HR@10 on four datasets, and the second statement needs fewer than four.
  Randomization test in HR@10: p 0.25, 0.27, 0.72, 0.69 and 0.67, each 1 after the Holm adjustment. Outcome:
  undecided, the same pattern as `stats` of the token analysis.

Descriptions, without a statement attached (cases of at least two standard errors among the ten). `bias-cos` minus
the variant without the bias of 17 December: HR@10 +0.04 to +0.23, NDCG@10 +0.04 to +0.30, eight cases. `sel-cos`
minus the variant without link tokens: HR@10 +0.14 to +0.73, ten cases. `sel-rand` minus the variant without link
tokens: HR@10 +0.09 to +0.59, five cases. `noweights` minus `stats`: HR@10 -0.26 to +0.05, no case. `noweights`
minus the plain list transformer: HR@10 +0.14 to +1.06, nine cases (the exception is NDCG@10 on Pinterest-20).
`noweights` minus Feature-MLP of fold seed 0: HR@10 +0.15 to +1.14, nine cases (the exception is HR@10 on
MovieLens-1M). `noweights` minus EASE: HR@10 +0.25 to +2.25, ten cases. Among the test users with more than 16
training items, `full` minus `sel-rand` is +0.42 (0.12) in HR@10 and +0.25 (0.06) in NDCG@10 on Gowalla and +0.26
(0.11) in NDCG@10 on MovieLens-1M, and the other seven cases are ties; `full` minus `sel-cos` has no case of two
standard errors in favor of `full` and one in favor of the variant (NDCG@10 on MovieLens-1M).

What follows for the text.
- Two statements are made, each in the sense of the rule and with its limits (one other similarity, one fold seed,
  one training per variant): the choice of the links does not need the EASE weights, and the attention bias does
  not need the EASE weights. In both roles the cosine did as well. That an attention bias helps is unchanged: the
  bias from the cosine is above the variant without a bias in eight of the ten cases.
- No statement is made on whether it matters which links are read (`sel-rand`), and none on whether LST needs
  single EASE weights in at least one of the three places (`noweights`). The condition of point 3 of the plan for
  a new description of LST is therefore not met by the rule. The earlier limit stays in force all the same: no
  sentence may say that the gain comes from reading the EASE weights, because no analysis has shown a gain from a
  single EASE weight in any of the three places.
- What can be said of the variant without a single EASE weight: it differs from LST by less than 1.4 standard
  errors in every case, and it is above EASE, the plain list transformer and Feature-MLP as stated above.
- The roles of EASE that these analyses leave are the shortlist and the list features, which hold the EASE score
  and three summaries of the weights of the links.
- LST itself was not changed, and every accuracy number of the paper outside this analysis is unchanged.

After the outcome had been read, the tables program was touched in the part that writes the three new tables of the
supplement, and nowhere else: three row labels were reworded, and the row of `noweights` minus EASE, which block T
already held, was added to the table of differences. `tables/lst/numbers.txt` did not change by a character.

A note on the record: the plan above was saved in the working copy at 17:33 GMT, before the runs, but it was not
committed then. Plan and result enter the repository together, in a commit made after the runs, so the history of
the repository does not show their order.

**Fold seeds 1 to 4 for the comparison runs: the plan, written before any run (19 December 2026, 22:36 GMT).** LST,
Feature-MLP and EASE have five fold seeds, but the comparison re-rankers, the two controls and the variants of the
ablation were run with fold seed 0 only. Several of their differences to LST are small (0.2 to 0.3 points of HR@10),
and one fold seed is a thin base for them. A reader of the draft asked for the closest of these models on the fold
seeds of LST, and for the time that re-ranking one list takes. Both are made after all test results of LST were
known. LST is not changed, and no model is tuned.

1. What is run. No model code is new. `exp/lsr_seeds.sh` gives the commands of `exp/lsr_compare.sh` with the fold
   seed as an argument: the lists by `exp/link_lists.py`, the variants by `exp/lsr.py --variant`, the re-rankers by
   `exp/rerank_baselines.py`, all three unchanged and with the arguments of fold seed 0. The one difference is that
   the option `--lsr` is left out; it prints differences against a result file of LST and changes no result.
   - The lists of fold seeds 1 to 4 were removed after the final runs (`exp/lsr_final.sh` removes them). They are
     built again by the same program with the same arguments, on the Dell.
   - Part 1, the three models closest to LST with fold seed 0: the plain list transformer (`plain`), the MLP on
     link statistics (`agg`) and LambdaMART (`lgbm`). Fold seeds 1, 2, 3 and 4, all five datasets, validation item
     and test item, on the Dell (CUDA). Results in `results/lsr/seeds/`.
   - Parts 2 and 3, the rest of the ablation (`nolinks`, `nolist`, `nocc`) and the rest of the re-rankers (`prm`,
     `din`, `mir`) with the control `smooth`: the script runs them in the same way. They were queued on the Dell at
     22:54 GMT, before any result of part 1 was read, to start after part 1 and the timing run
     (`~/dev_v4/run_seeds23.sh`, the variants first). Before them the script repeats fold seed 0 of MovieLens-1M
     for both parts and goes on only if every array equals the published one. The author was told at the same
     time and can stop them. The rule below holds for them as well.
   - LST of a fold seed is the one of the final runs (`results/lsr/final/lsr_final_<name>_s<seed>.npz`), as for
     fold seed 0. It is not trained again. Fold seed 0 of every model is the published run in
     `results/lsr/compare/`.
2. What this does not give. The models are still not tuned, like LST. A fold seed changes the folds and with them
   the training lists; the EASE model that forms the shortlists of the validation item and the test item is the
   same for every fold seed. As with fold seed 0, the final runs of LST on MovieLens-1M, Amazon Beauty and
   Pinterest-20 were made on the Mac and the comparison runs are made on the Dell, with the lists built there.
3. How the result will be read (fixed now).
   - The measure. For a dataset with n test users, a model c and the fold seeds 0 to 4, let x(u) be the mean over
     the five fold seeds of the hit of LST at 10 for the user u, minus the mean over the five fold seeds of the hit
     of c. The difference is the mean of x over the users, and its standard error is the standard deviation of x
     divided by the square root of n, as for LST against Feature-MLP in block B of `lst_tables.py`. LST wins if the
     difference is at least two standard errors, loses if it is at most minus two, and ties otherwise. NDCG@10 is
     read in the same way. The HR@10 of every fold seed, its standard deviation over the fold seeds, and the
     differences of c to EASE and to Feature-MLP are reported with it.
   - Which number carries a claim. Once the four new fold seeds of a model are complete, every statement of the
     paper that LST is better than, equal to or worse than this model on a dataset rests on the five fold seeds,
     whichever way it goes. A statement that the five fold seeds do not support is withdrawn or weakened in every
     place where it stands. A win that only the five fold seeds show is reported as such, with the tie of fold
     seed 0 beside it.
   - The decision rule of 17 December was fixed for fold seed 0 and was judged on it. It is not judged again. The
     values of fold seed 0 stay in the paper or its supplement, marked as such, and the paper says on how many
     datasets each comparison holds with five fold seeds.
   - Nothing is left out because of its result. A run that fails is made again with the same command, and this is
     noted. If a part is not complete when the paper is written, the paper says which comparisons have five fold
     seeds and which have one.
   - The paper marks the analysis as made after the test runs.
4. Checks.
   - Before the runs: `exp/lsr_seeds.sh` is run for fold seed 0 of MovieLens-1M on the cached lists of fold seed 0.
     For every validation user and every test user it must give the ranks of the published files of fold seed 0:
     `results/lsr/compare/lsr_plain_ml-1m.npz` and, for `agg`, `lgbm`, EASE and Feature-MLP,
     `results/lsr/compare/baselines_ml-1m.npz`. This check gives no new number.
   - The lists: the log of every new list run is compared with the log of the final run of the same fold seed
     (`results/lsr/final/lists_<name>_s<seed>.log`), line by line apart from the run times. The numbers of training
     lists and of held-out lists of every new training are compared with those in the log of that final run.
   - Feature-MLP is trained again inside every new run. Its ranks are compared with those of Feature-MLP of the
     final run of the same fold seed, and the difference in HR@10 is reported.
5. The time of re-ranking one list is measured by a separate program after part 1, when no other job runs on the
   machine. Its plan gets its own entry before it runs.

Programs and machine: `exp/lsr_seeds.sh` (SHA-256 `0486acfd`), `exp/lsr.py` `1e2d392e`, `exp/link_lists.py`
`7ba77997`, `exp/rerank_baselines.py` `7da6a78e`; the Dell (Intel Core i7-9850H with 6 cores, 16 GB of memory,
Quadro RTX 3000 with 6 GB, PyTorch 2.5.1, LightGBM 4.7.0). From the run times of fold seed 0, part 1 takes about
7 to 8 hours, most of it for the lists, and parts 2 and 3 about 10 hours more.

**Fold seeds 1 to 4: the check before the runs, and the start (19 December 2026, 22:41 GMT).** `exp/lsr_seeds.sh` was
run for part 1 with fold seed 0 of MovieLens-1M on the cached lists of fold seed 0 (22:38 to 22:40 GMT, on the
Dell). All 24 arrays of its two result files were identical to the published files of fold seed 0: the ranks of the
validation item and of the test item under EASE, Feature-MLP and the plain list transformer
(`results/lsr/compare/lsr_plain_ml-1m.npz`, also the ranks among the sampled items) and under EASE, Feature-MLP,
the MLP on link statistics and LambdaMART (`results/lsr/compare/baselines_ml-1m.npz`). So the script repeats the
runs of fold seed 0 exactly, and a re-ranker gives the same ranks whether it is trained in one call with the other
re-rankers or without them. Part 1 was started on the Dell at 22:40:41 GMT (`~/dev_v4/run_seeds1.sh`, one job at
a time: for each fold seed and dataset the lists, then the plain list transformer, then the two re-rankers).

**Time of re-ranking one list: the plan, written before the run (19 December 2026, 22:47 GMT).** The paper gives the
time of a complete run of LST, but not the time that one request takes. The same reader of the draft asked for it.
1. What is measured. `exp/rerank_time.py` is new and changes no earlier file. For 1,000 test users of every dataset,
   drawn at random with seed 0, it runs one user at a time and takes the time of every step between the history of
   the user and the final order of the shortlist: the EASE scores of all items and the 50 best ones; the six list
   features and their scaling; Feature-MLP (three heads and their average); the link tokens, the EASE weights
   between the candidates, the user numbers and the scaling of all inputs; LST with one network and with three
   networks and their average, on one CPU thread and on the GPU (the list is moved to the GPU and the scores back);
   LambdaMART (its 55 inputs and three models with their average, on one CPU thread). It reports the median and the
   95th percentile, in milliseconds, of every step and of the sum of the steps that one request runs: EASE alone,
   EASE with Feature-MLP, EASE with LambdaMART, EASE with LST (one or three networks, CPU or GPU).
2. Where. On the Dell (Intel Core i7-9850H, 16 GB of memory, Quadro RTX 3000), after part 1 of the runs of the fold
   seeds, when no other job of this study runs there (`~/dev_v4/run_time.sh` waits for the end of part 1). All five
   datasets, results in `results/lsr/time/`.
3. What it is not. The networks of LST and the heads of Feature-MLP have the sizes of the paper but are not trained
   in this program, because the time does not depend on the values of the weights. LambdaMART is trained as in
   fold seed 0, because the number of its trees is learned. The code is the research code in Python and is not
   optimized; the counts of users who have both items, which the tokens hold, are computed from the interaction
   matrix for every request. One machine, one list at a time, no batching; memory is not measured.
4. The check inside the program. Where the frozen code loops over many users (the shortlist, the features, the
   tokens), the program repeats its lines for one user. For every sampled user the shortlist and all inputs are
   compared with the cached test lists of fold seed 0, which the frozen code wrote, and the program reports for how
   many users they are identical.
5. How it will be reported (fixed now). All times as measured, for all five datasets, in the cost section of the
   paper and in a table of the supplement, with the machine, the single CPU thread and the points of item 3. No
   statement that LST is fast enough for a given service is made from them.
6. A first try. The program was tried on 60 test users of MovieLens-1M while part 1 was running (about 22:46 GMT): the
   shortlist and all inputs were identical to the cached lists for 60 of 60 users, one network of LST had 22,170
   parameters, and LambdaMART had 214, 81 and 37 trees, as in the published log of fold seed 0. The times of this
   try were seen (the tokens took about 6 of the 10 milliseconds of a request with three networks on the CPU, on a
   busy machine). They are not used. `exp/rerank_time.py` has the SHA-256 `90b0259d`.

**Fold seeds 1 to 4, parts 2 and 3: confirmed (19 December 2026, 22:57 GMT).** The author answered that parts 2 and
3 stay in the queue. No result of part 1 had been read at that time: only the list logs and the first lines of the
training logs, for the checks of item 4, and the exit codes of the runs.

**Programs that read the runs of fold seeds 1 to 4 and the times, written before the results were complete (19
December 2026, 23:20 GMT).**

1. `lst_tables.py` has two new blocks at its end. Block U reads the runs of fold seeds 1 to 4 from
   `results/lsr/seeds` and forms, for every comparison model and every ablation variant, the outcome that the plan
   above fixed: per user the mean over the five fold seeds, the difference from LST, its standard error over the
   users, and the word win, tie or loss. It also gives each fold seed alone, the model against EASE and against
   Feature-MLP, the Feature-MLP of the new runs against that of the final runs, and the verdicts that differ from
   fold seed 0. A model enters block U only when its four new fold seeds are there for all five datasets. Until
   then the program writes what it wrote before (checked: the 36 files of a run are byte for byte those of the run
   before the change). Block V reads the measured times from `results/lsr/time`.
2. `exp/check_seed_runs.py` is new. It makes the checks of item 4 of the plan (the logs of the lists, the numbers
   of lists, Feature-MLP, the exit codes of the steps) and computes the numbers of block U again from the result
   files in another way.
3. Both were tried on a folder outside the repository in which copies of the runs of fold seed 0, with 3% of the
   ranks moved between users, stood in for the runs that did not exist yet. These made-up files are not results and
   are not kept. On them the check computed 1,350 values and verdicts again and none differed.
4. What had been seen of the real runs by then: the logs and the result files of fold seed 1 of MovieLens-1M and
   Amazon Beauty for part 1, which lay in the test folder next to the made-up files. The test printed this fold
   seed alone for MovieLens-1M (LST minus LambdaMART +0.05 points of HR@10, minus the MLP on link statistics +0.40,
   minus the plain list transformer +0.84). No outcome over five fold seeds existed, and the programs were not
   changed in response to these values.
5. A fact that the check shows and that was known for fold seed 0: where a final run was made on the laptop (the
   three smaller datasets), the Feature-MLP of a new run, made on the CUDA machine, gives some users another rank
   (674 of 6,040 on MovieLens-1M and 648 of 22,363 on Amazon Beauty at fold seed 1; HR@10 differs by -0.08 and
   +0.00 points). Where both runs were made on the same machine the ranks are equal. As in the published
   comparisons of fold seed 0, a model is compared with the LST and the Feature-MLP of the final runs.
6. SHA-256 (first 16 characters): `lst_tables.py` `52191579caf5f2c5`, `exp/check_seed_runs.py` `35ba1bcc93f959a4`.

**Fold seed 1 of part 1: fetched and checked (20 December 2026, 00:16 GMT).** The 25 files of fold seed 1 (the logs
of the lists and the runs of the plain list transformer, the MLP on link statistics and LambdaMART, five datasets)
were copied from the CUDA machine as one compressed archive (27.9 MB of files, 1.03 MB as an `xz` archive) and each
file has the SHA-256 that it has there. `exp/check_seed_runs.py` on them: every log of the rebuilt lists equals the
log of the lists of the final run of fold seed 1 in all 8 lines apart from the times; every training log reports
the numbers of lists of the final run (11,017, 7,130, 82,493, 51,782 and 30,545 training lists; 1,085, 630, 8,298,
5,169 and 3,089 held out); the Feature-MLP of the new runs has the ranks of the final run for every user on Gowalla
and Yelp2018, whose final runs were made on the same machine, and another rank for 674 of 6,040, 648 of 22,363 and
2,454 of 55,187 users on MovieLens-1M, Amazon Beauty and Pinterest-20, whose final runs were made on the laptop
(HR@10 of Feature-MLP differs by -0.08, +0.00 and -0.01 points). All ten steps of fold seed 1 ended with exit code
0; the fold seed took 90 minutes. No outcome over five fold seeds exists yet.

**Fold seeds 1 to 4, part 1: the result (20 December 2026, 05:06 GMT).** Part 1 (the plain list transformer, the MLP
on link statistics and LambdaMART; fold seeds 1 to 4; five datasets) ran on the CUDA machine from 22:40:41 GMT on
19 December to 04:39:25 GMT on 20 December. All 40 steps ended with exit code 0 and no run was repeated.

1. The files. The 100 files of `results/lsr/seeds/` (111.7 MB) were copied as one `xz` archive of 1.73 MB, and
   each file has the SHA-256 that it has on the machine of the runs.
2. The checks of item 4 of the plan (`exp/check_seed_runs.py`, which ended with "ALL CHECKS PASSED"). For all 20
   pairs of a dataset and a fold seed, the log of the rebuilt lists equals the log of the lists of the final run in
   all 8 lines apart from the times, and the training logs report the numbers of training lists and of held-out
   lists of the final run. Feature-MLP of the new runs has the ranks of the final run for every user on Gowalla and
   Yelp2018 in all four fold seeds. On the three datasets whose final runs were made on the laptop it gives another
   rank to 674 to 736 of 6,040 users (MovieLens-1M), 531 to 858 of 22,363 (Amazon Beauty) and 936 to 2,454 of
   55,187 (Pinterest-20), and its HR@10 differs from that of the final run by -0.10 to +0.05 points. As planned,
   every comparison uses the LST and the Feature-MLP of the final runs.
3. The second computation. The check program formed the 405 values and verdicts of block U of `lst_tables.py` for
   these three models again from the result files, and none differed.
4. The outcome by the rule fixed before the runs (per user the mean over the five fold seeds; LST minus the model
   in points, with the standard error over the users; HR@10, then NDCG@10; datasets in the order MovieLens-1M,
   Amazon Beauty, Pinterest-20, Gowalla, Yelp2018).
   - LambdaMART: +0.02 (0.23) tie, -0.19 (0.07) loss, +0.31 (0.05) win, +0.34 (0.10) win, +0.18 (0.07) win;
     NDCG@10 +0.15 (0.14) tie, -0.08 (0.03) loss, +0.15 (0.02) win, +0.43 (0.06) win, +0.12 (0.03) win.
   - MLP on link statistics: +0.51 (0.21) win, +0.10 (0.05) tie, +0.13 (0.04) win, +0.79 (0.10) win, +0.16 (0.06)
     win; NDCG@10 +0.54, +0.10, +0.06, +0.63, +0.09, a win on all five.
   - Plain list transformer: +0.96, +0.22, +0.18, +1.10, +0.28 and NDCG@10 +0.68, +0.19, +0.08, +0.89, +0.14, a
     win in all ten cases.
   - None of the 30 verdicts differs from the verdict of fold seed 0. The loss to LambdaMART on Amazon Beauty and
     the tie with it on MovieLens-1M stand. LambdaMART reaches 99% of the gain of LST over EASE in HR@10 on
     MovieLens-1M, 132% on Amazon Beauty, -6% on Pinterest-20, 85% on Gowalla and 76% on Yelp2018.
   - Single fold seeds (25 for a model): LST is above LambdaMART in HR@10 in 18, by at least two standard errors
     in 13, and below it by at least two standard errors in 4, all four on Amazon Beauty. It is above the MLP on
     link statistics in all 25 (by two standard errors in 15) and above the plain list transformer in all 25 (in
     24).
   - The HR@10 of a model varies little over the fold seeds: the standard deviation is 0.04 to 0.16 points for
     LambdaMART (the largest on MovieLens-1M), 0.03 to 0.06 for the MLP on link statistics and 0.01 to 0.05 for the
     plain list transformer.
5. What follows. The statements of the paper about these three models will rest on these numbers. Its text is
   changed in one pass when parts 2 and 3 are complete; until then it gives fold seed 0 for them, marked as such.
6. The entries of the plan above were written into this file before the runs. They had not been committed to the
   repository when the runs were made.

**Time of re-ranking one list: the result (20 December 2026, 05:06 GMT).** `exp/rerank_time.py` ran on the CUDA
machine from 04:41:00 to 04:54:21 GMT on 20 December, after part 1 had ended and before parts 2 and 3 started
(04:54:47 GMT). A look at the machine at 04:47 GMT showed no other busy process. The load averages that the launcher
printed (3.2 to 7.1) come from the preparation of the program itself, which trains LambdaMART and fits EASE on all
cores before the timed pass on one thread.

1. The check inside the program: on every dataset the shortlist and all inputs were identical to the cached test
   lists of fold seed 0 for 1,000 of 1,000 users. One network of LST has 22,170 parameters. LambdaMART has 22 to
   383 trees per model.
2. One request, median and 95th percentile in milliseconds over 1,000 users (MovieLens-1M, Amazon Beauty,
   Pinterest-20, Gowalla, Yelp2018):
   - EASE alone: 0.2 (0.7), 0.2 (0.2), 0.2 (0.2), 0.4 (1.4), 0.5 (1.4);
   - with Feature-MLP: 0.9 (1.7), 0.8 (0.8), 0.8 (0.9), 1.1 (2.1), 1.2 (2.1);
   - with LambdaMART: 7.7 (21.8), 3.5 (3.7), 3.6 (4.0), 4.6 (6.2), 3.2 (4.9);
   - with LST, one network: 7.1 (21.2), 2.4 (2.5), 2.8 (3.1), 2.8 (4.4), 3.1 (4.7);
   - with LST, three networks: 9.7 (23.8), 4.9 (5.1), 5.4 (5.8), 5.4 (7.1), 5.7 (7.4).
3. The steps. One network takes 1.21 to 1.26 ms and the two others with the average 2.52 to 2.64 ms. The link
   tokens with the scaling take 0.95 to 1.27 ms on four datasets and 5.55 ms on MovieLens-1M (95th percentile
   18.88 ms), where the timed users have a median of 92 history items against 4 to 30. On the GPU, with the list
   moved to it and the scores back, one network takes 1.70 to 1.78 ms, more than on one CPU thread. A request with
   three networks takes 11 to 45 times the median time of EASE alone.
4. The result file names the processor only as `x86_64`; the machine is the one named in the plan.
5. As planned, all times are given in the cost section of the paper and in a table of its supplement, with the
   limits of item 3 of the plan, and no statement about a particular service is made from them.

**Fold seeds 1 to 4, parts 2 and 3: the check before the runs, and the start (20 December 2026, 05:11 GMT).**
`exp/lsr_seeds.sh` was run for parts 2 and 3 with fold seed 0 of MovieLens-1M on the cached lists of fold seed 0
(04:54:47 to 05:00:28 GMT, on the CUDA machine, after the timing run). All 56 arrays of its four result files were
identical to the published files of fold seed 0: the ranks of the validation item and of the test item under the
three other ablation variants (`results/lsr/compare/lsr_nolinks_ml-1m.npz`, `lsr_nolist_ml-1m.npz`,
`lsr_nocc_ml-1m.npz`, also the ranks among the sampled items) and under EASE, Feature-MLP, score smoothing and the
PRM-style, DIN-style and MIR-style models (`results/lsr/compare/baselines_ml-1m.npz`). The runs of fold seeds 1 to 4
started after this check, on the lists that part 1 had built.

**Fold seeds 1 to 4, part 2: the result (20 December 2026, 08:44 GMT).** Part 2 (the variants of LST without link
tokens, without the attention bias and without the attention across the list; fold seeds 1 to 4; five datasets) ran
on the CUDA machine from 05:00:28 to 08:24:37 GMT on 20 December, after the check of the entry above. All 20 steps
ended with exit code 0 and no run was repeated. Part 3 started at 08:24:37 GMT and was still running when this entry
was written.

1. The files. The 120 files of part 2 in `results/lsr/seeds/` (195.4 MB) were copied as one `xz` archive of
   1.67 MB, and each file has the SHA-256 that it has on the machine of the runs.
2. The checks of item 4 of the plan (`exp/check_seed_runs.py`, which ended with "ALL CHECKS PASSED"; part 1: 40 of
   40 result files, part 2: 60 of 60, part 3: none yet). For all 20 pairs of a dataset and a fold seed, the stored
   settings name the lists and the variant, the users and the ranks of EASE are those of the final run, and the
   training logs report the numbers of training lists and of held-out lists of the final run. Feature-MLP has the
   same ranks in all new runs of a fold seed; against the final runs it differs as written in the entry of part 1.
3. The second computation. The check program formed the values and verdicts of block U of `lst_tables.py` again
   from the result files, 810 for the six models that are complete (405 of them for the three variants of part 2),
   and none differed.
4. The outcome by the rule fixed before the runs (per user the mean over the five fold seeds; LST minus the variant
   in points, with the standard error over the users; datasets in the order MovieLens-1M, Amazon Beauty,
   Pinterest-20, Gowalla, Yelp2018).
   - Without link tokens: HR@10 +0.64 (0.21) win, +0.16 (0.06) win, +0.18 (0.04) win, +0.81 (0.09) win, +0.23
     (0.06) win; NDCG@10 +0.42 (0.11), +0.12 (0.03), +0.07 (0.02), +0.66 (0.05), +0.10 (0.03), a win on all five.
   - Without the attention bias: HR@10 +0.42 (0.15) win, +0.07 (0.03) win, +0.11 (0.04) win, +0.17 (0.06) win,
     +0.07 (0.04) tie; NDCG@10 +0.37 (0.08) win, +0.05 (0.01) win, +0.05 (0.02) win, +0.15 (0.03) win, +0.03 (0.02)
     tie.
   - Without the attention across the list: HR@10 +0.82 (0.20) win, +0.08 (0.06) tie, +0.14 (0.05) win, +0.45
     (0.08) win, +0.12 (0.05) win; NDCG@10 +0.70 (0.11) win, +0.06 (0.02) win, +0.07 (0.02) win, +0.33 (0.04) win,
     +0.03 (0.02) tie.
   - Every variant is below LST on every dataset in both metrics, as with fold seed 0. Over the ten cases of a
     variant (five datasets, two metrics), the difference is at least two standard errors in ten without link
     tokens, in eight without the attention bias and in eight without the attention across the list (fold seed 0:
     nine, eight, seven). With the plain list transformer of part 1 (ten of ten), these are the four variants of
     the ablation.
   - Six of the 30 verdicts of these three variants differ from the verdict of fold seed 0. Four ties became wins
     of LST: without link tokens on Amazon Beauty in HR@10; without the attention bias on Amazon Beauty and on
     Gowalla in HR@10; without the attention across the list on Amazon Beauty in NDCG@10. Two wins became ties:
     without the attention bias on Yelp2018, in HR@10 (+0.07, SE 0.04) and in NDCG@10 (+0.03, SE 0.02).
   - Each variant against Feature-MLP in HR@10 (variant minus Feature-MLP). Without link tokens: +0.23 tie, +0.04
     tie, +0.03 tie, +0.37 win, +0.06 tie. Without the attention bias: +0.44 (0.22) tie, +0.14 win, +0.10 win,
     +1.02 win, +0.21 win. Without the attention across the list: +0.04 tie, +0.12 tie, +0.07 tie, +0.73 win, +0.16
     win. Against EASE the variant without link tokens ties on Pinterest-20 (+0.11, SE 0.06) and wins on the other
     four datasets; the other two variants win on all five.
   - The two new inputs alone and together, from the same five-seed means. The link tokens added to the plain list
     transformer: HR@10 +0.54 win, +0.15 win, +0.07 tie, +0.93 win, +0.20 win. The attention bias added to the
     plain list transformer: +0.32 win, +0.06 tie, -0.00 tie, +0.29 win, +0.05 tie. The gain from both minus the
     sum of the two single gains: HR@10 +0.10 tie, +0.01 tie, +0.11 (0.04) win, -0.12 tie, +0.02 tie; in NDCG@10 a
     win on Pinterest-20 (+0.04, SE 0.02), a loss on Gowalla (-0.08, SE 0.04) and three ties. With fold seed 0
     alone, none of these ten differences reached two standard errors.
   - Single fold seeds (25 for a variant): LST is above the variant without link tokens in HR@10 in all 25, by at
     least two standard errors in 23; above the variant without the attention bias in 23, by at least two standard
     errors in 15; above the variant without the attention across the list in all 25, by at least two standard
     errors in 20. In no single fold seed is LST below a variant by two standard errors.
   - The standard deviation of the HR@10 of a variant over the fold seeds is 0.01 to 0.08 points.
5. What follows. The statements of the paper about the ablation will rest on these numbers. Its text is changed in
   one pass when part 3 is complete; until then it gives fold seed 0 for the ablation, marked as such.

**The table program: one more block (20 December 2026, 08:51 GMT).** `lst_tables.py` was extended by block W. It
was added after the results of parts 1 and 2 had been read and while part 3 was running.

1. What it prints. For each recommender that ranks the whole catalog (the six trained and the three closed-form
   ones), LST averaged over the five fold seeds minus the recommender, in HR@10 and in NDCG@10, with the standard
   error, the ratio to it and the verdict; the counts of wins, ties and losses; the verdicts that differ from those
   with LST of fold seed 0; the case in which the extension of a grid changed the selected setting. It also writes
   two row files, `tab_d_full_s5.tex` and `tab_d_full_ndcg_s5.tex`.
2. Nothing is computed in a new way. The block reads the per-user differences that block C already forms and
   printed in part ("LST 5 seeds minus it": HR@10 for all nine recommenders, NDCG@10 for the trained ones).
3. Why. With the comparison re-rankers and the ablation variants on five fold seeds, the paper can compare every
   model with the mean of LST over the five fold seeds, which is the LST of its main table. The differences with
   LST of fold seed 0 alone stay in blocks C and K and in their tables.
4. The check of the change. With the new program, the 38 files that it wrote before are identical byte for byte
   except `numbers.txt`, and `numbers.txt` differs only by the added lines of block W: no earlier line is changed
   or removed, so blocks U and V are as they were when `exp/check_seed_runs.py` checked them.
5. The outcome. Against the six trained recommenders: 29 wins and 1 tie of 30 in HR@10 and the same in NDCG@10; the
   tie is XSimGCL on Pinterest-20 (+0.18, SE 0.10, and +0.10, SE 0.05). Against the three closed-form recommenders:
   15 wins of 15 in each metric. None of the 90 verdicts differs from the verdict with LST of fold seed 0.
6. SHA-256 (first 16 characters): `lst_tables.py` `3a2c1d71034a2336` (before this change `52191579caf5f2c5`);
   `exp/check_seed_runs.py` is unchanged (`35ba1bcc93f959a4`).

**Fold seeds 1 to 4, part 3: the result (20 December 2026, 13:44 GMT).** Part 3 (score smoothing and the PRM-style,
DIN-style and MIR-style re-rankers; fold seeds 1 to 4; five datasets) ran on the CUDA machine from 08:24:37 to
11:11:41 GMT on 20 December, directly after part 2. All 20 steps ended with exit code 0 and no run was repeated. The
run log of parts 2 and 3 has 40 steps, 40 with exit code 0. With this part, all ten models of the plan (four
re-rankers, two controls, four ablation variants) have five fold seeds on all five datasets.

1. The files. The 40 files of part 3 in `results/lsr/seeds/` (65.2 MB) were copied as one `xz` archive of 1.61 MB,
   and each file has the SHA-256 that it has on the machine of the runs. The folder now holds 260 files.
2. The checks of item 4 of the plan (`exp/check_seed_runs.py --all` with the two run logs, which ended with "ALL
   CHECKS PASSED"; part 1: 40 of 40 result files, part 2: 60 of 60, part 3: 20 of 20). For all 20 pairs of a
   dataset and a fold seed, the stored settings name the lists and the models, the users and the ranks of EASE are
   those of the final run, and Feature-MLP has the same ranks in all new runs of a fold seed; against the final
   runs it differs as written in the entry of part 1.
3. The second computation. The check program formed the values and verdicts of block U of `lst_tables.py` again
   from the result files: 50 rows (a dataset and a model), 1,350 values and verdicts, and none differed.
4. The outcome by the rule fixed before the runs (per user the mean over the five fold seeds; LST minus the model
   in points, with the standard error over the users; datasets in the order MovieLens-1M, Amazon Beauty,
   Pinterest-20, Gowalla, Yelp2018).
   - PRM-style: HR@10 +1.62 (0.25), +0.34 (0.07), +0.22 (0.05), +1.29 (0.11), +0.37 (0.07); NDCG@10 +0.99 (0.14),
     +0.24 (0.03), +0.10 (0.02), +0.97 (0.06), +0.18 (0.03). A win of LST in all ten cases.
   - DIN-style: HR@10 -0.81 (0.29) loss, +0.04 (0.08) tie, +0.28 (0.05) win, +1.62 (0.12) win, +0.36 (0.08) win;
     NDCG@10 -0.61 (0.18) loss, +0.04 (0.04) tie, +0.12 (0.02) win, +1.22 (0.07) win, +0.17 (0.04) win.
   - MIR-style: HR@10 -1.05 (0.29) loss, +0.01 (0.07) tie, +0.23 (0.05) win, +1.48 (0.11) win, +0.43 (0.08) win;
     NDCG@10 -0.86 (0.17) loss, +0.03 (0.04) tie, +0.11 (0.02) win, +1.15 (0.06) win, +0.20 (0.04) win.
   - Score smoothing (a control without training): HR@10 +1.38 (0.31), +0.63 (0.08), +0.29 (0.06), +2.24 (0.13),
     +0.70 (0.09); NDCG@10 +1.02 (0.18), +0.44 (0.05), +0.13 (0.03), +1.57 (0.07), +0.38 (0.05). A win of LST in all
     ten cases. Against EASE, score smoothing is a tie in HR@10 on all five datasets (+0.25, -0.03, +0.01, +0.05,
     +0.03), as with fold seed 0.
   - The four re-rankers together (LambdaMART of part 1 and the three of this part), 20 comparisons per metric: 14
     wins, 3 ties and 3 losses of LST in HR@10 and the same counts in NDCG@10. The losses are the DIN-style and the
     MIR-style model on MovieLens-1M and LambdaMART on Amazon Beauty; the ties are LambdaMART on MovieLens-1M and
     the DIN-style and the MIR-style model on Amazon Beauty. On the three datasets without time information
     (Pinterest-20, Gowalla, Yelp2018) LST wins all 12 comparisons in each metric, by +0.18 to +1.62 points of
     HR@10. The counts and the cases are those of fold seed 0, where the range was +0.20 to +1.54 points.
   - Verdicts of LST against a model that differ from fold seed 0: none of the 60 against the four re-rankers
     and the two controls. Over all ten models, 6 of 100 differ, and all six belong to the ablation variants
     (entry of part 2). The verdicts of a model against Feature-MLP are not in this count; several of them
     differ between fold seed 0 and the five fold seeds (the lines "minus Feature-MLP" of sections D, E and U of
     the ledger).
   - Single fold seeds (25 for a model). LST is above score smoothing and above the PRM-style model in HR@10 in all
     25, by at least two standard errors in all 25. Against the DIN-style and against the MIR-style model it is
     above in 18, by at least two standard errors in 15, and below by at least two standard errors in 5: the five
     fold seeds of MovieLens-1M (-0.70 to -0.93 and -0.86 to -1.24 points).
   - The standard deviation of the HR@10 of a model over the fold seeds: score smoothing 0.00 to 0.07, PRM-style
     0.02 to 0.25, DIN-style 0.01 to 0.04, MIR-style 0.01 to 0.16 points.
   - Each model against Feature-MLP in HR@10 (model minus Feature-MLP). PRM-style: -0.76 loss, -0.13 loss, -0.00
     tie, -0.10 tie, -0.09 loss. DIN-style: +1.68 win, +0.16 tie, -0.07 tie, -0.43 loss, -0.08 tie. MIR-style:
     +1.91 win, +0.20 win, -0.02 tie, -0.30 loss, -0.15 loss. Score smoothing: -0.51 tie, -0.43 loss, -0.08 tie,
     -1.06 loss, -0.42 loss.
   - The plain list transformer minus the PRM-style model: HR@10 +0.66 win, +0.12 win, +0.04 tie, +0.18 win, +0.09
     win; NDCG@10 a win on all five (+0.30, +0.05, +0.03, +0.08, +0.05).
   - The highest mean HR@10 among the re-rankers of the shortlist: the MIR-style model on MovieLens-1M (13.41; LST
     12.36), LambdaMART on Amazon Beauty (8.65; LST 8.46), LST on Pinterest-20 (8.09), Gowalla (20.66) and Yelp2018
     (7.99).
5. What follows. The comparisons of the paper with the re-rankers, the controls and the ablation variants rest on
   these five fold seeds, whichever way they went: the two losses on MovieLens-1M and the loss on Amazon Beauty are
   stated as losses. The condition of 17 December was judged on fold seed 0 and is not judged again. The text for
   parts 1 and 2 and for the recommenders that rank the whole catalog was prepared in the sources of the paper
   while part 3 ran (this replaces the last sentence of the entry of part 2); the paper was built only after part 3
   had been checked.
6. SHA-256 (first 16 characters), unchanged: `lst_tables.py` `3a2c1d71034a2336`, `exp/check_seed_runs.py`
   `35ba1bcc93f959a4`.

**Sensitivity of LST to three of its settings: the plan, written before any run (20 December 2026, 16:17 GMT).**
LST has 32 hidden units, 16 link tokens per candidate and two blocks. These three settings were fixed once, before
any result of LST was seen, and were never varied. A reader may ask how much the results depend on them. The study
below answers this. It is made after all test results of LST, of the comparison models and of the ablation variants
are known, it reads the test item again, and it is exploratory. The frozen model is not changed by it, whatever it
shows, and no other number of the study changes.

1. What is run. No model code is new or changed. `exp/lsr.py` (SHA-256 `1e2d392e43f0369f`, the program of the final
   runs) takes the three settings as options. `exp/lsr_sens.sh` (new) calls it for one dataset and one fold seed
   with six settings, each of which differs from the frozen model in ONE setting:
   - hidden units 16 (`d16`) and 64 (`d64`); frozen: 32. The four attention heads stay.
   - blocks 1 (`b1`) and 3 (`b3`); frozen: 2.
   - link tokens per candidate 8 (`t8`) and 32 (`t32`); frozen: 16. The cached lists hold, for a history of more
     than 32 items, the 24 links with the largest and the 8 with the smallest forward weight, strongest first. The
     frozen model reads the first 12 and the last 4 of them. With 8 tokens the program reads the first 4 and the
     last 4, and with 32 tokens all that the lists hold, that is 24 and 8. A candidate of a user with fewer history
     items than tokens has one token per history item in every setting.
   Everything else is as in the final runs: the cached lists of the fold seed with the validation and the test
   item (fold seed 0: the lists of the comparison runs of fold seed 0; fold seeds 1 to 4: the lists of the runs of
   19 and 20 December), three network seeds, 15 epochs, the optimizer, the batch size, the dropout, the choice of
   the epoch on the held-out tenth of the fold users, and the average of the three standardized scores.
   Five datasets, five fold seeds and six settings make 150 runs, on the CUDA machine, fold seed 0 first. Results:
   `results/lsr/sens/lsr_<setting>_<name>_s<seed>.npz` and `.log`.
   Not varied: the length of the shortlist (50). It is fixed in the cached lists, and another length would need new
   lists and new fits of EASE for every fold. The number of averaged networks was already examined (section P of
   the ledger).
2. The reference is LST of the final runs with its five fold seeds (`results/lsr/final`). It is not trained again.
   As in the comparison runs of fold seeds 1 to 4, the final runs of three datasets were made on another machine.
3. The rule for reading the result, fixed now. Per user, the outcome of a setting is its mean over the five fold
   seeds, as for LST. The difference is the setting minus LST, its mean over the users is reported in points with
   the standard error over the users, for HR@10 and NDCG@10 on the test item. A setting is called better or worse
   than the frozen one on a dataset only if the difference is at least two standard errors; otherwise we say that
   no difference was detected, which is not a proof of equality. All six settings on all five datasets are
   reported, whichever way they go, with the value of each fold seed, the standard deviation over the fold seeds
   and the number of parameters of a network. The validation item is reported in the same way.
   What will be said. If a setting is better than the frozen one on a dataset, this is stated with its size, and
   it is stated that the frozen setting was chosen before any result and is kept: the better setting is not
   adopted and no comparison of the study is repeated with it. If no setting is better anywhere, we say that we
   detected no better setting among the six, and no more.
4. Checks before the runs. (i) Memory, measured without training anything: the largest dataset (82,017 training
   lists) needs at most 10.3 GB with 16 tokens and 13.9 GB with 32 tokens while the lists are prepared; the machine
   has 15 GB and swap space, and the preparation took 34 seconds. (ii) The command of `exp/lsr_sens.sh` with the
   frozen settings is run on the cached lists of Yelp2018, fold seed 0, whose final run was made on this machine.
   The runs start only if every array of its result equals the saved file of the final run.
5. Checks after the runs. All 150 result files exist; the settings stored in each file are those of its name;
   the users and the ranks of EASE in each file equal those of the final run of its fold seed; each log reports
   the numbers of training lists of the final run; the launcher log shows exit code 0 for every step; the numbers
   of the tables are computed a second time by a separate program.
6. A run that fails is repeated with the same command and noted. If a setting cannot be run on a dataset for lack
   of memory, it is reported as not run there and given for the other datasets.

**Sensitivity of LST: the check before the runs, and the start (20 December 2026, 16:24 GMT).** The launcher on
the CUDA machine first trained the frozen settings through `exp/lsr_sens.sh` on the cached lists of Yelp2018, fold
seed 0 (16:19:31 to 16:22:51 GMT). All 14 arrays of the result were identical to the saved file of the final run of
that fold seed (`results/lsr/final/lsr_final_yelp2018_s0.npz`): the users and the ranks of the validation and the
test item under EASE, Feature-MLP and LST, also among the sampled items. The file of the final run on that machine
holds the same arrays as the published file, which differs only in the folder name stored with it. So the command
and the cached lists give the frozen model exactly, and a run of the study differs from it in the one setting that
its name states. The 150 runs started at 16:22:51 GMT, fold seed 0 first, one at a time. Programs: `exp/lsr_sens.sh`
(SHA-256, first 16 characters, `29667ff182be2890`), `exp/lsr.py` `1e2d392e43f0369f`.

**The table program and a check program for the sensitivity runs (20 December 2026, 16:34 GMT).** Written while
the runs were going and before any of their results was read.

1. `lst_tables.py` has one more block, X. It writes nothing until all 150 result files of `results/lsr/sens` exist.
   Then it prints, per dataset and setting, the accuracy over five fold seeds, each fold seed, the standard
   deviation over the fold seeds, the setting minus LST (final runs) in HR@10 and NDCG@10 with the standard error
   and the word of the rule (better, worse, no difference), each fold seed alone, and the same for the validation
   item; summaries over the datasets; the number of parameters of a network for each setting; and six row files
   (`tab_sens_hr`, `tab_sens_ndcg`, `tab_sens_val_hr`, `tab_sens_val_ndcg`, `tab_sens_levels`, `tab_sens_each`).
   The numbers of parameters come from a formula that counts the layers of the class `LSR` of `exp/lsr.py`; for the
   five sizes of the study it gives the count of the class itself (22,170 for the frozen model; 5,978 and 85,274
   with 16 and 64 hidden units; 13,626 and 30,714 with 1 and 3 blocks). The option `--sens DIR` exists for tests.
2. The check of the change: with the new program and without the new runs, all 49 files that it wrote before are
   identical byte for byte to those of the checked run of 13:44 GMT, so blocks A to W are as they were.
3. `exp/check_sens_runs.py` is new. It makes the checks of item 5 of the plan and computes the numbers of block X
   a second time from the result files, in another way, and counts the parameters on the class itself.
4. Both were tried on made-up result files in a scratch folder (the ranks of the final runs with a few entries
   moved). These files are not results and were deleted from no result folder, because they never were in one.
   On them the check program passed, and it failed, as it must, when one number of the ledger was altered.
5. SHA-256 (first 16 characters): `lst_tables.py` `e7a5833d93220bad` (before this change `3a2c1d71034a2336`),
   `exp/check_sens_runs.py` `de7f6751e096aba5`, `exp/check_seed_runs.py` unchanged (`35ba1bcc93f959a4`).

**Sensitivity of LST: the result (21 December 2026, 08:41 GMT).** The 150 runs ran on the CUDA machine from 16:22:51
GMT on 20 December to 02:26:07 GMT on 21 December, after the check of the entry above. All 25 steps (five datasets,
five fold seeds) ended with exit code 0 and no run was repeated.

1. The files. The 150 result files and their 150 logs in `results/lsr/sens/` (488.6 MB) were copied as one `xz`
   archive of 2.70 MB, and each file has the SHA-256 that it has on the machine of the runs.
2. The checks of item 5 of the plan (`exp/check_sens_runs.py --all` with the run log, which ended with "ALL CHECKS
   PASSED"). All 150 result files exist; the settings stored in each file are those of its name and all others are
   the frozen ones; the users and the ranks of EASE equal those of the final run of the same fold seed; every log
   reports the numbers of training lists and held-out lists of the final run and the setting of its name; the run
   log has 25 steps, 25 with exit code 0. Feature-MLP has the same ranks in all six runs of a dataset and fold seed;
   on Gowalla and Yelp2018 it equals the final runs, and on the three datasets whose final runs were made on the
   laptop it gives some users another rank, as in the entries of the comparison runs.
3. The second computation. The check program formed the 780 values and verdicts of block X again from the result
   files, and none differed; it counted the parameters of each size on the network class itself, and they equal
   the ledger. With the new results the ledger differs from that of 13:44 GMT on 20 December only by the 50 added
   lines of block X.
4. The outcome by the rule fixed before the runs (per user the mean over the five fold seeds; the setting minus the
   frozen LST in points, with the standard error over the users; datasets in the order MovieLens-1M, Amazon Beauty,
   Pinterest-20, Gowalla, Yelp2018; test item unless said otherwise).
   - 16 hidden units (5,978 parameters): HR@10 -0.61 (0.17) worse, +0.00 (0.04), -0.05 (0.02) worse, -0.20 (0.05)
     worse, -0.00 (0.03); NDCG@10 worse on the same three datasets.
   - 64 hidden units (85,274 parameters): HR@10 +0.66 (0.18) better, +0.09 (0.04) better, +0.00 (0.02), +0.21 (0.05)
     better, +0.02 (0.03); NDCG@10 better on the same three datasets (+0.45, +0.09, +0.11). On the validation item
     it is better on Amazon Beauty, Gowalla and Yelp2018 and worse on MovieLens-1M, by 1.97 points of HR@10 (SE 0.24).
     With single fold seeds it is higher in HR@10 in 22 of 25 cases, by at least two standard errors in 11, and
     never lower by two standard errors.
   - 1 block (13,626 parameters): HR@10 worse on Pinterest-20 (-0.06, SE 0.02) and Gowalla (-0.13, SE 0.05), no
     difference detected on the other three; NDCG@10 the same.
   - 3 blocks (30,714 parameters): no difference detected in HR@10 on any dataset (-0.03 to +0.11); NDCG@10 better on
     Amazon Beauty (+0.06, SE 0.02) and worse on Pinterest-20 (-0.02, SE 0.01).
   - 8 link tokens: no difference detected in HR@10 on any dataset (-0.08 to +0.03); NDCG@10 worse on Gowalla (-0.06,
     SE 0.02).
   - 32 link tokens: no difference detected on any dataset in either metric (HR@10 -0.04 to +0.23).
   - Over the 30 cases of a metric (six settings, five datasets): HR@10 3 better, 5 worse, 22 with no difference
     detected; NDCG@10 4 better, 7 worse, 19.
5. What follows, by the rule. A wider network than the frozen one, with 64 instead of 32 hidden units, is more
   accurate on three of the five datasets in both metrics, by 0.09 to 0.66 points of HR@10. The frozen setting was
   chosen before any result and is kept: the wider network is not adopted, and no comparison of the study is
   repeated with it. The paper states this, with its size, and that the LST it reports is therefore not the most
   accurate version of its design that we found. Narrower or shallower networks lose on two or three datasets;
   neither a third block nor another number of link tokens changed HR@10 by two standard errors on any dataset.

**Exact tests with an adjustment for multiple comparisons, on the saved rankings: the plan (21 December 2026, 09:21 GMT).**
Why. A reader of a draft (a review that the first author obtained from ChatGPT on 21 December 2026) recomputed
paired tests of HR@10 from the result files of this repository at commit bf383a9 and asked which results stay
when the many comparisons are taken into account. The comparisons of LST with the other re-rankers, the controls
and the ablation variants are read in the paper with one descriptive rule, fixed before those runs: a difference
counts only from two standard errors. That rule makes no adjustment for the number of comparisons. The reader's
values were seen before this entry was written: with the Holm adjustment over the 20 comparisons of the four
ablation variants, the loss without the attention bias on Amazon Beauty (2.05 standard errors) has an adjusted
p of 0.13, and every other difference that the rule counts stays below 0.05. This is therefore not a test planned
before its outcome was known. It is a second reading of the same saved rankings, and it is reported as such.

What is computed, by our own program (a new block Y of `lst_tables.py`; no training, no new run).
1. Outcome, as in block U: for each user, the number of the five fold seeds in which the test item is among the
   first ten, for LST and for the other model. The difference of a user is a whole number from -5 to 5.
2. Test: the two-sided paired randomization test (random signs of the differences of the users), computed exactly.
   The users are grouped by the size of their difference; the number of positive signs in a group is binomial, and
   the distribution of the sum is the convolution of the groups. The p-value is the probability of a sum at least
   as large in size as the observed one. No random draws are used.
3. Families, fixed here before the block is written, each adjusted by Holm's method on its own: (a) LST minus each
   of the four re-rankers on the five datasets, 20 comparisons; (b) LST minus each of the two controls, 10
   comparisons; (c) LST minus each of the four ablation variants, 20 comparisons. HR@10 only: it is the primary
   metric, and the exact computation needs whole numbers.
4. Check: the reader's script, which is an independent program, was run on the same files; its values for the
   families (a) and (c) and for the MLP on link statistics must agree with ours.

Reading. The rule of the paper stays the two-standard-error rule, and no verdict of the paper is changed. The
adjusted tests are reported next to it, for all 50 comparisons, and the paper names every case in which a
difference that the rule counts has an adjusted p of 0.05 or more.

**Exact tests: one more contrast, added to the plan before our program computed it (21 December 2026, 09:26 GMT).**
The same reader also formed, from the saved rankings, the difference between the variant of LST without the
attention bias, which reads the link tokens, and the MLP on link statistics, which reads fixed summaries of the same
tokens and has no attention. The reader's values were seen before this entry: only Gowalla has a clear difference.
Block Y gets this contrast as a fourth family, (d), of five comparisons, with the paired difference, its standard
error over the users, the verdict by the rule of two standard errors, and the exact test adjusted by Holm's method
over the five datasets. Reading: the two models differ in more than the encoding of the tokens (the perceptron has
no attention across the list), so the contrast cannot show what the learned encoding of the set of tokens adds. It
is reported because it bounds what the saved runs can say on that question, whichever way it goes.

**Exact tests with an adjustment for multiple comparisons: the result (21 December 2026, 09:31 GMT).**
1. The program. `lst_tables.py` was extended by blocks Y and Z, after block X; nothing before them was changed, and
   no run was made. The ledger differs from that of 08:41 GMT only by the 39 added lines of blocks Y and Z. SHA-256
   (first 16 characters) of `lst_tables.py`: `3e1e38f8350627fc` (before this change `e7a5833d93220bad`). `exp/check_seed_runs.py` and
   `exp/check_sens_runs.py` are unchanged and pass on the new ledger (blocks U and X computed again, 0 values differ).
2. The checks of block Y. (a) The function for the exact p-value was compared with the full enumeration of all sign
   patterns on 300 small made-up cases: no disagreement. (b) The reader's script, an independent program, was run on
   the same result files: for the 45 comparisons that both programs form with LST, the differences agree to six
   decimals and the largest relative difference between the two p-values is 3.6e-10. (c) The 95 printed values of
   block Y that the reader's program also gives (differences, p-values, and the adjustment formed again from its
   unadjusted values) were compared: none differs. Score smoothing is not in the reader's program; its five p-values
   are below 0.001 (the differences are 4.5 to 17 standard errors).
3. The outcome (HR@10, five fold seeds, LST minus the other model; datasets in the order MovieLens-1M, Amazon Beauty,
   Pinterest-20, Gowalla, Yelp2018; the adjusted p of the exact test).
   - (a) Four re-rankers, 20 comparisons. LambdaMART 1.000, 0.021, <0.001, 0.005, 0.037; PRM-style <0.001 on all
     five; DIN-style 0.029, 1.000, <0.001, <0.001, <0.001; MIR-style 0.002, 1.000, <0.001, <0.001, <0.001. The 14
     wins and the 3 losses by the rule of two standard errors all have an adjusted p below 0.05; the 3 ties do not.
   - (b) Two controls, 10 comparisons. Score smoothing <0.001 on all five; the MLP on link statistics 0.032, 0.071,
     0.018, <0.001, 0.018. The 9 wins by the rule have an adjusted p below 0.05; the tie (Amazon Beauty) does not.
   - (c) Four ablation variants, 20 comparisons. Without link tokens 0.019, 0.036, <0.001, <0.001, 0.005; without
     the attention bias 0.042, 0.128, 0.042, 0.042, 0.131; without attention across the list <0.001, 0.142, 0.019,
     <0.001, 0.042; plain list transformer 0.001, 0.007, 0.006, <0.001, 0.002. Of the 18 wins by the rule, 17 have
     an adjusted p below 0.05. The exception is the variant without the attention bias on Amazon Beauty: +0.07
     points, 2.05 standard errors, p 0.043 before the adjustment and 0.128 after it. The 2 ties do not.
   - Over the three families: the rule counts a difference in 44 of the 50 comparisons, and 43 of these have an
     adjusted p below 0.05; no tie by the rule has one.
   - (d) The variant without the attention bias minus the MLP on link statistics: +0.09 (SE 0.18), +0.03 (0.05),
     +0.02 (0.03), +0.62 (0.09), +0.09 (0.05); a difference of two standard errors on Gowalla only (adjusted p
     <0.001; the others 1.000, 1.000, 1.000, 0.346).
4. What follows. No verdict of the paper is changed: its rule stays the two-standard-error rule. The paper now
   reports the adjusted tests next to it, names the one disagreement (the attention bias on Amazon Beauty), and says
   that, with the adjustment, the loss without the bias is supported on three datasets. It also reports contrast (d)
   and states what the runs do not show: how much the learned encoding of the set of tokens adds to fixed summaries
   of the same links. A network with the attention and the bias of LST that reads the summaries in place of the
   tokens has not been trained.
5. Block Z, added with block Y. The paper said that the hit rate of the protocol with 99 sampled items is "blind" to
   a re-ranker of the top 50. The same reader pointed out that this holds only as long as fewer than ten of the
   sampled items are in the shortlist. Block Z therefore compares the methods user by user in all 25 final runs: the
   sampled hit at 10 of EASE and of a re-ranker (LST or Feature-MLP) is the same for every user of every dataset
   and fold seed (0 users differ in 50 runs), while the sampled rank differs for 137 to 945 users of a run of LST.
   The paper now states the condition and this fact in place of the word "blind".
6. The main table. The rows that `lst_tables.py` writes for the table of the accuracy over five fold seeds
   (`tab_main_s5.tex` and its copy at cutoff 20) now include the two controls, score smoothing and the MLP on link
   statistics, with the values that block U already holds. The reader had asked for the MLP on link statistics in
   that table; both controls were added so that the table shows every model trained on the same shortlists. No
   number of the ledger changed with this.

**Fixed summaries in place of the set of tokens: the plan, written before any run (21 December 2026, 09:49 GMT).**
The paper names the set of link tokens of a candidate as one of its two new inputs. The ablation shows that the
network without the tokens is less accurate on all five datasets. It does not show that the learned encoding of the
SET is what helps. The control "MLP on link statistics", a perceptron on 25 fixed statistics of the same tokens
without any attention, reaches 57% to 84% of the gain of LST over EASE, and the variant of LST that reads the tokens
without the attention bias is above that control by two standard errors on Gowalla only (block Y, family (d)). The
reader's review of 21 December proposed the run that separates the two: the same network with the fixed statistics
in place of the set encoder. The author decided on 21 December to make it. It is made after all test results of LST,
of the comparison models and of the variants are known, it reads the test item again, and it is exploratory. The
frozen model is not changed by it, whatever it shows, and no other number of the study changes.

1. What is run. `exp/lsr.py` (SHA-256 `1e2d392e43f0369f`, the program of the final runs) and
   `exp/rerank_baselines.py` are not changed. `exp/lsr_summary.py` (new) lets the training code of `exp/lsr.py` build
   another class, `SummaryLSR`, a subclass of its class `LSR`. One part of the network is exchanged:
   - Removed: the branch that encodes each link token and pools the tokens of a candidate (the layers `link`, `att`
     and `pool`; 4,417 parameters).
   - In its place: a perceptron on 25 fixed statistics of the same tokens, with one hidden layer of 76 units with
     ReLU and 32 outputs (4,440 parameters). The statistics are those of the control "MLP on link statistics" and
     come from its function (`link_stats` of `exp/rerank_baselines.py`): the mean, the maximum, the minimum and the
     standard deviation of each of the six numbers of a token over the tokens of the candidate, and the logarithm of
     their number. The output is added to the vector of the candidate where the frozen model adds the pooled tokens.
   - The same as in the frozen model: the cached lists and shortlists of the fold seed, the 16 tokens that are kept
     for a candidate and their scaling, the 11 list features, the 4 user numbers, the two blocks with attention
     across the list, the attention bias from the EASE weights between the candidates, 32 hidden units, 4 heads,
     the dropout, the loss, the optimizer, 15 epochs, the batch size, the choice of the epoch on the held-out tenth
     of the fold users, network seeds 0 to 2, and the average of the three standardized scores. The layers that
     both networks have are created first and in the order of the frozen class, so with the same network seed they
     start from the same values as in the frozen model.
   One network has 22,193 parameters (frozen model: 22,170). The 76 hidden units come from the reader's proposal:
   they give the branch about as many parameters as the branch that it replaces. This size is set now, before any
   run, and is not tuned; no other size and no other set of statistics will be tried in this study.
   `exp/lsr_summary.sh` (new) calls the program for one dataset and one fold seed. Five datasets and five fold seeds
   make 25 runs, on the CUDA machine, on the cached lists that the sensitivity runs used, fold seed 0 first.
   Results: `results/lsr/summary/lsr_summary_<name>_s<seed>.npz` and `.log`.
2. The reference is LST of the final runs with its five fold seeds (`results/lsr/final`). It is not trained again.
   As in the comparison runs of fold seeds 1 to 4, the final runs of three datasets were made on another machine.
3. The rule for reading the result, fixed now. Per user, the outcome of the variant is its mean over the five fold
   seeds, as for LST. The difference is LST minus the variant; its mean over the users is reported in points with
   the standard error over the users, for HR@10 and NDCG@10 on the test item. LST is called above the variant on a
   dataset, or the variant above LST, only if the difference is at least two standard errors; otherwise we say that
   no difference was detected, which is not a proof of equality. The exact randomization test of block Y is given
   next to it for HR@10, adjusted over the five datasets, as a second reading. HR@10 decides the wording below.
   What will be said.
   (a) If LST is above the variant on at least three of the five datasets and the variant is above LST on none: the
       learned encoding of the set of tokens adds to fixed statistics of the same tokens. The paper says so, with the
       sizes and the datasets, and keeps its claim for the link tokens.
   (b) If LST is above the variant on one or two datasets, or on three or more while the variant is above LST on at
       least one: the result is mixed. Every dataset is reported. A gain of the set over the statistics is claimed
       only where it was found, and for the other datasets the paper says that the fixed statistics served this
       network as well as the set within the precision of the study.
   (c) If LST is above the variant on no dataset: we detected no gain of the learned encoding of the set over the
       fixed statistics. The paper then claims the gain of LST over the plain list transformer for the information
       of the links, read as tokens or as statistics, together with the attention bias, and not for the set
       encoder; the abstract, the list of contributions, the discussion and the conclusion are changed to say so.
   In every case: if the variant is above LST on a dataset, this is stated with its size, and it is stated that the
   frozen model was fixed before any result and is kept; the variant is not adopted and no comparison of the study
   is repeated with it. All 25 runs are reported, whichever way they go, with the value of each fold seed, the
   standard deviation over the fold seeds and the validation item.
   Reported as descriptions, by the same rule, with no claim planned on them: the variant minus the MLP on link
   statistics (what the attention across the list and its bias add to the same statistics), the variant minus the
   variant without link tokens and minus the plain list transformer (what the statistics add to the network), and
   the variant minus EASE and minus Feature-MLP.
4. Checks before the runs. (i) The class was tried on made-up tensors, without any data: the branch has 4,440
   parameters and the network 22,193; the removed layers have 4,417; with network seeds 0, 1 and 2 all 36 tensors
   that both classes have start from the same values; the 25 statistics of a candidate equal their definition;
   the gradient reaches the new branch, the bias and the blocks; a changed token changes the scores of its list
   only. (ii) On the CUDA machine the launcher first trains the frozen model THROUGH the new program (its option
   `--branch tokens`, which exchanges nothing) on the cached lists of Yelp2018, fold seed 0, whose final run was
   made on that machine. The runs start only if every array of its result equals the saved file of the final run.
5. Checks after the runs. All 25 result files exist; the variant stored in each file is "summary" and every other
   setting is the frozen one; the users and the ranks of EASE in each file equal those of the final run of its fold
   seed; each log reports the numbers of training lists of the final run and 22,193 parameters; the launcher log
   shows exit code 0 for every step; the numbers of the tables are computed a second time by a separate program.
6. A run that fails is repeated with the same command and noted. No run is stopped or repeated because of what it
   shows. The launcher log and the watcher print no metric, and the table program writes nothing of this study
   until all 25 result files exist.

**Fixed summaries in place of the set of tokens: the check before the runs failed once, and why (21 December 2026, 09:58 GMT).**
The launcher on the CUDA machine first trained the frozen model through the new program (`--branch tokens`) on the
cached lists of Yelp2018, fold seed 0 (09:50:25 to 09:53:44 GMT). The check did not pass and, as the launcher is
written, nothing else was run: no network of the variant was trained, and no result of the variant exists.

1. What differed. Of the 14 arrays of the result, 10 were identical to the saved file of the final run: the users,
   the ranks under EASE and the ranks under LST, for the validation and the test item, also among the sampled
   items. The four arrays of Feature-MLP differed: another rank for 1,084 of the 31,668 users on the validation
   item and for 1,134 on the test item (2 and 2 among the sampled items). So the new program gave the frozen LST
   exactly, and another Feature-MLP.
2. The cause. `exp/lsr.py` loads numpy before torch. The first version of `exp/lsr_summary.py` loaded torch first.
   On that machine the order decides which threading layer the linear algebra library of the processor uses, and
   the last digits of the matrix products on the processor change with it. The networks of LST are trained on the
   graphics card and are not touched. Feature-MLP is trained on the processor by `exp/lsr.py`, in 200 steps, and
   the small differences grow to other ranks for a few percent of the users. Shown with made-up numbers and no data
   of the study (a copy of the training loop of the head, 30 steps, a hash of its output): numpy first gives one
   hash, torch first another, each the same in two runs; loading the module of the comparison models after
   `exp/lsr.py` changes nothing.
3. The fix. `exp/lsr_summary.py` now imports `exp/lsr.py` before anything that loads torch, and says why in its
   text. Nothing else in it changed: the class, the sizes and the options are as they were. With the same made-up
   numbers, loading the new file gives the hash of the order of `exp/lsr.py`. SHA-256 (first 16 characters):
   `exp/lsr_summary.py` `24346e29a8c7f5fb` (first version `3c3d20a57991e700`), `exp/lsr_summary.sh`
   `b31d8ba87cbd7f4e`.
4. What follows. The plan above is not changed. The launcher is started again; it repeats the check with the frozen
   model, and the 25 runs start only if all 14 arrays are identical. The folder and the log of the failed check
   are kept on that machine (`check_summary0_095025`, `check_summary0_try1.out`).

**Fixed summaries in place of the set of tokens: the check passed, and the start (21 December 2026, 10:02 GMT).**
The launcher was started again at 09:58:48 GMT. It trained the frozen model through the corrected program
(`--branch tokens`) on the cached lists of Yelp2018, fold seed 0. All 14 arrays of the result were identical to the
saved file of the final run of that fold seed (`results/lsr/final/lsr_final_yelp2018_s0.npz`): the users and the
ranks of the validation and the test item under EASE, Feature-MLP and LST, also among the sampled items (10:01:57
GMT). So the new program and the cached lists give the frozen model exactly, and a run of the study differs from it
in the one part that the plan names. The 25 runs started at 10:01:57 GMT, fold seed 0 first, one at a time.
Programs: `exp/lsr_summary.py` `24346e29a8c7f5fb`, `exp/lsr_summary.sh` `b31d8ba87cbd7f4e`, `exp/lsr.py`
`1e2d392e43f0369f`, `exp/rerank_baselines.py` `7da6a78e357366d1` (SHA-256, first 16 characters).

**The table program and a check program for the summary runs (21 December 2026, 10:02 GMT).** Written while the
runs were going and before any of their results was read.

1. `lst_tables.py` has one more block, AA. It writes nothing until all 25 result files of `results/lsr/summary`
   exist. Then it prints, per dataset, the accuracy of the variant over five fold seeds, each fold seed, the
   standard deviation over the fold seeds, LST minus the variant in HR@10 and NDCG@10 with the standard error and
   the word of the rule, the exact test of block Y with the Holm adjustment over the five datasets, each fold seed
   alone, the same differences on the validation item, the descriptions of item 3 of the plan (the variant minus
   the MLP on link statistics, minus LST without link tokens, minus the plain list transformer, minus Feature-MLP
   and minus EASE), the share of the gain of LST over EASE that the variant reaches, the Feature-MLP of these runs
   against that of the final runs, the case of the plan (a, b or c) that the result falls under, the numbers of
   parameters, and three row files (`tab_summ_lev`, `tab_summ_d`, `tab_summ_desc`). The option `--summary DIR`
   exists for tests.
2. The check of the change: with the new program and without the new runs, all 57 files that it wrote before are
   identical byte for byte to those of the run of 09:31 GMT, so blocks A to Z are as they were.
3. `exp/check_summary_runs.py` is new. It makes the checks of item 5 of the plan and computes the numbers of block
   AA a second time from the result files, in another way (the exact test by multiplying the polynomials of the
   users, where the table program uses binomial weights), and counts the parameters on the classes themselves.
4. Both were tried on made-up result files in a scratch folder (the arrays of the final runs with the ranks of LST
   moved for a few users). These files are not results and never were in a result folder. On them the check
   program passed with 475 values and verdicts computed again, and it failed, as it must, when one number of the
   ledger was altered and when one file was missing.
5. SHA-256 (first 16 characters): `lst_tables.py` `4478a01cf324474d` (before this change `3e1e38f8350627fc`),
   `exp/check_summary_runs.py` `1fd9618cfc7317fd`, `exp/check_sens_runs.py` and `exp/check_seed_runs.py` unchanged
   (`de7f6751e096aba5`, `35ba1bcc93f959a4`).

**Fixed summaries in place of the set of tokens: the result (21 December 2026, 11:31 GMT).**

1. The runs. The 25 runs were made on the CUDA machine from 10:01:57 to 11:26:04 GMT, one at a time, fold seed 0
   first; every step of the launcher ended with exit code 0, and no run was stopped or repeated. The 25 result files
   and their logs were copied to this machine in one archive, and every file equals its SHA-256 on the CUDA
   machine. No accuracy number of the variant was read before all 25 runs had ended and the checks of item 2 had
   passed.
2. The checks of item 5 of the plan (`exp/check_summary_runs.py --all`): all passed. All 25 result files exist;
   each stores the variant "summary" and the frozen settings; the users and the ranks of EASE equal those of the
   final run of the fold seed; each log reports the numbers of training lists of the final run, a branch of 4,440
   parameters in a network of 22,193, and three trained networks; the launcher log shows the passed check with the
   frozen model and 25 steps with exit code 0. Feature-MLP of these runs has the ranks of the final run for every
   user on Gowalla and Yelp2018, and on the other three datasets, whose final runs were made on the other machine,
   it differs for exactly the numbers of users that the comparison runs of fold seeds 0 to 4 report (block U). The
   475 values and verdicts of block AA were computed a second time by the check program: 0 differ. The numbers of
   parameters were counted on the classes themselves. The two older check programs still pass on the new ledger
   (blocks U and X), and no line of blocks A to Z changed.
3. The outcome (block AA of `tables/lst/numbers.txt`; LST of the final runs minus the network with fixed
   summaries, five fold seeds, percentage points):

   | Dataset | HR@10 (SE) | in SE | rule | adjusted p | NDCG@10 (SE) | rule | share of the gain of LST over EASE |
   |---|---|---|---|---|---|---|---|
   | MovieLens-1M | +0.28 (0.16) | 1.7 | no difference | 0.180 | +0.20 (0.08) | LST above | 83% |
   | Amazon Beauty | +0.04 (0.04) | 0.9 | no difference | 0.377 | +0.00 (0.02) | no difference | 94% |
   | Pinterest-20 | +0.08 (0.02) | 3.0 | LST above | 0.010 | +0.02 (0.01) | LST above | 75% |
   | Gowalla | +0.29 (0.07) | 4.0 | LST above | <0.001 | +0.28 (0.04) | LST above | 87% |
   | Yelp2018 | +0.11 (0.05) | 2.5 | LST above | 0.043 | +0.05 (0.02) | LST above | 84% |

   LST is above the variant in HR@10 on three of the five datasets and the variant is above LST on none. This is
   case (a) of the plan. The exact test, adjusted over the five datasets, is below 0.05 on the same three datasets
   and on no other. Of the 25 single fold seeds, LST is the higher one in 24, by at least two standard errors in 9,
   and lower by at least two standard errors in none.
4. What limits the reading, stated with it. (i) The differences are small: 0.04 to 0.29 points of HR@10. The
   network with the summaries reaches 75% to 94% of the gain of LST over EASE, so most of what the links give to
   this network is already in 25 fixed statistics. (ii) On MovieLens-1M and Amazon Beauty no difference was
   detected in HR@10, which is not a proof of equality; on MovieLens-1M the difference is 1.7 standard errors and
   NDCG@10 is 2.6. (iii) On the validation item the pattern differs: LST is above the variant in HR@10 on
   MovieLens-1M (+0.68, SE 0.21) and Gowalla (+0.28, SE 0.07), and no difference is detected on Amazon Beauty,
   Pinterest-20 (-0.00) and Yelp2018 (+0.03). Gowalla is the only dataset with a difference of two standard errors
   on both items in both metrics. (iv) One size of the perceptron and one set of statistics were tried, as planned;
   another summary could come closer or fall further behind. (v) The three datasets whose final runs of LST were
   made on the other machine are compared across machines, as in the comparison runs and the sensitivity study.
5. The descriptions of item 3 of the plan. The variant minus the MLP on link statistics, HR@10: +0.23, +0.06,
   +0.05, +0.51, +0.05; only Gowalla is at least two standard errors, so the attention across the list and its bias
   add to the same statistics by this rule on one dataset in HR@10 (in NDCG@10 on three: MovieLens-1M, Amazon
   Beauty and Gowalla). The variant minus LST without link tokens: +0.36 (1.9 SE), +0.13, +0.11, +0.53, +0.11; at
   least two standard errors on four datasets, so the statistics add to the network without link information. The
   variant is above the plain list transformer (+0.10 to +0.81), Feature-MLP (+0.14 to +0.90) and EASE (+0.22 to
   +2.01) on all five datasets.
6. What follows for the paper, by the plan. The paper states that the learned encoding of the set of tokens adds to
   fixed statistics of the same tokens on three datasets, with the sizes, and that most of the gain of the links is
   reached with the statistics. It keeps its claim for the link tokens as a part of the network and does not claim
   that a summary could not serve on MovieLens-1M and Amazon Beauty. The frozen model is kept. The statements that
   this comparison had not been made are replaced by the result.


**Fixed summaries in place of the set of tokens: one more line in the ledger, and a corrected reading (21 December 2026, 11:46 GMT).**

1. A correction to item 4 (i) of the result above. It says that the network with the summaries reaches 75% to 94% of
   the gain of LST over EASE, "so most of what the links give to this network is already in 25 fixed statistics".
   The second half does not follow from the first. That share has EASE as its base, and the network without any
   link token already reaches a part of the gain over EASE. With the network without link tokens as the base, the
   link tokens add +0.64, +0.16, +0.18, +0.81 and +0.23 points of HR@10 on the five datasets (block U), and the
   network with the summaries reaches +0.36, +0.13, +0.11, +0.53 and +0.11 of them: 56%, 78%, 59%, 65% and 49%.
   The fixed statistics therefore give the network about half to four fifths of what the link tokens give it, and
   the learned encoding of the set gives the rest. The paper uses these numbers next to the share over EASE. No
   verdict changes, and the outcome by the rule of the plan stays case (a).
2. The programs. `lst_tables.py` writes one more line at the end of block AA: the five differences of block U, the
   five shares, and the smallest and the largest share. `exp/check_summary_runs.py` computes them a second time. The
   check passes on the new ledger (487 values and verdicts in place of 475, 0 differ) and fails, as it must, on a
   copy of the ledger in which one share was altered. The ledger gained this one line and lost none, and every
   other file that the table program writes is identical byte for byte to the file before the change.
   `exp/check_seed_runs.py` and `exp/check_sens_runs.py` are unchanged and still pass. SHA-256 (first 16
   characters): `lst_tables.py` `b72951eb89ed66ad` (before this change `4478a01cf324474d`),
   `exp/check_summary_runs.py` `708f68489fa8fc84` (before this change `1fd9618cfc7317fd`).
3. Item 4 (v) of the result above, in numbers. MovieLens-1M, Amazon Beauty and Pinterest-20 are the datasets on
   which LST of the final runs and the network with the summaries were trained on two machines, and Pinterest-20 is
   one of the three datasets on which LST is above the variant. With fold seed 0, the frozen model trained again on
   the CUDA machine for the token variants (block S) was -0.20, +0.03 and -0.02 points of HR@10 from the final run
   on these three datasets, each time less than two standard errors. On MovieLens-1M that change has the size of
   the difference between the two networks (+0.28 in HR@10, +0.20 in NDCG@10), so the difference in NDCG@10 there,
   2.6 standard errors, is to be read with care. On Gowalla and Yelp2018 both networks were trained on the same
   machine. The paper states this next to the result. A run of the frozen model on the CUDA machine for all five
   fold seeds of the three datasets would remove this limit; it was not part of the plan and has not been made.

**LST trained again on the device of the comparison runs: the plan, written before any run (21 December 2026, 13:42 GMT).**
Why. The result files record the device of every run. The final runs of LST on MovieLens-1M, Amazon Beauty and
Pinterest-20 were made on the laptop (device `mps`), and the final runs of Gowalla with fold seeds 0 and 1 on the
processor of the CUDA machine (device `cpu`). Every run that the paper compares with LST on the same shortlists was
made on the graphics card of the CUDA machine (device `cuda`): the four re-rankers, the two controls and the four
ablation variants with all five fold seeds, the six settings of the sensitivity study, and the network with fixed
summaries. Each of these comparisons therefore carries the change from one machine or device to the other, which is
not in the standard errors over the users. With fold seed 0, the frozen model trained again on CUDA for the token
variants (block S) was -0.20, +0.03, -0.02 and +0.09 points of HR@10 from the final run on MovieLens-1M, Amazon
Beauty, Pinterest-20 and Gowalla, and equal to it for every user on Yelp2018. The outcome of the fixed summaries
(block AA) counts Pinterest-20, with a difference of +0.08 points, as one of its three datasets. The author decided
on 21 December ("Run the check") to train the frozen model on the device of the comparison runs for the three
smaller datasets. While this plan was written, the two fold seeds of Gowalla were found to be in the same position
(device `cpu`), and they are added. The runs are made after all test results are known, read the test item again
and are exploratory. Nothing of the frozen model is changed or tuned.

1. What is run. `exp/lsr_summary.py` with `--branch tokens`, which exchanges nothing: it runs the training code of
   `exp/lsr.py` (SHA-256 `1e2d392e43f0369f`) with the frozen class and the frozen settings. It is called through
   `exp/lsr_summary.sh` with `BRANCH=tokens` and `OUT=results/lsr/same`. Neither file is changed (`24346e29a8c7f5fb`
   and `b31d8ba87cbd7f4e`). Runs: MovieLens-1M, Amazon Beauty and Pinterest-20 with fold seeds 0 to 4, and Gowalla
   with fold seeds 0 and 1; 17 runs, on the graphics card of the CUDA machine, on the cached lists that the
   comparison runs used. Results: `results/lsr/same/lsr_same_<name>_s<seed>.npz` and `.log`.
2. The CUDA reference. For a dataset and a fold seed it is the run of the frozen model that was made on CUDA: the
   new run where the final run was made elsewhere (17 runs), and the final run itself where it was made on CUDA
   (Gowalla with fold seeds 2 to 4, Yelp2018 with all five). Per user, its outcome is the mean over the five fold
   seeds, as for LST everywhere in the study.
3. What stays. Every number of the paper stays computed with the LST of the final runs: the levels, the
   differences and the verdicts. No final run is replaced by a new run, whichever of the two is the more accurate.
   The new runs give a second reading of the comparisons that were made across machines or devices.
4. The rule for reading the result, fixed now. All differences are paired over the test users, in points of HR@10
   and NDCG@10, with the standard error over the users; a difference counts only if it is at least two standard
   errors.
   (a) The change itself: the CUDA reference minus the LST of the final runs on the four datasets, on the test item
       and on the validation item, and for each fold seed the number of users with another rank. A description.
   (b) The main result: the CUDA reference minus EASE and minus Feature-MLP of the final runs, next to the same
       differences of the final runs. LST of the final runs remains the model that the paper reports. If a verdict
       differs between the two, the paper says so.
   (c) The fixed summaries (block AA): LST minus the network with fixed summaries is computed again with the CUDA
       reference on the four datasets; on Yelp2018 the two references are the same runs. The exact test of HR@10
       is computed again and adjusted over the five datasets. From now on a dataset counts as one on which LST is
       above that network, or that network above LST, only if the difference in HR@10 is at least two standard
       errors with BOTH references. The cases of the plan of 09:49 GMT are read again with these counts. If LST is
       above the network on at least three datasets and the network above LST on none, the statement of case (a)
       stays, and the paper adds that it holds with both references. Otherwise the paper reports both readings,
       claims a gain of the set over the summaries only for the datasets on which both readings give it, calls the
       result mixed (or, with no such dataset, not detected), and the abstract, the contributions, the highlights,
       the discussion and the conclusion are changed to say so. A dataset on which only one of the two references
       gives a difference is reported as such and is not counted.
   (d) Every other comparison of LST that the paper makes on these four datasets is computed again with the CUDA
       reference in place of the LST of the final runs: LST against the ten models of block U (the four re-rankers,
       the two controls, the four ablation variants), the interaction of the two new inputs (block R, five fold
       seeds), the six settings of block X on the test item and on the validation item, and LST against the
       recommenders that rank the whole catalog (blocks C and W, with SASRec). The verdicts of the paper remain
       those with the final runs. Every verdict that differs between the two references is listed, whichever way
       it goes; if a statement of the article rests on such a verdict, the article names it. For block X the
       number of datasets on which the network with 64 hidden units is better is stated for both references if it
       differs.
   Not computed again: the exact tests of block Y; blocks S and T and the transfer experiment, whose reference is
   the frozen model trained again in the same runs; the analyses that use the final runs alone (popularity,
   sampled protocol, a single network, run times).
5. Checks before the runs. The programs on the CUDA machine have the SHA-256 values of this repository. The
   launcher first repeats the check of 10:01 GMT: the frozen model through the same program on the cached lists of
   Yelp2018, fold seed 0, whose final run was made on CUDA; the runs start only if every array equals the saved
   file of the final run.
6. Checks after the runs. All 17 result files exist; each stores the variant "full", the device "cuda" and the
   frozen settings; the users and the ranks of EASE equal those of the final run of the fold seed; each log reports
   the number of training lists of the final run and 22,170 parameters; Feature-MLP of a new run has the ranks of
   Feature-MLP in the run of the network with fixed summaries of the same dataset and fold seed (same machine,
   same lists) for every user; the launcher log shows the passed check and exit code 0 for every step. Reported
   with them, as a description: whether the new run of fold seed 0 has, for every user, the ranks of the frozen
   model that was trained on CUDA for block S (`results/lsr/tokens/lsr_tok-full_<name>.npz`), that is, whether two
   trainings on this device give the same ranks. The numbers of the new block of the ledger are computed a second
   time by a separate program.
7. A run that fails is repeated with the same command and noted. No run is stopped or repeated because of what it
   shows. The launcher log and the watcher print no metric, the table program writes nothing of this analysis until
   all 17 result files exist, and no accuracy number of a new run is read before all 17 runs have ended and the
   checks of item 6 on the files have passed.

**LST trained again on the device of the comparison runs: the check passed, the start, and the programs (21 December 2026, 14:02 GMT).**

1. Before the start. The programs on the CUDA machine had the SHA-256 values of this repository (`exp/lsr_summary.py`
   `24346e29a8c7f5fb`, `exp/lsr_summary.sh` `b31d8ba87cbd7f4e`, `exp/lsr.py` `1e2d392e43f0369f`,
   `exp/rerank_baselines.py` `7da6a78e357366d1`, `exp/fold_head.py` `dbde5ad4788f033a`, `exp/ease_head.py`
   `ec08d0cf0b9c3df5`). All 126 files of cached lists that the 17 runs and the check need were there. No other job
   was running on the machine.
2. The launcher (kept outside the repository, SHA-256 `2bc476cac7291eb8`) was started once at 13:46:51 GMT. It first
   trained the frozen model through `exp/lsr_summary.py --branch tokens` on the cached lists of Yelp2018, fold seed
   0, and compared the result with the saved file of the final run: "14 arrays compared: ALL IDENTICAL" at 13:50:13
   GMT. The 17 runs follow one at a time, fold seed 0 first; within a fold seed MovieLens-1M, Amazon Beauty, Gowalla
   (fold seeds 0 and 1 only) and Pinterest-20. The launcher log prints the exit code and the time of each step and
   no metric.
3. `lst_tables.py` has one more block, AB, for the rule of item 4 of the plan. It writes nothing until all 17 result
   files of `results/lsr/same` exist: run without them, it wrote the 60 files of before the change, each identical
   byte for byte, the ledger included. The block was tried on made-up files in a scratch folder (the ranks of the
   final runs with a random part replaced; not results, not kept).
4. `exp/check_same_runs.py` is new. It makes the checks of item 6 of the plan and computes the numbers of block AB a
   second time in its own way (its own loading of every result file, the exact test by products of polynomials).
   On the made-up files the two programs agree on all 4,094 values and verdicts of the block; the check fails, as
   it must, when one value, one verdict or one count of the ledger is altered, when a result file is missing, and
   when a step of the launcher log has another exit code than 0.
5. One point of item 6 of the plan cannot be made as written: the log of the frozen class does not print its number
   of parameters (only the class with fixed summaries prints one). The check program counts the parameters on the
   class of `exp/lsr.py` instead: 22,170.
6. SHA-256 (first 16 characters): `lst_tables.py` `79bd216643d8f7d9` (before this change `b72951eb89ed66ad`),
   `exp/check_same_runs.py` `53b411f77646eaec`. `exp/check_summary_runs.py`, `exp/check_sens_runs.py` and
   `exp/check_seed_runs.py` are unchanged.

**LST trained again on the device of the comparison runs: the result (21 December 2026, 15:02 GMT).**

1. The runs. The 17 runs were made on the graphics card of the CUDA machine from 13:50:13 to 14:55:55 GMT, one at a
   time; every step of the launcher ended with exit code 0, and no run was stopped or repeated. The 17 result files
   and their logs were copied to this machine in one archive, and every file equals its SHA-256 on the CUDA machine.
   Before all runs had ended and the checks of item 2 had passed, only the launcher log was read, which prints no
   metric.
2. The checks of item 6 of the plan (`exp/check_same_runs.py --all`): all passed. The 17 fold seeds whose final run
   was not made on CUDA are those of the plan; all 17 result files exist; each stores the variant "full", the device
   "cuda" and the frozen settings; the users and the ranks of EASE equal those of the final run of the fold seed;
   each log reports the numbers of training lists of the final run and three trained networks; Feature-MLP of every
   new run has, for every user, the ranks of Feature-MLP in the run of the network with fixed summaries of the same
   dataset and fold seed; the launcher log shows the passed check with the frozen model and 17 steps with exit code
   0; the class of the frozen model has 22,170 parameters. The 2,946 values and verdicts of block AB were computed a
   second time by the check program: 0 differ. The three older check programs still pass on the new ledger, which
   gained the 66 lines of block AB and lost none; no other table file changed. SHA-256 of `lst_tables.py`:
   `786b75f0e9e528c7` (the entry of 14:02 GMT gives `79bd216643d8f7d9`; one row label of a table file was shortened
   after that entry and before the program read any new run).
3. Two trainings on CUDA give the same ranks. The new run of fold seed 0 has, for every user of each of the four
   datasets, the ranks of the frozen model that was trained on CUDA on 19 December for block S, by another program.
   The CUDA reference is therefore repeatable on this machine, and its distance from the final runs is a property
   of the device, not of the day.
4. (a) The change itself, the CUDA reference minus LST of the final runs, five fold seeds, points (SE):

   | Dataset | HR@10 | NDCG@10 | validation HR@10 | validation NDCG@10 | users with another rank, per new fold seed |
   |---|---|---|---|---|---|
   | MovieLens-1M | +0.03 (0.06) | -0.01 (0.03) | -0.23 (0.07) | -0.16 (0.03) | 979 to 1,155 of 6,040 |
   | Amazon Beauty | +0.01 (0.01) | +0.01 (0.01) | +0.01 (0.01) | -0.00 (0.01) | 1,034 to 1,100 of 22,363 |
   | Pinterest-20 | -0.03 (0.01) | -0.01 (0.00) | +0.01 (0.01) | +0.00 (0.00) | 5,366 to 5,748 of 55,187 |
   | Gowalla | +0.03 (0.02) | +0.01 (0.01) | -0.00 (0.01) | -0.00 (0.01) | 4,418 and 4,470 of 29,858 |

   On the test item the change is 0.03 points of HR@10 or less on every dataset. It is at least two standard errors
   on Pinterest-20 (2.5 in HR@10, 3.1 in NDCG@10), where the model of the final runs is the more accurate one, and
   on the validation item of MovieLens-1M (3.1 and 4.8), where it is also the more accurate one. A single fold seed
   moves more: on MovieLens-1M the five differences are -0.20, +0.30, +0.03, +0.00 and +0.00 points.
5. (b) The main result holds with both references. LST minus EASE in HR@10: +1.63, +0.61, +0.30 and +2.29 with the
   final runs, +1.66, +0.62, +0.27 and +2.32 with the CUDA reference; over the five datasets the smallest ratio to
   the standard error is 4.2 with the CUDA reference (4.7 with the final runs, on Pinterest-20 in both). LST minus
   Feature-MLP: +0.86, +0.21, +0.21 and +1.19, against +0.89, +0.21, +0.18 and +1.22; smallest ratio 3.1. No verdict
   differs.
6. (c) The fixed summaries (block AA), LST minus the network with fixed summaries, HR@10 in points (SE):

   | Dataset | final runs | rule | CUDA reference | rule | adjusted p, CUDA reference | counted |
   |---|---|---|---|---|---|---|
   | MovieLens-1M | +0.28 (0.16) | no difference | +0.31 (0.16) | no difference | 0.165 | no |
   | Amazon Beauty | +0.04 (0.04) | no difference | +0.04 (0.04) | no difference | 0.283 | no |
   | Pinterest-20 | +0.08 (0.02) | LST above | +0.05 (0.03) | no difference (1.9 SE) | 0.165 | no |
   | Gowalla | +0.29 (0.07) | LST above | +0.32 (0.07) | LST above | <0.001 | yes |
   | Yelp2018 | +0.11 (0.05) | LST above | the same runs | LST above | 0.057 | yes |

   By the rule of item 4 (c) of the plan, LST is above the network on 2 datasets with both references (Gowalla and
   Yelp2018), the network is above LST on none, the two references disagree on Pinterest-20, and no difference is
   found with either on MovieLens-1M and Amazon Beauty. This is NOT the outcome of case (a) any more: with both
   references the result is mixed, case (b). The verdict of 11:31 GMT rested on a comparison across two machines on
   Pinterest-20, where the model of the final runs is 0.03 points above the same model trained on the device of the
   network with fixed summaries. With the CUDA reference the exact test, adjusted over the five datasets, is below
   0.05 on Gowalla only; Yelp2018, whose runs are the same in both readings, has 0.057 in this family (0.043 in the
   family of the final runs), because the values of the other datasets changed. NDCG@10 with the CUDA reference:
   LST above on MovieLens-1M, Gowalla and Yelp2018. Validation item with the CUDA reference: HR@10 on MovieLens-1M
   and Gowalla, NDCG@10 on Gowalla and Yelp2018. With a single fold seed and the CUDA reference, LST is the higher
   one in all 25 cases, by at least two standard errors in 9. The network reaches 81% to 93% of the gain of the
   CUDA reference over EASE and 49% to 75% of what the link tokens add to the network without them.
7. (d) The other comparisons on the four datasets: 15 of 286 verdicts differ between the two references.
   - None of the 80 verdicts of LST against the four re-rankers, the two controls and the four ablation variants
     (block U) differs, none of the 86 against the recommenders that rank the whole catalog, and none of the 16 of
     the main result.
   - The interaction of the two new inputs (3 of 8 differ): the three terms that reach two standard errors with the
     final runs do not reach them with the CUDA reference: Pinterest-20, HR@10 +0.11 (SE 0.04) against +0.08 (SE
     0.04) and NDCG@10 +0.04 against +0.03 (SE 0.02); Gowalla, NDCG@10 -0.08 against -0.07 (SE 0.04). With the CUDA
     reference none of the ten terms of the five datasets reaches two standard errors.
   - The sensitivity study (12 of 96 differ, in both directions). On the test item: 16 hidden units on Pinterest-20
     is worse with the final runs only (HR@10 -0.05 against -0.02, NDCG@10 -0.03 against -0.01); 1 block on
     Pinterest-20 is worse with the final runs only (HR@10 -0.06 against -0.03, NDCG@10 -0.02 against -0.01); 3
     blocks on Pinterest-20 is worse in NDCG@10 with the final runs only; 16 hidden units on Amazon Beauty is worse
     in NDCG@10 with the CUDA reference only (-0.03 in both, on either side of two standard errors); 8 link tokens on
     Gowalla is worse in HR@10 with the CUDA reference only (-0.08 against -0.11, SE 0.05). On the validation item:
     five verdicts, three of them on MovieLens-1M. The network with 64 hidden units is better than LST in HR@10 on
     the same three datasets with both references (MovieLens-1M, Amazon Beauty, Gowalla). Counts of the 30 cases
     on the test item, HR@10: 3 better, 5 worse, 22 without a difference with the final runs; 3, 4 and 23 with the
     CUDA reference.
8. What follows for the paper, by the plan. (i) The paper reports both readings of the fixed summaries, claims a
   gain of the learned encoding of the set over the fixed summaries for Gowalla and Yelp2018 only, and calls the
   result mixed; the abstract, the contributions, the highlights, the discussion and the conclusion are changed from
   three datasets to two. For the other three datasets the paper says that no difference was established, which is
   not a proof of equality; it does not say that the summaries serve as well as the set (the plan of 09:49 GMT had
   that wording for case (b); the stricter wording is used). (ii) The statements of the article about the
   interaction on Pinterest-20 and Gowalla, and about 16 hidden units, one block and three blocks on Pinterest-20 and
   8 link tokens on Gowalla, name the second reading. (iii) Every number of the paper stays computed with the
   final runs, and no final run is replaced. (iv) The limit "trained on two machines" is replaced in the paper by
   this result.

**The exact tests of block Y with the CUDA reference: the plan, written before they are computed here (21 December 2026, 16:44 GMT).**
Why. The plan of 13:42 GMT left the exact tests of block Y out of the second reading ("Not computed again: the exact
tests of block Y"). A reader's fourth review of 21 December (obtained by the first author from ChatGPT, on the files
of commit 5ffd832) reports that it repeated the three families of block Y with the CUDA reference, that 39 of the
44 differences that the rule counts then have an adjusted p below 0.05 (43 with the final runs), and it names four
comparisons that cross 0.05: Pinterest-20 for the MLP on link statistics, for the variant without the attention
bias and for the variant without attention across the list, and Yelp2018 for the variant without attention across
the list. The article names adjusted results in three places (Sections 4.5 and 5.4 and the list of contributions),
so they must be given for both references. The claim of the review is known before this computation; it is checked
here, not taken over.
What is computed. The three families of block Y (LST against the four re-rankers, 20 comparisons; against the two
controls, 10; against the four ablation variants, 20), HR@10, exact two-sided paired randomization test on the
number of fold seeds with a hit, Holm adjustment within each family, with the CUDA reference of block AB in place
of the LST of the final runs on the four datasets (on Yelp2018 the two are the same runs; the adjustment is over
the whole family, so a value of Yelp2018 can change). Family (d) does not involve LST and is not computed again.
The numbers are written as a part (e) of block AB by `lst_tables.py` and computed a second time by
`exp/check_same_runs.py`.
How it is read. The verdicts of the article remain those of the rule of two standard errors with the final runs,
and the adjusted tests remain a second reading. Every comparison whose adjusted p is on another side of 0.05 with
the CUDA reference than with the final runs is listed, whichever way it goes. Where the article says that a
difference remains after the adjustment, it will say so only for the datasets on which this holds with both
references, and it will name the others.

**The exact tests of block Y with the CUDA reference: the result (21 December 2026, 16:46 GMT).**
Part (e) of block AB. With the final runs the rule counts a difference in 44 of the 50 comparisons and 43 of these
have an adjusted p below 0.05; with the CUDA reference the rule counts the same 44 and 39 of them have an adjusted
p below 0.05. Four comparisons are on another side of 0.05, all from below to above: the MLP on link statistics on
Pinterest-20 (0.0175 with the final runs, 0.0543 with the CUDA reference), the variant without the attention bias on
Pinterest-20 (0.0424, 0.1330), the variant without attention across the list on Pinterest-20 (0.0186, 0.0616) and on
Yelp2018 (0.0424, 0.0518; the runs of Yelp2018 are the same, its place in the ordered family changed). The review's
four comparisons and its count are confirmed to the printed digits. Against the four re-rankers no adjusted decision
changes. Without the link tokens and for the plain list transformer the adjusted p is below 0.05 on all five
datasets with both references. Without the attention bias it is below 0.05 with both on MovieLens-1M and Gowalla
(with the final runs also on Pinterest-20); without attention across the list with both on MovieLens-1M and Gowalla
(with the final runs also on Pinterest-20 and Yelp2018). With the CUDA reference the rule and the adjusted test
disagree in five cases (one with the final runs).
Checks: `exp/check_same_runs.py` computes part (e) a second time (3,144 values and verdicts of block AB, 0 differ)
and fails on a copy of the ledger with one adjusted value altered. The ledger gained the 26 lines of part (e) and
lost none; one row file was added (`tab_exactp_cuda`). SHA-256 (first 16 characters): `lst_tables.py`
`b3c988be9c3c1d2d` (before `786b75f0e9e528c7`), `exp/check_same_runs.py` `449870390cbe3689` (before
`53b411f77646eaec`).
For the paper: the statements that a loss "remains after the adjustment" are restricted to the datasets on which
it does with both references (the bias: MovieLens-1M and Gowalla), and Section 4.5 no longer speaks of one case of
disagreement only.

**LST on the shortlists of DEQL: the plan, written before any run (21 December 2026, 17:03 GMT).**
Why. Every experiment of the study uses EASE as the first stage. The paper names this as a limit: whether the link
tokens of another linear model, such as DEQL, serve as well was not tested. A reader's proposal of 21 December
(obtained by the first author from ChatGPT) suggests this test among others, and the author decided on 21 December
to make it ("Run it"). The other suggestions of that proposal are not followed here; in particular nothing of the
frozen model is changed. The runs are made after all test results are known, read the test item again and are
exploratory.

1. What is run. The frozen model and its training code (`exp/lsr.py`, SHA-256 `1e2d392e43f0369f`) are trained, with
   the frozen settings, on lists that are built from the item-item weights of DEQL in place of those of EASE.
   `exp/link_lists.py` (the program that builds the lists; not changed) takes the weights from one function,
   `ease_head.fit`. A new program, `exp/link_lists_first.py`, calls `exp/link_lists.py` with that one function
   exchanged for the DEQL fit of `exp/recent_baselines.py` (not changed). Everything else is as in the final runs:
   the shortlist of the 50 items with the highest first-stage score, the link tokens and the rule that keeps 16 of
   them, the list features, the user numbers, the weights between the candidates, the folds with their random
   draws (the most recent items where the files carry time stamps), fold seeds 0 to 4, three networks with seeds 0
   to 2, 15 epochs, the choice of the epoch, and Feature-MLP, which the same code trains on the same lists.
   - DEQL has the setting that was selected for DEQL alone on the validation item in the first search of 17
     December (`results/lsr/recent/deql_<name>.json`, "selected"), the DEQL of the main table. It is not tuned for
     the re-ranker. In each fold DEQL is fitted again on the fold's data with this setting, as EASE is.
   - The diagonal of the DEQL matrix is set to zero. It does not enter the score of an item that the user has not
     interacted with, so the ranking of DEQL does not change; the weights between the candidates then have the form
     that they have with EASE (zero for a candidate with itself).
   - Five datasets and five fold seeds, 25 runs, on the CUDA machine: the lists on its processor, the networks on
     its graphics card. `exp/lsr_first.sh` (new) runs one dataset and one fold seed. Results:
     `results/lsr/first/lsr_deql_<name>_s<seed>.npz`, with their logs and the logs of the lists.
   - Only DEQL is run. EDLAE and other first stages are not run in this study.
2. What stays. Every number of the paper stays as it is. The model of the paper is LST on the shortlists of EASE.
3. The rule for reading the result, fixed now. Per user, the outcome of DEQL with LST is its mean over the five fold
   seeds. The difference is DEQL with LST minus DEQL alone (the first-stage ranks of the same lists), in points of
   HR@10 and NDCG@10 on the test item, with the standard error over the users. It counts as a gain on a dataset
   only if it is at least two standard errors in HR@10, and as a loss if it is at least two standard errors below
   zero. The paired randomization test of the primary outcome (100,000 sign changes, Holm adjustment over the five
   datasets) is given next to it as a second reading.
   (a) Gain on all five datasets: the paper says that the frozen design also improves a second linear first stage
       on all five datasets, with the sizes.
   (b) Gain on three or four datasets and loss on none: the paper says on how many and which, and that no
       difference was detected on the others.
   (c) Gain on fewer than three datasets, or a loss on any: the paper says that the gain of LST over its first
       stage was not shown to carry over to DEQL in general, reports every dataset, and keeps its claims to EASE.
   In every case all 25 runs are reported, whichever way they go, with each fold seed, the standard deviation over
   the fold seeds, NDCG@10 and the validation item, and the share of test items that DEQL puts into the shortlist.
   Reported as descriptions, with no claim planned: DEQL with LST minus DEQL with Feature-MLP, DEQL with
   Feature-MLP minus DEQL, DEQL with LST minus LST on the shortlists of EASE (final runs and CUDA reference), and
   the gain over DEQL next to the gain over EASE.
4. Checks before the runs. (i) `exp/link_lists_first.py ease`, which exchanges nothing, must give files that equal
   those of `exp/link_lists.py` array by array (MovieLens-1M, fold seed 0, on each machine on which it is tried).
   (ii) With `deql`, the first-stage rank of the test item in the test lists must equal the saved rank of DEQL alone
   (`results/lsr/recent/deql_<name>.npz`) for at least 99% of the users, with a difference in HR@10 of at most 0.05
   points; a small difference can come from the precision of the product of the scores, which is not the same in
   the two programs. This is checked on the first run of each dataset before its other fold seeds are read. The
   first-stage accuracy of DEQL is already published; no accuracy of a re-ranker is read for this check. (iii) The
   check of the final runs that no input depends on the test item (`--selfcheck`) is run once for every dataset on
   the lists of DEQL and must pass. (iv) The programs on the CUDA machine have the SHA-256 values of this
   repository.
5. Checks after the runs. All 25 result files exist; each stores the variant "full", the device "cuda" and the
   frozen settings; the users equal those of the final runs; the first-stage ranks are the same in the five fold
   seeds of a dataset and meet check (ii); each log reports three trained networks; the launcher log shows exit code
   0 for every step; the numbers of the new block of the ledger are computed a second time by a separate program.
6. A run that fails is repeated with the same command and noted. No run is stopped or repeated because of what it
   shows. The launcher log and the watcher print no metric, the table program writes nothing of this study until all
   25 result files exist, and no accuracy number of a re-ranker of these runs is read before all 25 runs have ended
   and the checks of item 5 on the files have passed.

**LST on the shortlists of DEQL: the programs, the checks on the laptop, and the start (21 December 2026, 17:23 GMT).**

1. The programs. `exp/link_lists_first.py` (SHA-256, first 16 characters, `51dae13488c1927b`) calls
   `exp/link_lists.py` with `ease_head.fit` exchanged for the DEQL fit of `exp/recent_baselines.py`; with the word
   `ease` in place of `deql` it exchanges nothing. `exp/lsr_first.sh` (`e3cece5ceee6824e`) builds the lists of one
   dataset and one fold seed in a cache folder of its own, trains with `exp/lsr.py`, and removes the lists. No
   frozen file is changed (`exp/link_lists.py` `7ba7799766071865`, `exp/ease_head.py` `ec08d0cf0b9c3df5`,
   `exp/recent_baselines.py` `40c8f1448f9a7bbb`, `exp/lsr.py` `1e2d392e43f0369f`).
2. Checks on the laptop, MovieLens-1M, fold seed 0, lists only (no re-ranker was trained). Check (i): the program
   with `ease` wrote seven files (validation, test, five folds) whose 121 arrays all equal those of
   `exp/link_lists.py`. Check (ii): with `deql`, the first-stage rank of the test item equals the saved rank of DEQL
   alone for 99.98% of the 6,040 users (largest difference one rank; the hit rate at 10 is the same). The files of
   the DEQL lists have the arrays and the shapes of the EASE lists, every value is finite, and the weight of a
   candidate with itself is zero. The two first stages give different shortlists: on average 43 of the 50 items
   are shared.
3. The start. The programs and the saved files of DEQL on the CUDA machine have the SHA-256 values of this
   repository. The launcher (kept outside the repository, `868f0c614975fec6`) was started once at 17:22:51 GMT. It
   first repeats check (i) on that machine against the cached lists of MovieLens-1M, then runs check (iii) on the
   lists of DEQL for every dataset, then the 25 runs, fold seed 0 first; after fold seed 0 of a dataset it makes
   check (ii) and stops if the check does not pass. Its log prints the exit code and the time of each step and the
   two numbers of check (ii), and no accuracy of a re-ranker.

**LST on the shortlists of DEQL: the table program and a check program (21 December 2026, 17:28 GMT).**

1. `lst_tables.py` has one more block, AC, for the rule of item 3 of the plan. It writes nothing until all 25 result
   files of `results/lsr/first` exist: run without them, it wrote the 64 files of before the change, each identical
   byte for byte, the ledger included. Next to the randomization test with 100,000 sign changes that the plan names,
   the block gives the same test computed exactly (the difference of a user, times five, is a whole number), because
   the exact value can be computed a second time by another program and the drawn value cannot.
2. `exp/check_first_runs.py` is new. It makes the checks of item 5 of the plan and computes the numbers of block AC a
   second time in its own way; the drawn p-value is compared with the exact one within the error of 100,000 draws.
3. Both were tried on made-up files in a scratch folder (the saved ranks of DEQL alone as the first stage, and for
   the re-rankers those ranks with a random part moved; not results, not kept). The two programs agree on all 580
   values and verdicts of the block. The check fails, as it must, when a difference, a p-value or the case of the
   rule is altered in the ledger, when a step of the launcher log has another exit code than 0, and when the
   first-stage ranks of one file are changed.
4. SHA-256 (first 16 characters): `lst_tables.py` `631b0b9b32608aaa` (before this change `b3c988be9c3c1d2d`),
   `exp/check_first_runs.py` `fe1dfd6b85989e11`.

**LST on the shortlists of DEQL: the runs, the checks and the result (22 December 2026, 01:17 GMT).**

1. The runs. The launcher log begins on 21 December at 17:22:49 GMT and ends on 22 December at 01:10:36 GMT. Check
   (i) passed on the CUDA machine (seven files, all arrays identical), check (iii) passed on the lists of DEQL for
   all five datasets, and check (ii) passed after fold seed 0 of every dataset: the first-stage rank of the test
   item equals the saved rank of DEQL alone for 99.98%, 99.97%, 99.99%, 99.99% and 99.98% of the users, and the hit
   rate at 10 of the first stage differs by 0.000 points. All 25 steps ended with exit code 0. No run failed, none
   was repeated, and none was stopped.
2. The files. 80 files were fetched (25 result files, their 25 logs, the 25 logs of the lists and the five logs of
   check (iii)); each equals the file on the CUDA machine by SHA-256. The checks of item 5 of the plan
   (`exp/check_first_runs.py --all`, without the ledger) passed before any accuracy of a re-ranker was read: 25
   result files; each stores the variant "full", the device "cuda" and the frozen settings; the users equal those
   of the final runs; the first-stage ranks are the same in the five fold seeds of a dataset and meet check (ii);
   every log reports three trained networks; the launcher log shows exit code 0 for every step.
3. The ledger. `lst_tables.py` (not changed, `631b0b9b32608aaa`) then wrote block AC: the ledger gained 31 lines and
   lost none, three row files were added (`tab_first_lev`, `tab_first_d`, `tab_first_desc`), and no other table
   file changed. `exp/check_first_runs.py --all` (not changed, `fe1dfd6b85989e11`) computed the 580 values and
   verdicts of the block a second time: none differs. `exp/check_same_runs.py`, `exp/check_summary_runs.py`,
   `exp/check_seed_runs.py` and `exp/check_sens_runs.py` pass on the new ledger.
4. The result by the rule of item 3 of the plan: case (a), a gain on all five datasets. DEQL with LST minus DEQL
   alone, HR@10 on the test item, in points (standard error): MovieLens-1M +1.48 (0.32), Amazon Beauty +0.53 (0.08),
   Pinterest-20 +0.24 (0.06), Gowalla +2.08 (0.13), Yelp2018 +0.45 (0.08). The smallest ratio to its standard error
   is 3.9 (Pinterest-20). NDCG@10: +0.94 (0.18), +0.41 (0.04), +0.12 (0.03), +1.44 (0.07), +0.22 (0.04), a gain on
   all five. Levels of HR@10: DEQL alone 10.79, 7.93, 7.81, 18.91, 7.65; DEQL with LST 12.27, 8.46, 8.06, 20.99, 8.10
   (standard deviation over the fold seeds 0.07, 0.02, 0.02, 0.08, 0.03). Second reading: the randomization test
   with 100,000 sign changes gives an adjusted p of 0.00005 on four datasets and of 0.00015 on Pinterest-20, and
   the same test computed exactly gives an adjusted p below 0.001 on all five. Each of the 25 single fold seeds
   shows a gain of at least two standard errors (the smallest is 3.2 standard errors, Pinterest-20, fold seed 1).
5. The validation item. DEQL with LST minus DEQL alone in HR@10: -2.27 (0.43) on MovieLens-1M, a loss, and +0.41
   (0.09), +0.42 (0.07), +2.14 (0.14), +0.40 (0.08) on the other four, gains. The final runs with EASE show the same
   pattern (block B: -1.76 (0.44), +0.43 (0.09), +0.48 (0.07), +2.05 (0.14), +0.76 (0.09)): on the validation item
   of MovieLens-1M both re-rankers are below their first stage, with either first stage (Feature-MLP: -2.50 (0.42)
   with DEQL, -2.02 (0.39) with EASE). The rule of the plan reads the test item; the loss on the validation item of
   MovieLens-1M is reported with it.
6. Descriptions, with no claim planned (HR@10, test item, points and standard error).
   - DEQL with LST minus DEQL with Feature-MLP: +0.65 (0.23), +0.23 (0.06), +0.22 (0.05), +1.03 (0.11), +0.32
     (0.07); at least two standard errors on all five.
   - DEQL with Feature-MLP minus DEQL alone: +0.83 (0.31), +0.30 (0.08), +0.02 (0.05), +1.05 (0.11), +0.13 (0.06);
     at least two standard errors on four, no difference detected on Pinterest-20. Feature-MLP reaches 56%, 57%, 7%,
     51% and 29% of the gain of LST over DEQL.
   - The gain of LST over DEQL next to its gain over EASE in the final runs: +1.48 and +1.63, +0.53 and +0.61, +0.24
     and +0.30, +2.08 and +2.29, +0.45 and +0.73. The gain over DEQL is the smaller one on every dataset; the two
     were not tested against each other.
   - DEQL with LST minus EASE with LST: with the final runs -0.09 (0.20), +0.00 (0.03), -0.04 (0.03), +0.33 (0.07),
     +0.12 (0.05); with the CUDA reference -0.11 (0.21), -0.01 (0.03), -0.01 (0.03), +0.30 (0.08), +0.12 (0.05). No
     difference is detected on MovieLens-1M, Amazon Beauty and Pinterest-20; on Gowalla and Yelp2018 LST on the
     lists of DEQL is higher by at least two standard errors with both references. These are the two datasets on
     which DEQL alone is above EASE (DEQL minus EASE: +0.07 (0.21), +0.08 (0.05), +0.02 (0.04), +0.54 (0.10), +0.39
     (0.08)).
   - The test item is in the shortlist of DEQL for 31.5%, 15.3%, 23.5%, 37.2% and 20.5% of the users (of EASE:
     31.9%, 15.2%, 23.3%, 36.2%, 19.7%).
7. What the paper says, by case (a): the frozen design, with no setting changed, also improves a second linear
   first stage, DEQL, on all five datasets, with the sizes of item 4. What it does not say: that this holds for
   first stages of another kind (only DEQL, a closed-form linear model close to EASE, was run); that the gain comes
   from the DEQL weights in the tokens (the limits on the claims about single weights stay as they are); or that
   LST on the lists of DEQL is the model of the paper. The model of the paper remains LST on the shortlists of
   EASE, every number with EASE stays as it is, and the comparison of the two first stages under LST is given as a
   description. The runs were made after all test results were known and read the test item again; the paper says
   so.

**LST on the shortlists of DEQL: the names of the arrays in the result files (22 December 2026, 08:59 GMT).**
A note for readers of the files; no program, no result file and no number changes. The 25 files of
`results/lsr/first/` were written by `exp/lsr.py`, which is not changed, so their arrays have the names of the
final runs: `test_ease` and `eval_ease` (and the two with `_samp`) hold the rank under the first stage of the
lists, and in these files the first stage is DEQL, not EASE. `test_ftr` and `test_lsr` hold the rank under
Feature-MLP and LST trained on these lists. Checked on the 25 files for this note: `test_ease` equals the saved
rank of DEQL alone (`results/lsr/recent/deql_<name>.npz`) for 99.97% to 99.99% of the users of a dataset, as in
check (ii) of the plan, and the hit rate at 10 of `test_ease` and of `eval_ease` equals the test value and the
validation value of DEQL alone in `results/lsr/recent/deql_<name>.json`; the rank under EASE in the final runs is
the same for 3% to 10% of the users only. A reader's fifth review of 22 December (obtained by the first author
from ChatGPT, on the files of commit 6e63cab) made the same comparison of the test ranks and asked that the names
be explained. The README and the table "What the result files hold" above now say so.
