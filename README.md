# Fold-trained re-ranking of a linear recommender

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
on any test set. After that, each test set was read once for EASE and EASE + FTR. The runs of the trained
baselines print test values (see "Test values in the run files" in [NOTES.md](NOTES.md)). No choice in the
design of FTR or of the baselines was based on these values.

## Main result

Test sets, full ranking, in percent. EASE + FTR is the mean over five runs with fold seeds 0 to 4.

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
- Gain: mean difference per user, with a 95% bootstrap interval over users. p: paired randomization test,
  not adjusted. With the Holm correction over the three datasets, p for HR@10 is 0.020 on MovieLens-1M,
  0.110 on Pinterest-20 and below 0.001 on Gowalla.

In the full ranking, the re-ranker raises HR@10 and NDCG@10 of EASE on Gowalla and MovieLens-1M, by about one
point or less. On
Pinterest-20 the change is small and not significant. In the sampled setting (the held-out item ranked
against 99 sampled items), the re-ranker changes almost nothing, and on Pinterest-20 and Gowalla most
baselines have a much higher HR@10 than EASE. The values of all methods, including the baselines MF, NeuMF,
LightGCN, SGL, SimGCL, XSimGCL and GF-CF, are in `tables/numbers.txt`.

## What is in the repository

```
exp/                 The scripts of EASE, GF-CF and FTR, the checks, and the study of the trained baselines
                     (its plan, its job list, and the result file and log of every run).
results/final/       Final test runs of EASE and EASE + FTR, with the rank of every user, and of GF-CF.
results/ablation/    Ablations and popularity breakdown (validation data only).
results/selection/   Choice of the EASE hyper-parameter lambda on the validation data.
results/checks/      Checks on the training data, tie demonstration and data counts.
results/development/ Logs of designs that were tried and dropped.
tables/numbers.txt   The numbers of the tables of the paper, written by make_tables.py.
data/                MovieLens-1M, Pinterest-20 and Gowalla in the leave-one-out format of He et al. (2017),
                     with the validation splits.
run_exp.py           Trainer and evaluator of the trained baselines. The EASE, GF-CF and FTR scripts in exp/
                     read the data with it.
graphvit_model.py    Data readers and the LightGCN model class used by run_exp.py.
graph_baselines.py   SGL encoder and losses used by run_exp.py.
baselines.py         NeuMF used by run_exp.py.
graph_filter.py      Full-ranking evaluation helper used by the scripts in exp/, and a graph filter of the
                     development phase.
cgp_dev.py           Model variants of the development phase (not reported in the paper).
make_tables.py       Builds the tables of the paper from the saved result files.
make_loo_split.py    Builds the Gowalla leave-one-out split from data/gowalla_raw.
requirements.txt     numpy, scipy, torch.
LICENSE              MIT license of the code, with a note on the datasets.
NOTES.md             The files in detail, the commands, the source of each result, and technical notes.
```

## Requirements

Python 3.10 or later with `numpy`, `scipy` and `torch`. EASE, FTR, GF-CF and all checks run on the CPU.
EASE on Gowalla needs about 6.7 GB of memory for its item-to-item matrix. The trained baselines were run on
one laptop GPU with 6 GB of memory.

## Quick start

All commands are started from the repository folder.

Rebuild the tables of the paper from the saved result files (about two minutes, no model is trained):

```
python make_tables.py
```

Choose lambda of EASE on the validation data, and run GF-CF (for the other datasets, replace `ml-1m` by
`pinterest-20` or `gowalla`):

```
python exp/ease.py data/ml-1m
python exp/gfcf.py data/ml-1m --test
```

Repeat the final runs of EASE and EASE + FTR. These commands write into a new folder, so the published
files stay as they are:

```
mkdir rerun
python exp/ease_head_final.py data/ml-1m 1000 --out rerun/final_ease_head_ml-1m.npz --recent
python exp/ease_head_final.py data/pinterest-20 300 --out rerun/final_ease_head_pinterest-20.npz
python exp/ease_head_final.py data/gowalla 30 --out rerun/final_ease_head_gowalla.npz
```

`--recent` makes the folds remove the most recent training items of a user. It is used for MovieLens-1M,
where the test item is the latest interaction of the user. The three commands took about 6 minutes,
36 minutes and 2 hours.

The commands of the ablations, of the checks and of the trained baselines are in [NOTES.md](NOTES.md).

## More detail

[NOTES.md](NOTES.md) describes the files, gives the commands of the runs, names the file behind each result
of the paper, and holds notes on code versions, on the runs of an earlier design that the paper does not
report, and on the logs. In the code, the file names and the logs, the re-ranker is called the "head", and
the code carries the name CGP, the name of that earlier design.

## License

The code is under the MIT license (`LICENSE`). The datasets remain under their original terms. See the note
at the end of `LICENSE`.
