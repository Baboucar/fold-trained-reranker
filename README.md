# Link-Set Transformer

Code, data splits and result files of the Link-Set Transformer (LST), a small network that re-ranks the shortlist
of a linear recommender from the links between its candidates and the user's history.

The repository keeps its first name, `fold-trained-reranker`: every re-ranker in it is trained on folds of the
training data.

## The method in short

1. **First stage.** The linear recommender EASE (Steck, 2019) is fitted on the training interactions and gives
   every user a shortlist of its 50 best items. The EASE score of an item is a sum of item-to-item weights, one
   from each item of the user's history to the candidate. We call the pair of a history item and a candidate
   a link, and the EASE weight between them the weight of this link.
2. **Link tokens.** EASE adds the weights of the links of a candidate and keeps only their sum. LST keeps the
   links. Each candidate is described by a set of tokens, one per history item (at most 16 are kept). A token
   holds the EASE weight in both directions, the co-occurrence count and the cosine similarity of the two items,
   the popularity of the history item and the relative size of the forward weight. A shared encoder and a pooling
   step turn the set into one vector. Eleven list features of the candidate and four numbers of the user are
   added to it.
3. **Attention across the shortlist.** The 50 candidate vectors pass through two blocks of self-attention. The
   attention from one candidate to another is shifted by a learned linear function of the EASE weights between
   the two.
4. **Training on folds.** Each of five folds removes one training item per user and refits EASE without these
   items. A shortlist of the refitted model is used for training only if it contains the removed item, which is
   then its label. No validation or test item is used to fit anything.

The network has 22,170 parameters. It reads no user or item identity, so its size does not depend on the size of
the catalog. Three networks are trained from different starting values, and their scores are averaged.

## Main result

Test items, full ranking, in percent. Feature-MLP and LST are means over five fold seeds. The differences are
means over users, with their standard error in brackets.

| Dataset       | Metric  | EASE  | Feature-MLP | LST   | LST minus EASE | LST minus Feature-MLP |
|---------------|---------|-------|-------------|-------|----------------|-----------------------|
| MovieLens-1M  | HR@10   | 10.73 | 11.49       | 12.36 | +1.63 (0.31)   | +0.86 (0.24)          |
| MovieLens-1M  | NDCG@10 | 5.36  | 5.91        | 6.50  | +1.14 (0.18)   | +0.59 (0.13)          |
| Amazon Beauty | HR@10   | 7.85  | 8.25        | 8.46  | +0.61 (0.08)   | +0.21 (0.07)          |
| Amazon Beauty | NDCG@10 | 4.55  | 4.76        | 4.98  | +0.43 (0.05)   | +0.21 (0.03)          |
| Pinterest-20  | HR@10   | 7.80  | 7.88        | 8.09  | +0.30 (0.06)   | +0.21 (0.05)          |
| Pinterest-20  | NDCG@10 | 3.97  | 4.01        | 4.11  | +0.14 (0.03)   | +0.10 (0.02)          |
| Gowalla       | HR@10   | 18.37 | 19.47       | 20.66 | +2.29 (0.13)   | +1.19 (0.11)          |
| Gowalla       | NDCG@10 | 10.92 | 11.51       | 12.47 | +1.55 (0.07)   | +0.96 (0.06)          |
| Yelp2018      | HR@10   | 7.26  | 7.70        | 7.99  | +0.73 (0.10)   | +0.28 (0.07)          |
| Yelp2018      | NDCG@10 | 3.80  | 4.05        | 4.19  | +0.39 (0.05)   | +0.14 (0.03)          |

- HR@10 is the share of users whose held-out item is among the 10 best items. NDCG@10 also gives weight to the
  position of the item in these 10.
- Full ranking: the held-out item is ranked among all items that the user has not interacted with in the
  training or validation data.
- Feature-MLP is a baseline: a network with 417 parameters that re-ranks the same shortlists from six summary
  features of each candidate, trained on the same lists and labels. It already reaches 29% to 66% of the gain of
  LST over EASE in HR@10. What LST adds beyond it is the last column.
- LST minus EASE in HR@10 was the outcome fixed in advance. Its paired randomization test gives p below 0.001 on
  every dataset, also after the Holm correction over the five datasets.

## Comparisons

A difference of at least two standard errors is called a win or a loss, and anything smaller a tie. This rule is
descriptive and is not adjusted for the number of comparisons. LST, the re-rankers of the same shortlists and
the variants of LST are averaged over five fold seeds; the two analyses marked "fold seed 0" and the transfer
experiment use the run with fold seed 0. Most trained recommenders were trained once.

- **Trained recommenders** (MF, NeuMF, LightGCN, SGL, SimGCL, XSimGCL, each with the setting selected on the
  validation item). In HR@10, LST wins 29 of the 30 comparisons and ties one (XSimGCL on Pinterest-20). In 17 of
  the 30 cases the selected value lay at an edge of its grid. These grids were extended after the test runs,
  under a rule written down before the added runs. One selection changed (SGL on Pinterest-20, where LST is
  ahead by 0.86 points instead of 0.95) and no verdict did.
- **Recent closed-form recommenders** (EDLAE, DEQL, Turbo-CF). LST wins all 15 comparisons in HR@10.
- **Re-rankers trained on the same shortlists** (LambdaMART and PRM-style, DIN-style and MIR-style networks),
  each averaged over five fold seeds like LST. Of the 20 comparisons in HR@10, LST wins 14, ties 3 and loses 3.
  The losses and ties are all on MovieLens-1M and Amazon Beauty, the two datasets whose files carry time stamps:
  LST loses to the DIN-style and MIR-style networks on MovieLens-1M and to LambdaMART on Amazon Beauty. On the
  other three datasets LST wins all 12, but there the three networks are not above Feature-MLP, so these wins
  weigh little. No verdict of LST against these re-rankers differs from the verdict with fold seed 0 alone, on
  which the condition for the claim about the design was judged.
- **SASRec**, a sequential model that reads the order of a user's interactions, which no other model here uses.
  It is a reference on the two datasets with time stamps, not a baseline that LST is claimed to beat. On
  MovieLens-1M it is far ahead of every other model (HR@10 28.71 against 12.36 for LST). On Amazon Beauty LST is
  ahead (8.46 against 8.02).
- **Parts of the network.** Four variants with one part removed (no link tokens, no attention bias, no attention
  across the list, and a plain list transformer with neither tokens nor bias) are below LST in HR@10 on all five
  datasets, by at least two standard errors on 5, 4, 4 and 5 of them over five fold seeds (with fold seed 0
  alone: 4, 3, 4 and 5). The plain list transformer shows no difference from Feature-MLP in HR@10 on any dataset.
- **What a token must hold** (analysis made after the test runs, fold seed 0). LST was trained again with part of
  the six numbers of a token set to their mean. With the three co-occurrence statistics alone (co-occurrence
  count, cosine, popularity of the history item) it stays within one standard error of the network with all six
  numbers on all five datasets, in HR@10 and in NDCG@10. With the three numbers that hold an EASE weight alone it
  is below both on all five datasets, and with the forward weight and its relative size alone it does not differ
  from the network without tokens by two standard errors on any dataset. By the rule that was written down before
  these runs (`NOTES.md`, "Token channels") the outcome is undecided. The gain is therefore claimed for the link
  tokens as a whole and not for the EASE weights inside them.
- **Whether the links and the bias need the EASE weights** (analysis made after the test runs, fold seed 0). LST
  chooses the links of a candidate by their EASE weights and takes its attention bias from the EASE weights
  between the candidates. Four variants were trained with other rules: links chosen by cosine, links drawn at
  random, the bias from the cosine between the candidates, and a network with no single EASE weight in the
  tokens, in the choice of the links or in the bias. By the rule that was written down before these runs
  (`NOTES.md`, "Roles of the EASE weights"), neither the choice of the links nor the bias needs the EASE
  weights: with the cosine in their place the network stays within two standard errors of the reference (LST
  trained again on the same lists) in 19 of the 20 cases, and the one exception favors the cosine. We read this
  as no detected advantage of the weights over the cosine, not as proof that the two are equivalent. For links
  drawn at random and for the network with no single EASE weight the outcome is undecided. That last network is
  within two standard errors of the reference in all ten cases but is the lower one in HR@10 on four of the five
  datasets; it stays above EASE in all ten cases. In every variant EASE still forms the shortlist and gives the
  list features.
- **Transfer.** Because no input identifies a user or an item, networks trained on four datasets can re-rank the
  shortlists of the fifth without any training on it. They beat EASE on Gowalla and Yelp2018 and tie it on the
  other three, and the network trained on the target is more accurate on all five. This is not a transfer method.
- **Popularity.** The gains are found mostly among the less popular items. On Pinterest-20 and Yelp2018 LST is
  below EASE on the most popular fifth of the test items.
- **Sensitivity to three settings** (made after the test runs; five fold seeds; the rule for reading it is in
  `NOTES.md`, "Sensitivity of LST to three of its settings"). LST was trained again with one setting changed at a
  time: 16 or 64 hidden units instead of 32, 1 or 3 blocks instead of 2, 8 or 32 link tokens per candidate
  instead of 16. With 64 hidden units it is more accurate on MovieLens-1M, Amazon Beauty and Gowalla (by 0.66,
  0.09 and 0.21 points of HR@10); with 16 hidden units or one block it is less accurate on two or three datasets;
  a third block or another number of tokens changed HR@10 by less than two standard errors everywhere. The
  settings of LST were fixed before any result and are kept, so the reported LST is not the most accurate version
  of its design, and no comparison was repeated with the wider network.
- **Time of one request** (measured after the test runs; research code in Python, not optimized, one user at a
  time on one processor thread). From the history of a user to the final order of the shortlist, the median is
  0.2 to 0.5 ms for EASE alone, 4.9 to 9.7 ms with LST (three networks) and 3.2 to 7.7 ms with LambdaMART.
- **Tests adjusted for the number of comparisons** (a second reading of the saved rankings, made after the test
  runs; `NOTES.md`, "Exact tests with an adjustment for multiple comparisons"). The verdicts above use one rule, a
  difference of at least two standard errors. For the comparisons of LST with the four re-rankers, the two controls
  and the four ablation variants (50 comparisons, HR@10, five fold seeds), an exact paired randomization test with
  the Holm adjustment agrees with the rule in every case but one: without the attention bias on Amazon Beauty the
  loss is 2.05 standard errors and its adjusted p is 0.13. The variant without the attention bias, which reads the
  link tokens, is above a perceptron on fixed summaries of the same tokens by two standard errors on Gowalla only,
  so these runs do not show how much the learned encoding of the tokens adds to such summaries. The next point
  gives the run that was made to measure it.
- **Fixed summaries in place of the set of tokens** (made after the test runs; five fold seeds; the plan and the
  rule for reading the result are in `NOTES.md`, "Fixed summaries in place of the set of tokens"). The network of
  LST was trained with one part exchanged: in place of the branch that encodes and pools the link tokens of a
  candidate, a perceptron of about the same size reads 25 fixed statistics of the same tokens. This network
  reaches 75% to 94% of the gain of LST over EASE in HR@10, and 49% to 78% of what the link tokens add to the
  network without them. LST is above it by 0.04 to 0.29 points of HR@10. The result is mixed. The difference is at
  least two standard errors on Gowalla and Yelp2018; on Pinterest-20 it is so only with the LST of the final runs,
  which was trained on another machine, and not with LST trained on the device of this network (see the next
  point); on MovieLens-1M and Amazon Beauty no difference was detected. The learned encoding of the set therefore
  improves on fixed summaries of the same links by at least two standard errors, with both versions of LST, on two
  of the five datasets, and after an adjustment for multiple comparisons on Gowalla only. On the other three
  datasets such a gain was not shown, which is no proof that the two inputs are equal there. On the validation
  item the difference reaches two standard errors on MovieLens-1M and Gowalla only, and one size of the perceptron
  and one set of statistics were tried.
- **The frozen model on the device of the comparison runs** (made after the test runs; `NOTES.md`, "LST trained
  again on the device of the comparison runs"). The result files record the device of every run. The final runs of
  LST on MovieLens-1M, Amazon Beauty and Pinterest-20 were made on another machine than the runs that are compared
  with them, and two fold seeds of Gowalla on another device. The frozen model was therefore trained again on the
  device of the comparison runs (a graphics card) for these 17 fold seeds, and every comparison of LST on the four
  datasets was computed with both versions. Over five fold seeds the two versions differ by at most 0.03 points of
  HR@10. No verdict of LST against EASE, Feature-MLP, the re-rankers, the controls, the ablation variants or the
  recommenders that rank the whole catalog changes. In all, 286 comparisons were computed with both versions, and
  15 of them change their verdict: three interaction terms of the two new inputs and twelve verdicts of the
  sensitivity study, in both directions; the wider network is better on the same three datasets with both
  versions. The verdict for the fixed summaries on Pinterest-20 changes as well (see the point above). These
  verdicts are those of the rule of two standard errors. The adjusted exact tests were repeated as well: of the 44
  differences that the rule counts, 43 have an adjusted p below 0.05 with the final runs and 39 with the
  device-matched model (the four that cross are on Pinterest-20 and Yelp2018; none concerns the re-rankers, the
  link tokens or the plain list transformer). Every number of the paper stays computed with the final runs.
- **Another first stage: DEQL** (made after the test runs; five fold seeds; the plan and the rule for reading the
  result are in `NOTES.md`, "LST on the shortlists of DEQL"). In every other experiment of the study the re-rankers
  read the shortlist of EASE. Here the frozen model was trained, with no setting changed, on lists that are built from
  the item-item weights of DEQL: the shortlist holds the 50 items with the highest DEQL score, the link tokens and the
  attention bias hold DEQL weights, and DEQL is fitted again in every fold. DEQL has the setting that was selected for
  DEQL alone. By the rule that was written down before the runs, the result is a gain on all five datasets: DEQL with
  LST is above DEQL alone by 1.48 (SE 0.32), 0.53 (SE 0.08), 0.24 (SE 0.06), 2.08 (SE 0.13) and 0.45 (SE 0.08) points
  of HR@10, at least 3.9 standard errors, with an adjusted p below 0.001 on every dataset and a gain of at least two
  standard errors in each of the 25 single fold seeds. On the validation item of MovieLens-1M it is 2.27 points below
  DEQL (SE 0.43), as LST is below EASE there. As descriptions, with no claim planned: the gains over DEQL are smaller
  than those over EASE on every dataset (the two were not tested against each other); LST on the lists of DEQL shows
  no detectable difference from LST on the lists of EASE on three datasets and is above it on Gowalla (+0.33, SE 0.07)
  and Yelp2018 (+0.12, SE 0.05), where DEQL alone is the more accurate first stage. DEQL was the only other first
  stage that was run, and it is a closed-form linear model close to EASE; no ablation and no analysis of the weights
  was repeated on its lists. The model of the paper stays LST on the shortlists of EASE, and no other number changes.
  The result files of these runs (`results/lsr/first/`) keep the array names of the program that wrote them: the
  arrays that are named after EASE (`test_ease`, `eval_ease`, and the two with `_samp`) hold the rank under DEQL.

`tables/lst/numbers.txt` holds every one of these numbers with the file it comes from, and `python lst_tables.py`
writes it again from the saved result files.

## Names in the code

The code and the file names keep the working names of the project.

| Name in the code and the files | Name in the paper |
|--------------------------------|-------------------|
| `lsr`, LSR, "link-set re-ranker" | LST, the Link-Set Transformer |
| `ftr`, FTR, FTR-MLP, "head", "six-feature head" | Feature-MLP |
| variant `nolinks` | LST without link tokens |
| variant `nocc` | LST without the attention bias |
| variant `nolist` | LST without attention across the list |
| variant `plain` | plain list transformer |
| variant `summary` | the network with fixed summaries in place of the set of tokens |
| `agg` | MLP on link statistics |
| `smooth` | score smoothing (no training) |
| `lgbm` | LambdaMART |
| `prm`, `din`, `mir` | PRM-style, DIN-style and MIR-style re-rankers |
| `lgn` | LightGCN |
| `ml`, `bty`, `pin`, `gow`, `yelp` | MovieLens-1M, Amazon Beauty, Pinterest-20, Gowalla, Yelp2018 (tags of the trained recommenders) |
| "eval" target | the validation item |
| CGP, `cgp`, `cgps` | an earlier design that was dropped; it is not part of the results |

## What is in the repository

```
exp/link_lists.py        Shortlists of EASE with the link tokens, for the validation item, the test item and the folds.
exp/lsr.py               LST and its variants: the network, the training on folds and the evaluation.
exp/lsr_final.sh         Final runs of LST and Feature-MLP (five fold seeds).
exp/rerank_baselines.py  The comparison re-rankers on the same shortlists.
exp/lsr_compare.sh       Runs the variants and the comparison re-rankers (fold seed 0).
exp/lsr_seeds.sh         Runs the variants, the comparison re-rankers and the controls on another fold seed.
exp/check_seed_runs.py   Checks the runs of fold seeds 1 to 4 and computes their block of the ledger a second time.
exp/rerank_time.py       Times one request step by step: EASE, the shortlist, the tokens, the networks, LambdaMART.
exp/lsr_sens.sh          LST with one of three settings changed (hidden units, blocks, link tokens per candidate).
exp/check_sens_runs.py   Checks these runs and computes their block of the ledger a second time.
exp/lsr_summary.py       LST with a perceptron on 25 fixed statistics of the link tokens in place of the branch that
                         encodes and pools the tokens (exp/lsr_summary.sh runs it on one dataset and one fold seed).
exp/check_summary_runs.py
                         Checks these runs and computes their block of the ledger a second time.
exp/check_same_runs.py   Checks the runs of the frozen model on the device of the comparison runs (exp/lsr_summary.sh
                         with BRANCH=tokens) and computes their block of the ledger a second time.
exp/link_lists_first.py  The same shortlists and tokens with another first stage: calls exp/link_lists.py with
                         the fit of EASE exchanged for that of DEQL.
exp/lsr_first.sh         The frozen model on the lists of DEQL, one dataset and one fold seed.
exp/check_first_runs.py  Checks these runs and computes their block of the ledger a second time.
exp/lsr_tokens.py        LST with part of the six numbers of a token left out (exp/lsr_tokens.sh runs the four
                         variants on one dataset, fold seed 0).
exp/link_roles.py        For the same shortlists: links chosen by cosine or at random, and the cosine between the
                         candidates in place of their EASE weights.
exp/lsr_roles.py         LST trained on these inputs (exp/lsr_roles.sh runs the four variants on one dataset,
                         fold seed 0).
exp/lst_transfer.py      Transfer across datasets (exp/lst_transfer.sh runs it).
exp/recent_baselines.py  EDLAE, DEQL and Turbo-CF under the protocol of the study.
exp/sasrec.py            SASRec as a reference on the two datasets with time stamps.
exp/plan.py              Grids, seeds and selection rule of the trained recommenders (run by run_exp.py).
exp/grid_extension.py    Extension of these grids where the selected value lay at an edge.
exp/check_extension_runs.py
                         Checks every run of the extension against the selected run of its grid.
exp/ease.py, exp/ease_head*.py, exp/fold_head.py
                         EASE and the six-feature re-ranker (Feature-MLP) of the first phase of the work.
lst_tables.py            Every number of the paper, computed from the saved result files.
results/lsr/             Result files of LST: final runs, comparisons (compare/ for fold seed 0, seeds/ for fold
                         seeds 1 to 4), sensitivity to three settings (sens/), fixed summaries in place of the
                         set of tokens (summary/), the frozen model trained again on the device of the
                         comparison runs (same/), the frozen model on the shortlists of DEQL (first/),
                         request times (time/), transfer,
                         closed-form baselines, SASRec, development logs. The .npz files hold the rank of the test
                         item of every user.
exp/results/, exp/logs/  One result file and one log per run of the trained recommenders.
exp_ext/                 The runs of the extension of the grids: result files, logs, the rule and a summary.
results/final/ and the other folders of results/
                         Runs of the first phase: EASE with the six-feature re-ranker on three datasets.
tables/                  numbers.txt of the first phase (make_tables.py) and lst/numbers.txt of the LST study.
data/                    The five datasets as leave-one-out splits in the format of He et al. (2017).
NOTES.md                 The files in detail, the commands, the source of each result, and the dated log of
                         every rule and decision of the study.
```

## Requirements

Python 3.10 or later with `numpy`, `scipy` and `torch`. `lightgbm` is needed only for the LambdaMART baseline.

- EASE, the shortlists and the closed-form baselines run on the CPU. EASE on Gowalla needs about 6.7 GB of memory
  for its item-to-item matrix.
- LST trains on a CPU or on a laptop GPU. One fold seed took between a few minutes and about two hours,
  depending on the dataset and the machine (the times of every run are in `tables/lst/numbers.txt`, section H).
- The trained recommenders were run on one laptop GPU with 6 GB of memory.

## Quick start

All commands are started from the repository folder.

Write every number of the paper again from the saved result files (under a minute, no model is trained):

```
python lst_tables.py
```

Print the result tables of one part of the study from the saved files:

```
python exp/lsr_report.py results/lsr/final ml-1m          # final runs of one dataset
python exp/lsr_compare_report.py results/lsr ml-1m        # variants and comparison re-rankers
python exp/trained_compare.py                             # LST against the trained recommenders
python exp/recent_compare.py                              # LST against EDLAE, DEQL and Turbo-CF
python exp/lst_transfer_report.py results/lsr/transfer    # transfer across datasets
```

Repeat the final runs of one dataset (EASE, Feature-MLP and LST, five fold seeds). The last argument is a folder
for the cached shortlists, which can be deleted afterward:

```
bash exp/lsr_final.sh data/ml-1m 1000 /tmp/lst_cache --recent
bash exp/lsr_final.sh data/amazon-beauty 100 /tmp/lst_cache --recent
bash exp/lsr_final.sh data/pinterest-20 300 /tmp/lst_cache
bash exp/lsr_final.sh data/gowalla 30 /tmp/lst_cache
bash exp/lsr_final.sh data/yelp2018 300 /tmp/lst_cache
```

The number is lambda, the only hyperparameter of EASE, chosen on the validation item. `--recent` makes the folds
remove the most recent training items of a user; it is used where the files carry time stamps and the test item is
the user's latest interaction. The scripts skip a run whose result file exists, so work in a copy of the
repository and delete the result files that you want to build again.

The commands of all other runs are in [NOTES.md](NOTES.md).

## Order of the work

The settings of LST were fixed on development data before LST was run on any test item, and they are the same
for every dataset. The six-feature re-ranker came first: LST was designed after the test results of that
re-ranker on MovieLens-1M, Pinterest-20 and Gowalla were known. Amazon Beauty and Yelp2018 were added afterward,
and their test items were first read after the design was fixed. The comparison re-rankers, the two controls,
the runs of the variants on the test item and the three closed-form baselines were added after the first test
results of LST were known. Before any of the re-rankers or variants was run on a test item, the condition for
the claim about the design was written down. It was judged on fold seed 0. Afterward the re-rankers, the controls
and the variants were also run on fold seeds 1 to 4, under a rule for reading these runs that was written down
before them: the condition is not judged again and every result is reported. Later analyses (the sensitivity to
three settings, the fixed summaries, the frozen model on the device of the comparison runs and the frozen model on
the shortlists of DEQL) were each made under a rule that was written down before their runs. That condition, these
rules, the rules of the searches (the closed-form baselines, the continued search for DEQL, the extension of the
grids of the trained recommenders) and the protocol of the transfer experiment are in [NOTES.md](NOTES.md) with
their dates. They were not registered with a third party.

## License

The code is under the MIT license (`LICENSE`). The datasets remain under their original terms. See the note at
the end of `LICENSE`.
