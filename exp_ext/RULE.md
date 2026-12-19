Copy of the entry in NOTES.md of the code repository (written before the runs of this folder).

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
