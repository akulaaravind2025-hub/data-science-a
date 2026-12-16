# Diabetes screening with Random Forest and XGBoost (Claude lane)

`main.py` is a single standalone script. It cleans the workbook, draws four EDA
charts, trains default and tuned Random Forest and XGBoost models at two split
ratios, and saves all figures and metrics.

## Run steps

```bash
cd repo/claude
python3 -m pip install -r requirements.txt
python3 main.py
```

Input: `../data/MLNN_assignment_data_2026A.xlsx` (sheet `Data`).
Output: 12 PNG files (300 dpi) in `figures/` and `results_summary.json`.
A full run takes about two minutes on one CPU core (`n_jobs=1` everywhere).

## Pipeline summary

1. **Cleaning.** The blank first row is skipped and headers are matched by
   keyword. 722 text cells are converted to numbers: 396 feature cells
   (quoted numbers, unit suffixes mg/dL, mmHg, kg/m2, comma decimals, the
   word `zero`) and 326 outcome labels written in 10 spellings. 157 genuine
   missing markers (`?`, `N/A`, `null`, `None`, `missing`, `-999`) become NaN.
   The parser also accepts blank cells, but this sheet has none.
2. **Duplicates.** The 8 exact duplicate records are dropped, leaving 768 rows
   (500 negative, 268 positive, 34.90% positive).
3. **Splits.** Stratified 81/19 (622 training, 146 test rows) and 67/33
   (514 and 254), seed 247.
4. **Pipeline, fitted on training rows only.** Zeros in Glucose,
   BloodPressure, SkinThickness, Insulin and BMI, and ages outside 18 to 100,
   become NaN; `SimpleImputer(strategy='median')` fills them with training
   medians; `log1p` (clipped at zero) is then applied to Insulin,
   DiabetesPedigreeFunction and Pregnancies.
5. **Random Forest tuning.** `GridSearchCV` over 36 candidates with
   `StratifiedKFold(5)`, refit on F2. The stored `winning_candidate_cv` holds
   the selected candidate's mean, SD and five fold scores at
   `search.best_index_`.
6. **XGBoost tuning with early stopping.** A manual `StratifiedKFold(5)` loop
   over 24 candidates. Inside each fold, a 15% stratified stopping slice is
   split off *before* the imputer and log1p are fitted; the slice is
   transformed with the fit part's parameters only. A probe booster (up to
   1000 rounds, `early_stopping_rounds=40`, log loss) finds `best_iteration`,
   then the final booster is refitted on the whole fold with
   `n_estimators = best_iteration + 1` and scored on the fold's validation
   rows. Candidates are ranked by mean F2, with PR-AUC as the tie-break. The
   final model repeats the same probe and refit on the full training part.
   `best_iteration`, `refit_rounds`, `probe_rounds` and
   `early_stopping_rounds` are saved under `early_stopping`.
7. **Reported per split and model.** F2 and PR-AUC lead, alongside ROC-AUC,
   recall, precision, F1, MCC, specificity, accuracy and balanced accuracy;
   confusion cells; refit training scores; signed CV minus test gaps; named
   built-in and permutation (PR-AUC drop) importances; convergence curves;
   and observed-only feature means with observed counts (`n_obs`) for TP, FN,
   FP and TN.

## Figures

| File | Content |
| --- | --- |
| `eda_1_class_split_horizontal.png` | Horizontal class split bar |
| `eda_2_box_swarm_by_outcome.png` | Boxplots with swarm overlay by outcome |
| `eda_3_pearson_heatmap.png` | Pearson correlation of all columns |
| `eda_4_pedigree_vs_bmi.png` | Pedigree vs BMI coloured by outcome |
| `confusion_<split>.png` | Default and tuned RF and XGBoost |
| `convergence_<split>.png` | XGBoost probe log loss per round, train-stop gap, RF scores vs trees |
| `feature_importance_<split>.png` | Built-in and test permutation importance |
| `fn_vs_fp_<split>.png` | Observed means for missed diabetics, false alarms, TP and TN |

In the box and swarm chart, dense columns cannot fit every swarm point at the
chosen marker size. Seaborn's "points cannot be placed" warning is silenced for
that chart only, and the overflow points are stacked at the swarm edges.

## Headline test results (tuned models)

| Split | Model | F2 | PR-AUC | Recall | Precision | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 81/19 | Random Forest | 0.7386 | 0.6592 | 0.7647 | 0.6500 | 0.8279 |
| 81/19 | XGBoost (35 rounds) | 0.7358 | 0.6721 | 0.7647 | 0.6393 | 0.8301 |
| 67/33 | Random Forest | 0.6908 | 0.6924 | 0.7079 | 0.6300 | 0.8245 |
| 67/33 | XGBoost (179 rounds) | 0.6813 | 0.6939 | 0.6966 | 0.6263 | 0.8183 |

The 81/19 test set holds only 51 positives, so one patient moves recall by
about 0.020. All other numbers are in `results_summary.json`.
