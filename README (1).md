# Diabetes classification — Aravind Akula

From this directory with Python 3.11 or later:

```sh
python3 -m pip install -r requirements.txt
python3 main.py
```

The input is the Data tab of `../data/MLNN_assignment_data_2026A.xlsx`.
The run writes 300-DPI PNGs to `figures/` and machine-readable audit,
split, model and diagnostic results to `results_summary.json`. A holdout
comparison table and the missed-case/false-alarm comparison print to stdout.

Deduplicated stratified holdouts and five-fold CV. Median imputation precedes log1p on insulin, pedigree and pregnancies. Each tuned XGBoost fit probes an isolated inner validation slice, then refits a freshly preprocessed pipeline for best_iteration + 1 boosting rounds. The boxplot overlay uses a reproducible 45-row sample per class.

The search selects by `f2`. Both `f2` and `pr_auc`
lead the holdout table. PR-AUC is defined here as average precision.
Baseline models use default model hyperparameters apart from reproducibility
and thread controls. Clinical zeros and ages outside 18–100 are masked in
each fitted pipeline. Workbook EDA uses parsed observed measurements before
this model-specific masking. Convergence uses training-CV validation loss,
and the error profiles report only observed, clinically valid readings
with their per-feature denominators. The two holdouts are sensitivity
checks, not independent external validation sets.
