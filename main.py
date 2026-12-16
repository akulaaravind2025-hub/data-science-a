"""Recall-weighted diabetes screening with Random Forest and XGBoost.

Usage (from this folder):  python3 main.py

Stages
------
A. Load the ``Data`` sheet of ../data/MLNN_assignment_data_2026A.xlsx, repair
   every number or label stored as text, log the genuine missing markers and
   drop the exact duplicate records (776 -> 768).
B. Four EDA charts in the BuPu palette.
C. Stratified 81/19 and 67/33 splits with seed 247. All cleaning that learns
   from data (medians) lives in a Pipeline fitted on training rows only:
   biological zeros and impossible ages -> NaN, median imputation, then log1p
   on Insulin, DiabetesPedigreeFunction and Pregnancies.
D. Default and tuned models. Random Forest is tuned with GridSearchCV over
   StratifiedKFold(5). XGBoost is tuned with a manual StratifiedKFold(5) loop
   that uses early stopping: inside every fold (and in the final refit) a 15%
   stratified stopping slice is carved off before the imputer and log1p are
   fitted, a probe booster finds the best round on that slice, and the final
   booster is refitted on the whole fold with best_iteration + 1 rounds.
E. Figures to figures/ and every number to results_summary.json.

Headline metrics are F2 (recall weighted) and PR-AUC; candidates are ranked by
mean CV F2, with PR-AUC as the tie-break.
"""

from __future__ import annotations

import itertools
import json
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin, clone  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

# ----------------------------------------------------------------- settings
ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
FIGURES = ROOT / "figures"
SUMMARY = ROOT / "results_summary.json"

SEED = 247
TEST_SHARES = {"81_19": 0.19, "67_33": 0.33}
N_FOLDS = 5
STOP_SHARE = 0.15            # inner stratified slice used only for stopping
EARLY_STOPPING_ROUNDS = 40
PROBE_MAX_ROUNDS = 1000
CMAP = "BuPu"
DPI = 300

COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
           "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
LABEL = "Outcome"
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin",
                   "BMI"]
LOG_COLUMNS = ["Insulin", "DiabetesPedigreeFunction", "Pregnancies"]
AGE_MIN, AGE_MAX = 18, 100

# Header keywords -> clean names (explicit, so column order does not matter).
HEADER_RULES = [("pregnan", "Pregnancies"), ("glucose", "Glucose"),
                ("blood", "BloodPressure"), ("skin", "SkinThickness"),
                ("insulin", "Insulin"), ("bmi", "BMI"),
                ("pedigree", "DiabetesPedigreeFunction"), ("age", "Age"),
                ("outcome", LABEL)]
MISSING_WORDS = {"?", "n/a", "na", "null", "none", "missing", "-999", ""}
LABEL_WORDS = {"1": 1, "yes": 1, "pos": 1, "positive": 1, "true": 1,
               "0": 0, "no": 0, "neg": 0, "negative": 0, "false": 0}
WITH_UNIT = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s*(mg/dl|mmhg|kg/m2)$", re.I)
DECIMAL_COMMA = re.compile(r"^-?\d+,\d+$")
PLAIN_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$")

F2 = make_scorer(fbeta_score, beta=2, zero_division=0)
CV_SCORING = {"f2": F2, "pr_auc": "average_precision", "roc_auc": "roc_auc",
              "recall": "recall", "f1": "f1",
              "mcc": make_scorer(matthews_corrcoef)}


# ============================================================ A. cleaning
def clean_feature_cell(cell):
    """Return (value, tag). Tags starting 'fix:' are recovered text cells,
    tags starting 'na:' are genuine missing markers."""
    if not isinstance(cell, str):
        if pd.isna(cell):
            return np.nan, "na:blank"
        if float(cell) == -999:
            return np.nan, "na:-999"
        return float(cell), "ok"
    text = cell.strip()
    low = text.lower()
    if low in MISSING_WORDS:
        return np.nan, "na:" + (low or "blank")
    if text.startswith('"') and text.endswith('"') and len(text) > 1:
        return float(text.strip('"').strip().replace(",", ".")), "fix:quoted"
    found = WITH_UNIT.match(text)
    if found:
        return float(found.group(1).replace(",", ".")), "fix:unit"
    if DECIMAL_COMMA.match(text):
        return float(text.replace(",", ".")), "fix:comma_decimal"
    if low == "zero":
        return 0.0, "fix:zero_word"
    if PLAIN_NUMBER.match(text):
        return float(text), "fix:number_as_text"
    raise ValueError(f"cannot read feature cell {cell!r}")


def clean_label_cell(cell):
    """Return (0/1, tag) for one outcome cell."""
    if not isinstance(cell, str):
        if cell in (0, 1):
            return int(cell), "ok"
        raise ValueError(f"bad outcome {cell!r}")
    key = cell.strip().lower()
    if key not in LABEL_WORDS:
        raise ValueError(f"bad outcome {cell!r}")
    return LABEL_WORDS[key], "fix:label_text"


def load_and_clean(path: Path):
    """Stage A: parse, audit and de-duplicate the workbook."""
    # na_filter=False keeps "N/A", "null" and "None" as text so each marker
    # is counted under its own spelling instead of vanishing into NaN.
    sheet = pd.read_excel(path, sheet_name="Data", header=None, dtype=object,
                          na_filter=False)
    blank = sheet.apply(lambda r: all(str(v).strip() == "" for v in r),
                        axis=1)
    sheet = sheet[~blank].reset_index(drop=True)
    names = {}
    for pos, head in enumerate(sheet.iloc[0]):
        text = str(head).strip().lower()
        match = [name for key, name in HEADER_RULES if key in text]
        if len(match) != 1:
            raise ValueError(f"unmapped header {head!r}")
        names[pos] = match[0]
    rows = sheet.iloc[1:].reset_index(drop=True)

    report = {"fixed_per_column": {}, "fixed_per_type": {},
              "missing_per_column": {}, "missing_per_marker": {},
              "label_spellings": {}}
    data = {}
    for pos, name in names.items():
        reader = clean_label_cell if name == LABEL else clean_feature_cell
        parsed = [reader(c) for c in rows[pos]]
        data[name] = [v for v, _ in parsed]
        tags = [t for _, t in parsed]
        report["fixed_per_column"][name] = sum(t.startswith("fix:")
                                               for t in tags)
        report["missing_per_column"][name] = sum(t.startswith("na:")
                                                 for t in tags)
        for t in tags:
            bucket = ("fixed_per_type" if t.startswith("fix:") else
                      "missing_per_marker" if t.startswith("na:") else None)
            if bucket:
                key = t.split(":", 1)[1]
                report[bucket][key] = report[bucket].get(key, 0) + 1
        if name == LABEL:
            for c in rows[pos]:
                if isinstance(c, str):
                    sp = c.strip()
                    report["label_spellings"][sp] = (
                        report["label_spellings"].get(sp, 0) + 1)

    frame = pd.DataFrame(data)[COLUMNS + [LABEL]]
    frame[LABEL] = frame[LABEL].astype(int)
    report["rows_read"] = len(frame)
    report["feature_cells_fixed"] = sum(report["fixed_per_column"][c]
                                        for c in COLUMNS)
    report["label_cells_fixed"] = report["fixed_per_column"][LABEL]
    report["total_fixed"] = (report["feature_cells_fixed"]
                             + report["label_cells_fixed"])
    report["total_missing_markers"] = sum(
        report["missing_per_column"].values())
    report["label_spelling_count"] = len(report["label_spellings"])

    dupes = frame.duplicated(keep="first")
    report["exact_duplicates_dropped"] = int(dupes.sum())
    frame = frame[~dupes].reset_index(drop=True)
    report["rows_after_dedup"] = len(frame)
    report["class_counts_after_dedup"] = {
        "negative": int((frame[LABEL] == 0).sum()),
        "positive": int((frame[LABEL] == 1).sum())}
    report["positive_share_after_dedup"] = float(frame[LABEL].mean())
    report["exact_duplicates_remaining"] = int(frame.duplicated().sum())
    return frame, report


# ============================================================ C. pipeline
class ZeroAndAgeToNaN(BaseEstimator, TransformerMixin):
    """Fixed rule, nothing learned: biological zeros and ages outside
    18-100 become NaN so the next step fills them with training medians."""

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        arr = np.array(X, dtype=float, copy=True)
        for col in ZERO_AS_MISSING:
            j = COLUMNS.index(col)
            arr[arr[:, j] == 0, j] = np.nan
        a = COLUMNS.index("Age")
        arr[(arr[:, a] < AGE_MIN) | (arr[:, a] > AGE_MAX), a] = np.nan
        return arr


class SkewLog1p(BaseEstimator, TransformerMixin):
    """log1p on the skewed columns, clipped at zero first."""

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        arr = np.array(X, dtype=float, copy=True)
        for col in LOG_COLUMNS:
            j = COLUMNS.index(col)
            arr[:, j] = np.log1p(np.clip(arr[:, j], 0, None))
        return arr


def preprocessing_steps():
    return [("zero_age_mask", ZeroAndAgeToNaN()),
            ("median_impute", SimpleImputer(strategy="median")),
            ("log1p_skew", SkewLog1p())]


def make_pipeline(estimator) -> Pipeline:
    return Pipeline(preprocessing_steps() + [("clf", estimator)])


def masked_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(ZeroAndAgeToNaN().transform(frame[COLUMNS].values),
                       columns=COLUMNS, index=frame.index)
    out[LABEL] = frame[LABEL].values
    return out


# ============================================================ metrics
def scores(y, pred, prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "pr_auc": float(average_precision_score(y, prob)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn),
                      "tp": int(tp)},
    }


def evaluate(model, X, y) -> dict:
    return scores(y, model.predict(X), model.predict_proba(X)[:, 1])


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    return obj


# ============================================================ B. EDA
def eda_horizontal_class_bar(frame):
    counts = frame[LABEL].value_counts().sort_index()
    shades = sns.color_palette(CMAP, 5)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    labels = ["Outcome 0 (no diabetes)", "Outcome 1 (diabetes)"]
    ax.barh(labels, counts.values, color=[shades[1], shades[4]],
            edgecolor="black")
    for i, n in enumerate(counts.values):
        ax.text(n + 5, i, f"{n}  ({n / len(frame):.2%})", va="center")
    ax.set_xlim(0, counts.max() * 1.25)
    ax.set_xlabel("Patients")
    ax.set_title(f"Class split after removing exact duplicates "
                 f"(n={len(frame)})")
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_1_class_split_horizontal.png", dpi=DPI)
    plt.close(fig)


def eda_box_swarm(masked):
    """Boxplots with a swarm overlay.

    Dense columns cannot fit every swarm point at this marker size; seaborn
    warns and stacks the overflow at the edge of each swarm, which is fine
    for an overlay, so only that one warning is silenced here.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*cannot be placed.*",
                                category=UserWarning)
        return _draw_box_swarm(masked)


def _draw_box_swarm(masked):
    shades = sns.color_palette(CMAP, 6)
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))
    n_obs = {}
    for ax, col in zip(axes.ravel(), COLUMNS):
        part = masked[[col, LABEL]].dropna()
        n_obs[col] = int(len(part))
        sns.boxplot(data=part, x=LABEL, y=col, hue=LABEL, legend=False,
                    palette=[shades[1], shades[3]], showfliers=False,
                    width=0.55, ax=ax)
        sns.swarmplot(data=part, x=LABEL, y=col, color=shades[5],
                      size=1.4, alpha=0.7, ax=ax)
        ax.set_title(f"{col} (observed n={len(part)})")
        ax.set_xlabel("Outcome (0 = no diabetes, 1 = diabetes)")
    fig.suptitle("Boxplots with swarm overlay by outcome "
                 "(biological zeros and impossible ages hidden)")
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_2_box_swarm_by_outcome.png", dpi=DPI)
    plt.close(fig)
    return n_obs


def eda_pearson(masked):
    corr = masked[COLUMNS + [LABEL]].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, cmap=CMAP, annot=True, fmt=".2f", vmin=-1, vmax=1,
                square=True, cbar_kws={"label": "Pearson r"}, ax=ax)
    ax.set_title("Pearson correlation of all columns (pairwise observed)")
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_3_pearson_heatmap.png", dpi=DPI)
    plt.close(fig)
    return {k: float(v) for k, v in
            corr[LABEL].drop(LABEL).sort_values(ascending=False).items()}


def eda_pedigree_bmi(masked):
    part = masked[["BMI", "DiabetesPedigreeFunction", LABEL]].dropna()
    shades = sns.color_palette(CMAP, 6)
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, colour, marker in [(0, shades[2], "o"), (1, shades[5], "^")]:
        sub = part[part[LABEL] == label]
        ax.scatter(sub["BMI"], sub["DiabetesPedigreeFunction"], s=16,
                   color=colour, marker=marker, alpha=0.7, edgecolor="none",
                   label=f"Outcome {label} (n={len(sub)})")
    ax.set_xlabel("BMI (kg/m2)")
    ax.set_ylabel("Diabetes pedigree function")
    ax.set_title(f"Pedigree vs BMI by outcome ({len(part)} rows with BMI "
                 "observed)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_4_pedigree_vs_bmi.png", dpi=DPI)
    plt.close(fig)
    return {"rows_plotted": int(len(part))}


# ============================================================ D. models
RF_GRID = {
    "clf__n_estimators": [200, 400],
    "clf__max_depth": [None, 6, 10],
    "clf__min_samples_leaf": [1, 3, 5],
    "clf__class_weight": [None, "balanced"],
}


def xgb_grid(neg_pos_ratio: float) -> list[dict]:
    keys = ["max_depth", "learning_rate", "min_child_weight",
            "scale_pos_weight"]
    values = [[2, 3, 4], [0.03, 0.1], [1, 5], [1.0, round(neg_pos_ratio, 4)]]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def xgb_estimator(params: dict, n_rounds: int, stopping: bool):
    extra = {"early_stopping_rounds": EARLY_STOPPING_ROUNDS} if stopping \
        else {}
    return XGBClassifier(n_estimators=n_rounds, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="logloss",
                         tree_method="hist", random_state=SEED, n_jobs=1,
                         **params, **extra)


def early_stopped_fit(params: dict, X, y):
    """Probe on a 15% stopping slice, then refit on all of X.

    The slice is split off before the imputer and log1p are fitted; the slice
    is transformed with parameters learned from the fit part only.
    """
    X_fit, X_stop, y_fit, y_stop = train_test_split(
        X, y, test_size=STOP_SHARE, stratify=y, random_state=SEED)
    prep = Pipeline(preprocessing_steps()).fit(X_fit, y_fit)
    probe = xgb_estimator(params, PROBE_MAX_ROUNDS, stopping=True)
    probe.fit(prep.transform(X_fit), y_fit,
              eval_set=[(prep.transform(X_fit), y_fit),
                        (prep.transform(X_stop), y_stop)],
              verbose=False)
    best_iteration = int(probe.best_iteration)
    history = probe.evals_result()
    final = make_pipeline(xgb_estimator(params, best_iteration + 1,
                                        stopping=False)).fit(X, y)
    info = {"best_iteration": best_iteration,
            "refit_rounds": best_iteration + 1,
            "probe_rounds": len(history["validation_1"]["logloss"]),
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "fit_part_rows": int(len(y_fit)),
            "stopping_slice_rows": int(len(y_stop))}
    return final, info, history


def tune_xgb(X, y, folds, ratio):
    """Manual StratifiedKFold search with early stopping inside each fold."""
    grid = xgb_grid(ratio)
    table = []
    for params in grid:
        per_fold = {m: [] for m in ["f2", "pr_auc", "roc_auc", "recall",
                                    "f1", "mcc"]}
        iters = []
        for tr, va in folds.split(X, y):
            model, info, _ = early_stopped_fit(params, X[tr], y[tr])
            res = evaluate(model, X[va], y[va])
            for m in per_fold:
                per_fold[m].append(res[m])
            iters.append(info["best_iteration"])
        table.append({"params": params, "folds": per_fold,
                      "fold_best_iterations": iters,
                      "mean_f2": float(np.mean(per_fold["f2"])),
                      "mean_pr_auc": float(np.mean(per_fold["pr_auc"]))})
    best_index = max(range(len(table)),
                     key=lambda i: (table[i]["mean_f2"],
                                    table[i]["mean_pr_auc"]))
    win = table[best_index]
    summary = {"best_index": best_index,
               "fold_best_iterations": win["fold_best_iterations"]}
    for m, vals in win["folds"].items():
        summary[m] = {"mean": float(np.mean(vals)),
                      "std": float(np.std(vals)),
                      "folds": [float(v) for v in vals]}
    leaderboard = sorted(
        ({"params": t["params"], "mean_f2": t["mean_f2"],
          "mean_pr_auc": t["mean_pr_auc"]} for t in table),
        key=lambda r: (-r["mean_f2"], -r["mean_pr_auc"]))
    return win["params"], summary, leaderboard[:5], len(grid)


def gridsearch_winner(search) -> dict:
    i = search.best_index_
    res = search.cv_results_
    out = {"best_index": int(i)}
    for m in ["f2", "pr_auc", "roc_auc", "recall", "f1", "mcc"]:
        out[m] = {"mean": float(res[f"mean_test_{m}"][i]),
                  "std": float(res[f"std_test_{m}"][i]),
                  "folds": [float(res[f"split{k}_test_{m}"][i])
                            for k in range(N_FOLDS)]}
    return out


def observed_error_means(masked_test, y, pred) -> dict:
    cells = {"TP": (y == 1) & (pred == 1), "FN": (y == 1) & (pred == 0),
             "FP": (y == 0) & (pred == 1), "TN": (y == 0) & (pred == 0)}
    out = {}
    for name, sel in cells.items():
        sub = masked_test.loc[sel, COLUMNS]
        out[name] = {
            "n": int(sel.sum()),
            "mean": {c: (float(sub[c].mean()) if sub[c].notna().any()
                         else None) for c in COLUMNS},
            "n_obs": {c: int(sub[c].notna().sum()) for c in COLUMNS}}
    return out


# ============================================================ E. figures
def fig_confusions(block, tag):
    shades = CMAP
    order = [("Random Forest", "rf", "default"), ("XGBoost", "xgb", "default"),
             ("Random Forest", "rf", "tuned"), ("XGBoost", "xgb", "tuned")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    for ax, (title, key, stage) in zip(axes, order):
        res = block[key][stage]["test"]
        c = res["confusion"]
        sns.heatmap([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], annot=True,
                    fmt="d", cmap=shades, cbar=False, ax=ax,
                    annot_kws={"size": 13},
                    xticklabels=["Predicted 0", "Predicted 1"],
                    yticklabels=["Actual 0", "Actual 1"])
        ax.set_title(f"{title} ({stage})\nF2 {res['f2']:.3f}, "
                     f"PR-AUC {res['pr_auc']:.3f}")
    fig.suptitle(f"Test confusion matrices, {tag.replace('_', '/')} split")
    fig.tight_layout()
    fig.savefig(FIGURES / f"confusion_{tag}.png", dpi=DPI)
    plt.close(fig)


def fig_boosting_curve(history, info, rf_curve, tag):
    shades = sns.color_palette(CMAP, 6)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    rounds = np.arange(1, len(history["validation_0"]["logloss"]) + 1)
    axes[0].plot(rounds, history["validation_0"]["logloss"],
                 color=shades[5], label="Fit part")
    axes[0].plot(rounds, history["validation_1"]["logloss"],
                 color=shades[3], label="Stopping slice")
    axes[0].axvline(info["best_iteration"] + 1, ls="--", color="black",
                    label=f"Best round {info['best_iteration'] + 1}")
    axes[0].set_xlabel("Boosting round")
    axes[0].set_ylabel("Log loss")
    axes[0].set_title("XGBoost probe: log loss per round")
    axes[0].legend()
    gap = (np.array(history["validation_1"]["logloss"])
           - np.array(history["validation_0"]["logloss"]))
    axes[1].plot(rounds, gap, color=shades[4])
    axes[1].axvline(info["best_iteration"] + 1, ls="--", color="black")
    axes[1].set_xlabel("Boosting round")
    axes[1].set_ylabel("Stopping minus fit log loss")
    axes[1].set_title("XGBoost generalisation gap per round")
    axes[2].plot(rf_curve["trees"], rf_curve["fit_f2"], "-o", ms=3,
                 color=shades[5], label="Fit part F2")
    axes[2].plot(rf_curve["trees"], rf_curve["stop_f2"], "-o", ms=3,
                 color=shades[3], label="Stopping slice F2")
    axes[2].plot(rf_curve["trees"], rf_curve["stop_pr_auc"], "--s", ms=3,
                 color=shades[2], label="Stopping slice PR-AUC")
    axes[2].axvline(rf_curve["tuned_trees"], ls=":", color="black",
                    label=f"Tuned trees ({rf_curve['tuned_trees']})")
    axes[2].set_xlabel("Number of trees")
    axes[2].set_ylabel("Score")
    axes[2].set_title("Random Forest (tuned settings) vs tree count")
    axes[2].legend(fontsize=8)
    fig.suptitle(f"Convergence on the 15% stopping slice of the training "
                 f"set, {tag.replace('_', '/')} split")
    fig.tight_layout()
    fig.savefig(FIGURES / f"convergence_{tag}.png", dpi=DPI)
    plt.close(fig)


def fig_importance(imp, tag):
    shades = sns.color_palette(CMAP, 6)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    panels = [("rf", "built_in", "Random Forest built-in"),
              ("rf", "permutation_pr_auc_drop", "Random Forest permutation"),
              ("xgb", "built_in", "XGBoost built-in (gain share)"),
              ("xgb", "permutation_pr_auc_drop", "XGBoost permutation")]
    for ax, (model, kind, title) in zip(axes, panels):
        if kind == "built_in":
            s = pd.Series(imp[model][kind]).sort_values()
            ax.barh(s.index, s.values, color=shades[3], edgecolor="black")
            ax.set_xlabel("Importance")
        else:
            d = pd.DataFrame(imp[model][kind]).T.sort_values("mean")
            ax.barh(d.index, d["mean"], xerr=d["std"], color=shades[5],
                    edgecolor="black")
            ax.axvline(0, color="black", lw=0.8)
            ax.set_xlabel("Mean PR-AUC drop (20 test shuffles)")
        ax.set_title(title)
    fig.suptitle(f"Tuned model feature importance, "
                 f"{tag.replace('_', '/')} split")
    fig.tight_layout()
    fig.savefig(FIGURES / f"feature_importance_{tag}.png", dpi=DPI)
    plt.close(fig)


def fig_fn_fp(profiles, tag):
    """Heatmap of observed means per confusion cell, coloured by column
    z-score so FN and FP can be read against TP and TN."""
    fig, axes = plt.subplots(1, 2, figsize=(17, 4.2))
    for ax, (model, title) in zip(axes, [("rf", "Random Forest"),
                                         ("xgb", "XGBoost")]):
        prof = profiles[model]
        cells = ["TP", "FN", "FP", "TN"]
        means = pd.DataFrame({c: prof[c]["mean"] for c in cells}).T
        means = means.astype(float)
        zs = (means - means.mean()) / means.std(ddof=0).replace(0, 1)
        labels = means.round(1).astype(str)
        for c in cells:
            labels.loc[c] = [f"{means.loc[c, f]:.1f}\n(n={prof[c]['n_obs'][f]})"
                             for f in COLUMNS]
        sns.heatmap(zs, annot=labels.values, fmt="", cmap=CMAP, cbar=False,
                    ax=ax, annot_kws={"size": 7})
        ax.set_yticklabels([f"{c} ({prof[c]['n']})" for c in cells],
                           rotation=0)
        ax.set_xticklabels([c.replace("DiabetesPedigreeFunction", "Pedigree")
                            for c in COLUMNS], rotation=30, ha="right")
        ax.set_title(f"{title}: observed mean (observed n) per cell")
    fig.suptitle("Missed diabetics (FN) vs false alarms (FP), tuned models, "
                 f"{tag.replace('_', '/')} split; shading = column z-score")
    fig.tight_layout()
    fig.savefig(FIGURES / f"fn_vs_fp_{tag}.png", dpi=DPI)
    plt.close(fig)


def rf_tree_curve(rf_params, X, y):
    X_fit, X_stop, y_fit, y_stop = train_test_split(
        X, y, test_size=STOP_SHARE, stratify=y, random_state=SEED)
    prep = Pipeline(preprocessing_steps()).fit(X_fit, y_fit)
    a_fit, a_stop = prep.transform(X_fit), prep.transform(X_stop)
    out = {"tuned_trees": int(rf_params["n_estimators"]), "trees": [],
           "fit_f2": [], "stop_f2": [], "stop_pr_auc": []}
    for n in range(20, 520, 20):
        rf = RandomForestClassifier(**{**rf_params, "n_estimators": n})
        rf.fit(a_fit, y_fit)
        out["trees"].append(n)
        out["fit_f2"].append(float(fbeta_score(y_fit, rf.predict(a_fit),
                                               beta=2)))
        out["stop_f2"].append(float(fbeta_score(y_stop, rf.predict(a_stop),
                                                beta=2)))
        out["stop_pr_auc"].append(float(average_precision_score(
            y_stop, rf.predict_proba(a_stop)[:, 1])))
    return out


# ============================================================ experiment
def run_experiment(frame, masked, tag, test_share):
    X = frame[COLUMNS].to_numpy()
    y = frame[LABEL].to_numpy()
    idx_tr, idx_te = train_test_split(np.arange(len(frame)),
                                      test_size=test_share, stratify=y,
                                      random_state=SEED)
    X_tr, X_te, y_tr, y_te = X[idx_tr], X[idx_te], y[idx_tr], y[idx_te]
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                            random_state=SEED)
    ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())
    split = {"train_rows": int(len(idx_tr)), "test_rows": int(len(idx_te)),
             "train_classes": {"neg": int((y_tr == 0).sum()),
                               "pos": int((y_tr == 1).sum())},
             "test_classes": {"neg": int((y_te == 0).sum()),
                              "pos": int((y_te == 1).sum())},
             "neg_pos_ratio_train": ratio}

    block = {"rf": {}, "xgb": {}}
    # Defaults: CV estimate on the training part, then refit and test.
    for key, est in [("rf", RandomForestClassifier(random_state=SEED,
                                                   n_jobs=1)),
                     ("xgb", XGBClassifier(random_state=SEED, n_jobs=1,
                                           eval_metric="logloss",
                                           tree_method="hist"))]:
        pipe = make_pipeline(est)
        cv = cross_validate(clone(pipe), X_tr, y_tr, cv=folds,
                            scoring=CV_SCORING, n_jobs=1)
        pipe.fit(X_tr, y_tr)
        test = evaluate(pipe, X_te, y_te)
        block[key]["default"] = {
            "cv": {m: {"mean": float(cv[f"test_{m}"].mean()),
                       "std": float(cv[f"test_{m}"].std()),
                       "folds": cv[f"test_{m}"].tolist()}
                   for m in ["f2", "pr_auc", "roc_auc", "mcc"]},
            "train": evaluate(pipe, X_tr, y_tr), "test": test,
            "cv_minus_test": {m: float(cv[f"test_{m}"].mean() - test[m])
                              for m in ["f2", "pr_auc"]}}

    # Tuned Random Forest: GridSearchCV, refit on F2.
    search = GridSearchCV(make_pipeline(RandomForestClassifier(
        random_state=SEED, n_jobs=1)), RF_GRID, scoring=CV_SCORING,
        refit="f2", cv=folds, n_jobs=1)
    search.fit(X_tr, y_tr)
    rf_best = search.best_estimator_
    rf_win = gridsearch_winner(search)
    rf_test = evaluate(rf_best, X_te, y_te)
    block["rf"]["tuned"] = {
        "search": "GridSearchCV(StratifiedKFold(5)), refit='f2'",
        "candidates_evaluated": len(search.cv_results_["params"]),
        "best_params": {k.replace("clf__", ""): v
                        for k, v in search.best_params_.items()},
        "winning_candidate_cv": rf_win,
        "train": evaluate(rf_best, X_tr, y_tr), "test": rf_test,
        "cv_minus_test": {m: rf_win[m]["mean"] - rf_test[m]
                          for m in ["f2", "pr_auc"]}}

    # Tuned XGBoost: manual CV with early stopping, then early-stopped refit.
    params, xgb_win, top5, n_cand = tune_xgb(X_tr, y_tr, folds, ratio)
    xgb_best, stop_info, history = early_stopped_fit(params, X_tr, y_tr)
    xgb_test = evaluate(xgb_best, X_te, y_te)
    block["xgb"]["tuned"] = {
        "search": "manual StratifiedKFold(5) grid with early stopping, "
                  "ranked by mean F2 then PR-AUC",
        "candidates_evaluated": n_cand,
        "fixed_params": {"subsample": 0.8, "colsample_bytree": 0.8,
                         "probe_max_rounds": PROBE_MAX_ROUNDS,
                         "stopping_metric": "logloss",
                         "stopping_slice_share": STOP_SHARE},
        "best_params": params,
        "early_stopping": stop_info,
        "winning_candidate_cv": xgb_win,
        "top5_candidates": top5,
        "train": evaluate(xgb_best, X_tr, y_tr), "test": xgb_test,
        "cv_minus_test": {m: xgb_win[m]["mean"] - xgb_test[m]
                          for m in ["f2", "pr_auc"]}}

    imp = {}
    for key, model in [("rf", rf_best), ("xgb", xgb_best)]:
        perm = permutation_importance(model, X_te, y_te,
                                      scoring="average_precision",
                                      n_repeats=20, random_state=SEED,
                                      n_jobs=1)
        imp[key] = {
            "built_in": dict(zip(COLUMNS, map(float, model.named_steps["clf"]
                                              .feature_importances_))),
            "permutation_pr_auc_drop": {
                c: {"mean": float(perm.importances_mean[j]),
                    "std": float(perm.importances_std[j])}
                for j, c in enumerate(COLUMNS)}}
        block[key]["tuned"]["feature_importance"] = imp[key]

    masked_te = masked.iloc[idx_te].reset_index(drop=True)
    profiles = {k: observed_error_means(masked_te, y_te, m.predict(X_te))
                for k, m in [("rf", rf_best), ("xgb", xgb_best)]}
    rf_params = {k.replace("clf__", ""): v
                 for k, v in rf_best.get_params().items()
                 if k.startswith("clf__")}
    rf_curve = rf_tree_curve(rf_params, X_tr, y_tr)

    fig_confusions(block, tag)
    fig_boosting_curve(history, stop_info, rf_curve, tag)
    fig_importance(imp, tag)
    fig_fn_fp(profiles, tag)
    return {"split": split, "models": block, "error_profiles": profiles,
            "convergence": {
                "xgb_probe": {
                    "fit_logloss": history["validation_0"]["logloss"],
                    "stop_logloss": history["validation_1"]["logloss"],
                    **stop_info},
                "rf_trees": rf_curve}}


def main():
    FIGURES.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    frame, report = load_and_clean(WORKBOOK)
    # Fail loudly if the workbook does not match the documented audit.
    assert report["total_fixed"] == 722
    assert report["feature_cells_fixed"] == 396
    assert report["label_cells_fixed"] == 326
    assert report["total_missing_markers"] == 157
    assert report["label_spelling_count"] == 10
    assert report["rows_after_dedup"] == 768
    assert report["class_counts_after_dedup"] == {"negative": 500,
                                                  "positive": 268}
    print(f"Fixed {report['total_fixed']} text cells, "
          f"{report['total_missing_markers']} missing markers, dropped "
          f"{report['exact_duplicates_dropped']} duplicates -> "
          f"{report['rows_after_dedup']} rows")

    masked = masked_frame(frame)
    eda_horizontal_class_bar(frame)
    eda = {"observed_counts": eda_box_swarm(masked),
           "pearson_with_outcome": eda_pearson(masked),
           "pedigree_bmi": eda_pedigree_bmi(masked)}

    results = {
        "settings": {"seed": SEED, "test_shares": TEST_SHARES,
                     "cv": "StratifiedKFold(5, shuffle=True)", "n_jobs": 1,
                     "pipeline": ["ZeroAndAgeToNaN (zeros in "
                                  + ", ".join(ZERO_AS_MISSING)
                                  + f"; Age outside {AGE_MIN}-{AGE_MAX})",
                                  "SimpleImputer(strategy='median')",
                                  "log1p (clipped at 0) on "
                                  + ", ".join(LOG_COLUMNS), "classifier"],
                     "lead_metrics": ["f2", "pr_auc"],
                     "early_stopping_rounds": EARLY_STOPPING_ROUNDS},
        "data_cleaning": report,
        "eda": eda,
        "experiments": {},
    }
    for tag, share in TEST_SHARES.items():
        print(f"Split {tag} ...")
        out = run_experiment(frame, masked, tag, share)
        results["experiments"][tag] = out
        for key in ["rf", "xgb"]:
            t = out["models"][key]["tuned"]["test"]
            print(f"  {key} tuned  F2 {t['f2']:.4f}  PR-AUC {t['pr_auc']:.4f}"
                  f"  recall {t['recall']:.4f}")
        print("  xgb early stopping:",
              out["models"]["xgb"]["tuned"]["early_stopping"])
    results["figures"] = sorted(p.name for p in FIGURES.glob("*.png"))
    SUMMARY.write_text(json.dumps(jsonable(results), indent=2))
    print(f"Wrote {len(results['figures'])} figures and {SUMMARY.name}")


if __name__ == "__main__":
    main()
