"""Reproducible workbook audit, stratified model comparison and diagnostics."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, fbeta_score, log_loss, make_scorer,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold, StratifiedKFold,
    cross_validate, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, RobustScaler
from xgboost import XGBClassifier
SEED = 247
TEST_SIZES = (0.19, 0.33)
KEEP_DUPLICATES = False
PALETTE = 'BuPu'
HEADLINES = ('f2', 'pr_auc')

FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
UNITS = ['count', 'mg/dL', 'mmHg', 'mm', 'µU/mL', 'kg/m²', 'index', 'years']
ZERO_COLS = FEATURES[1:6]
FLAG_COLS = [*ZERO_COLS, 'Pregnancies', 'Age']
SKEW = ['Insulin', 'DiabetesPedigreeFunction', 'Pregnancies']
FIGURES = Path('figures')
SCORERS = {
    'roc_auc': 'roc_auc', 'pr_auc': 'average_precision', 'f1': 'f1',
    'f2': make_scorer(fbeta_score, beta=2, zero_division=0),
    'recall': 'recall', 'precision': make_scorer(precision_score, zero_division=0),
    'balanced_accuracy': 'balanced_accuracy', 'mcc': make_scorer(matthews_corrcoef),
    'accuracy': 'accuracy',
    'specificity': make_scorer(recall_score, pos_label=0, zero_division=0),
}


def load_workbook():
    """Parse known encodings explicitly. Reject unknown tokens rather than losing them."""
    raw = pd.read_excel('../data/MLNN_assignment_data_2026A.xlsx',
                        sheet_name='Data', header=1, keep_default_na=False)
    expected_headers = ['Pregnancies', 'glucose_level (mg/dL)', 'Blood Pressure',
                        'SKIN_THICKNESS', 'Insulin (mu U/ml)', 'BMI',
                        'Diabetes_Pedigree_Func', 'Age', 'Outcome / Target']
    if raw.columns.str.strip().tolist() != expected_headers:
        raise ValueError('Unexpected workbook schema')
    raw.columns = [*FEATURES, 'Outcome']
    recovery, missing = {}, {}
    parsed = pd.DataFrame(index=raw.index)
    positive, negative = {'1', 'yes', 'true', 'pos', 'positive'}, {
        '0', 'no', 'false', 'neg', 'negative'}
    for col in raw:
        fixes, markers, values = Counter(), Counter(), []
        for cell in raw[col]:
            token = str(cell).strip().casefold()
            if token in {'', '?', 'n/a', 'missing', 'null', 'none', '-999'}:
                markers[str(cell)] += 1
                values.append(np.nan)
                continue
            if col == 'Outcome':
                if token not in positive | negative:
                    raise ValueError(f'Unknown target {cell!r}')
                value = int(token in positive)
                kind = str(cell)
            elif isinstance(cell, str):
                labels = []
                if token.startswith(('"', "'")):
                    labels.append('quoted')
                if ',' in token:
                    labels.append('comma_decimal')
                if re.search(r'\s*(mg/dl|mmhg|kg/m2)$', token):
                    labels.append('unit_suffix')
                if token == 'zero':
                    labels.append('word_zero')
                kind = '+'.join(labels) or 'numeric_text'
                number = re.sub(r'\s*(mg/dl|mmhg|kg/m2)$', '', token)
                value = 0.0 if token == 'zero' else float(number.strip('"\'').replace(',', '.'))
            else:
                value = float(cell)
                kind = ''
            if isinstance(cell, str):
                fixes[kind] += 1
            values.append(value)
        parsed[col] = values
        recovery[col], missing[col] = dict(fixes), dict(markers)
    recovered = {col: sum(counts.values()) for col, counts in recovery.items()}
    absent = {col: sum(counts.values()) for col, counts in missing.items()}
    assert len(raw) == 776 and sum(recovered.values()) == 722
    assert recovered['Outcome'] == 326 and len(recovery['Outcome']) == 10
    assert sum(absent.values()) == 157 and not parsed.Outcome.isna().any()
    duplicate = parsed.duplicated()
    groups = parsed.groupby(list(parsed.columns), dropna=False, sort=False).ngroup()
    assert int(duplicate.sum()) == 8 and groups.nunique() == 768
    retained = parsed if KEEP_DUPLICATES else parsed.loc[~duplicate]
    audit = dict(raw_rows=len(raw), model_rows=len(retained), duplicate_rows=int(duplicate.sum()),
                 duplicates_removed=len(raw) - len(retained), distinct_groups=groups.nunique(),
                 recovered_total=sum(recovered.values()), recovered_features=396,
                 recovered_outcome=recovered['Outcome'], recovered_by_column=recovered,
                 recovery_types_by_column=recovery, missing_total=sum(absent.values()),
                 missing_by_column=absent, missing_tokens_by_column=missing,
                 class_balance=retained.Outcome.value_counts().sort_index().to_dict(),
                 raw_class_balance=parsed.Outcome.value_counts().sort_index().to_dict(),
                 clinical_zeros=parsed[ZERO_COLS].eq(0).sum().to_dict(),
                 impossible_ages=parsed.loc[~parsed.Age.between(18, 100), 'Age'].tolist())
    return retained, groups.loc[retained.index], audit


class ClinicalMask(TransformerMixin, BaseEstimator):
    """Apply fixed plausibility rules without estimating thresholds from data."""

    def __init__(self, add_flags=False):
        self.add_flags = add_flags

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def transform(self, X):
        result = X.copy()
        result[ZERO_COLS] = result[ZERO_COLS].mask(result[ZERO_COLS].eq(0))
        result['Age'] = result.Age.where(result.Age.between(18, 100))
        if self.add_flags:
            for col in FLAG_COLS:
                result[f'{col}_missing_flag'] = result[col].isna().astype(int)
        return result


def preprocessing():
    steps = [('clinical', ClinicalMask(add_flags=False))]
    log = ColumnTransformer(
        [('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one'), SKEW)],
        remainder='passthrough', verbose_feature_names_out=False)
    steps += [('fill', SimpleImputer(strategy='median').set_output(transform='pandas')),
              ('skew', log)]
    return Pipeline(steps)


def transformed_names():
    return SKEW + [col for col in FEATURES if col not in SKEW]
    return FEATURES


def xgb(**kwargs):
    return XGBClassifier(random_state=SEED, n_jobs=1, **kwargs)


class EarlyStopXGB(ClassifierMixin, BaseEstimator):
    """Nest a probe inside fit, then train a fresh pipeline on the whole fit slice."""

    def __init__(self, max_depth=3, learning_rate=0.06, min_child_weight=1,
                 probe_rounds=240, early_stopping_rounds=20):
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.probe_rounds = probe_rounds
        self.early_stopping_rounds = early_stopping_rounds

    def fit(self, X, y):
        core, stop, y_core, y_stop = train_test_split(
            X, y, test_size=0.18, stratify=y, random_state=SEED)
        params = dict(max_depth=self.max_depth, learning_rate=self.learning_rate,
                      min_child_weight=self.min_child_weight)
        prep = preprocessing()
        core_values = prep.fit_transform(core, y_core)
        probe = xgb(**params, n_estimators=self.probe_rounds, eval_metric='logloss',
                    early_stopping_rounds=self.early_stopping_rounds)
        probe.fit(core_values, y_core, eval_set=[(prep.transform(stop), y_stop)],
                  verbose=False)
        history = probe.evals_result()['validation_0']['logloss']
        self.stopping_ = dict(best_iteration=probe.best_iteration,
                              refit_rounds=probe.best_iteration + 1,
                              probe_rounds=self.probe_rounds,
                              completed_probe_rounds=len(history),
                              early_stopping_rounds=self.early_stopping_rounds,
                              inner_fit_rows=len(core), inner_validation_rows=len(stop),
                              validation_log_loss=history)
        self.fitted_ = Pipeline([
            ('prep', preprocessing()),
            ('model', xgb(**params, n_estimators=self.stopping_['refit_rounds'])),
        ]).fit(X, y)
        self.classes_ = self.fitted_.classes_
        return self

    def predict(self, X):
        return self.fitted_.predict(X)

    def predict_proba(self, X):
        return self.fitted_.predict_proba(X)


def outer_split(y, groups, test_size):
    if not KEEP_DUPLICATES:
        return train_test_split(np.arange(len(y)), test_size=test_size,
                                stratify=y, random_state=SEED)
    # Stratify representatives, then expand to all observations in each group.
    representatives = ~groups.duplicated()
    train_groups, test_groups = train_test_split(
        groups[representatives], test_size=test_size, random_state=SEED,
        stratify=y[representatives])
    return np.flatnonzero(groups.isin(train_groups)), np.flatnonzero(groups.isin(test_groups))


def search_for(model_name, baseline, folds):
    rf = model_name == 'RF'
    if not rf:
        estimator = EarlyStopXGB()
        grid = dict(max_depth=[2, 4], learning_rate=[0.04, 0.10],
                    min_child_weight=[1, 4])
    else:
        estimator = baseline
        grid = {'model__n_estimators': [90, 150], 'model__max_depth': [5, None],
                'model__min_samples_leaf': [1, 4]}
    kwargs = dict(scoring=SCORERS, refit=HEADLINES[0], cv=folds, n_jobs=1,
                  error_score='raise', return_train_score=True)
    return GridSearchCV(estimator, grid, **kwargs)


def fold_stats(values):
    return dict(mean=float(np.mean(values)), std=float(np.std(values)),
                fold_scores=[float(value) for value in values])


def measure(y, pred, prob):
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(roc_auc=roc_auc_score(y, prob), pr_auc=average_precision_score(y, prob),
                f1=f1_score(y, pred), f2=fbeta_score(y, pred, beta=2),
                recall=recall_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                mcc=matthews_corrcoef(y, pred), accuracy=accuracy_score(y, pred),
                specificity=tn / (tn + fp)), dict(tn=tn, fp=fp, fn=fn, tp=tp)


def error_profile(model, X, y, pred):
    """Describe observed readings only, not the values the model filled in."""
    pipe = model.fitted_ if isinstance(model, EarlyStopXGB) else model
    readings = pipe.named_steps['prep'][:1].transform(X)[FEATURES]
    result = {}
    for name, actual, predicted in [('tn', 0, 0), ('fp', 0, 1),
                                     ('fn', 1, 0), ('tp', 1, 1)]:
        bucket = readings.loc[(y == actual) & (pred == predicted)]
        result[name] = dict(rows=len(bucket), features={
            col: dict(observed_n=int(bucket[col].count()),
                      mean=float(bucket[col].mean()) if bucket[col].count() else None)
            for col in FEATURES})
    return result


def summarize(model, X, y, T, truth):
    a, b = model.predict(X), model.predict(T)
    train, train_cm = measure(y, a, model.predict_proba(X)[:, 1])
    test, test_cm = measure(truth, b, model.predict_proba(T)[:, 1])
    pipe = model.fitted_ if isinstance(model, EarlyStopXGB) else model
    fitted = pipe.named_steps['model']
    return dict(refit_train_metrics=train, train_confusion_matrix=train_cm, test_metrics=test,
                test_confusion_matrix=test_cm, feature_importances=dict(zip(
                    transformed_names(), map(float, fitted.feature_importances_), strict=True)),
                error_profiles=error_profile(model, T, truth, b))


def convergence(estimator, X, y, folds):
    """Validation log loss for tree prefixes. No holdout rows enter the trace."""
    curves = []
    stopping = []
    for tr, va in folds:
        fitted = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        if isinstance(fitted, EarlyStopXGB):
            stopping.append(fitted.stopping_)
            pipeline = fitted.fitted_
        else:
            pipeline = fitted
        model = pipeline.named_steps['model']
        valid = pipeline.named_steps['prep'].transform(X.iloc[va])
        actual = y.iloc[va]
        rounds = model.n_estimators
        checkpoints = sorted({1, rounds, *range(10, rounds, 10)})
        loss = {}
        if isinstance(model, RandomForestClassifier):
            running = np.zeros(len(va))
            for n, tree in enumerate(model.estimators_, 1):
                running += tree.predict_proba(valid)[:, 1]
                if n in checkpoints:
                    loss[n] = log_loss(actual, running / n, labels=[0, 1])
        else:
            for n in checkpoints:
                loss[n] = log_loss(actual, model.predict_proba(
                    valid, iteration_range=(0, n))[:, 1], labels=[0, 1])
        curves.append(dict(tree_counts=list(loss), validation_log_loss=list(loss.values())))
    return curves, stopping


def save(fig, name, title):
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIGURES / f'{name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def exploratory(frame, audit):
    """EDA uses parsed readings, not fitted imputations or scaled inputs."""
    colors = sns.color_palette(PALETTE, 6)
    shades = [colors[2], colors[5]]
    counts = frame.Outcome.value_counts().sort_index()
    labels = ['Negative', 'Positive']
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(labels, counts, color=shades)
    ax.bar_label(bars, labels=[f'{n} ({n / len(frame):.1%})' for n in counts])
    ax.set(xlabel='Records', xlim=(0, max(counts) * 1.25))
    save(fig, '01_balance', 'Outcome distribution')

    display = frame.assign(Class=frame.Outcome.map(dict(enumerate(labels))))
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for col, unit, ax in zip(FEATURES, UNITS, axes.flat, strict=True):
        sns.boxplot(data=display, x='Class', y=col, order=labels, hue='Class',
                    palette=shades, legend=False, ax=ax, showfliers=False)
        sample = display.groupby('Class', group_keys=False).sample(
            n=45, random_state=SEED)
        sns.swarmplot(data=sample, x='Class', y=col, order=labels, size=2,
                      color=colors[-1], ax=ax)
        ax.set(ylabel=unit, xlabel='')
        ax.set_title(col, fontsize=10)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=c) for c in shades], labels, loc='lower center', ncol=2,
               bbox_to_anchor=(0.5, -0.025))
    save(fig, '02_feature_distributions', 'Parsed feature distributions by outcome')

    method = 'pearson'
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(frame.corr(method=method), cmap=PALETTE, vmin=-1, vmax=1,
                annot=True, fmt='.2f', square=True, ax=ax, annot_kws={'size': 8})
    save(fig, '03_correlation', f'{method.title()} correlations · pairwise observed readings')

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(data=display, x='DiabetesPedigreeFunction', y='BMI', hue='Class',
                    hue_order=labels, palette=shades, alpha=0.65, ax=ax)
    ax.set(xlabel='Diabetes pedigree index', ylabel='BMI (kg/m²)')
    title = 'Diabetes pedigree and BMI'
    save(fig, '04_eda_detail', title)


def diagnostics(records, tag):
    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    for (name, result), ax in zip(records.items(), axes.flat, strict=True):
        cm = result['test_confusion_matrix']
        sns.heatmap([[cm['tn'], cm['fp']], [cm['fn'], cm['tp']]], ax=ax,
                    annot=True, fmt='d', cmap=PALETTE, cbar=False,
                    xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
        ax.set(title=name, xlabel='Predicted', ylabel='Actual')
    save(fig, f'{tag}_confusion', f'{tag} · holdout confusion matrices')

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for model_name, ax in zip(('RF', 'XGB'), axes, strict=True):
        scores = pd.Series(records[f'{model_name}_tuned']['feature_importances']).sort_values()
        ax.barh(scores.index, scores, color=sns.color_palette(PALETTE, 6)[-1])
        ax.set(title=model_name, xlabel='Native model importance')
    save(fig, f'{tag}_importance', f'{tag} · tuned feature importances')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for model_name, ax in zip(('RF', 'XGB'), axes, strict=True):
        tuned = records[f'{model_name}_tuned']
        color = sns.color_palette(PALETTE, 6)[-1]
        for i, trace in enumerate(tuned['convergence']):
            ax.plot(trace['tree_counts'], trace['validation_log_loss'],
                    color=color, alpha=0.35, label='CV fold' if i == 0 else None)
        if 'early_stopping' in tuned:
            stop = tuned['early_stopping']
            ax.plot(range(1, len(stop['validation_log_loss']) + 1),
                    stop['validation_log_loss'], '--', color='black',
                    label='Final fit inner probe')
            ax.axvline(stop['refit_rounds'], color='black', ls=':', label='Refit rounds')
        ax.set(title=model_name, xlabel='Trees / boosting rounds', ylabel='Validation log loss')
        ax.legend()
    save(fig, f'{tag}_convergence', f'{tag} · validation convergence')


def run_split(X, y, groups, fraction):
    tr, te = outer_split(y, groups, fraction)
    X_train, X_test = X.iloc[tr], X.iloc[te]
    y_train, y_test = y.iloc[tr], y.iloc[te]
    grp = groups.iloc[tr]
    n_folds = 5
    outer_cross = len(set(grp) & set(groups.iloc[te]))
    assert outer_cross == 0
    if KEEP_DUPLICATES:
        folds = list(StratifiedGroupKFold(n_folds, shuffle=True, random_state=SEED)
                     .split(X_train, y_train, grp))
    else:
        folds = list(StratifiedKFold(n_folds, shuffle=True, random_state=SEED)
                     .split(X_train, y_train))
    fold_audit = []
    for fit, valid in folds:
        crossings = len(set(grp.iloc[fit]) & set(grp.iloc[valid]))
        assert crossings == 0
        fold_audit.append(dict(train_rows=len(fit), validation_rows=len(valid),
                               group_crossings=crossings,
                               validation_class_balance=y_train.iloc[valid].value_counts().to_dict()))
    records = {}
    for name, model in [('RF', RandomForestClassifier(random_state=SEED, n_jobs=1)),
                        ('XGB', xgb())]:
        baseline = Pipeline([('prep', preprocessing()), ('model', model)])
        baseline_cv = cross_validate(baseline, X_train, y_train, cv=folds, scoring=SCORERS,
                                     n_jobs=1, error_score='raise', return_train_score=True)
        baseline.fit(X_train, y_train)
        records[f'{name}_baseline'] = summarize(baseline, X_train, y_train, X_test, y_test)
        records[f'{name}_baseline']['cv'] = {
            metric: fold_stats(baseline_cv[f'test_{metric}']) for metric in SCORERS}
        search = search_for(name, baseline, folds).fit(X_train, y_train)
        winning = search.best_index_
        result = summarize(search.best_estimator_, X_train, y_train, X_test, y_test)
        result['best_params'] = search.best_params_
        result['best_index'] = int(winning)
        result['candidate_count'] = len(search.cv_results_['params'])
        result['winning_candidate_cv'] = {
            metric: dict(mean=float(search.cv_results_[f'mean_test_{metric}'][winning]),
                         std=float(search.cv_results_[f'std_test_{metric}'][winning]),
                         fold_scores=[float(search.cv_results_[f'split{i}_test_{metric}'][winning])
                                      for i in range(n_folds)])
            for metric in SCORERS}
        result['convergence'], stop = convergence(search.best_estimator_, X_train, y_train, folds)
        if stop:
            result['early_stopping'] = search.best_estimator_.stopping_
            result['early_stopping_cv_folds'] = stop
        records[f'{name}_tuned'] = result
    tag = f'{100 - round(fraction * 100)}_{round(fraction * 100)}'
    diagnostics(records, tag)
    return tag, dict(train_shape=list(X_train.shape), test_shape=list(X_test.shape),
                     train_class_balance=y_train.value_counts().to_dict(),
                     test_class_balance=y_test.value_counts().to_dict(),
                     requested_test_fraction=fraction, actual_test_fraction=len(te) / len(y),
                     train_test_group_crossings=outer_cross, cv_folds=fold_audit, models=records)


def main():
    sns.set_theme(style='whitegrid', palette=PALETTE)
    FIGURES.mkdir(exist_ok=True)
    frame, groups, audit = load_workbook()
    exploratory(frame, audit)
    X, y = frame[FEATURES], frame.Outcome.astype(int)
    results = dict(student=20, seed=SEED, headline_metrics=HEADLINES,
                   selection_metric=HEADLINES[0], audit=audit, splits={})
    print(json.dumps(audit, indent=2), flush=True)
    table = []
    for fraction in TEST_SIZES:
        tag, split = run_split(X, y, groups, fraction)
        results['splits'][tag] = split
        for name, record in split['models'].items():
            table.append(dict(split=tag, model=name, **record['test_metrics'],
                              **record['test_confusion_matrix']))
        forest = split['models']['RF_tuned']['test_confusion_matrix']
        boost = split['models']['XGB_tuned']['test_confusion_matrix']
        split['error_comparison'] = {
            label: dict(rf=forest[label], xgb=boost[label],
                        fewer='tie' if forest[label] == boost[label]
                        else ('RF' if forest[label] < boost[label] else 'XGB'))
            for label in ('fn', 'fp')}
        print(f'{tag} tuned error comparison: {split["error_comparison"]}', flush=True)
    with open('results_summary.json', 'w', encoding='utf-8') as output:
        json.dump(results, output, indent=2, allow_nan=False)
    order = list(dict.fromkeys([*HEADLINES, *SCORERS]))
    print(pd.DataFrame(table)[['split', 'model', *order, 'tn', 'fp', 'fn', 'tp']]
          .round(4).to_string(index=False))


if __name__ == '__main__':
    main()
