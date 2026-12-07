"""
Next-day productivity-decline risk: data preparation, features, evaluation.

Every step uses only information available at prediction time:
  - the label is the decline flag of the NEXT observation of the same department-team;
  - all inputs come from the current day or earlier;
  - scaling, imputation and "usual headcount" are estimated from training-period data only.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_score,
                             recall_score, f1_score, balanced_accuracy_score, confusion_matrix)

SEED = 42
THRESH = 0.05          # decline = more than 0.05 productivity points below the baseline
WINDOW = '30D'         # baseline window, calendar days, current day excluded
MIN_OBS = 5            # minimum prior observations for a valid baseline


# ----------------------------------------------------------------------------- data
def load_clean(path):
    df = pd.read_csv(path)
    df['department'] = df['department'].astype(str).str.strip().str.lower().replace({'sweing': 'sewing'})
    df['date'] = pd.to_datetime(df['date'], errors='coerce', format='mixed')
    df = df.dropna(subset=['date']).drop_duplicates()
    num = ['targeted_productivity', 'actual_productivity', 'smv', 'wip', 'over_time', 'incentive',
           'idle_time', 'idle_men', 'no_of_style_change', 'no_of_workers']
    for c in num:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['series'] = df['department'] + '_' + df['team'].astype(str)     # department-team series
    return df.sort_values(['series', 'date']).reset_index(drop=True)


def _trailing(d, col, fn, min_obs):
    out = []
    for _, g in d.groupby('series', sort=False):
        s = g.set_index('date')[col].rolling(WINDOW, closed='left', min_periods=min_obs)
        out.append(pd.Series(getattr(s, fn)().values, index=g.index))
    return pd.concat(out)


def add_target(df, thresh=THRESH):
    d = df.copy()
    d['baseline'] = _trailing(d, 'actual_productivity', 'mean', MIN_OBS)
    d['gap'] = d['actual_productivity'] - d['baseline']
    d['decline'] = np.where(d['baseline'].notna(), (d['gap'] < -thresh).astype(float), np.nan)
    d['usual_workers'] = _trailing(d, 'no_of_workers', 'median', 3)
    return d


def build_prediction_points(d):
    """One row per (department-team, day t); label = decline at the next observation."""
    rows = []
    for _, g in d.groupby('series', sort=False):
        g = g.sort_values('date').copy()
        g['prod_lag1'] = g['actual_productivity'].shift(1)
        g['prod_lag2'] = g['actual_productivity'].shift(2)
        g['prod_std5'] = g['actual_productivity'].rolling(5, min_periods=3).std()
        for c in ['decline', 'date', 'targeted_productivity', 'smv', 'no_of_workers', 'baseline', 'no_of_style_change']:
            g['next_' + c] = g[c].shift(-1)
        rows.append(g)
    f = pd.concat(rows)
    f = f[f['next_decline'].notna()].copy()
    f['y'] = f['next_decline'].astype(int)
    f['today_flag'] = f['decline']
    f['days_to_next'] = (f['next_date'] - f['date']).dt.days
    f['is_sewing'] = (f['department'] == 'sewing').astype(int)
    return f.reset_index(drop=True)


def cutoff_date(df, frac=0.8):
    dates = np.sort(df['date'].unique())
    return dates[int(len(dates) * frac) - 1]


# ----------------------------------------------------------------------------- features
def fit_minmax(train, cols):
    return {c: (train[c].min(), train[c].max()) for c in cols}


def _mm(x, st):
    lo, hi = st
    return (x - lo) / (hi - lo) if hi > lo else x * 0.0


ORIG_MM = ['idle_time', 'no_of_style_change', 'actual_productivity', 'incentive', 'over_time']
ORIGINAL_9 = ['planned_to_done_ratio', 'absenteeism_rate', 'output_quality_rate', 'employee_utilization_rate',
              'engagement_score', 'active_work_time_hours', 'task_switching_frequency', 'burnout_score',
              'job_satisfaction_score']


def add_original_features(d, st):
    """The nine features exactly as in the originally submitted analysis (kept for comparison)."""
    d = d.copy()
    d['planned_to_done_ratio'] = (d.actual_productivity / d.targeted_productivity).clip(0, 2)
    d['absenteeism_rate'] = (d.idle_time / (d.smv * d.no_of_workers)).clip(0, 1)
    ni = _mm(d.idle_time, st['idle_time']).clip(0, 1)
    d['output_quality_rate'] = (1 - ni).clip(0, 1)
    avail = 480 * d.no_of_workers + d.over_time
    prod_t = avail - d.idle_time
    d['employee_utilization_rate'] = (prod_t / avail).clip(0, 1)
    d['active_work_time_hours'] = prod_t / 60 / d.no_of_workers
    tsf = _mm(d.no_of_style_change, st['no_of_style_change']).clip(0, 1)
    d['task_switching_frequency'] = tsf
    npd = _mm(d.actual_productivity, st['actual_productivity'])
    ninc = _mm(d.incentive, st['incentive'])
    d['engagement_score'] = 0.5 * npd + 0.3 * (1 - ni) + 0.2 * ninc
    d['burnout_score'] = 0.5 * _mm(d.over_time, st['over_time']) + 0.3 * ni + 0.2 * tsf
    d['job_satisfaction_score'] = 0.4 * npd + 0.3 * ninc + 0.2 * (1 - ni) + 0.1 * (1 - tsf)
    return d


REV_MM = ['idle_pm', 'ot_pw', 'inc_pw', 'no_of_style_change']
REVISED_8 = ['planned_to_done', 'headcount_shortfall', 'utilization', 'active_hours_per_worker',
             'task_switching', 'incentive_idle_index', 'workload_index', 'working_conditions_index']


def add_helpers(d):
    d = d.copy()
    d['idle_pm'] = d.idle_time * d.idle_men                 # idle person-minutes
    d['ot_pw'] = d.over_time / d.no_of_workers              # overtime per worker
    d['inc_pw'] = d.incentive / d.no_of_workers             # incentive per worker
    return d


def add_revised_features(d, stx):
    """Revised operational indicators (see FEATURES.md)."""
    d = add_helpers(d)
    n = lambda c: _mm(d[c], stx[c]).clip(0, 1)
    avail = 480 * d.no_of_workers + d.over_time
    d['planned_to_done'] = (d.actual_productivity / d.targeted_productivity).clip(0, 2)
    d['headcount_shortfall'] = (1 - d.no_of_workers / d.usual_workers).clip(-1, 1).fillna(0)
    d['utilization'] = (1 - d.idle_pm / avail).clip(0, 1)
    d['active_hours_per_worker'] = (avail - d.idle_pm) / 60 / d.no_of_workers
    d['task_switching'] = n('no_of_style_change')
    d['incentive_idle_index'] = 0.5 * n('inc_pw') + 0.5 * (1 - n('idle_pm'))
    d['workload_index'] = 0.5 * n('ot_pw') + 0.5 * n('no_of_style_change')
    d['working_conditions_index'] = (n('inc_pw') + (1 - n('no_of_style_change')) + (1 - n('idle_pm'))) / 3
    return d


TREND_3 = ['gap', 'baseline', 'today_flag']   # current deviation, current baseline, current decline flag
NEXT_PLAN = ['next_targeted_productivity', 'next_no_of_workers']
EXTENDED_EXTRA = ['actual_productivity', 'today_flag', 'prod_lag1', 'prod_lag2', 'prod_std5', 'baseline',
                  'over_time', 'incentive', 'idle_time', 'no_of_style_change', 'wip',
                  'next_targeted_productivity', 'next_smv', 'next_no_of_workers', 'next_baseline',
                  'next_no_of_style_change', 'days_to_next', 'is_sewing', 'gap']


def add_history(d, cols):
    d = d.sort_values(['series', 'date']).copy()
    g = d.groupby('series')
    for c in cols:
        d[c + '_lag1'] = g[c].shift(1)
        d[c + '_mean3'] = g[c].transform(lambda x: x.rolling(3, min_periods=1).mean())
    return d


def featurize(points, df, cut):
    """All feature sets, with every scaling statistic estimated on data dated on or before `cut`."""
    hist = df[df.date <= cut]
    st = fit_minmax(hist, ORIG_MM)
    stx = fit_minmax(add_helpers(hist), REV_MM)
    out = add_revised_features(add_original_features(points, st), stx)
    return add_history(out, ORIGINAL_9)


# ----------------------------------------------------------------------------- models
MODELS = {
    'Random Forest': lambda: make_pipeline(SimpleImputer(strategy='median'),
                                           RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED)),
    'Gradient Boosting': lambda: make_pipeline(SimpleImputer(strategy='median'),
                                               GradientBoostingClassifier(max_depth=3, n_estimators=150,
                                                                          learning_rate=0.05, random_state=SEED)),
    'Logistic Regression': lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                                 LogisticRegression(C=0.1, max_iter=3000, class_weight='balanced')),
}


def forward_chaining_cv(points, df, cut, feats, make_model, n_folds=4):
    """Expanding-window CV inside the training period; scaling refitted per fold."""
    tr = points[points.next_date <= cut]
    tr_dates = np.sort(tr.next_date.unique())
    folds = np.array_split(tr_dates[len(tr_dates) // 3:], n_folds)
    aucs = []
    for f in folds:
        fold_cut = f[0] - np.timedelta64(1, 'D')
        X = featurize(tr, df, fold_cut)
        fit, val = X[X.next_date < f[0]], X[X.next_date.isin(f)]
        m = make_model().fit(fit[feats], fit.y)
        aucs.append(roc_auc_score(val.y, m.predict_proba(val[feats])[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def metrics(y, score, thr=0.5):
    pred = (np.asarray(score) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) > 1 and len(np.unique(score)) > 1
    return dict(roc_auc=roc_auc_score(y, score) if both else np.nan,
                pr_auc=average_precision_score(y, score) if both else np.nan,
                accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0), TN=tn, FP=fp, FN=fn, TP=tp)


def bootstrap_ci(y, s, metric=roc_auc_score, n=2000, seed=SEED):
    rng = np.random.default_rng(seed); y = np.asarray(y); s = np.asarray(s); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            v.append(metric(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])


def paired_gain(y, s_model, s_base, metric, n=2000, seed=SEED):
    rng = np.random.default_rng(seed); y = np.asarray(y); a = np.asarray(s_model); b = np.asarray(s_base); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            d.append(metric(y[i], a[i]) - metric(y[i], b[i]))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
