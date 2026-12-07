"""Reproduce every table and figure.  Usage:  python run_all.py"""
import os, sys, warnings, json
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
import pipeline as P

ROOT = os.path.dirname(os.path.abspath(__file__))
T = lambda n: os.path.join(ROOT, 'results', 'tables', n)
FG = lambda n: os.path.join(ROOT, 'results', 'figures', n)
os.makedirs(os.path.dirname(T('x')), exist_ok=True); os.makedirs(os.path.dirname(FG('x')), exist_ok=True)

# ---------------------------------------------------------------- data, target, split
df = P.add_target(P.load_clean(os.path.join(ROOT, 'data', 'garments_worker_productivity.csv')))
pts = P.build_prediction_points(df)
CUT = P.cutoff_date(df)
X = P.featurize(pts, df, CUT)
X['split'] = np.where(X.next_date <= CUT, 'train', 'test')
train, test = X[X.split == 'train'], X[X.split == 'test']
yt = test.y.values
persist = test.today_flag.fillna(0).values

summary = {
    'records_after_cleaning': int(len(df)), 'department_team_series': int(df.series.nunique()),
    'first_date': str(df.date.min().date()), 'last_date': str(df.date.max().date()), 'working_days': int(df.date.nunique()),
    'records_with_valid_baseline': int(df.decline.notna().sum()), 'prediction_points': int(len(X)),
    'decline_rate_all': round(float(X.y.mean()), 3), 'cutoff_date': str(pd.Timestamp(CUT).date()),
    'train_points': int(len(train)), 'train_decline_rate': round(float(train.y.mean()), 3),
    'test_points': int(len(test)), 'test_decline_rate': round(float(test.y.mean()), 3),
    'test_dates': int(test.next_date.nunique()),
}
json.dump(summary, open(T('data_summary.json'), 'w'), indent=2)
print(json.dumps(summary, indent=2))

# engineered dataset (one row per prediction point)
keep = ['series', 'department', 'team', 'date', 'next_date', 'split', 'y'] + P.FINAL_FEATURES
X[keep].sort_values(['series', 'date']).to_csv(os.path.join(ROOT, 'data', 'engineered_dataset.csv'), index=False)

# ---------------------------------------------------------------- model selection (training data only)
FEATS = P.FINAL_FEATURES
cvs = {mn: P.forward_chaining_cv(pts, df, CUT, FEATS, mk) for mn, mk in P.MODELS.items()}
pd.DataFrame([dict(model=m, cv_roc_auc_mean=v[0], cv_roc_auc_std=v[1]) for m, v in cvs.items()]) \
  .sort_values('cv_roc_auc_mean', ascending=False).to_csv(T('model_selection_cv.csv'), index=False)
best = max(cvs, key=lambda k: cvs[k][0])
print('Model selection (forward-chaining CV ROC-AUC):', {k: round(v[0], 3) for k, v in cvs.items()}, '-> selected:', best)
s_final = P.MODELS[best]().fit(train[FEATS], train.y).predict_proba(test[FEATS])[:, 1]

# ---------------------------------------------------------------- final model and baselines
base = {'Majority class (always no decline)': np.zeros(len(yt)),
        'Persistence (tomorrow = today)': persist,
        'Planned-to-done rule (lower ratio = higher risk)': -test.planned_to_done.values,
        'Missed-target rule (planned-to-done < 1)': (test.planned_to_done.values < 1).astype(int)}
fr = {f'Final model ({best})': P.metrics(yt, s_final)}
lo, hi = P.bootstrap_ci(yt, s_final); fr[list(fr)[0]]['roc_auc_ci'] = f'{lo:.3f}-{hi:.3f}'
for k, v in base.items():
    fr[k] = P.metrics(yt, v)
    if k.startswith('Planned-to-done rule'):          # a ranking score, not a yes/no rule
        for c in ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1', 'TN', 'FP', 'FN', 'TP']:
            fr[k][c] = np.nan
for name, m in [('roc_auc', roc_auc_score), ('pr_auc', average_precision_score)]:
    g = P.paired_gain(yt, s_final, persist, m)
    fr[list(fr)[0]][f'{name}_gain_vs_persistence'] = f'{g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]'
pd.DataFrame(fr).T.to_csv(T('final_results_and_baselines.csv'))

pi = permutation_importance(P.MODELS[best]().fit(train[FEATS], train.y), test[FEATS], yt,
                            scoring='roc_auc', n_repeats=30, random_state=P.SEED)
imp = pd.DataFrame({'mean_auc_drop': pi.importances_mean, 'std': pi.importances_std},
                   index=FEATS).sort_values('mean_auc_drop', ascending=False)
imp.to_csv(T('permutation_importance_final.csv'))

# ---------------------------------------------------------------- label-threshold sensitivity (final setup)
sens = []
for t in [0.02, 0.05, 0.10]:
    d2 = P.add_target(P.load_clean(os.path.join(ROOT, 'data', 'garments_worker_productivity.csv')), thresh=t)
    p2 = P.build_prediction_points(d2); X2 = P.featurize(p2, d2, CUT)
    tr2, te2 = X2[X2.next_date <= CUT], X2[X2.next_date > CUT]
    s2 = P.MODELS[best]().fit(tr2[FEATS], tr2.y).predict_proba(te2[FEATS])[:, 1]
    pe = te2.today_flag.fillna(0).values
    sens.append(dict(threshold=t, decline_rate=X2.y.mean(), model_roc_auc=roc_auc_score(te2.y, s2),
                     model_pr_auc=average_precision_score(te2.y, s2), persistence_roc_auc=roc_auc_score(te2.y, pe),
                     persistence_pr_auc=average_precision_score(te2.y, pe)))
pd.DataFrame(sens).to_csv(T('threshold_sensitivity.csv'), index=False)

# ---------------------------------------------------------------- leakage diagnostics (same-day label)
def rf_default():
    return RandomForestClassifier(n_estimators=300, random_state=P.SEED)

diag = []
# D1: exact replication of the originally submitted analysis
o = pd.read_csv(os.path.join(ROOT, 'data', 'garments_worker_productivity.csv'))   # raw file order, as in the original notebook
o['department'] = o['department'].str.strip().str.lower().replace({'sweing': 'sewing'})
o['date'] = pd.to_datetime(o['date'], format='mixed'); o = o.drop_duplicates()
numc =['targeted_productivity', 'actual_productivity', 'smv', 'wip', 'over_time', 'incentive', 'idle_time',
        'idle_men', 'no_of_style_change', 'no_of_workers']
o[numc] = o[numc].fillna(o[numc].median()); o = o.sort_values(['team', 'date']).reset_index(drop=True)
o = P.add_original_features(o, P.fit_minmax(o, P.ORIG_MM))
ra = o.groupby('team')['actual_productivity'].transform(lambda x: x.rolling(30, min_periods=5).mean())
o['y'] = ((o.actual_productivity - ra).fillna(0) < -0.05).astype(int)
def random_split_eval(data, feats, label):
    a, b, c, d = train_test_split(data[feats], data.y, test_size=0.2, random_state=P.SEED, stratify=data.y)
    s = rf_default().fit(a, c).predict_proba(b)[:, 1]
    diag.append(dict(check=label, test_n=len(d), roc_auc=roc_auc_score(d, s), accuracy=accuracy_score(d, s >= .5),
                     majority_accuracy=1 - d.mean()))
random_split_eval(o, P.ORIGINAL_9, 'D1 Original analysis replicated (team-only, 30 rows incl. today, random split)')
# D2/D3: corrected target construction, still same-day label, random split
sd = P.add_original_features(df[df.decline.notna()].copy(), P.fit_minmax(df, P.ORIG_MM)); sd['y'] = sd.decline.astype(int)
LEAKY = ['planned_to_done_ratio', 'engagement_score', 'job_satisfaction_score']
random_split_eval(sd, P.ORIGINAL_9, 'D2 Corrected target construction, same-day label, random split')
random_split_eval(sd, [c for c in P.ORIGINAL_9 if c not in LEAKY], 'D3 As D2 without the 3 productivity-derived features')
# D4/D5: time split + training-only scaling, same-day label
st = P.fit_minmax(df[df.date <= CUT], P.ORIG_MM)
sdt = P.add_original_features(df[df.decline.notna()].copy(), st); sdt['y'] = sdt.decline.astype(int)
tr_, te_ = sdt[sdt.date <= CUT], sdt[sdt.date > CUT]
for feats, label in [(P.ORIGINAL_9, 'D4 Same-day label with time split and training-only scaling'),
                     ([c for c in P.ORIGINAL_9 if c not in LEAKY], 'D5 As D4 without the 3 productivity-derived features')]:
    s = rf_default().fit(tr_[feats], tr_.y).predict_proba(te_[feats])[:, 1]
    diag.append(dict(check=label, test_n=len(te_), roc_auc=roc_auc_score(te_.y, s), accuracy=accuracy_score(te_.y, s >= .5),
                     majority_accuracy=1 - te_.y.mean()))
pd.DataFrame(diag).to_csv(T('leakage_diagnostics.csv'), index=False)
corr = df[df.decline.notna()].pipe(P.add_original_features, P.fit_minmax(df, P.ORIG_MM))[P.ORIGINAL_9 + ['actual_productivity']].corr()['actual_productivity'].drop('actual_productivity')
corr.rename('correlation_with_actual_productivity').to_csv(T('original_features_correlation.csv'))

# ---------------------------------------------------------------- figures
from matplotlib.patches import Patch
NAMES = {'gap': "Today's gap to baseline", 'today_flag': "Today's decline flag", 'baseline': 'Team baseline (30-day mean)',
         'incentive_idle_index': 'Incentive & idle index', 'workload_index': 'Workload index',
         'working_conditions_index': 'Working-conditions index', 'headcount_shortfall': 'Headcount shortfall',
         'task_switching': 'Task switching', 'utilization': 'Utilization rate', 'planned_to_done': 'Planned-to-done ratio',
         'active_hours_per_worker': 'Active hours per worker'}
iv = imp.iloc[::-1]; yy = range(len(iv))
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(yy, iv.mean_auc_drop, height=0.55, color=['#257de0' if i in P.TREND_3 else '#f47230' for i in iv.index],
        edgecolor='white', linewidth=2)
ax.errorbar(iv.mean_auc_drop, yy, xerr=iv['std'], fmt='none', ecolor='#666666', elinewidth=1)
for yi, v, s in zip(yy, iv.mean_auc_drop, iv['std']):
    ax.text(max(v + s, 0) + 0.004, yi, f'{v:.3f}'.replace('-0.000', '0.000'), va='center', fontsize=9)
ax.set_yticks(list(yy)); ax.set_yticklabels([NAMES[i] for i in iv.index]); ax.axvline(0, color='#666666', lw=0.8)
ax.xaxis.grid(True, color='#e6e6e6'); ax.set_axisbelow(True)
for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
ax.set_xlabel('Mean drop in test ROC-AUC when the input is shuffled (30 repeats; lines = ±1 SD)')
ax.set_title('Permutation importance, final model (test set)', loc='left')
ax.legend(handles=[Patch(color='#257de0', label='Trend inputs'), Patch(color='#f47230', label='Operational indicators')],
          loc='lower right', frameon=False)
plt.tight_layout(); plt.savefig(FG('permutation_importance_final.png'), dpi=300); plt.close()
print('\nFinal model:', best); print(pd.DataFrame(fr).T[['roc_auc', 'pr_auc', 'accuracy', 'precision', 'recall', 'f1']].round(3))
print('Done. Tables in results/tables, figures in results/figures.')
