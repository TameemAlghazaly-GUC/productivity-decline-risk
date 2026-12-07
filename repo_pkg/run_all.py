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
keep = (['series', 'department', 'team', 'date', 'next_date', 'split', 'y'] + P.ORIGINAL_9 + P.REVISED_8 +
        ['gap', 'baseline', 'today_flag', 'next_targeted_productivity', 'next_no_of_workers'])
X[keep].sort_values(['series', 'date']).to_csv(os.path.join(ROOT, 'data', 'engineered_dataset.csv'), index=False)

# ---------------------------------------------------------------- versions compared
VERSIONS = {
    'V1 Original 9 features': P.ORIGINAL_9,
    'V2 Original 9 + trend inputs': P.ORIGINAL_9 + P.TREND_3,
    'V3 Original 9 + trend + previous-day values of the 9': P.ORIGINAL_9 + P.TREND_3 + [c + '_lag1' for c in P.ORIGINAL_9],
    'V4 Original 9 + trend + 3-day means of the 9': P.ORIGINAL_9 + P.TREND_3 + [c + '_mean3' for c in P.ORIGINAL_9],
    'V5 Original 9 + trend + next-day plan': P.ORIGINAL_9 + P.TREND_3 + P.NEXT_PLAN,
    'V6 Revised 8 features': P.REVISED_8,
    'V7 Revised 8 + trend inputs (FINAL)': P.REVISED_8 + P.TREND_3,
    'V8 Revised 8 + trend + next-day plan': P.REVISED_8 + P.TREND_3 + P.NEXT_PLAN,
    'V9 Extended set (original 9 + raw, history and plan variables)': P.ORIGINAL_9 + P.EXTENDED_EXTRA,
}
FINAL = 'V7 Revised 8 + trend inputs (FINAL)'
rows, cv_rows, scores = [], [], {}
for name, feats in VERSIONS.items():
    cvs = {mn: P.forward_chaining_cv(pts, df, CUT, feats, mk) for mn, mk in P.MODELS.items()}
    for mn, (mu, sd) in cvs.items():
        cv_rows.append(dict(version=name, model=mn, cv_roc_auc_mean=mu, cv_roc_auc_std=sd))
    best = max(cvs, key=lambda k: cvs[k][0])                      # chosen on training data only
    s = P.MODELS[best]().fit(train[feats], train.y).predict_proba(test[feats])[:, 1]
    scores[name] = (best, s)
    r = P.metrics(yt, s); lo, hi = P.bootstrap_ci(yt, s)
    g1 = P.paired_gain(yt, s, persist, roc_auc_score); g2 = P.paired_gain(yt, s, persist, average_precision_score)
    rows.append(dict(version=name, n_features=len(feats), model_chosen_by_cv=best, cv_roc_auc=cvs[best][0], **r,
                     roc_auc_ci=f'{lo:.3f}-{hi:.3f}',
                     roc_auc_gain_vs_persistence=f'{g1[0]:+.3f} [{g1[1]:+.3f}, {g1[2]:+.3f}]',
                     pr_auc_gain_vs_persistence=f'{g2[0]:+.3f} [{g2[1]:+.3f}, {g2[2]:+.3f}]'))
    print(f'{name:66s} {best:20s} test AUC {r["roc_auc"]:.3f}  PR {r["pr_auc"]:.3f}')
versions = pd.DataFrame(rows).set_index('version'); versions.to_csv(T('versions_compared.csv'))
pd.DataFrame(cv_rows).to_csv(T('model_selection_cv.csv'), index=False)

# ---------------------------------------------------------------- final model and baselines
best, s_final = scores[FINAL]
base = {'Majority class (always no decline)': np.zeros(len(yt)),
        'Persistence (tomorrow = today)': persist,
        'Planned-to-done rule (lower ratio = higher risk)': -test.planned_to_done.values,
        'Missed-target rule (planned-to-done < 1)': (test.planned_to_done.values < 1).astype(int)}
fr = {f'FINAL: {best}, revised 8 + trend inputs': P.metrics(yt, s_final)}
lo, hi = P.bootstrap_ci(yt, s_final); fr[list(fr)[0]]['roc_auc_ci'] = f'{lo:.3f}-{hi:.3f}'
for k, v in base.items():
    fr[k] = P.metrics(yt, v)
    if k.startswith('Planned-to-done rule'):          # a ranking score, not a yes/no rule
        for c in ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1', 'TN', 'FP', 'FN', 'TP']:
            fr[k][c] = np.nan
pd.DataFrame(fr).T.to_csv(T('final_results_and_baselines.csv'))

pi = permutation_importance(P.MODELS[best]().fit(train[VERSIONS[FINAL]], train.y), test[VERSIONS[FINAL]], yt,
                            scoring='roc_auc', n_repeats=30, random_state=P.SEED)
imp = pd.DataFrame({'mean_auc_drop': pi.importances_mean, 'std': pi.importances_std},
                   index=VERSIONS[FINAL]).sort_values('mean_auc_drop', ascending=False)
imp.to_csv(T('permutation_importance_final.csv'))

# ---------------------------------------------------------------- label-threshold sensitivity (final setup)
sens = []
for t in [0.02, 0.05, 0.10]:
    d2 = P.add_target(P.load_clean(os.path.join(ROOT, 'data', 'garments_worker_productivity.csv')), thresh=t)
    p2 = P.build_prediction_points(d2); X2 = P.featurize(p2, d2, CUT)
    tr2, te2 = X2[X2.next_date <= CUT], X2[X2.next_date > CUT]
    s2 = P.MODELS[best]().fit(tr2[VERSIONS[FINAL]], tr2.y).predict_proba(te2[VERSIONS[FINAL]])[:, 1]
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
SHORT = {'V1': 'Original 9', 'V2': 'Original 9 + trend', 'V3': 'Original 9 + trend + previous day',
         'V4': 'Original 9 + trend + 3-day means', 'V5': 'Original 9 + trend + next-day plan',
         'V6': 'Revised 8', 'V7': 'Revised 8 + trend (final)', 'V8': 'Revised 8 + trend + next-day plan',
         'V9': 'Extended set'}
fig, ax = plt.subplots(figsize=(8, 5))
v = versions['roc_auc'][::-1]
ax.barh([f'{n[:2]} {SHORT[n[:2]]}' for n in v.index], v.values,
        color=['#c0504d' if 'FINAL' in n else '#7f9cc0' for n in v.index])
ax.axvline(roc_auc_score(yt, persist), ls='--', c='k', lw=1, label='Persistence baseline (0.784)')
ax.set_xlim(0.5, 0.9); ax.set_xlabel('Test ROC-AUC'); ax.set_title('Versions compared (test set, 252 predictions)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), frameon=False)
plt.tight_layout(); plt.savefig(FG('versions_roc_auc.png'), dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
imp['mean_auc_drop'][::-1].plot(kind='barh', xerr=imp['std'][::-1], ax=ax, color='#7f9cc0')
ax.set_xlabel('Mean drop in test ROC-AUC when permuted'); ax.set_title('Permutation importance, final model')
plt.tight_layout(); plt.savefig(FG('permutation_importance_final.png'), dpi=150); plt.close()
print('\nFinal model:', best); print(pd.DataFrame(fr).T[['roc_auc', 'pr_auc', 'accuracy', 'precision', 'recall', 'f1']].round(3))
print('Done. Tables in results/tables, figures in results/figures.')
