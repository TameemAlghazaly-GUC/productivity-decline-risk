"""
Save the final model for the chatbot.

Trains the final model exactly as in run_all.py (Random Forest, revised 8 features + 3 trend inputs,
training period only) and stores it together with the training-period scaling statistics and the
thresholds used by the rule-based recommendation layer.

Usage (from the repository root):  python chatbot/backend/train_chatbot_model.py
"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import joblib
import numpy as np
import pipeline as P

df = P.add_target(P.load_clean(os.path.join(ROOT, 'data', 'garments_worker_productivity.csv')))
pts = P.build_prediction_points(df)
CUT = P.cutoff_date(df)
X = P.featurize(pts, df, CUT)
train = X[X.next_date <= CUT]

model = P.MODELS['Random Forest']().fit(train[P.FINAL_FEATURES], train.y)
stx = P.fit_minmax(P.add_helpers(df[df.date <= CUT]), P.REV_MM)

# Thresholds for the rule-based focus areas, taken from the training period
thresholds = {
    'workload_index_high': float(np.percentile(train.workload_index, 75)),
    'incentive_idle_index_low': float(np.percentile(train.incentive_idle_index, 25)),
    'working_conditions_index_low': float(np.percentile(train.working_conditions_index, 25)),
    'headcount_shortfall_high': 0.05,      # at least 5% fewer workers than the team's usual headcount
    'gap_decline': -P.THRESH,              # already more than 0.05 below the team baseline today
}
bundle = {'model': model, 'scaling': stx, 'features': P.FINAL_FEATURES, 'thresholds': thresholds,
          'decision_threshold': 0.5, 'trained_until': str(np.datetime_as_string(CUT, unit='D'))}
out = os.path.join(ROOT, 'chatbot', 'model', 'final_model.joblib')
joblib.dump(bundle, out)
print('Saved', out)
print('Thresholds:', {k: round(v, 3) for k, v in thresholds.items()})
