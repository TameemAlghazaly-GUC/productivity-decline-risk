from __future__ import annotations

import os
import sys
from functools import lru_cache
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

# Reuse the exact feature code of the analysis (src/pipeline.py) so the chatbot and the paper agree.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
import pipeline as P  # noqa: E402

from .schemas import ProductivityLabel  # noqa: E402

DEFAULT_MODEL_PATH = os.path.join(_ROOT, 'chatbot', 'model', 'final_model.joblib')
RECORD_COLUMNS = ['date', 'department', 'team', 'targeted_productivity', 'actual_productivity', 'smv', 'wip',
                  'over_time', 'incentive', 'idle_time', 'idle_men', 'no_of_style_change', 'no_of_workers']


class TeamRiskPipeline:
    """
    Turns a team's recent daily records into the final model's inputs and predicts the risk that
    the team's productivity at its NEXT working day falls more than 0.05 below its 30-day baseline.
    """

    def __init__(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found at '{model_path}'. Run: python chatbot/backend/train_chatbot_model.py")
        bundle = joblib.load(model_path)
        self.model = bundle['model']
        self.scaling = bundle['scaling']
        self.features: List[str] = bundle['features']
        self.thresholds: Dict[str, float] = bundle['thresholds']
        self.decision_threshold: float = bundle['decision_threshold']

    @staticmethod
    def _clean(records: pd.DataFrame) -> pd.DataFrame:
        d = records.copy()
        d['department'] = d['department'].astype(str).str.strip().str.lower().replace({'sweing': 'sewing'})
        d['date'] = pd.to_datetime(d['date'], errors='coerce', format='mixed')
        d = d.dropna(subset=['date'])
        for c in RECORD_COLUMNS[2:]:
            d[c] = pd.to_numeric(d[c], errors='coerce')
        d['series'] = d['department'] + '_' + d['team'].astype('Int64').astype(str)
        return d.sort_values(['series', 'date']).reset_index(drop=True)

    def predict_teams(self, records: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        One result per team (department + team), based on that team's most recent record.
        A team needs at least 5 earlier records within the previous 30 days to have a baseline.
        """
        d = P.add_target(self._clean(records))
        latest = d.groupby('series', sort=True).tail(1).copy()
        latest['today_flag'] = latest['decline']
        X = P.add_revised_features(latest, self.scaling)
        results = []
        for _, row in X.iterrows():
            base = {'team_id': row['series'], 'department': row['department'], 'team': int(row['team']),
                    'last_record_date': row['date'].date().isoformat(),
                    'records_received': int((d.series == row['series']).sum())}
            if pd.isna(row['baseline']):
                base['error'] = ('Not enough history: at least 5 earlier daily records within the previous '
                                 '30 days are needed to compute the team baseline.')
                results.append(base)
                continue
            x = row[self.features].to_frame().T.astype(float)
            proba = float(self.model.predict_proba(x)[0][1])
            base.update({
                'label': ProductivityLabel.DECLINE_RISK if proba >= self.decision_threshold else ProductivityLabel.NO_DECLINE,
                'proba_decline': proba,
                'features': {f: (None if pd.isna(row[f]) else float(row[f])) for f in self.features},
                'actual_productivity': float(row['actual_productivity']),
                'targeted_productivity': float(row['targeted_productivity']),
            })
            results.append(base)
        return results


@lru_cache(maxsize=1)
def get_model_pipeline(model_path: str | None = None) -> TeamRiskPipeline:
    return TeamRiskPipeline(model_path or os.getenv('PRODUCTIVITY_MODEL_PATH') or DEFAULT_MODEL_PATH)
