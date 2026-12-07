"""
Rule-based decision-support layer. No language model is used: every focus area is triggered by a
fixed rule on one model input, and every recommendation is a predefined text. All output is therefore
derived directly from the model's inputs and prediction.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from .schemas import EvaluationSummary, ProductivityLabel, RecommendationItem

# (focus-area label, recommendation area, recommendation text)
RULES: Dict[str, Tuple[str, str, str]] = {
    'below_baseline': (
        "Productivity already below the team's recent level",
        'review_recent_output',
        "Review today's output with the team lead to identify what changed compared with the team's "
        "usual level (e.g. product mix, machine issues, absences) before the next shift."),
    'below_target': (
        "Below today's productivity target",
        'target_review',
        "Check whether today's target was realistic for the current product and team size, and agree "
        "on a target and plan for the next shift with the team lead."),
    'headcount_shortfall': (
        "Fewer workers than the team's usual headcount",
        'staffing_cover',
        "Confirm tomorrow's staffing with the team lead and arrange cover or adjust the line plan if "
        "the team will again be below its usual headcount."),
    'high_workload': (
        'High overtime and workload',
        'workload_balance',
        "Review overtime for this team over recent days and rebalance work across teams where "
        "possible to avoid sustained fatigue."),
    'style_changeover': (
        'Style changeovers',
        'changeover_planning',
        "Plan the next style changeover in advance (materials, machine setup, short briefing) to "
        "shorten the time the team needs to return to normal output."),
    'stoppages': (
        'Production stoppages (idle time)',
        'stoppage_follow_up',
        "Follow up on the causes of today's idle time (machines, materials, power) with maintenance "
        "and planning, and confirm they are resolved before the next shift."),
    'low_incentive': (
        'Low incentive relative to other teams',
        'recognition_and_incentives',
        "Discuss with the team lead whether recognition or incentive arrangements for this team are "
        "in line with comparable teams."),
}
ALWAYS_ON_RISK = RecommendationItem(
    area='team_check_in',
    description="Hold a short check-in with the team lead to discuss the signal and agree on one or two "
                "concrete actions for the next shift. The final decision remains with the manager.")
NO_RISK_ACTIONS = [
    RecommendationItem(area='continue_monitoring',
                       description="No action needed. Continue monitoring the team's daily indicators."),
]


def infer_focus_areas(features: Dict[str, float], t: Dict[str, float]) -> List[str]:
    f = lambda k, default=0.0: default if features.get(k) is None else features[k]
    keys = []
    if f('gap') < t['gap_decline']:
        keys.append('below_baseline')
    if f('planned_to_done', 1.0) < 1.0:
        keys.append('below_target')
    if f('headcount_shortfall') >= t['headcount_shortfall_high']:
        keys.append('headcount_shortfall')
    if f('workload_index') > t['workload_index_high']:
        keys.append('high_workload')
    if f('task_switching') > 0:
        keys.append('style_changeover')
    if f('utilization', 1.0) < 1.0:
        keys.append('stoppages')
    if f('incentive_idle_index', 1.0) < t['incentive_idle_index_low']:
        keys.append('low_incentive')
    return keys


def build_evaluation_summary(label: ProductivityLabel, proba_decline: float, features: Dict[str, float],
                             thresholds: Dict[str, float], actual: float, target: float) -> EvaluationSummary:
    keys = infer_focus_areas(features, thresholds)
    focus = [RULES[k][0] for k in keys]
    baseline = features.get('baseline')
    level = (f"Today's productivity was {actual:.2f} against a target of {target:.2f} and a 30-day team "
             f"baseline of {baseline:.2f}.")
    if label == ProductivityLabel.DECLINE_RISK:
        label_text = 'Elevated risk of productivity decline at the next working day'
        recs = [RecommendationItem(area=RULES[k][1], description=RULES[k][2]) for k in keys] + [ALWAYS_ON_RISK]
        explanation = (f"{level} The model estimates a {proba_decline:.0%} probability that the team's productivity "
                       "at its next working day will be more than 0.05 below its baseline. This is a signal to "
                       "support the manager's judgement, not a conclusion about the team's performance.")
    else:
        label_text = 'No productivity decline expected at the next working day'
        recs = list(NO_RISK_ACTIONS)
        explanation = (f"{level} The model estimates a {proba_decline:.0%} probability of a decline at the next "
                       "working day, which is below the alert threshold. Regular monitoring remains important.")
    return EvaluationSummary(label=label, label_human_readable=label_text, confidence=proba_decline,
                             explanation=explanation, weak_areas=focus, recommendations=recs)
