from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Dict, Optional

from .schemas import EvaluationResult, ManagerDecision, ManagerReviewResult, RecommendationItem, TeamFeedbackRecord


@dataclass
class EvaluationRecord:
    evaluation: EvaluationResult
    manager_review: Optional[ManagerReviewResult] = None
    team_feedback: Optional[TeamFeedbackRecord] = None


class InMemoryEvaluationRepository:
    """In-memory store for demonstrations; a host system can replace it with a database."""

    def __init__(self) -> None:
        self._store: Dict[str, EvaluationRecord] = {}

    def generate_id(self) -> str:
        return str(uuid.uuid4())

    def create_evaluation(self, evaluation: EvaluationResult) -> EvaluationResult:
        self._store[evaluation.evaluation_id] = EvaluationRecord(evaluation=evaluation)
        return evaluation

    def get_evaluation(self, evaluation_id: str) -> Optional[EvaluationRecord]:
        return self._store.get(evaluation_id)

    def save_manager_review(self, evaluation_id: str, manager_id: str, final_recommendations: list[RecommendationItem],
                            decision: ManagerDecision, manager_comment: str | None = None) -> ManagerReviewResult:
        record = self._store[evaluation_id]
        review = ManagerReviewResult(evaluation_id=evaluation_id, manager_id=manager_id,
                                     final_recommendations=final_recommendations, decision=decision,
                                     manager_comment=manager_comment)
        record.manager_review = review
        return review

    def save_team_feedback(self, feedback: TeamFeedbackRecord) -> TeamFeedbackRecord:
        self._store[feedback.evaluation_id].team_feedback = feedback
        return feedback
