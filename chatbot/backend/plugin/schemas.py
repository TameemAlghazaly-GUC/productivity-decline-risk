from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ProductivityLabel(str, Enum):
    NO_DECLINE = "no_decline"
    DECLINE_RISK = "decline_risk"


class RecommendationItem(BaseModel):
    area: str
    description: str


class EvaluationSummary(BaseModel):
    label: ProductivityLabel
    label_human_readable: str
    confidence: Optional[float] = Field(None, description="Model probability of next-day decline (0-1).")
    explanation: str = Field(..., description="Plain-language explanation built from the model inputs.")
    weak_areas: List[str] = Field(default_factory=list, description="Focus areas triggered by fixed rules.")
    recommendations: List[RecommendationItem] = Field(
        default_factory=list, description="Predefined actions for the team lead and manager.")


class EvaluationResult(BaseModel):
    evaluation_id: str
    team_id: str
    manager_id: str
    last_record_date: str
    summary: EvaluationSummary
    raw_features: Dict[str, Any] = Field(default_factory=dict, description="Model inputs for the latest day.")
    model_output: Dict[str, Any] = Field(default_factory=dict)


class EmailNotification(BaseModel):
    to: str
    subject: str
    body: str
    html_body: Optional[str] = None


class ManagerDecision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    MODIFY = "modify"


class ManagerReviewRequest(BaseModel):
    evaluation_id: str
    manager_id: str
    decision: ManagerDecision
    modified_recommendations: Optional[List[RecommendationItem]] = Field(
        default=None, description="Required when decision == MODIFY.")
    manager_comment: Optional[str] = None


class ManagerReviewResult(BaseModel):
    evaluation_id: str
    manager_id: str
    final_recommendations: List[RecommendationItem]
    decision: ManagerDecision
    manager_comment: Optional[str] = None


class TeamFeedbackReason(str, Enum):
    WORKLOAD_PRESSURE = "workload_pressure"
    STAFF_SHORTAGE = "staff_shortage"
    MACHINE_OR_MATERIAL_ISSUES = "machine_or_material_issues"
    STYLE_CHANGEOVER = "style_changeover"
    INSUFFICIENT_TRAINING = "insufficient_training"
    OTHER = "other"


class TeamFeedbackRequest(BaseModel):
    evaluation_id: str
    team_id: str
    primary_reason: TeamFeedbackReason
    free_text_explanation: Optional[str] = Field(default=None, description="Optional explanation from the team lead.")


class TeamFeedbackRecord(BaseModel):
    evaluation_id: str
    team_id: str
    primary_reason: TeamFeedbackReason
    free_text_explanation: Optional[str] = None


class CsvTeamEvaluationResult(BaseModel):
    team_id: str
    last_record_date: Optional[str] = None
    records_received: int = 0
    actual_productivity: Optional[float] = None
    baseline: Optional[float] = None
    will_decline: Optional[bool] = None
    decline_probability: Optional[float] = None
    focus_areas: List[str] = Field(default_factory=list)
    recommended_actions: List[str] = Field(default_factory=list)
    status: str = Field(..., description="success or error")
    error: Optional[str] = None


class CsvBatchEvaluationResponse(BaseModel):
    job_id: str
    total_rows: int
    teams_evaluated: int
    teams_failed: int
    teams: List[CsvTeamEvaluationResult] = Field(default_factory=list)
    download_url: str
