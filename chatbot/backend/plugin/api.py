from __future__ import annotations

import io
import uuid
from html import escape
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .chatbot_logic import build_evaluation_summary
from .email_service import EmailSender, default_email_sender
from .model_pipeline import RECORD_COLUMNS, get_model_pipeline
from .repository import InMemoryEvaluationRepository
from .schemas import (CsvBatchEvaluationResponse, CsvTeamEvaluationResult, EmailNotification, EvaluationResult,
                      ManagerDecision, ManagerReviewRequest, TeamFeedbackRecord, TeamFeedbackRequest)

app = FastAPI(
    title="Proactive Productivity Monitoring Chatbot",
    description="Rule-based decision-support assistant that flags production teams at risk of a productivity "
                "decline at their next working day and proposes predefined actions for managers to review.",
    version="2.0.0",
)
app.add_middleware(CORSMiddleware,
                   allow_origins=["http://127.0.0.1:5173", "http://localhost:5173",
                                  "http://127.0.0.1:4173", "http://localhost:4173"],
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

_repo = InMemoryEvaluationRepository()
_email_sender: EmailSender = default_email_sender()
_csv_output_dir = Path(__file__).resolve().parent.parent / "tmp_csv_outputs"
_csv_output_dir.mkdir(parents=True, exist_ok=True)
CONTACT_COLUMNS = ['manager_id', 'manager_email', 'team_email']


def get_repo() -> InMemoryEvaluationRepository:
    return _repo


def get_email_sender() -> EmailSender:
    return _email_sender


def _evaluate_records(records: pd.DataFrame, repo: InMemoryEvaluationRepository, email_sender: EmailSender):
    """Evaluate every team in `records` (its latest day) and notify the team lead and the manager."""
    pipeline = get_model_pipeline()
    contacts = records.copy()
    contacts['_series'] = (contacts['department'].astype(str).str.strip().str.lower().replace({'sweing': 'sewing'})
                           + '_' + pd.to_numeric(contacts['team'], errors='coerce').astype('Int64').astype(str))
    contacts = contacts.groupby('_series').tail(1).set_index('_series')
    out = []
    for r in pipeline.predict_teams(records):
        c = contacts.loc[r['team_id']] if r['team_id'] in contacts.index else {}
        if 'error' in r:
            out.append((r, None))
            continue
        summary = build_evaluation_summary(r['label'], r['proba_decline'], r['features'], pipeline.thresholds,
                                           r['actual_productivity'], r['targeted_productivity'])
        evaluation = EvaluationResult(
            evaluation_id=repo.generate_id(), team_id=r['team_id'], manager_id=str(c.get('manager_id', '')),
            last_record_date=r['last_record_date'], summary=summary, raw_features=r['features'],
            model_output={'label': r['label'], 'proba_decline': r['proba_decline']})
        repo.create_evaluation(evaluation)
        emails = []
        if c.get('team_email'):
            emails.append(EmailNotification(to=str(c['team_email']), subject="Team Productivity Insight",
                                            body=_text_email(evaluation, for_manager=False),
                                            html_body=_html_email(evaluation, for_manager=False)))
        if c.get('manager_email'):
            emails.append(EmailNotification(to=str(c['manager_email']),
                                            subject="Manager Review Required: Team Productivity Insight",
                                            body=_text_email(evaluation, for_manager=True),
                                            html_body=_html_email(evaluation, for_manager=True)))
        email_sender.send_bulk(emails)
        out.append((r, evaluation))
    return out


@app.post("/evaluate/csv", response_model=CsvBatchEvaluationResponse,
          summary="Evaluate teams from a CSV of recent daily team records")
async def evaluate_teams_csv(file: UploadFile = File(...), repo: InMemoryEvaluationRepository = Depends(get_repo),
                             email_sender: EmailSender = Depends(get_email_sender)) -> CsvBatchEvaluationResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Please upload a CSV file.")
    try:
        records = pd.read_csv(io.StringIO((await file.read()).decode("utf-8-sig")))
    except Exception as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Could not read the CSV: {exc}") from exc
    if records.empty:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "CSV is empty.")
    missing = set(RECORD_COLUMNS + CONTACT_COLUMNS) - set(records.columns)
    if missing:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"CSV missing required columns: {', '.join(sorted(missing))}")

    results = _evaluate_records(records, repo, email_sender)
    teams: List[CsvTeamEvaluationResult] = []
    rows_out: List[Dict[str, Any]] = []
    for r, ev in results:
        if ev is None:
            item = CsvTeamEvaluationResult(team_id=r['team_id'], last_record_date=r['last_record_date'],
                                           records_received=r['records_received'], status='error', error=r['error'])
        else:
            s = ev.summary
            item = CsvTeamEvaluationResult(
                team_id=r['team_id'], last_record_date=r['last_record_date'], records_received=r['records_received'],
                actual_productivity=r['actual_productivity'], baseline=r['features']['baseline'],
                will_decline=s.label.value == 'decline_risk', decline_probability=s.confidence,
                focus_areas=s.weak_areas, recommended_actions=[x.description for x in s.recommendations],
                status='success')
        teams.append(item)
        rows_out.append({**item.model_dump(exclude={'focus_areas', 'recommended_actions'}),
                         'focus_areas': ' ; '.join(item.focus_areas),
                         'recommended_actions': ' ; '.join(item.recommended_actions)})
    # Highest-risk teams first; teams that could not be evaluated last
    order = sorted(range(len(teams)), key=lambda i: (teams[i].status != 'success', -(teams[i].decline_probability or 0)))
    teams = [teams[i] for i in order]; rows_out = [rows_out[i] for i in order]
    job_id = str(uuid.uuid4())
    pd.DataFrame(rows_out).to_csv(_csv_output_dir / f"{job_id}.csv", index=False)
    ok = sum(t.status == 'success' for t in teams)
    return CsvBatchEvaluationResponse(job_id=job_id, total_rows=len(records), teams_evaluated=ok,
                                      teams_failed=len(teams) - ok, teams=teams,
                                      download_url=f"/evaluate/csv/{job_id}/download")


@app.get("/evaluate/csv/{job_id}/download", summary="Download the team results as CSV")
def download_evaluated_csv(job_id: str) -> FileResponse:
    path = _csv_output_dir / f"{job_id}.csv"
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "CSV result not found for this job id.")
    return FileResponse(path=path, media_type="text/csv", filename=f"team_risk_{job_id}.csv")


@app.post("/manager/review", summary="Manager approves, modifies or rejects the proposed actions")
def submit_manager_review(request: ManagerReviewRequest, repo: InMemoryEvaluationRepository = Depends(get_repo)) -> dict:
    record = repo.get_evaluation(request.evaluation_id)
    if not record:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Evaluation not found.")
    if request.decision == ManagerDecision.MODIFY and not request.modified_recommendations:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "modified_recommendations is required when decision is 'modify'.")
    final = (request.modified_recommendations if request.decision == ManagerDecision.MODIFY
             else [] if request.decision == ManagerDecision.REJECT else list(record.evaluation.summary.recommendations))
    review = repo.save_manager_review(request.evaluation_id, request.manager_id, final, request.decision,
                                      request.manager_comment)
    return {"status": "ok", "review": review.model_dump()}


@app.post("/team/feedback", summary="Team lead explains the context behind a flagged decline")
def submit_team_feedback(request: TeamFeedbackRequest, repo: InMemoryEvaluationRepository = Depends(get_repo)) -> dict:
    if not repo.get_evaluation(request.evaluation_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Evaluation not found.")
    fb = repo.save_team_feedback(TeamFeedbackRecord(**request.model_dump()))
    return {"status": "ok", "feedback": fb.model_dump()}


@app.get("/evaluations/{evaluation_id}", summary="Full evaluation trace for auditing")
def get_evaluation_trace(evaluation_id: str, repo: InMemoryEvaluationRepository = Depends(get_repo)) -> dict:
    record = repo.get_evaluation(evaluation_id)
    if not record:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Evaluation not found.")
    return {"evaluation": record.evaluation.model_dump(),
            "manager_review": record.manager_review.model_dump() if record.manager_review else None,
            "team_feedback": record.team_feedback.model_dump() if record.team_feedback else None}


# --- Notification content -------------------------------------------------------------------------------

def _text_email(ev: EvaluationResult, for_manager: bool) -> str:
    s = ev.summary
    lines = [f"Team: {ev.team_id}", f"Latest record: {ev.last_record_date}", "",
             f"Result: {s.label_human_readable}", f"Probability of decline: {s.confidence:.2f}", "", s.explanation, ""]
    if s.weak_areas:
        lines += ["Focus areas:"] + [f"- {a}" for a in s.weak_areas] + [""]
    lines += ["Proposed actions:" if for_manager else "Suggested actions:"]
    lines += [f"- {r.description}" for r in s.recommendations] + [""]
    lines.append("Please approve, modify or reject these actions in the manager workflow." if for_manager else
                 "These insights are decision support; your manager will confirm any actions with you.")
    return "\n".join(lines)


def _html_email(ev: EvaluationResult, for_manager: bool) -> str:
    s = ev.summary
    cards = "".join(
        f'<div style="background:#f8fafc;border:1px solid #e5e7eb;border-radius:12px;padding:12px 14px;">'
        f'<div style="font-size:12px;color:#64748b;text-transform:uppercase;">{escape(k)}</div>'
        f'<div style="margin-top:6px;font-size:16px;font-weight:600;color:#0f172a;">{escape(v)}</div></div>'
        for k, v in [("Team", ev.team_id), ("Result", s.label_human_readable),
                     ("Probability of decline", f"{s.confidence:.2f}")])
    li = lambda items: "".join(f'<li style="margin:0 0 8px;">{escape(i)}</li>' for i in items) or "<li>None</li>"
    title = "Manager Review Required" if for_manager else "Team Productivity Insight"
    return f"""<html><body style="font-family:'Segoe UI',Arial,sans-serif;color:#1f2937;background:#eef2ff;margin:0;">
<div style="max-width:760px;margin:24px auto;padding:0 14px;">
<div style="background:linear-gradient(135deg,#0f766e,#0ea5e9);border-radius:16px 16px 0 0;padding:22px 26px;color:#fff;">
<div style="font-size:12px;text-transform:uppercase;opacity:.9;">AI Productivity Monitor</div>
<h1 style="margin:8px 0 0;font-size:22px;">{escape(title)}</h1></div>
<div style="background:#fff;border-radius:0 0 16px 16px;padding:22px 26px;border:1px solid #dbeafe;border-top:none;">
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin-bottom:16px;">{cards}</div>
<p style="font-size:14px;line-height:1.6;">{escape(s.explanation)}</p>
<h3 style="font-size:16px;">Focus areas</h3><ul>{li(s.weak_areas)}</ul>
<h3 style="font-size:16px;">{'Proposed' if for_manager else 'Suggested'} actions</h3><ol>{li([r.description for r in s.recommendations])}</ol>
</div></div></body></html>"""
