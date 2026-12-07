# Productivity-monitoring chatbot (prototype)

Decision-support prototype built on the final model. A manager uploads a CSV of recent daily team records; for each production team the chatbot estimates the risk that the team's productivity at its **next working day** falls more than 0.05 below its 30-day baseline, shows the focus areas behind the signal, and proposes actions for the manager to approve, modify or reject.

![Results](screenshots/fig09_results_top.png)

## How it works

```
React interface (ui/)  →  FastAPI backend (backend/plugin/api.py)
                           →  feature construction from ../src/pipeline.py (same code as the analysis)
                           →  final Random Forest (model/final_model.joblib)
                           →  rule-based decision-support layer (backend/plugin/chatbot_logic.py)
                           →  results table, downloadable CSV, notifications to team lead and manager
```

- **Same model and features as the paper.** The backend imports the analysis code in `../src/pipeline.py` and uses the final Random Forest trained on the training period (`backend/train_chatbot_model.py`). For the same team and day it returns exactly the same probability as the analysis.
- **Team level.** Each department-team (e.g. `sewing_2`) is one unit. The chatbot evaluates each team's most recent day and needs at least five earlier records within the previous 30 days to compute the baseline.
- **No language model.** All text is predefined. Each focus area is triggered by a fixed rule on one model input, and each focus area maps to one predefined action, so every output can be traced to the data and the model's prediction:

| Focus area | Rule (latest day) | Proposed action |
|---|---|---|
| Productivity already below the team's recent level | `gap` < −0.05 | Review today's output with the team lead to identify what changed |
| Below today's productivity target | `planned_to_done` < 1 | Check whether the target was realistic; agree a plan for the next shift |
| Fewer workers than the team's usual headcount | `headcount_shortfall` ≥ 0.05 | Confirm tomorrow's staffing; arrange cover or adjust the line plan |
| High overtime and workload | `workload_index` > 75th percentile of training period | Review overtime and rebalance work across teams |
| Style changeovers | `task_switching` > 0 | Plan the next changeover in advance |
| Production stoppages (idle time) | `utilization` < 1 | Follow up the causes of idle time with maintenance and planning |
| Low incentive relative to other teams | `incentive_idle_index` < 25th percentile of training period | Discuss recognition and incentive arrangements |

  When a team is flagged, a check-in with the team lead is always added; the final decision stays with the manager. When a team is not flagged, the chatbot recommends continued monitoring only.
- **Human in the loop.** `POST /manager/review` lets the manager approve, modify or reject the proposed actions; `POST /team/feedback` lets the team lead record the context behind a flagged decline (e.g. staff shortage, machine or material issues, style changeover).
- **Notifications.** By default notifications are printed to the console. Real email is used only when SMTP settings are provided as environment variables (`SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM_EMAIL`, `SMTP_FROM_NAME`, `SMTP_STARTTLS`); no credentials are stored in the code.

## Running it

From the repository root:

```bash
pip install -r requirements.txt
python chatbot/backend/train_chatbot_model.py          # optional: recreates model/final_model.joblib

cd chatbot/backend && uvicorn plugin.api:app --port 8000      # backend; API docs at http://127.0.0.1:8000/docs
cd chatbot/ui && npm install && npm run dev                    # interface at http://127.0.0.1:5173
```

Attach `sample_data/team_records_demo.csv` and click **Evaluate teams**. The sample contains the original records of six teams from 1 February to 4 March 2015 (dates in the held-out test period), with invented contact addresses.

## Input format

One row per team per working day, with the original dataset columns (`date, department, team, targeted_productivity, actual_productivity, smv, wip, over_time, incentive, idle_time, idle_men, no_of_style_change, no_of_workers`) plus `manager_id`, `manager_email` and `team_email` (team lead or team mailbox) for notifications.

## Screenshots

Taken from the running prototype with `sample_data/team_records_demo.csv`. The emails were actually sent by the backend to a local test mail server (`SMTP_HOST=127.0.0.1`, `SMTP_STARTTLS=false`) and are shown as received.

| File | Shows |
|---|---|
| `screenshots/fig08_upload_and_processing.png` | CSV attached and the batch being processed |
| `screenshots/fig09_results_top.png` | Results: summary and the highest-risk team |
| `screenshots/fig10_results_middle.png` | Results: a team with several focus areas and actions |
| `screenshots/fig11_results_bottom_and_download.png` | Results: teams not flagged, and the download link |
| `screenshots/fig12_results_spreadsheet.png` | Downloaded results opened in a spreadsheet |
| `screenshots/fig13_results_spreadsheet_actions.png` | Close-up of the focus areas and recommended actions |
| `screenshots/fig14_email_notification_manager.png` | Notifications received, with the manager's review email |
| `screenshots/fig15_email_notification_team_lead.png` | Notification sent to the team lead |

## Limitations

The prototype has not been evaluated with users, and the effectiveness of the predefined actions has not been tested. The rules and actions are design choices informed by the interviews and the feature definitions, not validated interventions.
