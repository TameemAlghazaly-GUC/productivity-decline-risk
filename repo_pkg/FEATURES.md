# Feature dictionary

All features for a prediction made at the end of day *t* use data from day *t* or earlier. Source columns are from the original dataset.

**Notation**
- **norm(x)** = (x − min) / (max − min), with min and max taken from training-period data only (`fit_minmax` in `src/pipeline.py`).
- **available time** = 480 × `no_of_workers` + `over_time` (minutes).
- **idle person-minutes** = `idle_time` × `idle_men`.
- **usual workers** = median `no_of_workers` of the same department-team over the previous 30 calendar days, excluding day *t*, with at least 3 observations.

## Revised operational indicators (used in the final model)

| Feature | Formula | Source columns | What it captures / does not capture |
|---|---|---|---|
| `planned_to_done` | `actual_productivity` / `targeted_productivity`, clipped to [0, 2] | actual_productivity, targeted_productivity | Attainment of the day's target. Unchanged from the original. |
| `headcount_shortfall` | 1 − `no_of_workers` / usual workers, clipped to [−1, 1]; 0 when usual workers is unavailable | no_of_workers | Fewer workers than the team's normal level. Closest available proxy for absence; it cannot distinguish absence from planned reallocation. |
| `utilization` | 1 − idle person-minutes / available time, clipped to [0, 1] | idle_time, idle_men, no_of_workers, over_time | Share of available time not lost to production stoppages. Equal to 1 in about 98% of records, because stoppages are rare. |
| `active_hours_per_worker` | (available time − idle person-minutes) / 60 / `no_of_workers` | idle_time, idle_men, no_of_workers, over_time | Working hours per worker; mainly reflects overtime per worker. |
| `task_switching` | norm(`no_of_style_change`) | no_of_style_change | Product style changes. Zero in about 87% of records. Unchanged from the original. |
| `incentive_idle_index` | 0.5 · norm(`incentive` / `no_of_workers`) + 0.5 · (1 − norm(idle person-minutes)) | incentive, no_of_workers, idle_time, idle_men | Incentive per worker and absence of stoppages. Not a measure of engagement. |
| `workload_index` | 0.5 · norm(`over_time` / `no_of_workers`) + 0.5 · norm(`no_of_style_change`) | over_time, no_of_workers, no_of_style_change | Overtime per worker and disruption. Not a measure of burnout. |
| `working_conditions_index` | [norm(`incentive` / `no_of_workers`) + (1 − norm(`no_of_style_change`)) + (1 − norm(idle person-minutes))] / 3 | incentive, no_of_workers, no_of_style_change, idle_time, idle_men | Incentive, stability and absence of stoppages. Not a measure of job satisfaction. |

Composite indices use equal weights because no source supports specific weights.

## Trend inputs (used in the final model)

| Feature | Formula | What it captures |
|---|---|---|
| `gap` | `actual_productivity` − baseline, on day *t* | How far the team is from its usual level today |
| `baseline` | Mean `actual_productivity` of the same department-team over the previous 30 calendar days, excluding day *t* (at least 5 observations) | The team's usual level |
| `today_flag` | 1 if `gap` < −0.05 on day *t*, else 0 | Whether the team is already in a decline today |

## Original features (originally submitted analysis; kept for comparison)

| Original feature | Formula | Revised as | Reason for the revision |
|---|---|---|---|
| `planned_to_done_ratio` | actual / target, clipped to [0, 2] | `planned_to_done` (unchanged) | Leaky only with a same-day label; valid for next-day prediction |
| `absenteeism_rate` | `idle_time` / (`smv` × `no_of_workers`), clipped to [0, 1] | `headcount_shortfall` | Idle time measures stoppage, not absence; SMV × workers is not scheduled time; constant in 98.5% of records |
| `output_quality_rate` | 1 − norm(`idle_time`) | Removed | The dataset has no quality data; duplicates idle time (constant in 98.3% of records) |
| `employee_utilization_rate` | (available − `idle_time`) / available | `utilization` | Ignored how many workers were idle |
| `active_work_time_hours` | (available − `idle_time`) / 60 / `no_of_workers` | `active_hours_per_worker` | Same correction as utilization |
| `task_switching_frequency` | norm(`no_of_style_change`) | `task_switching` (unchanged) | – |
| `engagement_score` | 0.5 · norm(`actual_productivity`) + 0.3 · (1 − norm(`idle_time`)) + 0.2 · norm(`incentive`) | `incentive_idle_index` | Contained actual productivity (correlation 0.99, the main source of leakage); weights unsupported |
| `burnout_score` | 0.5 · norm(`over_time`) + 0.3 · norm(`idle_time`) + 0.2 · norm(`no_of_style_change`) | `workload_index` | Idle time is not fatigue; total overtime mostly reflects team size; weights unsupported |
| `job_satisfaction_score` | 0.4 · norm(`actual_productivity`) + 0.3 · norm(`incentive`) + 0.2 · (1 − norm(`idle_time`)) + 0.1 · (1 − norm(`no_of_style_change`)) | `working_conditions_index` | Contained actual productivity (correlation 0.95); weights unsupported |

In the original analysis, norm() was fitted on the full dataset before the train/test split. In this repository it is fitted on training-period data only, for both the original and the revised features.

## Other variables (versions V5, V8 and V9 only)

- `next_targeted_productivity`, `next_no_of_workers`: the next observation's planned target and headcount. These are valid inputs only if they are fixed before the day starts.
- V9 also uses raw day-*t* columns (`actual_productivity`, `over_time`, `incentive`, `idle_time`, `no_of_style_change`, `wip`), productivity lags, 5-day productivity volatility, and other next-day plan columns (`src/pipeline.py`, `EXTENDED_EXTRA`).
