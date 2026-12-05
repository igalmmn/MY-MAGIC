"""Turns a RoleProfile into the numbers and groupings the report page shows."""

from dataclasses import dataclass

from .schema import Opportunity, RoleProfile, Task

FREQUENCY = {
    "daily": "יומי",
    "weekly": "שבועי",
    "monthly": "חודשי",
    "quarterly": "רבעוני",
    "yearly": "שנתי",
    "ad_hoc": "לפי צורך",
}
CONFIDENCE = {"high": "גבוה", "medium": "בינוני", "low": "נמוך"}
LEVEL = {"high": "גבוה", "medium": "בינוני", "low": "נמוך"}
ACTION = {
    "eliminate": "לבטל",
    "simplify": "לפשט",
    "automate": "אוטומציה",
    "ai_agent": "סוכן AI",
    "keep_human": "להשאיר אצל אדם",
}
SYSTEM_TYPE = {
    "ERP": "ERP",
    "MES": "MES",
    "WMS": "WMS",
    "CRM": "CRM",
    "spreadsheet": "גיליון",
    "email": "מייל",
    "messaging": "מסרים",
    "document": "מסמכים",
    "paper": "נייר",
    "other": "אחר",
}
STATUS = {
    "new": "טרם התחיל",
    "active": "בראיון",
    "completed": "הראיון הסתיים",
    "analyzed": "נותח",
    "in_review": "באימות",
    "validated": "אומת",
}
AUTHOR = {"ai": "Claude", "employee": "העובד/ת", "manager": "המנהל/ת"}


@dataclass
class TaskRow:
    task: Task
    share: float  # % of the reported weekly hours
    cumulative: float


@dataclass
class ReportView:
    profile: RoleProfile
    task_rows: list[TaskRow]
    total_hours: float
    top_share: float  # % of time in the top 3 tasks
    manual_transfers: list[tuple[str, str]]  # (system, transfer)
    hours_saved: float
    matrix: dict[tuple[str, str], list[Opportunity]]  # (value, effort) -> opportunities


def build_view(profile: RoleProfile) -> ReportView:
    tasks = sorted(profile.tasks, key=lambda t: t.hours_per_week, reverse=True)
    total = sum(t.hours_per_week for t in tasks)
    rows, running = [], 0.0
    for t in tasks:
        share = 100 * t.hours_per_week / total if total else 0.0
        running += share
        rows.append(TaskRow(task=t, share=share, cumulative=running))

    matrix: dict[tuple[str, str], list[Opportunity]] = {}
    for opp in profile.opportunities:
        if opp.action != "keep_human":
            matrix.setdefault((opp.value, opp.effort), []).append(opp)

    return ReportView(
        profile=profile,
        task_rows=rows,
        total_hours=total,
        top_share=sum(r.share for r in rows[:3]),
        manual_transfers=[(s.name, m) for s in profile.systems for m in s.manual_transfers],
        hours_saved=sum(o.est_hours_saved_per_week or 0 for o in profile.opportunities),
        matrix=matrix,
    )
