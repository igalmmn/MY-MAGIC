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
LOCATION = {
    "remote_ok": "אפשר מאתר אחר",
    "partial": "חלקית",
    "on_site": "חייב להישאר",
    "unknown": "לא ברור",
}
LOCATION_ORDER = ["remote_ok", "partial", "on_site", "unknown"]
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
    location_hours: dict[str, float]  # location_fit -> weekly hours, every key of LOCATION
    location_ties: list[tuple[str, list[str]]]  # (what ties work to the site, tasks), most hours first
    site_hours: list[tuple[str, float]]  # (site, weekly hours), most first; a task serving n sites counts 1/n each

    @property
    def location_known(self) -> bool:
        return self.total_hours > 0 and self.location_hours["unknown"] < self.total_hours

    def location_share(self, fit: str) -> float:
        return 100 * self.location_hours[fit] / self.total_hours if self.total_hours else 0.0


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

    location_hours = {k: 0.0 for k in LOCATION}
    ties: dict[str, tuple[float, list[str]]] = {}
    sites: dict[str, float] = {}
    for t in tasks:
        location_hours[t.location_fit] += t.hours_per_week
        for tie in t.location_ties:
            hours, names = ties.get(tie, (0.0, []))
            ties[tie] = (hours + t.hours_per_week, names + [t.name])
        for site in t.sites:
            sites[site] = sites.get(site, 0.0) + t.hours_per_week / len(t.sites)

    return ReportView(
        profile=profile,
        task_rows=rows,
        total_hours=total,
        top_share=sum(r.share for r in rows[:3]),
        manual_transfers=[(s.name, m) for s in profile.systems for m in s.manual_transfers],
        hours_saved=sum(o.est_hours_saved_per_week or 0 for o in profile.opportunities),
        matrix=matrix,
        location_hours=location_hours,
        location_ties=[(tie, names) for tie, (_, names) in sorted(ties.items(), key=lambda kv: -kv[1][0])],
        site_hours=sorted(sites.items(), key=lambda kv: -kv[1]),
    )
