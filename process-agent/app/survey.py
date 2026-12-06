"""The questionnaire the employee fills in before the interview.

It collects the inventory (tasks, how often, how long, which systems) in a few minutes, so the interview can
spend its time going deep instead of listing. It adapts as it goes: the follow-up questions are built from the
first answers (each task, each system the employee picked, and a question only where an answer calls for it).
"""

from pydantic import BaseModel, Field

from .schema import Frequency

SYSTEM_CHOICES = ["ERP", "Excel", "מייל", "WhatsApp", "Teams", "MES", "WMS", "CRM", "נייר וטפסים"]
CHANNELS = {"WhatsApp", "נייר וטפסים", "מייל"}  # where work hides outside the systems: ask what goes there

# Times a week a task happens, by frequency. A work week is 5 days.
PER_WEEK = {"daily": 5, "weekly": 1, "monthly": 12 / 52, "quarterly": 4 / 52, "yearly": 1 / 52}
REPETITIVE = {"yes": "כן, כמעט תמיד אותו דבר", "mostly": "ברוב הפעמים", "no": "כל פעם שונה"}

MAX_TASKS = 20
MAX_TEXT = 1000


class SurveyError(ValueError):
    pass


class SurveyTask(BaseModel):
    name: str
    frequency: Frequency
    times_per_month: float | None = None  # only for ad_hoc
    minutes: float
    systems: list[str] = []
    frustration: int = Field(3, ge=1, le=5)
    repetitive: str = "mostly"  # yes | mostly | no

    @property
    def hours_per_week(self) -> float:
        per_week = PER_WEEK.get(self.frequency) or (self.times_per_month or 0) * 12 / 52
        return per_week * self.minutes / 60


class SurveySystem(BaseModel):
    name: str
    manual_copy: bool = False
    copy_detail: str = ""  # what is copied, from where to where
    channel_detail: str = ""  # for WhatsApp, paper, mail: what goes through it


class Survey(BaseModel):
    purpose: str = ""
    reports_to: str = ""  # the direct manager's role
    has_reports: bool = False
    reports_count: float | None = None
    reports_roles: str = ""  # roles of the people who report to the employee
    tasks: list[SurveyTask]
    systems: list[SurveySystem]
    volume: str = ""  # what sets the size of the work: customers, order lines, suppliers...
    time_waster: str = ""
    magic_wand: str = ""

    @property
    def total_hours(self) -> float:
        return sum(t.hours_per_week for t in self.tasks)

    def automation_candidates(self) -> list[SurveyTask]:
        """Repetitive, frustrating or big tasks first: where the interview should dig."""
        scored = [
            (t.hours_per_week * (2 if t.repetitive == "yes" else 1) * (1 + t.frustration / 5), t)
            for t in self.tasks
            if t.repetitive != "no"
        ]
        return [t for _, t in sorted(scored, key=lambda x: x[0], reverse=True)[:3]]


def _text(form, key: str) -> str:
    return " ".join(str(form.get(key) or "").split())[:MAX_TEXT]


def _number(form, key: str, label: str, required: bool) -> float | None:
    raw = _text(form, key)
    if not raw:
        if required:
            raise SurveyError(f"חסר מספר: {label}")
        return None
    try:
        value = float(raw)
    except ValueError as e:
        raise SurveyError(f"צריך מספר: {label}") from e
    if value < 0 or value > 10000:
        raise SurveyError(f"מספר לא סביר: {label}")
    return value


def parse_form(form) -> Survey:
    """form: a starlette FormData (several values per key, for checkboxes)."""
    systems = [s for s in form.getlist("systems") if s in SYSTEM_CHOICES]
    systems += [s.strip() for s in _text(form, "systems_other").split(",") if s.strip()]
    systems = list(dict.fromkeys(systems))

    indexes = sorted({int(k.split("-")[1]) for k in form.keys() if k.startswith("tasks-") and k.split("-")[1].isdigit()})
    tasks = []
    for i in indexes:
        name = _text(form, f"tasks-{i}-name")
        if not name:
            continue
        frequency = _text(form, f"tasks-{i}-frequency")
        if frequency not in (*PER_WEEK, "ad_hoc"):
            raise SurveyError(f"תדירות לא תקינה במשימה {name}")
        repetitive = _text(form, f"tasks-{i}-repetitive") or "mostly"
        tasks.append(
            SurveyTask(
                name=name,
                frequency=frequency,
                times_per_month=_number(form, f"tasks-{i}-times", f"כמה פעמים בחודש – {name}", frequency == "ad_hoc"),
                minutes=_number(form, f"tasks-{i}-minutes", f"דקות לפעם – {name}", True),
                systems=[s for s in form.getlist(f"tasks-{i}-systems") if s in systems],
                frustration=int(_number(form, f"tasks-{i}-frustration", f"תסכול – {name}", False) or 3),
                repetitive=repetitive if repetitive in REPETITIVE else "mostly",
            )
        )
    if not tasks:
        raise SurveyError("צריך לפחות משימה אחת")
    if len(tasks) > MAX_TASKS:
        raise SurveyError(f"עד {MAX_TASKS} משימות")

    follow = []
    for name in systems:
        key = f"sys-{systems.index(name)}"
        follow.append(
            SurveySystem(
                name=name,
                manual_copy=_text(form, f"{key}-copy") == "yes",
                copy_detail=_text(form, f"{key}-copy_detail"),
                channel_detail=_text(form, f"{key}-channel"),
            )
        )
    has_reports = _text(form, "has_reports") == "yes"
    return Survey(
        purpose=_text(form, "purpose"),
        reports_to=_text(form, "reports_to"),
        has_reports=has_reports,
        reports_count=_number(form, "reports_count", "כמה עובדים מדווחים אליך", False) if has_reports else None,
        reports_roles=_text(form, "reports_roles") if has_reports else "",
        tasks=tasks,
        systems=follow,
        volume=_text(form, "volume"),
        time_waster=_text(form, "time_waster"),
        magic_wand=_text(form, "magic_wand"),
    )


FREQ_HE = {"daily": "יומי", "weekly": "שבועי", "monthly": "חודשי", "quarterly": "רבעוני", "yearly": "שנתי", "ad_hoc": "לפי צורך"}


def to_text(s: Survey) -> str:
    """The answers as plain Hebrew, for the interviewer and the synthesizer."""
    lines = ["תשובות השאלון המקדים (דיווח עצמי של העובד/ת, לפני הראיון):"]
    if s.purpose:
        lines.append(f"- מטרת התפקיד בעיניו/ה: {s.purpose}")
    if s.reports_to:
        lines.append(f"- מדווח/ת ל: {s.reports_to}")
    if s.has_reports:
        count = f"{s.reports_count:g} " if s.reports_count else ""
        lines.append(f"- עובדים שמדווחים אליו/ה: {count}{('(' + s.reports_roles + ')') if s.reports_roles else ''}".rstrip())
    elif s.reports_to:
        lines.append("- אין עובדים שמדווחים אליו/ה")
    if s.volume:
        lines.append(f"- היקף העבודה (לקוחות, ספקים, שורות הזמנה): {s.volume}")
    lines.append("- משימות:")
    for t in sorted(s.tasks, key=lambda t: t.hours_per_week, reverse=True):
        freq = FREQ_HE[t.frequency] + (f" (כ-{t.times_per_month:g} בחודש)" if t.frequency == "ad_hoc" else "")
        lines.append(
            f"  - {t.name}: {freq}, {t.minutes:g} דקות לפעם ≈ {t.hours_per_week:.1f} שעות בשבוע; "
            f"מערכות: {', '.join(t.systems) or 'לא צוין'}; תסכול {t.frustration}/5; "
            f"חוזרת על עצמה: {REPETITIVE.get(t.repetitive, t.repetitive)}"
        )
    lines.append("- מערכות וכלים:")
    for sy in s.systems:
        extra = []
        if sy.manual_copy:
            extra.append("מעתיקים נתונים ידנית" + (f": {sy.copy_detail}" if sy.copy_detail else ""))
        if sy.channel_detail:
            extra.append(f"מה עובר שם: {sy.channel_detail}")
        lines.append(f"  - {sy.name}" + (f" ({'; '.join(extra)})" if extra else ""))
    if s.time_waster:
        lines.append(f"- מה הכי מבזבז זמן: {s.time_waster}")
    if s.magic_wand:
        lines.append(f"- מה היה/הייתה משנה: {s.magic_wand}")
    focus = s.automation_candidates()
    if focus:
        lines.append("- כדאי להעמיק במיוחד ב: " + ", ".join(t.name for t in focus))
    return "\n".join(lines)
