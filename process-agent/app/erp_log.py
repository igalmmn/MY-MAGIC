"""Activity logs from the ERP (or any system), exported to Excel or CSV.

The manager uploads an export of who did what and when (for example a transaction or change log). This module
reads it, guesses which column is which, keeps the rows of one user, and turns them into a summary: how often
each action happens, an estimate of the time in the system, when in the day, and which actions follow each other.
Only the summary is stored, never the file: the log holds other employees' activity and document numbers.

Time in the system is estimated from the gaps between events: an event lasts until the next one, up to
IDLE_GAP; after a longer gap the user was doing something else, and the event gets LAST_EVENT.
"""

import csv
import io
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from pydantic import BaseModel

from .schema import LogMatch, RoleProfile

IDLE_GAP = timedelta(minutes=5)
LAST_EVENT = timedelta(minutes=1)
MAX_ROWS = 300_000
MAX_BYTES = 30 * 1024 * 1024
TOP_ACTIONS = 25

ROLES = {
    "timestamp": "תאריך ושעה (בעמודה אחת)",
    "date": "תאריך",
    "time": "שעה",
    "user": "משתמש",
    "action": "פעולה / טרנזקציה / מסך",
    "detail": "תיאור הפעולה (לא חובה)",
}
HINTS = {  # header words, lowercase, Hebrew and English
    "timestamp": ["timestamp", "datetime", "date/time", "date time", "תאריך ושעה", "זמן", "created at"],
    "date": ["date", "תאריך", "day", "יום"],
    "time": ["time", "שעה", "hour"],
    "user": ["user", "username", "משתמש", "שם משתמש", "employee", "עובד", "uname"],
    "action": ["tcode", "transaction", "t-code", "טרנזקציה", "action", "פעולה", "program", "תוכנית", "מסך", "screen", "activity", "event", "form", "טופס"],
    "detail": ["description", "תיאור", "text", "טקסט", "details", "פירוט"],
}


class LogError(ValueError):
    pass


class ActionStat(BaseModel):
    action: str
    detail: str = ""
    events: int
    events_per_week: float
    hours_per_week: float  # estimated time in the system
    active_days: int
    peak_hour: int


class Sequence(BaseModel):
    first: str
    then: str
    count: int


class LogSummary(BaseModel):
    system: str
    user: str
    start: str  # ISO date
    end: str
    weeks: float
    active_days: int
    events: int
    hours_per_week: float
    actions: list[ActionStat]  # by hours, largest first; the rest are folded into "אחר"
    by_hour: list[int]  # events per hour of the day, 0..23
    by_weekday: list[int]  # events per weekday, Sunday..Saturday
    sequences: list[Sequence]  # action pairs that follow each other most often


@dataclass
class Table:
    headers: list[str]
    rows: list[list]  # cells: str, int, float, datetime, date, time or None


# ---- reading --------------------------------------------------------------------------------------

def read_table(filename: str, data: bytes) -> Table:
    if len(data) > MAX_BYTES:
        raise LogError("הקובץ גדול מדי (עד 30MB). ייצאו טווח תאריכים קצר יותר.")
    suffix = Path(filename).suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        rows = _read_xlsx(data)
    elif suffix in (".csv", ".txt", ".tsv"):
        rows = _read_csv(data)
    else:
        raise LogError("אפשר להעלות Excel (xlsx) או CSV.")
    rows = [r for r in rows if any(c not in (None, "") for c in r)]
    if len(rows) < 2:
        raise LogError("לא נמצאו נתונים בקובץ.")
    width = max(len(r) for r in rows[:50])
    headers = [str(c).strip() if c not in (None, "") else f"עמודה {i + 1}" for i, c in enumerate(rows[0])]
    headers += [f"עמודה {i + 1}" for i in range(len(headers), width)]
    body = [list(r) + [None] * (width - len(r)) for r in rows[1 : MAX_ROWS + 1]]
    return Table(headers=headers, rows=body)


def _read_xlsx(data: bytes) -> list[list]:
    from openpyxl import load_workbook

    try:
        wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as e:  # openpyxl raises many kinds for a broken file
        raise LogError("לא הצלחתי לקרוא את קובץ ה-Excel.") from e
    ws = wb.worksheets[0]
    return [list(r) for r in ws.iter_rows(values_only=True, max_row=MAX_ROWS + 1)]


def _read_csv(data: bytes) -> list[list]:
    for encoding in ("utf-8-sig", "cp1255"):  # Hebrew exports from older systems are often Windows-1255
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise LogError("קידוד הקובץ לא מוכר. שמרו אותו כ-CSV UTF-8.")
    sample = text[:20000]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    return [row for _, row in zip(range(MAX_ROWS + 1), csv.reader(io.StringIO(text), dialect))]


# ---- columns ----------------------------------------------------------------------------------------

def guess_mapping(headers: list[str]) -> dict[str, int | None]:
    """Each role -> column index, by header words. The manager confirms it before anything is computed."""
    lowered = [h.lower().strip() for h in headers]
    mapping: dict[str, int | None] = {}
    taken: set[int] = set()
    for role in ("timestamp", "user", "action", "date", "time", "detail"):
        found = None
        for hint in HINTS[role]:
            exact = [i for i, h in enumerate(lowered) if h == hint and i not in taken]
            partial = [i for i, h in enumerate(lowered) if hint in h and i not in taken]
            if exact or partial:
                found = (exact or partial)[0]
                break
        mapping[role] = found
        if found is not None:
            taken.add(found)
    if mapping["timestamp"] is not None and mapping["date"] is not None:
        mapping["date"] = mapping["time"] = None  # one way of reading the time is enough
    return mapping


DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d.%m.%Y", "%d-%m-%Y", "%Y/%m/%d", "%d/%m/%y", "%d.%m.%y"]
TIME_FORMATS = ["%H:%M:%S", "%H:%M"]


def _parse_date(v) -> date | None:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    s = str(v or "").strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _parse_time(v) -> time | None:
    if isinstance(v, datetime):
        return v.time()
    if isinstance(v, time):
        return v
    s = str(v or "").strip()
    for fmt in TIME_FORMATS:
        try:
            return datetime.strptime(s, fmt).time()
        except ValueError:
            continue
    return None


def _parse_timestamp(v) -> datetime | None:
    if isinstance(v, datetime):
        return v
    s = str(v or "").strip().replace("T", " ")
    if not s:
        return None
    for d in DATE_FORMATS:
        for t in TIME_FORMATS:
            try:
                return datetime.strptime(s[:19] if d.startswith("%Y-") else s, f"{d} {t}")
            except ValueError:
                continue
    return None


def _cell(row: list, i: int | None) -> str:
    return "" if i is None or row[i] is None else " ".join(str(row[i]).split())


def users(table: Table, mapping: dict[str, int | None]) -> list[tuple[str, int]]:
    """Users and their event counts, the busiest first."""
    if mapping.get("user") is None:
        return []
    return Counter(_cell(r, mapping["user"]) for r in table.rows if _cell(r, mapping["user"])).most_common(200)


# ---- summary ----------------------------------------------------------------------------------------

def summarize(table: Table, mapping: dict[str, int | None], user: str, system: str) -> LogSummary:
    if mapping.get("action") is None:
        raise LogError("צריך לבחור את עמודת הפעולה.")
    if mapping.get("timestamp") is None and mapping.get("date") is None:
        raise LogError("צריך לבחור עמודת תאריך ושעה, או עמודת תאריך.")
    if mapping.get("timestamp") is None and mapping.get("time") is None:
        raise LogError("צריך גם עמודת שעה, כדי להעריך זמן במערכת.")

    events: list[tuple[datetime, str]] = []
    details: dict[str, str] = {}
    skipped = 0
    for r in table.rows:
        if mapping.get("user") is not None and user and _cell(r, mapping["user"]) != user:
            continue
        action = _cell(r, mapping["action"])
        if not action:
            continue
        if mapping.get("timestamp") is not None:
            at = _parse_timestamp(r[mapping["timestamp"]])
        else:
            d, t = _parse_date(r[mapping["date"]]), _parse_time(r[mapping["time"]])
            at = datetime.combine(d, t) if d and t else None
        if at is None:
            skipped += 1
            continue
        events.append((at, action))
        if action not in details and mapping.get("detail") is not None:
            details[action] = _cell(r, mapping["detail"])[:120]
    if len(events) < 10:
        raise LogError(
            "נמצאו פחות מ-10 אירועים למשתמש הזה" + (f" ({skipped} שורות עם תאריך לא מזוהה)" if skipped else "") + "."
        )
    events.sort()

    start, end = events[0][0].date(), events[-1][0].date()
    weeks = max(1.0, ((end - start).days + 1) / 7)
    spent: dict[str, timedelta] = defaultdict(timedelta)
    count: Counter = Counter()
    days: dict[str, set] = defaultdict(set)
    hours: dict[str, Counter] = defaultdict(Counter)
    pairs: Counter = Counter()
    for i, (at, action) in enumerate(events):
        gap = events[i + 1][0] - at if i + 1 < len(events) else None
        spent[action] += gap if gap is not None and gap <= IDLE_GAP else LAST_EVENT
        count[action] += 1
        days[action].add(at.date())
        hours[action][at.hour] += 1
        if gap is not None and gap <= IDLE_GAP and events[i + 1][1] != action:
            pairs[(action, events[i + 1][1])] += 1

    stats = sorted(
        (
            ActionStat(
                action=a,
                detail=details.get(a, ""),
                events=count[a],
                events_per_week=round(count[a] / weeks, 1),
                hours_per_week=round(spent[a].total_seconds() / 3600 / weeks, 2),
                active_days=len(days[a]),
                peak_hour=hours[a].most_common(1)[0][0],
            )
            for a in count
        ),
        key=lambda s: s.hours_per_week,
        reverse=True,
    )
    if len(stats) > TOP_ACTIONS:  # keep the summary short: fold the long tail
        rest = stats[TOP_ACTIONS:]
        stats = stats[:TOP_ACTIONS] + [
            ActionStat(
                action="אחר",
                detail=f"{len(rest)} פעולות נוספות",
                events=sum(s.events for s in rest),
                events_per_week=round(sum(s.events_per_week for s in rest), 1),
                hours_per_week=round(sum(s.hours_per_week for s in rest), 2),
                active_days=len({d for s in rest for d in days[s.action]}),
                peak_hour=0,
            )
        ]
    by_hour = [0] * 24
    by_weekday = [0] * 7
    for at, _ in events:
        by_hour[at.hour] += 1
        by_weekday[(at.weekday() + 1) % 7] += 1  # Python's Monday=0 -> Sunday=0
    return LogSummary(
        system=system.strip() or "ERP",
        user=user,
        start=start.isoformat(),
        end=end.isoformat(),
        weeks=round(weeks, 1),
        active_days=len({at.date() for at, _ in events}),
        events=len(events),
        hours_per_week=round(sum(spent.values(), timedelta()).total_seconds() / 3600 / weeks, 1),
        actions=stats,
        by_hour=by_hour,
        by_weekday=by_weekday,
        sequences=[Sequence(first=a, then=b, count=n) for (a, b), n in pairs.most_common(8) if n >= 3],
    )


def to_text(s: LogSummary) -> str:
    """The summary as plain text, for Claude. No user names or document numbers: actions and counts only."""
    lines = [
        f'<system_log system="{s.system}" from="{s.start}" to="{s.end}" weeks="{s.weeks}" '
        f'events="{s.events}" est_hours_per_week="{s.hours_per_week}">',
        "פעולה | תיאור | אירועים בשבוע | שעות בשבוע (הערכה) | ימים פעילים | שעת שיא",
    ]
    for a in s.actions:
        lines.append(f"{a.action} | {a.detail} | {a.events_per_week:g} | {a.hours_per_week:g} | {a.active_days} | {a.peak_hour}:00")
    if s.sequences:
        lines.append("רצפים חוזרים (פעולה ← הפעולה שאחריה, תוך 5 דקות): " + "; ".join(
            f"{q.first} ← {q.then} ({q.count})" for q in s.sequences))
    lines.append("</system_log>")
    return "\n".join(lines)


# ---- comparison with the profile ------------------------------------------------------------------

GAP_RATIO = 1.5
GAP_HOURS = 1.0


@dataclass
class TaskCompare:
    task: str
    reported: float
    logged: float
    actions: list[str]
    more_in_log: bool  # the system shows clearly more time than reported: probably underestimated


@dataclass
class LogView:
    tasks: list[TaskCompare]
    other: list[tuple[str, str, float, str]]  # (system, action, hours/week, what it probably is)
    insights: list[str]


def compare(profile: RoleProfile, summaries: list[LogSummary], match: LogMatch) -> LogView:
    hours = {(s.system, a.action): a.hours_per_week for s in summaries for a in s.actions}
    used: set[tuple[str, str]] = set()
    by_task = {m.task_name: m for m in match.matches}
    rows = []
    for t in profile.tasks:
        m = by_task.get(t.name)
        refs = [(r.system, r.action) for r in (m.actions if m else []) if (r.system, r.action) in hours]
        refs = [r for r in refs if r not in used]
        used.update(refs)
        logged = sum(hours[r] for r in refs)
        rows.append(
            TaskCompare(
                task=t.name,
                reported=t.hours_per_week,
                logged=logged,
                actions=[a for _, a in refs],
                more_in_log=logged >= GAP_RATIO * t.hours_per_week and logged - t.hours_per_week >= GAP_HOURS,
            )
        )
    notes = {(n.system, n.action): n.description for n in match.other_activity}
    other = sorted(
        ((sy, a, h, notes.get((sy, a), "")) for (sy, a), h in hours.items() if (sy, a) not in used and h >= 0.25),
        key=lambda x: x[2],
        reverse=True,
    )
    return LogView(tasks=rows, other=other, insights=match.insights)
