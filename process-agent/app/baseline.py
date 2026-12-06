"""An occupational analysis the manager already has (Excel): who does what, as a share of the job.

It is the manager's view of the work, made before or beside the interviews. Imported, it becomes a baseline:
- each person's tasks and their share of the job, by site where the sheet says so;
- the volumes that drive the work (customers, order lines) and why the work can or cannot move to another site;
- a comparison with what the interview found: Claude maps the sheet's tasks to the profile's tasks (the names
  differ), and the shares are computed here from the profile's hours.

Two layouts are read, on every sheet, under any number of header rows:
- wide: a row per person, a column per task holding its share of the job (0.25 or 25);
- long: a row for the person, then a row per task with its share; rows starting with '*' are steps of the task
  above, and a short row with no share ('סין') heads the tasks below it, which belong to that site.
"""

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from .report import build_view
from .schema import BaselineMatch, RoleProfile, WorkloadDriver

MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 5000
GAP_POINTS = 10  # a task whose share differs by this many points of the job is worth a conversation


class BaselineError(ValueError):
    pass


class BaselineTask(BaseModel):
    name: str
    share: float | None  # fraction of the job, 0..1
    site: str = ""
    details: list[str] = []
    transfer: str = ""  # the sheet's note on moving this task elsewhere


class BaselinePerson(BaseModel):
    name: str
    role: str
    department: str
    sheet: str
    drivers: list[WorkloadDriver] = []
    tasks: list[BaselineTask] = []
    transfer: str = ""  # why the role can or cannot move to another site, per the sheet

    @property
    def total_share(self) -> float:
        return sum(t.share or 0 for t in self.tasks)

    @property
    def has_shares(self) -> bool:
        return any(t.share for t in self.tasks)

    @property
    def transfer_notes(self) -> list[str]:
        notes = [self.transfer] if self.transfer else []
        notes += [t.transfer for t in self.tasks if t.transfer and t.transfer not in notes]
        return notes


@dataclass
class Parsed:
    people: list[BaselinePerson]
    warnings: list[str] = field(default_factory=list)


# ---- reading -------------------------------------------------------------------------------------------

def read(filename: str, data: bytes) -> Parsed:
    if len(data) > MAX_BYTES:
        raise BaselineError("הקובץ גדול מדי (עד 5MB).")
    suffix = Path(filename).suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        sheets = _xlsx_sheets(data)
    elif suffix in (".csv", ".txt", ".tsv"):
        from .erp_log import LogError, _read_csv

        try:
            sheets = [(Path(filename).stem, _read_csv(data))]
        except LogError as e:
            raise BaselineError(str(e)) from e
    else:
        raise BaselineError("אפשר להעלות Excel (xlsx) או CSV.")
    parsed = Parsed([])
    for title, rows in sheets:
        _parse_sheet(title, [[_clean(c) for c in r] for r in rows[:MAX_ROWS]], parsed)
    if not parsed.people:
        raise BaselineError(
            "לא מצאתי בקובץ טבלת עובדים. צריכה להיות שורת כותרות עם עמודת שם ועמודת תפקיד, "
            "ואחריה עמודה לכל משימה (עם אחוז משרה), או עמודת משימות ועמודת אחוז משרה."
        )
    for p in parsed.people:
        if p.has_shares and not 0.8 <= p.total_share <= 1.2:
            parsed.warnings.append(f"{p.name}: סך אחוזי המשרה הוא {100 * p.total_share:.0f}% ולא 100%.")
    return parsed


def _xlsx_sheets(data: bytes) -> list[tuple[str, list[list]]]:
    from openpyxl import load_workbook

    try:
        wb = load_workbook(io.BytesIO(data), data_only=True)
    except Exception as e:  # openpyxl raises many kinds for a broken file
        raise BaselineError("לא הצלחתי לקרוא את קובץ ה-Excel.") from e
    return [(ws.title, [list(r) for r in ws.iter_rows(values_only=True)]) for ws in wb.worksheets]


def _clean(c):
    if isinstance(c, str):
        c = " ".join(c.replace("\n", " ").split())
        return c or None
    return c


# ---- headers --------------------------------------------------------------------------------------------

_NAME = re.compile(r"(^|\s)שם(\s|$)|^name$|employee", re.I)
_ROLE = re.compile(r"תפקיד|^role$|title", re.I)
_DEPT = re.compile(r"מחלקה|department", re.I)
_INDEX = re.compile(r"^(אינדקס|מס\"?ד|#|index|no\.?)$", re.I)
_TASKS = re.compile(r"משימ|task", re.I)
_SHARE = re.compile(r"אחוז|%|משרה|share|fte", re.I)
_TRANSFER = re.compile(r"להעביר|העבר|מונע|מרוחק|remote|offshor|relocat", re.I)
_COUNT_PREFIX = re.compile(r"^(מס['׳\"]?|מספר|כמות|#)\s*")


def _is_header(row: list) -> bool:
    texts = [c for c in row if isinstance(c, str)]
    return any(_NAME.search(t) for t in texts) and any(_ROLE.search(t) for t in texts)


@dataclass
class Header:
    names: list[str]  # '' for an unnamed column
    name: int
    role: int
    dept: int | None
    skip: set[int]  # index columns
    transfer: int | None
    tasks: int | None  # long layout
    share: int | None

    @property
    def long(self) -> bool:
        return self.tasks is not None and self.share is not None


def _header(row: list, previous: Header | None) -> Header:
    names = [c if isinstance(c, str) else "" for c in row]

    def find(rx: re.Pattern, exclude: set[int] = frozenset()) -> int | None:
        return next((i for i, n in enumerate(names) if n and i not in exclude and rx.search(n)), None)

    name = find(_NAME)
    role = find(_ROLE, {name})
    dept = find(_DEPT, {name, role})
    transfer = find(_TRANSFER)
    if transfer is None and previous and previous.transfer is not None and previous.transfer < len(names) \
            and not names[previous.transfer]:
        transfer = previous.transfer  # a repeated header block that left that column unnamed
    tasks = find(_TASKS, {name, role, dept, transfer})
    share = find(_SHARE, {name, role, dept, transfer, tasks})
    return Header(
        names=names, name=name, role=role, dept=dept, transfer=transfer, tasks=tasks, share=share,
        skip={i for i, n in enumerate(names) if n and _INDEX.match(n)},
    )


# ---- values ---------------------------------------------------------------------------------------------

_PERCENT_IN_TEXT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def _number(c) -> float | None:
    if isinstance(c, bool):
        return None
    if isinstance(c, (int, float)):
        return float(c)
    if isinstance(c, str):
        m = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(%?)", c.strip())
        if m:
            value = float(m.group(1).replace(",", "."))
            return value / 100 if m.group(2) else value
    return None


def _share(value: float | None, fractions: bool) -> float | None:
    """0.25 or 25 -> 0.25, depending on how the sheet writes shares."""
    if value is None or value < 0:
        return None
    return value if fractions else value / 100


def _text(c) -> str:
    if c is None:
        return ""
    if isinstance(c, float) and c.is_integer():
        c = int(c)
    return str(c).strip()


def _cell(row: list, i: int | None):
    return row[i] if i is not None and i < len(row) else None


# ---- sheets ---------------------------------------------------------------------------------------------

def _parse_sheet(title: str, rows: list[list], out: Parsed) -> None:
    starts = [i for i, r in enumerate(rows) if _is_header(r)]
    previous = None
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(rows)
        header = _header(rows[start], previous)
        body = [r for r in rows[start + 1 : end] if any(c not in (None, "") for c in r)]
        (_parse_long if header.long else _parse_wide)(title, header, body, out)
        previous = header


def _person(out: Parsed, sheet: str, name: str, role: str, dept: str) -> BaselinePerson:
    """The same person may appear twice (listed first, detailed later): one record."""
    for p in out.people:
        if p.name == name and p.sheet == sheet and (not role or not p.role or p.role == role):
            p.role, p.department = p.role or role, p.department or dept
            return p
    p = BaselinePerson(name=name, role=role, department=dept, sheet=sheet)
    out.people.append(p)
    return p


def _parse_wide(sheet: str, h: Header, body: list[list], out: Parsed) -> None:
    identity = {h.name, h.role, h.dept, h.transfer, *h.skip}
    width = max([len(h.names)] + [len(r) for r in body])
    columns = [i for i in range(width) if i not in identity]
    numbers = {i: [v for r in body if (v := _number(_cell(r, i))) is not None] for i in columns}
    is_count = lambda i: i < len(h.names) and bool(_COUNT_PREFIX.match(h.names[i]) or re.search(r"שורות|lines|count", h.names[i], re.I))
    share_cols = [i for i in columns if numbers[i] and not is_count(i) and max(numbers[i]) <= 1]
    fractions = bool(share_cols)
    if not share_cols:  # shares written as 25 rather than 0.25
        share_cols = [i for i in columns if numbers[i] and not is_count(i) and max(numbers[i]) <= 100]
    for r in body:
        name = _text(_cell(r, h.name))
        if not name:
            continue
        p = _person(out, sheet, name, _text(_cell(r, h.role)), _text(_cell(r, h.dept)))
        for i in columns:
            raw = _cell(r, i)
            label = h.names[i] if i < len(h.names) and h.names[i] else f"עמודה {i + 1}"
            if i in share_cols:
                share = _share(_number(raw), fractions)
                if share:
                    site = m.group(1) if (m := _SITE_IN_NAME.search(label)) else ""
                    p.tasks.append(BaselineTask(name=label, share=share, site=site))
            elif (value := _number(raw)) is not None:
                p.drivers.append(WorkloadDriver(name=_COUNT_PREFIX.sub("", label).strip() or label, value=value, note=""))
            elif (text := _text(raw)) and text not in ("-", "—") and i < len(h.names) and h.names[i]:
                p.drivers.append(WorkloadDriver(name=label, value=None, note=text))
        if text := _text(_cell(r, h.transfer)):
            p.transfer = text


_SITE_IN_NAME = re.compile(r"אתר\s+(\S+)")
_BULLET = re.compile(r"^\s*[*•·\-–]\s*")


def _parse_long(sheet: str, h: Header, body: list[list], out: Parsed) -> None:
    shares = [v for r in body if (v := _number(_cell(r, h.share))) is not None]
    fractions = not shares or sorted(shares)[len(shares) // 2] <= 1  # the typical value decides
    person: BaselinePerson | None = None
    site = ""
    for r in body:
        name, role = _text(_cell(r, h.name)), _text(_cell(r, h.role))
        text, transfer = _text(_cell(r, h.tasks)), _text(_cell(r, h.transfer))
        raw = _number(_cell(r, h.share))
        if name or role:
            person = _person(out, sheet, name or role, role, _text(_cell(r, h.dept)))
            site = ""
            if transfer:
                person.transfer, transfer = transfer, ""
        if person is None or not text:
            continue
        share = _share(raw, fractions)
        if share is None and (m := _PERCENT_IN_TEXT.search(text)):
            share = float(m.group(1)) / 100
        if _BULLET.match(text):
            step = _BULLET.sub("", text)
            if person.tasks:
                person.tasks[-1].details.append(step)
            else:
                person.tasks.append(BaselineTask(name=step, share=share, site=site, transfer=transfer))
        elif len(text.split()) <= 2 and (share is None or share > 1):
            site = text.replace("\\", "/")  # a heading: the tasks below belong to it
        else:
            person.tasks.append(BaselineTask(name=text, share=share if share and share <= 1 else None,
                                             site=site, transfer=transfer))
    # people listed without tasks (e.g. a list of the team at the top of the sheet) carry no information
    out.people[:] = [p for p in out.people if p.tasks or p.drivers or p.transfer or p.sheet != sheet]


# ---- linking to interviews -------------------------------------------------------------------------------

def _first(name: str) -> str:
    return name.split()[0] if name.split() else ""


def guess_interview(person: BaselinePerson, people: list[BaselinePerson], interviews: list) -> int | None:
    """The interview of the same person: the same full name, or the same first name in the same role, when only
    one person and one interview have that first name."""
    full = [iv for iv in interviews if iv.employee_name.strip() == person.name.strip()]
    if len(full) == 1:
        return full[0].id
    first = _first(person.name)
    same_first = [iv for iv in interviews if _first(iv.employee_name) == first]
    if first and len(same_first) == 1 and sum(_first(p.name) == first for p in people) == 1 \
            and _same_role(person.role, getattr(same_first[0], "role_title", "")):
        return same_first[0].id
    return None


def _same_role(a: str, b: str) -> bool:
    """A first name alone is weak evidence: the roles must also share a word ('פרויקטור/ית' ~ 'פרויקטור')."""
    from .org import norm

    words = lambda t: set(norm(t.replace("\\", "/")).split())
    return bool(words(a) & words(b))


# ---- comparison with the interview ------------------------------------------------------------------------

@dataclass
class TaskRow:
    task: BaselineTask
    profile_tasks: list[str]
    interview_share: float | None  # fraction of the reported hours, None if the interview has no match

    @property
    def gap(self) -> float | None:
        if self.task.share is None or self.interview_share is None:
            return None
        return 100 * (self.interview_share - self.task.share)

    @property
    def big_gap(self) -> bool:
        return self.gap is not None and abs(self.gap) >= GAP_POINTS


@dataclass
class Comparison:
    rows: list[TaskRow]
    unmatched_profile: list[tuple[str, float]]  # interview tasks the sheet does not have, with their share
    insights: list[str]
    total_hours: float
    location_hours: dict[str, float]
    location_ties: list[tuple[str, list[str]]]

    @property
    def missing_from_interview(self) -> list[TaskRow]:
        return [r for r in self.rows if not r.profile_tasks]

    @property
    def gaps(self) -> list[TaskRow]:
        return [r for r in self.rows if r.big_gap]


def compare(person: BaselinePerson, profile: RoleProfile, match: BaselineMatch) -> Comparison:
    view = build_view(profile)
    hours = {t.name.strip(): t.hours_per_week for t in profile.tasks}
    claimed: dict[str, list[int]] = {}
    mapped: list[list[str]] = []
    by_name = {m.baseline_task.strip(): m for m in match.matches}
    for i, t in enumerate(person.tasks):
        m = by_name.get(t.name.strip())
        names = [n.strip() for n in (m.profile_tasks if m else []) if n.strip() in hours]
        names = list(dict.fromkeys(names))
        mapped.append(names)
        for n in names:
            claimed.setdefault(n, []).append(i)
    total = view.total_hours
    rows = []
    for i, t in enumerate(person.tasks):
        # an interview task mapped to several of the sheet's tasks is split between them evenly
        h = sum(hours[n] / len(claimed[n]) for n in mapped[i])
        rows.append(TaskRow(t, mapped[i], h / total if mapped[i] and total else None))
    unmatched = [(t.name, t.hours_per_week / total if total else 0.0) for t in profile.tasks if t.name.strip() not in claimed]
    return Comparison(
        rows=rows,
        unmatched_profile=sorted(unmatched, key=lambda x: -x[1]),
        insights=match.insights,
        total_hours=total,
        location_hours=view.location_hours,
        location_ties=view.location_ties,
    )


def to_text(person: BaselinePerson) -> str:
    """The sheet's view of the person's work, for Claude (no name: Claude does not need it)."""
    lines = [f"תפקיד: {person.role or 'לא צוין'}", f"מחלקה: {person.department or 'לא צוינה'}"]
    for d in person.drivers:
        value = f"{d.value:g}" if d.value is not None else ""
        lines.append(f"- היקף: {d.name}: {value} {d.note}".rstrip())
    if person.transfer:
        lines.append(f"- הערת המנהל/ת על העברה לאתר אחר: {person.transfer}")
    lines.append("משימות (אחוז משרה לפי הניתוח):")
    for t in person.tasks:
        share = f"{100 * t.share:.0f}%" if t.share is not None else "לא צוין"
        extra = [f"אתר: {t.site}"] if t.site else []
        if t.details:
            extra.append("פירוט: " + "; ".join(t.details))
        if t.transfer:
            extra.append(f"העברה: {t.transfer}")
        lines.append(f'- <task name="{t.name}"> {share}' + (f" ({' | '.join(extra)})" if extra else ""))
    return "\n".join(lines)


def interview_notes(person: BaselinePerson) -> str:
    """Background for a new interview of this person: the tasks the manager listed, without their shares."""
    tasks = ", ".join(t.name for t in person.tasks[:12])
    return f"לפי ניתוח העיסוקים של המנהל/ת, המשימות העיקריות: {tasks}." if tasks else ""
