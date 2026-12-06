"""The activity dictionary of a function: one shared list of activities, and every interview's tasks mapped to it.

Every interview describes the work in the employee's own words ("הקלדת הזמנות", "קליטה ואישור הזמנות"), so tasks of
different people cannot be added up. The dictionary gives the work of a function fixed names (as the columns of the
manager's occupational analysis do). Claude maps each profile's tasks to it; the hours stay the employee's, and the
matrix here (employee x activity) and its totals are computed in code.

The dictionary is built from the occupational analysis (its task names, in code), from Claude's proposal over the
interviews and the analysis, and by the manager; activities that did not come from the manager wait as proposed.
"""

import csv
import io
import re
from dataclasses import dataclass, field

from .baseline import BaselinePerson
from .schema import ActivityDraft, ActivityMatch, RoleProfile

KIND = {"core": "ליבה", "support": "תמיכה", "waste": "בזבוז"}
KIND_ORDER = ["core", "support", "waste"]
SOURCE = {"manager": "המנהל/ת", "analysis": "ניתוח העיסוקים", "claude": "הצעת Claude", "mapping": "עלה בשיוך ראיון"}

_PUNCT = re.compile(r"[^\w\s]")
_SHARE_IN_NAME = re.compile(r"\s*\d+(?:\.\d+)?\s*%\s*")
_PLACEHOLDER = re.compile(r"^עמודה \d+$")  # a task column with no header in the sheet


def key(name: str) -> str:
    """Two names are the same activity when they differ only in spacing, punctuation or case."""
    return " ".join(_PUNCT.sub(" ", name).split()).casefold()


def _attr(text: str) -> str:
    return " ".join(str(text).replace('"', "'").split())


def dictionary_text(activities) -> str:
    return "\n".join(
        f'<activity name="{_attr(a.name)}" kind="{a.kind}">{_attr(a.definition)}</activity>' for a in activities
    )


def sources_text(profiles: list[tuple[str, RoleProfile]], people: list[BaselinePerson]) -> str:
    """The tasks Claude builds a dictionary from: the interviews' (with hours) and the analysis' (with shares).
    Labelled by role only; no employee names."""
    blocks = []
    for role, profile in profiles:
        tasks = "\n".join(
            f'<task name="{_attr(t.name)}" hours_per_week="{t.hours_per_week:g}">{_attr(t.description)}</task>'
            for t in profile.tasks
        )
        blocks.append(f'<interview role="{_attr(role)}">\n{tasks}\n</interview>')
    for p in people:
        tasks = "\n".join(
            f'<task name="{_attr(t.name)}"' + (f' share="{100 * t.share:.0f}%"' if t.share is not None else "")
            + f">{_attr('; '.join(t.details))}</task>"
            for t in p.tasks
        )
        blocks.append(f'<analysis role="{_attr(p.role)}">\n{tasks}\n</analysis>')
    return "\n\n".join(blocks)


def from_baseline(people: list[BaselinePerson], existing: list[str]) -> list[ActivityDraft]:
    """The analysis' task names as activities, the biggest share of the job first; names already there are skipped.
    In the wide layout these are the sheet's columns, which is the dictionary the manager already uses."""
    seen = {key(n) for n in existing}
    found: dict[str, tuple[str, float, list[str]]] = {}
    for p in people:
        for t in p.tasks:
            clean = " ".join(_SHARE_IN_NAME.sub(" ", t.name).split())
            k = key(clean)
            if not k or k in seen or _PLACEHOLDER.match(clean):
                continue
            name, share, details = found.get(k, (clean, 0.0, []))
            found[k] = (name, share + (t.share or 0), details + [d for d in t.details if d not in details])
    ordered = sorted(found.values(), key=lambda v: -v[1])
    return [
        ActivityDraft(name=name, definition="כולל: " + "; ".join(details[:4]) if details else "", kind="core", examples=[name])
        for name, _, details in ordered
    ]


def resolve(match: ActivityMatch, activities, profile: RoleProfile, add_new) -> dict[str, list[int]]:
    """Claude's mapping by names -> {task name: activity ids}. New activities are added with add_new(draft) -> id;
    names that are neither in the dictionary nor proposed, and tasks not in the profile, are dropped."""
    ids = {key(a.name): a.id for a in activities}
    for draft in match.new_activities:
        if draft.name.strip() and key(draft.name) not in ids:
            ids[key(draft.name)] = add_new(draft)
    tasks = {t.name for t in profile.tasks}
    mapping: dict[str, list[int]] = {}
    for a in match.assignments:
        if a.task_name in tasks:
            mapping[a.task_name] = list(dict.fromkeys(ids[key(n)] for n in a.activities if key(n) in ids))
    return mapping


# ---- the matrix: employees x activities -------------------------------------------------------------

@dataclass
class MemberRow:
    interview: object  # store.Interview
    profile: RoleProfile | None  # the version the mapping was made for
    mapped: bool
    stale: bool  # the profile changed after the mapping
    hours: dict[int, float] = field(default_factory=dict)  # activity id -> weekly hours
    unmapped: list[tuple[str, float]] = field(default_factory=list)  # (task, weekly hours)
    total_hours: float = 0.0
    insights: list[str] = field(default_factory=list)

    def share(self, activity_id: int) -> float:
        return 100 * self.hours.get(activity_id, 0.0) / self.total_hours if self.total_hours else 0.0

    @property
    def unmapped_hours(self) -> float:
        return sum(h for _, h in self.unmapped)


@dataclass
class ActivityTotal:
    activity: object  # store.Activity
    hours: float = 0.0
    remote_ok: float = 0.0  # hours that can be done from another site, per the interviews
    partial: float = 0.0
    tasks: list[tuple[str, str]] = field(default_factory=list)  # (employee, task name as they called it)

    @property
    def people(self) -> int:
        return len({e for e, _ in self.tasks})


@dataclass
class Matrix:
    activities: list  # store.Activity, in dictionary order
    rows: list[MemberRow]
    totals: dict[int, ActivityTotal]

    @property
    def mapped_rows(self) -> list[MemberRow]:
        return [r for r in self.rows if r.mapped]

    @property
    def total_hours(self) -> float:
        return sum(r.total_hours for r in self.mapped_rows)

    @property
    def unmapped_hours(self) -> float:
        return sum(r.unmapped_hours for r in self.mapped_rows)

    def share(self, hours: float) -> float:
        return 100 * hours / self.total_hours if self.total_hours else 0.0

    @property
    def by_hours(self) -> list[ActivityTotal]:
        return sorted(self.totals.values(), key=lambda t: (-t.hours, t.activity.code))

    @property
    def kind_hours(self) -> dict[str, float]:
        out = {k: 0.0 for k in KIND}
        for t in self.totals.values():
            out[t.activity.kind] = out.get(t.activity.kind, 0.0) + t.hours
        return out

    @property
    def used(self) -> list:
        """Activities someone spends time on, in dictionary order: the matrix' columns."""
        return [a for a in self.activities if self.totals[a.id].hours > 0]


def build_matrix(activities, members: list[tuple[object, object, RoleProfile | None, bool]]) -> Matrix:
    """members: (interview, ActivityMap, the profile it was mapped on or None, stale)."""
    totals = {a.id: ActivityTotal(a) for a in activities}
    rows = []
    for iv, amap, profile, stale in members:
        row = MemberRow(iv, profile, mapped=profile is not None, stale=stale, insights=amap.insights)
        for t in profile.tasks if profile else []:
            row.total_hours += t.hours_per_week
            ids = [i for i in amap.mapping.get(t.name, []) if i in totals]
            if not ids:
                row.unmapped.append((t.name, t.hours_per_week))
                continue
            part = t.hours_per_week / len(ids)
            for i in ids:
                row.hours[i] = row.hours.get(i, 0.0) + part
                total = totals[i]
                total.hours += part
                total.remote_ok += part if t.location_fit == "remote_ok" else 0.0
                total.partial += part if t.location_fit == "partial" else 0.0
                total.tasks.append((iv.employee_name or iv.role_title, t.name))
        rows.append(row)
    return Matrix(activities=list(activities), rows=rows, totals=totals)


def to_csv(matrix: Matrix) -> bytes:
    """The matrix as Excel opens it: a row per employee, a column per activity, the share of the reported hours."""
    out = io.StringIO()
    w = csv.writer(out)
    cols = matrix.activities
    w.writerow(["עובד/ת", "תפקיד", "שעות בשבוע"] + [f"{a.code} {a.name}" for a in cols] + ["לא משויך"])
    w.writerow(["", "", "סוג"] + [KIND.get(a.kind, a.kind) for a in cols] + [""])
    for r in matrix.mapped_rows:
        cells = [f"{r.share(a.id):.0f}%" if r.hours.get(a.id) else "" for a in cols]
        unmapped = f"{100 * r.unmapped_hours / r.total_hours:.0f}%" if r.unmapped_hours and r.total_hours else ""
        w.writerow([r.interview.employee_name, r.interview.role_title, f"{r.total_hours:g}"] + cells + [unmapped])
    w.writerow(["סה\"כ שעות בשבוע", "", f"{matrix.total_hours:g}"]
               + [f"{matrix.totals[a.id].hours:.1f}" for a in cols] + [f"{matrix.unmapped_hours:.1f}"])
    return ("﻿" + out.getvalue()).encode("utf-8")
