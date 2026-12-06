"""Applies the edit form (employee or manager) to a RoleProfile and returns the new version.

Rows carry the index of the item they came from (`tasks-3-orig`), so fields the form does not show
(trigger, inputs, evidence, ...) are kept; rows added in the form start from empty defaults, and rows
removed in the form are dropped.
"""

import re
from typing import Any, Mapping, get_args

from .schema import (
    Action,
    Frequency,
    Level,
    LocationFit,
    Opportunity,
    OrgPosition,
    ReportGroup,
    RoleProfile,
    SystemType,
    SystemUsage,
    Task,
    WorkloadDriver,
)

FREQUENCIES = get_args(Frequency)
SYSTEM_TYPES = get_args(SystemType)
ACTIONS = get_args(Action)
LEVELS = get_args(Level)
LOCATION_FITS = get_args(LocationFit)


class EditError(ValueError):
    pass


def _lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _csv(text: str) -> list[str]:
    return [part.strip() for part in (text or "").replace("،", ",").split(",") if part.strip()]


def _number(text: str, field: str, required: bool) -> float | None:
    text = (text or "").strip()
    if not text:
        if required:
            raise EditError(f"חסר ערך בשדה {field}")
        return None
    try:
        value = float(text)
    except ValueError as e:
        raise EditError(f"'{text}' אינו מספר ({field})") from e
    if value < 0:
        raise EditError(f"ערך שלילי בשדה {field}")
    return value


def _choice(value: str, options: tuple[str, ...], field: str) -> str:
    if value not in options:
        raise EditError(f"ערך לא חוקי בשדה {field}")
    return value


def _rows(form: Mapping[str, str], prefix: str) -> list[int]:
    """Row numbers present in the form for a list (`tasks-0-name`, `tasks-5-name` -> [0, 5]), in form order."""
    seen: list[int] = []
    for key in form:
        parts = key.split("-")
        if len(parts) == 3 and parts[0] == prefix and parts[1].isdigit():
            n = int(parts[1])
            if n not in seen:
                seen.append(n)
    return seen


def _orig(form: Mapping[str, str], prefix: str, n: int, items: list[Any]) -> Any | None:
    raw = form.get(f"{prefix}-{n}-orig", "")
    if raw.lstrip("-").isdigit() and 0 <= int(raw) < len(items):
        return items[int(raw)]
    return None


def _task(form: Mapping[str, str], n: int, base: Task | None) -> Task | None:
    f = lambda name: form.get(f"tasks-{n}-{name}", "")
    name = f("name").strip()
    if not name:
        return None  # an empty row is ignored
    data = base.model_dump() if base else {
        "description": "", "trigger": "", "inputs": [], "outputs": [], "recipients": [], "exceptions": [],
        "workarounds": [], "confidence": "medium", "source": "interview", "evidence": "",
    }
    label = f"משימה '{name}'"
    data.update(
        name=name,
        description=f("description").strip(),
        frequency=_choice(f("frequency"), FREQUENCIES, f"תדירות ({label})"),
        time_per_occurrence_minutes=_number(f("minutes"), f"דקות לפעם ({label})", required=False),
        hours_per_week=_number(f("hours"), f"שעות בשבוע ({label})", required=True),
        systems=_csv(f("systems")),
        steps=_lines(f("steps")),
        pain_points=_lines(f("pain_points")),
    )
    if f"tasks-{n}-location_fit" in form:  # forms from before the location fields leave them as they were
        data.update(
            sites=_csv(f("sites")),
            location_fit=_choice(f("location_fit"), LOCATION_FITS, f"מיקום ({label})"),
            location_ties=_lines(f("location_ties")),
        )
    if base is None:
        data["confidence"] = "high"  # added by a person who does the work
    return Task.model_validate(data)


def _system(form: Mapping[str, str], n: int, base: SystemUsage | None) -> SystemUsage | None:
    f = lambda name: form.get(f"systems-{n}-{name}", "")
    name = f("name").strip()
    if not name:
        return None
    data = base.model_dump() if base else {"used_in_tasks": [], "issues": []}
    data.update(
        name=name,
        type=_choice(f("type"), SYSTEM_TYPES, f"סוג ({name})"),
        purpose=f("purpose").strip(),
        hours_per_week=_number(f("hours"), f"שעות בשבוע ({name})", required=False),
        manual_transfers=_lines(f("manual_transfers")),
    )
    return SystemUsage.model_validate(data)


def _opportunity(form: Mapping[str, str], n: int, base: Opportunity | None) -> Opportunity | None:
    f = lambda name: form.get(f"opps-{n}-{name}", "")
    description = f("description").strip()
    if not description:
        return None
    data = base.model_dump() if base else {"rationale": ""}
    data.update(
        task_name=f("task_name").strip(),
        action=_choice(f("action"), ACTIONS, "פעולה"),
        description=description,
        value=_choice(f("value"), LEVELS, "ערך"),
        effort=_choice(f("effort"), LEVELS, "מאמץ"),
        est_hours_saved_per_week=_number(f("hours_saved"), "חיסכון", required=False),
    )
    return Opportunity.model_validate(data)


_COUNT_AFTER = re.compile(r"^(.*?)\s*(?:[–\-:×xX*]\s*)?(\d+)$")
_COUNT_BEFORE = re.compile(r"^(\d+)\s+(.+)$")


def report_line(group: ReportGroup) -> str:
    return f"{group.role} – {group.count}" if group.count else group.role


def _report_group(line: str) -> ReportGroup:
    """'קניין – 2', 'קניין ×2', '2 קניינים' or just 'רכזת'."""
    if m := _COUNT_BEFORE.match(line):
        return ReportGroup(role=m.group(2).strip(), count=int(m.group(1)))
    if (m := _COUNT_AFTER.match(line)) and m.group(1).strip():
        return ReportGroup(role=m.group(1).strip(" –-:"), count=int(m.group(2)))
    return ReportGroup(role=line, count=None)


def _org(form: Mapping[str, str], base: OrgPosition) -> OrgPosition:
    reports = [_report_group(line) for line in _lines(form.get("org_reports", ""))]
    hours = _number(form.get("org_mgmt_hours", ""), "שעות ניהול בשבוע", required=False)
    return OrgPosition(
        reports_to=form.get("org_reports_to", "").strip(),
        dotted_line_to=_lines(form.get("org_dotted", "")),
        direct_reports=reports,
        management_hours_per_week=hours if reports else None,
        decides_alone=_lines(form.get("org_decides", "")),
        needs_approval=_lines(form.get("org_approval", "")),
    )


_DRIVER = re.compile(r"^(?P<name>[^:]+?)\s*:\s*(?P<value>\d[\d,]*(?:\.\d+)?)?\s*(?:[–\-]\s*)?(?P<note>.*)$")


def driver_line(d: WorkloadDriver) -> str:
    """'לקוחות פעילים: 11 – אורגל, תמר-טק' (the form's text for one driver)."""
    head = f"{d.name}: {d.value:g}" if d.value is not None else d.name
    return f"{head} – {d.note}" if d.note else head


def _driver(line: str) -> WorkloadDriver:
    """'לקוחות: 11 – אורגל, תמר-טק', 'שורות הזמנה: 600', or text alone ('לקוחות מרכזיים – נובה')."""
    if m := _DRIVER.match(line):
        value = m.group("value")
        return WorkloadDriver(
            name=m.group("name").strip(),
            value=float(value.replace(",", "")) if value else None,
            note=m.group("note").strip(),
        )
    name, _, note = line.partition(" – ")
    return WorkloadDriver(name=name.strip(), value=None, note=note.strip())


def apply_form(profile: RoleProfile, form: Mapping[str, str], manager: bool) -> RoleProfile:
    data = profile.model_dump()
    data["responsibilities"] = _lines(form.get("responsibilities", ""))
    if "org_reports_to" in form:  # forms from before the org section leave it as it was
        data["org"] = _org(form, profile.org).model_dump()
    if "workload_drivers" in form:
        data["workload_drivers"] = [_driver(line).model_dump() for line in _lines(form["workload_drivers"])]
    data["tasks"] = [
        t for n in _rows(form, "tasks") if (t := _task(form, n, _orig(form, "tasks", n, profile.tasks)))
    ]
    data["systems"] = [
        s for n in _rows(form, "systems") if (s := _system(form, n, _orig(form, "systems", n, profile.systems)))
    ]
    if not data["tasks"]:
        raise EditError("האפיון צריך לכלול לפחות משימה אחת")

    if manager:
        data["summary"] = form.get("summary", "").strip()
        data["purpose"] = form.get("purpose", "").strip()
        data["key_knowledge"] = _lines(form.get("key_knowledge", ""))
        data["pain_points"] = _lines(form.get("pain_points", ""))
        data["open_questions"] = _lines(form.get("open_questions", ""))
        data["opportunities"] = [
            o
            for n in _rows(form, "opps")
            if (o := _opportunity(form, n, _orig(form, "opps", n, profile.opportunities)))
        ]
    return RoleProfile.model_validate(data)


def answers_from_form(profile: RoleProfile, form: Mapping[str, str]) -> list[tuple[str, str]]:
    """(question, answer) pairs typed in the form; a general comment comes back with question ''."""
    pairs = []
    for i, question in enumerate(profile.open_questions):
        answer = form.get(f"answer-{i}", "").strip()
        if answer:
            pairs.append((question, answer))
    comment = form.get("comment", "").strip()
    if comment:
        pairs.append(("", comment))
    return pairs


def changed(before: RoleProfile, after: RoleProfile) -> bool:
    return before.model_dump() != after.model_dump()
