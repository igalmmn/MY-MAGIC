"""Consolidating several interviews of one role: the numbers.

Claude merges the profiles and maps each source task to a task of the merged profile. The hours come from the
source profiles, through that mapping, so the comparison never rests on numbers the model wrote itself.
"""

from dataclasses import dataclass

from .report import ReportView, build_view
from .schema import Consolidation, PracticeDifference, RoleProfile, Task, WorkloadDriver

HIGH_VARIATION_RATIO = 1.5  # the slowest performer takes at least this many times the fastest one's hours...
HIGH_VARIATION_HOURS = 1.0  # ...and at least this many hours a week more


def label(index: int) -> str:
    """Employees are compared under neutral labels; Claude never sees their names."""
    return f"עובד/ת {index + 1}"


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


@dataclass
class TaskCompare:
    task: Task  # the merged task; its hours_per_week is `average`
    hours: list[float | None]  # per employee, in label order; None = does not do this task
    average: float  # per employee in the role, counting those who don't do it as 0
    performers: int
    high_variation: bool


@dataclass
class RoleView:
    labels: list[str]
    tasks: list[TaskCompare]  # by average hours, largest first
    totals: list[float]  # weekly hours each employee reported
    systems: list[tuple[str, list[bool]]]  # (system, used by each employee)
    unmapped: list[tuple[str, str]]  # (label, source task) that the mapping left out
    differences: list[PracticeDifference]
    report: ReportView
    drivers: list[tuple[str, list[WorkloadDriver | None]]]  # (measure, each employee's figure), first-seen order

    @property
    def shared_tasks(self) -> int:
        return sum(1 for t in self.tasks if t.performers == len(self.labels))


def compare(consolidation: Consolidation, sources: list[RoleProfile]) -> RoleView:
    """sources: the source profiles in label order."""
    labels = [label(i) for i in range(len(sources))]
    index = {lbl: i for i, lbl in enumerate(labels)}
    source_tasks = [{_key(t.name): t for t in p.tasks} for p in sources]
    used: set[tuple[int, str]] = set()

    mapping = {_key(m.task_name): m for m in consolidation.task_map}
    rows = []
    for task in consolidation.profile.tasks:
        hours: list[float | None] = [None] * len(sources)
        m = mapping.get(_key(task.name))
        for variant in m.variants if m else []:
            i = index.get(variant.employee.strip())
            found = source_tasks[i].get(_key(variant.task_name)) if i is not None else None
            if found is None or (i, _key(found.name)) in used:
                continue
            used.add((i, _key(found.name)))
            hours[i] = (hours[i] or 0) + found.hours_per_week
        done = [h for h in hours if h is not None]
        average = sum(done) / len(sources) if sources else 0.0
        high = (
            len(done) >= 2
            and max(done) >= HIGH_VARIATION_RATIO * min(done)
            and max(done) - min(done) >= HIGH_VARIATION_HOURS
        )
        rows.append(
            TaskCompare(
                task=task.model_copy(update={"hours_per_week": round(average, 2)}),
                hours=hours,
                average=average,
                performers=len(done),
                high_variation=high,
            )
        )
    rows.sort(key=lambda r: r.average, reverse=True)

    unmapped = [
        (labels[i], t.name) for i, p in enumerate(sources) for t in p.tasks if (i, _key(t.name)) not in used
    ]

    system_users = {_key(m.system_name): {e.strip() for e in m.employees} for m in consolidation.system_map}
    systems = []
    for s in consolidation.profile.systems:
        users = system_users.get(_key(s.name))
        if users is None:  # not in the mapping: fall back to the systems each source profile lists
            flags = [any(_key(x.name) == _key(s.name) for x in p.systems) for p in sources]
        else:
            flags = [lbl in users for lbl in labels]
        systems.append((s.name, flags))

    drivers: dict[str, tuple[str, list[WorkloadDriver | None]]] = {}
    for i, p in enumerate(sources):
        for d in p.workload_drivers:
            name, values = drivers.setdefault(_key(d.name), (d.name, [None] * len(sources)))
            values[i] = values[i] or d

    profile = with_average_hours(consolidation.profile, rows)
    return RoleView(
        labels=labels,
        tasks=rows,
        totals=[sum(t.hours_per_week for t in p.tasks) for p in sources],
        systems=systems,
        unmapped=unmapped,
        differences=consolidation.differences,
        report=build_view(profile),
        drivers=list(drivers.values()),
    )


def with_average_hours(profile: RoleProfile, rows: list[TaskCompare]) -> RoleProfile:
    """The merged profile, with each task's hours set to the computed average per employee."""
    by_name = {_key(r.task.name): r.task.hours_per_week for r in rows}
    tasks = [t.model_copy(update={"hours_per_week": by_name.get(_key(t.name), t.hours_per_week)}) for t in profile.tasks]
    return profile.model_copy(update={"tasks": tasks})
