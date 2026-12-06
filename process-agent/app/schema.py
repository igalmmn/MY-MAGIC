"""The shared schema: every agent writes into this structure (the "Work Knowledge Graph" of one role)."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

Frequency = Literal["daily", "weekly", "monthly", "quarterly", "yearly", "ad_hoc"]
Confidence = Literal["high", "medium", "low"]
Level = Literal["high", "medium", "low"]
SystemType = Literal[
    "ERP", "MES", "WMS", "CRM", "spreadsheet", "email", "messaging", "document", "paper", "other"
]
Action = Literal["eliminate", "simplify", "automate", "ai_agent", "keep_human"]
Source = Literal["interview", "survey", "system_log", "screen", "document"]
# could the task be done from another site (a remote site of the company, a shared-service center, home)?
LocationFit = Literal["remote_ok", "partial", "on_site", "unknown"]


class Task(BaseModel):
    name: str = Field(description="Short task name, in Hebrew")
    description: str = Field(description="What the task is and why it is done")
    frequency: Frequency
    time_per_occurrence_minutes: Optional[float] = Field(
        description="Typical duration of one occurrence in minutes, if stated or estimable"
    )
    hours_per_week: float = Field(
        description="Estimated average hours per week spent on this task (frequency x duration)"
    )
    trigger: str = Field(description="What starts the task (event, request, schedule)")
    inputs: List[str]
    steps: List[str] = Field(description="Main steps in order, as the employee actually performs them")
    systems: List[str] = Field(description="Names of systems/tools used in this task")
    outputs: List[str]
    recipients: List[str] = Field(description="Who receives the output (role or department)")
    exceptions: List[str] = Field(description="Exceptions, edge cases and how they are handled")
    workarounds: List[str] = Field(description="Shadow tools or workarounds: Excel, WhatsApp, notes, etc.")
    pain_points: List[str]
    sites: List[str] = Field(
        description="Sites, plants or regions this task serves, when the company has several (e.g. 'אתר אסיה'); empty otherwise"
    )
    location_fit: LocationFit = Field(
        description=(
            "Could the task be done from another site or remotely: remote_ok (nothing ties it to the current site), "
            "partial (part of it, or with conditions), on_site (must stay), unknown (the interview did not show)"
        )
    )
    location_ties: List[str] = Field(
        description=(
            "What ties the task to the current site, as stated: physical goods or a warehouse, local customers or "
            "suppliers, face-to-face meetings, language, time zone, regulation, tacit knowledge; empty if nothing"
        )
    )
    confidence: Confidence = Field(description="How well the interview supports the details of this task")
    source: Source
    evidence: str = Field(description="A short quote or paraphrase from the source that supports this task")

    @model_validator(mode="before")
    @classmethod
    def _older_tasks(cls, data):
        """Tasks saved before the location fields existed load with them empty."""
        if isinstance(data, dict):
            data = {"sites": [], "location_fit": "unknown", "location_ties": [], **data}
        return data


class SystemUsage(BaseModel):
    name: str
    type: SystemType
    purpose: str = Field(description="What the employee actually uses it for")
    used_in_tasks: List[str] = Field(description="Names of tasks (from the tasks list) that use this system")
    hours_per_week: Optional[float]
    manual_transfers: List[str] = Field(
        description="Data copied or re-typed manually into or out of this system"
    )
    issues: List[str]


class Stakeholder(BaseModel):
    role: str = Field(description="Role or department, not a private person's name")
    interaction: str = Field(description="What is exchanged with them and how")


class ReportGroup(BaseModel):
    role: str = Field(description="Role of the people who report to this role, not their names")
    count: Optional[int] = Field(description="How many people in this role report directly, if known")


class OrgPosition(BaseModel):
    """Where the role sits: who it reports to, who reports to it, and what it may decide."""

    reports_to: str = Field(description="Role of the direct manager (not a name); empty if not known")
    dotted_line_to: List[str] = Field(
        description="Functional or indirect reporting (e.g. to the quality manager in a matrix); roles only"
    )
    direct_reports: List[ReportGroup] = Field(
        description="Who reports directly to this role; empty for a role with no reports"
    )
    management_hours_per_week: Optional[float] = Field(
        description="Hours a week spent managing people (assigning, guiding, approving their work), if the role has reports"
    )
    decides_alone: List[str] = Field(description="Decisions and approvals the role makes on its own")
    needs_approval: List[str] = Field(description="What the role must get approved, and by whom (role)")

    @property
    def team_size(self) -> int:
        return sum(g.count or 0 for g in self.direct_reports)

    @property
    def is_empty(self) -> bool:
        return not (self.reports_to or self.dotted_line_to or self.direct_reports or self.decides_alone or self.needs_approval)


EMPTY_ORG = {
    "reports_to": "", "dotted_line_to": [], "direct_reports": [], "management_hours_per_week": None,
    "decides_alone": [], "needs_approval": [],
}


class WorkloadDriver(BaseModel):
    """What sets the size of the work in the role: the numbers that make two people in one role differ."""

    name: str = Field(description="What is counted, in Hebrew, e.g. 'לקוחות פעילים', 'שורות הזמנה פתוחות', 'מק\"טים'")
    value: Optional[float] = Field(description="The number, if stated")
    note: str = Field(description="Context: key customers, a period, how variable it is; empty if none")


class Opportunity(BaseModel):
    task_name: str
    action: Action
    description: str = Field(description="Concrete proposal")
    value: Level
    effort: Level
    est_hours_saved_per_week: Optional[float]
    rationale: str


class RoleProfile(BaseModel):
    role_title: str
    department: str
    summary: str = Field(description="Executive summary of the role and the main findings, 3-5 sentences")
    purpose: str = Field(description="Why the role exists, in one or two sentences")
    responsibilities: List[str]
    org: OrgPosition = Field(
        description="Position in the organization: reporting lines up and down, and decision authority"
    )
    workload_drivers: List[WorkloadDriver] = Field(
        description="Volumes that drive the workload (customers, order lines, items, suppliers, shipments), as stated"
    )
    tasks: List[Task]
    systems: List[SystemUsage]
    stakeholders: List[Stakeholder]
    key_knowledge: List[str] = Field(
        description="Tacit knowledge that would be lost if the employee left (key-person risk)"
    )
    pain_points: List[str]
    opportunities: List[Opportunity]
    open_questions: List[str] = Field(
        description="Gaps, contradictions or estimates that need validation with the employee or manager"
    )

    @model_validator(mode="before")
    @classmethod
    def _older_profiles(cls, data):
        """Profiles saved before the org section and the workload drivers existed load with them empty."""
        if isinstance(data, dict):
            data = {"org": dict(EMPTY_ORG), "workload_drivers": [], **data}
        return data


# ---- consolidation: several interviews of the same role -> one profile ---------------------------

class TaskVariant(BaseModel):
    employee: str = Field(description="The employee's label exactly as given, e.g. 'עובד/ת 2'")
    task_name: str = Field(description="The task's name exactly as it appears in that employee's profile")


class TaskMapping(BaseModel):
    task_name: str = Field(description="Name of the task in the consolidated profile")
    variants: List[TaskVariant] = Field(
        description="Every source task merged into this task; empty only for a task no employee reported"
    )


class SystemMapping(BaseModel):
    system_name: str = Field(description="Name of the system in the consolidated profile")
    employees: List[str] = Field(description="Labels of the employees who use this system")


class PracticeDifference(BaseModel):
    topic: str = Field(description="Task or area where the employees work differently")
    description: str = Field(description="What each employee does differently, using their labels")
    recommendation: str = Field(description="Which practice to adopt or what to check, and why")


class Consolidation(BaseModel):
    profile: RoleProfile = Field(description="One profile of the role, merged from all the source profiles")
    task_map: List[TaskMapping] = Field(description="One entry per task in the consolidated profile")
    system_map: List[SystemMapping] = Field(description="One entry per system in the consolidated profile")
    differences: List[PracticeDifference] = Field(
        description="Meaningful differences in how the employees do the same work; the basis for a standard"
    )


# ---- system logs (ERP etc.) matched to the tasks of a profile ----------------------------------

class ActionRef(BaseModel):
    system: str = Field(description="The system's name exactly as in the log summary")
    action: str = Field(description="The action exactly as in the log summary")


class TaskActions(BaseModel):
    task_name: str = Field(description="Name of a task, exactly as in the profile")
    actions: List[ActionRef] = Field(description="Logged actions that are part of this task")


class ActivityNote(BaseModel):
    system: str
    action: str = Field(description="A logged action that belongs to no task of the profile, exactly as in the summary")
    description: str = Field(description="What this activity probably is, and which task it may be missing from")


class LogMatch(BaseModel):
    matches: List[TaskActions] = Field(description="One entry per task that has logged actions")
    other_activity: List[ActivityNote] = Field(
        description="Significant logged actions that match no task: work the interview may have missed"
    )
    insights: List[str] = Field(
        description="Findings from comparing the log with the profile, each a short Hebrew sentence for a manager"
    )


# ---- an occupational analysis (the manager's Excel) matched to the tasks of a profile -------------------

class BaselineTaskMatch(BaseModel):
    baseline_task: str = Field(description="A task of the occupational analysis, exactly as its name attribute")
    profile_tasks: List[str] = Field(
        description="Names of the profile's tasks, exactly as in the profile, that are this work; empty if none"
    )


class BaselineMatch(BaseModel):
    matches: List[BaselineTaskMatch] = Field(description="One entry per task of the occupational analysis")
    insights: List[str] = Field(
        description="Findings from comparing the analysis with the interview, each a short Hebrew sentence for a manager"
    )


# ---- the activity dictionary of a function: one shared list of activities, every interview mapped to it --------

ActivityKind = Literal["core", "support", "waste"]


class ActivityDraft(BaseModel):
    name: str = Field(description="Short activity name in Hebrew, a verb phrase that fits every employee's wording")
    definition: str = Field(
        description="One or two sentences: what the activity includes, and what it does not (the neighbouring activity)"
    )
    kind: ActivityKind = Field(
        description="core (the work the function exists for), support (needed but not the purpose: reports, "
        "coordination), waste (rework, chasing, duplicate entry, fixing errors)"
    )
    examples: List[str] = Field(description="Task names from the sources, exactly as given, that this activity covers")


class ActivityProposal(BaseModel):
    activities: List[ActivityDraft] = Field(description="The activities to add to the dictionary")
    notes: List[str] = Field(description="Short Hebrew notes for the manager: merges made, borderline cases")


class TaskActivities(BaseModel):
    task_name: str = Field(description="Name of a task, exactly as in the profile")
    activities: List[str] = Field(
        description="Names of the activities, exactly as in the dictionary or in new_activities, that this task is; "
        "usually one, more only when the task plainly spans several"
    )


class ActivityMatch(BaseModel):
    assignments: List[TaskActivities] = Field(description="One entry per task of the profile")
    new_activities: List[ActivityDraft] = Field(
        description="Activities to propose for tasks that fit no activity of the dictionary; empty when all fit"
    )
    insights: List[str] = Field(description="Short Hebrew notes for the manager about this mapping, at most 4")
