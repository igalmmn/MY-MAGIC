"""The shared schema: every agent writes into this structure (the "Work Knowledge Graph" of one role)."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

Frequency = Literal["daily", "weekly", "monthly", "quarterly", "yearly", "ad_hoc"]
Confidence = Literal["high", "medium", "low"]
Level = Literal["high", "medium", "low"]
SystemType = Literal[
    "ERP", "MES", "WMS", "CRM", "spreadsheet", "email", "messaging", "document", "paper", "other"
]
Action = Literal["eliminate", "simplify", "automate", "ai_agent", "keep_human"]
Source = Literal["interview", "survey", "system_log", "screen", "document"]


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
    confidence: Confidence = Field(description="How well the interview supports the details of this task")
    source: Source
    evidence: str = Field(description="A short quote or paraphrase from the source that supports this task")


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
