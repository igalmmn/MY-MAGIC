"""Claude calls: the interviewer (one chat turn at a time) and the synthesizer (transcript -> RoleProfile).

`DemoLLM` is a scripted stand-in with the same interface, for trying the app and for tests without an API key.
"""

import logging
import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic

from . import prompts
from .config import Settings
from .schema import (
    ActionRef,
    ActivityDraft,
    ActivityMatch,
    ActivityProposal,
    Consolidation,
    BaselineMatch,
    BaselineTaskMatch,
    LogMatch,
    RoleProfile,
    SystemMapping,
    TaskActions,
    TaskActivities,
    TaskMapping,
    TaskVariant,
)

FALLBACK_BETA = "server-side-fallback-2026-07-01"

REFUSAL_TEXT = "לא אוכל להמשיך בנושא הזה. בוא/י נחזור לתהליכי העבודה – על איזו משימה נדבר עכשיו?"
DEFAULT_CLOSING = "תודה רבה על הזמן! הראיון הסתיים, והממצאים יעברו לניתוח."


log = logging.getLogger(__name__)

# $ per million tokens: input, output, cache read, cache write (5 minutes). An estimate for the dashboard;
# the bill on the Claude Console is the source of truth.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "claude-opus-5": (5.0, 25.0, 0.50, 6.25),
    "claude-opus-4-8": (5.0, 25.0, 0.50, 6.25),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5),
}


class LLMError(RuntimeError):
    """A Claude call ended without a usable answer (refusal, truncation, API error)."""


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0

    @property
    def cost_usd(self) -> float:
        p_in, p_out, p_read, p_write = PRICES.get(self.model, PRICES["claude-opus-5-5"])
        return (
            self.input_tokens * p_in + self.output_tokens * p_out + self.cache_read * p_read + self.cache_write * p_write
        ) / 1_000_000


@contextmanager
def api_errors():
    """Turns API failures into an LLMError with a message the employee or manager can act on."""
    try:
        yield
    except anthropic.AuthenticationError as e:
        log.error("Claude API: authentication failed: %s", e)
        raise LLMError("מפתח ה-API של Claude חסר או לא תקין. פנו למנהל/ת המערכת.") from e
    except anthropic.PermissionDeniedError as e:
        log.error("Claude API: permission denied: %s", e)
        raise LLMError("למפתח ה-API אין הרשאה למודל. פנו למנהל/ת המערכת.") from e
    except anthropic.RateLimitError as e:
        log.warning("Claude API: rate limited: %s", e)
        raise LLMError("יש כרגע יותר מדי בקשות. נסו שוב בעוד דקה.") from e
    except anthropic.APIConnectionError as e:  # includes timeouts
        log.warning("Claude API: connection failed: %s", e)
        raise LLMError("אין חיבור לשירות של Claude. בדקו את החיבור ונסו שוב.") from e
    except anthropic.APIStatusError as e:
        log.error("Claude API: status %s: %s", e.status_code, e)
        if e.status_code >= 500:
            raise LLMError("השירות של Claude עמוס כרגע. נסו שוב בעוד רגע.") from e
        raise LLMError(f"שגיאה בקריאה ל-Claude ({e.status_code}).") from e


@dataclass
class InterviewTurn:
    text: str  # what the employee sees
    api_content: list[dict[str, Any]] | None  # assistant blocks to replay next turn; None = not replayed
    finished: bool = False
    finish_reason: str | None = None


class LLM(Protocol):
    def pop_usage(self) -> list[Usage]: ...

    def interview_turn(self, context: str, history: list[dict[str, Any]]) -> InterviewTurn: ...

    def synthesize(self, context: str, transcript: str, logs_text: str = "") -> RoleProfile: ...

    def match_log(self, context: str, profile: RoleProfile, logs_text: str) -> LogMatch: ...

    def revise(self, context: str, profile: RoleProfile, feedback: list[tuple[str, str, str]]) -> RoleProfile: ...

    def match_baseline(self, baseline_text: str, profile: RoleProfile) -> BaselineMatch: ...

    def propose_activities(self, function_name: str, dictionary_text: str, sources_text: str) -> ActivityProposal: ...

    def map_activities(self, dictionary_text: str, profile: RoleProfile) -> ActivityMatch: ...

    def consolidate(
        self, role_title: str, department: str, sources: list[tuple[str, RoleProfile, bool]]
    ) -> Consolidation: ...


@dataclass
class AnthropicLLM:
    settings: Settings
    client: anthropic.Anthropic = field(default_factory=anthropic.Anthropic)
    _local: threading.local = field(default_factory=threading.local, repr=False)

    def _record(self, message) -> None:
        """Usage of the calls this thread made; the app reads it with pop_usage() after each call."""
        u = getattr(message, "usage", None)
        if u is None:
            return
        usage = Usage(
            model=getattr(message, "model", None) or self.settings.model,
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        if not hasattr(self._local, "usage"):
            self._local.usage = []
        self._local.usage.append(usage)

    def pop_usage(self) -> list[Usage]:
        usage = getattr(self._local, "usage", [])
        self._local.usage = []
        return usage

    def _extra(self) -> dict[str, Any]:
        if not self.settings.fallbacks:
            return {}
        return {"betas": [FALLBACK_BETA], "fallbacks": "default"}

    def interview_turn(self, context: str, history: list[dict[str, Any]]) -> InterviewTurn:
        with api_errors():
            response = self._turn(context, history)
        self._record(response)

        if response.stop_reason == "refusal":
            return InterviewTurn(text=REFUSAL_TEXT, api_content=None)

        text = "\n\n".join(b.text for b in response.content if b.type == "text").strip()
        finish = next(
            (b for b in response.content if b.type == "tool_use" and b.name == "finish_interview"), None
        )
        if finish is not None:
            reason = finish.input.get("reason") if isinstance(finish.input, dict) else None
            return InterviewTurn(
                text=text or DEFAULT_CLOSING, api_content=None, finished=True, finish_reason=reason
            )
        if response.stop_reason == "max_tokens" and not text:
            raise LLMError("התשובה נקטעה לפני שנכתב טקסט.")

        # Replay every block unchanged (thinking and fallback blocks included) on the next turn.
        blocks = [b.to_dict() for b in response.content]
        return InterviewTurn(text=text, api_content=blocks)

    def _turn(self, context: str, history: list[dict[str, Any]]):
        return self.client.beta.messages.create(
            model=self.settings.model,
            max_tokens=16000,
            system=[
                {"type": "text", "text": prompts.INTERVIEWER_SYSTEM},
                {"type": "text", "text": context},
            ],
            tools=[prompts.FINISH_TOOL],
            output_config={"effort": self.settings.interview_effort},
            cache_control={"type": "ephemeral"},  # caches the growing conversation prefix
            messages=history,
            **self._extra(),
        )

    def synthesize(self, context: str, transcript: str, logs_text: str = "") -> RoleProfile:
        return self._profile_call(
            prompts.SYNTHESIZER_SYSTEM, prompts.synthesis_request(context, transcript, logs_text), "לנתח את התמליל"
        )

    def match_log(self, context: str, profile: RoleProfile, logs_text: str) -> LogMatch:
        request = prompts.log_match_request(context, profile.model_dump_json(indent=1), logs_text)
        return self._profile_call(prompts.LOG_MATCH_SYSTEM, request, "לנתח את הלוג", LogMatch)

    def match_baseline(self, baseline_text: str, profile: RoleProfile) -> BaselineMatch:
        request = prompts.baseline_match_request(baseline_text, profile.model_dump_json(indent=1))
        return self._profile_call(prompts.BASELINE_MATCH_SYSTEM, request, "להשוות לניתוח העיסוקים", BaselineMatch)

    def propose_activities(self, function_name: str, dictionary_text: str, sources_text: str) -> ActivityProposal:
        request = prompts.activity_propose_request(function_name, dictionary_text, sources_text)
        return self._profile_call(prompts.ACTIVITY_PROPOSE_SYSTEM, request, "להציע פעילויות", ActivityProposal)

    def map_activities(self, dictionary_text: str, profile: RoleProfile) -> ActivityMatch:
        request = prompts.activity_map_request(dictionary_text, profile.model_dump_json(indent=1))
        return self._profile_call(prompts.ACTIVITY_MAP_SYSTEM, request, "לשייך לפעילויות", ActivityMatch)

    def revise(self, context: str, profile: RoleProfile, feedback: list[tuple[str, str, str]]) -> RoleProfile:
        request = prompts.revision_request(context, profile.model_dump_json(indent=1), feedback)
        return self._profile_call(prompts.REVISER_SYSTEM, request, "לעדכן את האפיון")

    def consolidate(
        self, role_title: str, department: str, sources: list[tuple[str, RoleProfile, bool]]
    ) -> Consolidation:
        request = prompts.consolidation_request(
            role_title, department, [(label, p.model_dump_json(indent=1), ok) for label, p, ok in sources]
        )
        return self._profile_call(prompts.CONSOLIDATOR_SYSTEM, request, "לאחד את האפיונים", Consolidation)

    def _profile_call(self, system: str, request: str, what: str, output=RoleProfile):
        with api_errors(), self.client.beta.messages.stream(
            model=self.settings.model,
            max_tokens=64000,
            system=system,
            output_config={"effort": self.settings.synthesis_effort},
            output_format=output,
            messages=[{"role": "user", "content": request}],
            **self._extra(),
        ) as stream:
            message = stream.get_final_message()
        self._record(message)

        if message.stop_reason == "refusal":
            raise LLMError(f"המודל סירב {what}.")
        if message.stop_reason == "max_tokens":
            raise LLMError("האפיון ארוך מדי ונקטע. נסו שוב.")
        if message.parsed_output is None:
            raise LLMError("לא התקבל אפיון תקין מהמודל.")
        return message.parsed_output


# ----------------------------------------------------------------------------------------------
# Demo mode: a scripted interviewer and a fixed sample profile.

DEMO_QUESTIONS = [
    "שלום! אני הסוכן שמנתח תהליכי עבודה. זו לא הערכת ביצועים – המטרה היא להבין איך העבודה שלך נעשית בפועל, "
    "כדי להוריד ממך עבודה מיותרת. ייקח כ-30 דקות. נתחיל: מה המטרה העיקרית של התפקיד שלך?",
    "תודה. למי את/ה מדווח/ת – לאיזה תפקיד? והאם יש עובדים שמדווחים אליך?",
    "ספר/י לי על יום עבודה רגיל – מה הדבר הראשון שאת/ה עושה בבוקר?",
    "אילו משימות חוזרות יש לך במהלך השבוע? ולכל אחת, בערך כמה זמן היא לוקחת?",
    "בכמה לקוחות או ספקים את/ה מטפל/ת, ובערך כמה שורות הזמנה פתוחות יש לך?",
    "בוא/י נעמיק במשימה שלוקחת הכי הרבה זמן. מה מפעיל אותה, ובאילו מערכות את/ה עובד/ת בה?",
    "האם יש במשימה הזו משהו שמחייב להיות כאן פיזית – מחסן, סחורה, פגישות, או ספקים מקומיים?",
    "האם יש מקומות שבהם את/ה מעתיק/ה נתונים ידנית ממערכת אחת לאחרת, או משתמש/ת ב-Excel או בוואטסאפ בצד?",
    "מה הכי מתסכל אותך בעבודה היום, ומה היית משנה אם היה אפשר?",
]
DEMO_SUMMARY = (
    "לסיכום, הבנתי שרוב הזמן שלך הולך על עדכון הזמנות ותיאום מול ספקים, בעבודה בין ה-ERP ל-Excel, "
    "ושההעתקה הידנית בין המערכות היא נקודת הכאב העיקרית. זה מדויק?"
)


class DemoLLM:
    def pop_usage(self) -> list[Usage]:
        return []  # no API calls

    def interview_turn(self, context: str, history: list[dict[str, Any]]) -> InterviewTurn:
        asked = sum(1 for m in history if m["role"] == "assistant")
        if asked < len(DEMO_QUESTIONS):
            text = DEMO_QUESTIONS[asked]
        elif asked == len(DEMO_QUESTIONS):
            text = DEMO_SUMMARY
        else:
            return InterviewTurn(text=DEFAULT_CLOSING, api_content=None, finished=True, finish_reason="completed")
        return InterviewTurn(text=text, api_content=[{"type": "text", "text": text}])

    def synthesize(self, context: str, transcript: str, logs_text: str = "") -> RoleProfile:
        return demo_profile(variant=sum(map(ord, context)) % 3)

    def match_log(self, context: str, profile: RoleProfile, logs_text: str) -> LogMatch:
        # Scripted stand-in: actions whose description shares a word with a task's name belong to it.
        rows = [line.split(" | ") for line in logs_text.splitlines() if line.count(" | ") >= 5]
        system = logs_text.split('system="')[1].split('"')[0] if 'system="' in logs_text else "ERP"
        matches, used = [], set()
        for t in profile.tasks:
            words = {w for w in t.name.split() if len(w) > 2}
            refs = [r[0] for r in rows[1:] if r[0] not in used and words & set(r[1].split())]
            used.update(refs)
            if refs:
                matches.append(TaskActions(task_name=t.name, actions=[ActionRef(system=system, action=a) for a in refs]))
        return LogMatch(
            matches=matches,
            other_activity=[],
            insights=["(הדגמה) השיוך נעשה לפי מילים משותפות בין שם המשימה לתיאור הפעולה, בלי Claude."],
        )

    def match_baseline(self, baseline_text: str, profile: RoleProfile) -> BaselineMatch:
        # Scripted stand-in: a task of the sheet matches the profile's tasks that share a word with it.
        names = re.findall(r'<task name="([^"]*)">', baseline_text)
        words = _demo_words
        return BaselineMatch(
            matches=[
                BaselineTaskMatch(baseline_task=n, profile_tasks=[t.name for t in profile.tasks if words(n) & words(t.name)])
                for n in names
            ],
            insights=["(הדגמה) השיוך נעשה לפי מילים משותפות בשמות המשימות, בלי Claude."],
        )

    def propose_activities(self, function_name: str, dictionary_text: str, sources_text: str) -> ActivityProposal:
        # Scripted stand-in: every task name of the sources that shares no word with the dictionary is an activity.
        known = [n for n in re.findall(r'<activity name="([^"]*)"', dictionary_text)]
        drafts: dict[str, ActivityDraft] = {}
        for name in re.findall(r'<task name="([^"]*)"', sources_text):
            if any(_demo_words(name) & _demo_words(k) for k in known + list(drafts)):
                continue
            drafts[name] = ActivityDraft(name=name, definition=f"כל העבודה של {name}.", kind="core", examples=[name])
        return ActivityProposal(
            activities=list(drafts.values()),
            notes=["(הדגמה) כל משימה בלי מילה משותפת עם המילון הפכה לפעילות, בלי Claude."],
        )

    def map_activities(self, dictionary_text: str, profile: RoleProfile) -> ActivityMatch:
        # Scripted stand-in: a task belongs to the activities that share a word with it; otherwise a new activity.
        known = re.findall(r'<activity name="([^"]*)"', dictionary_text)
        assignments, new = [], []
        for t in profile.tasks:
            hits = [k for k in known if _demo_words(k) & _demo_words(t.name)]
            if not hits:
                new.append(ActivityDraft(name=t.name, definition=f"כל העבודה של {t.name}.", kind="core", examples=[t.name]))
                hits = [t.name]
            assignments.append(TaskActivities(task_name=t.name, activities=hits))
        return ActivityMatch(
            assignments=assignments,
            new_activities=new,
            insights=["(הדגמה) השיוך נעשה לפי מילים משותפות בשמות, בלי Claude."],
        )

    def revise(self, context: str, profile: RoleProfile, feedback: list[tuple[str, str, str]]) -> RoleProfile:
        # Scripted stand-in: drop the answered questions and note the comments in the summary.
        answered = {question for _, question, _ in feedback if question}
        comments = [answer for _, question, answer in feedback if not question]
        data = profile.model_dump()
        data["open_questions"] = [q for q in profile.open_questions if q not in answered]
        if comments:
            data["summary"] = profile.summary + " (עודכן לפי הערות האימות.)"
        return RoleProfile.model_validate(data)

    def consolidate(
        self, role_title: str, department: str, sources: list[tuple[str, RoleProfile, bool]]
    ) -> Consolidation:
        # Scripted stand-in: tasks and systems with the same name are the same; the first profile is the base.
        tasks, task_map, systems, system_map = {}, {}, {}, {}
        for label, p, _ in sources:
            for t in p.tasks:
                tasks.setdefault(t.name, t)
                task_map.setdefault(t.name, []).append(TaskVariant(employee=label, task_name=t.name))
            for s in p.systems:
                systems.setdefault(s.name, s)
                system_map.setdefault(s.name, []).append(label)
        base = sources[0][1].model_copy(
            update={
                "tasks": list(tasks.values()),
                "systems": list(systems.values()),
                "summary": f"אפיון מאוחד מ-{len(sources)} ראיונות. " + sources[0][1].summary,
            }
        )
        return Consolidation(
            profile=base,
            task_map=[TaskMapping(task_name=n, variants=v) for n, v in task_map.items()],
            system_map=[SystemMapping(system_name=n, employees=e) for n, e in system_map.items()],
            differences=[
                {
                    "topic": "מעקב מול ספקים",
                    "description": "חלק מהעובדים מרכזים את תשובות הספקים בקובץ Excel, ואחרים מעדכנים ישירות ב-ERP.",
                    "recommendation": "לאמץ עדכון ישיר ב-ERP כסטנדרט, ולבטל את הקובץ המקביל.",
                }
            ],
        )


def _demo_words(text: str) -> set[str]:
    common = {"מול", "של", "עם", "את", "לפי", "עבור", "בין"}
    return {w for w in re.split(r"[\s\-–/\\,]+", text) if len(w) > 2 and w not in common}


DEMO_VARIANTS = [1.0, 1.6, 0.6]  # hour multipliers, so demo interviews of one role differ


def demo_profile(variant: int = 0) -> RoleProfile:
    profile = _demo_profile()
    if variant:
        factor = DEMO_VARIANTS[variant % len(DEMO_VARIANTS)]
        for t in profile.tasks:
            t.hours_per_week = round(t.hours_per_week * factor, 1)
            if t.time_per_occurrence_minutes:
                t.time_per_occurrence_minutes = round(t.time_per_occurrence_minutes * factor)
    return profile


def _demo_profile() -> RoleProfile:
    return RoleProfile.model_validate(
        {
            "role_title": "מתאם/ת הזמנות",
            "department": "רכש ולוגיסטיקה",
            "summary": (
                "התפקיד מתאם בין הזמנות לקוח, ספקים והייצור. כ-60% מהזמן הולך על עדכון הזמנות ומעקב מול ספקים, "
                "רובו בהעתקה ידנית בין ה-ERP לקובץ Excel. ההזדמנות הבולטת: חיבור אוטומטי בין המערכות וסוכן AI "
                "שמסכם תשובות ספקים, עם חיסכון משוער של כ-8 שעות בשבוע."
            ),
            "purpose": "להבטיח שהזמנות לקוח יסופקו בזמן, על ידי תיאום בין ספקים, מלאי וייצור.",
            "responsibilities": ["קליטת הזמנות ועדכונן ב-ERP", "מעקב מול ספקים", "דיווח שבועי למנהל הרכש"],
            "org": {
                "reports_to": "מנהל/ת רכש ולוגיסטיקה",
                "dotted_line_to": ["מנהל/ת שירות לקוחות (בנושא תאריכי אספקה ללקוחות)"],
                "direct_reports": [],
                "management_hours_per_week": None,
                "decides_alone": ["עדכון תאריכי אספקה בהזמנה בתוך טווח של שבוע", "בחירת ספק חלופי מתוך רשימת ספקים מאושרים"],
                "needs_approval": [
                    "שינוי מחיר בהזמנה – מנהל/ת רכש ולוגיסטיקה",
                    "דחיית אספקה ללקוח אסטרטגי – מנהל/ת שירות לקוחות",
                ],
            },
            "workload_drivers": [
                {"name": "לקוחות פעילים", "value": 12, "note": "שני לקוחות מרכזיים מייצרים כמחצית מהשינויים"},
                {"name": "שורות הזמנה פתוחות", "value": 450, "note": "עולה לכ-600 בסוף רבעון"},
                {"name": "ספקים במעקב", "value": 25, "note": ""},
            ],
            "tasks": [
                {
                    "name": "עדכון הזמנות ב-ERP",
                    "description": "הקלדת שינויים בהזמנות שמגיעים במייל מהלקוחות",
                    "frequency": "daily",
                    "time_per_occurrence_minutes": 90,
                    "hours_per_week": 7.5,
                    "trigger": "מייל מלקוח עם שינוי",
                    "inputs": ["מייל לקוח"],
                    "steps": ["קריאת המייל", "איתור ההזמנה ב-ERP", "עדכון כמויות ותאריכים", "עדכון קובץ המעקב"],
                    "systems": ["ERP", "Outlook", "Excel"],
                    "outputs": ["הזמנה מעודכנת"],
                    "recipients": ["תכנון ייצור"],
                    "exceptions": ["שינוי אחרי שחרור לייצור דורש אישור מנהל"],
                    "workarounds": ["קובץ Excel מקביל למעקב"],
                    "pain_points": ["הקלדה כפולה ב-ERP וב-Excel"],
                    "sites": ["ישראל"], "location_fit": "remote_ok", "location_ties": [],
                    "confidence": "high",
                    "source": "interview",
                    "evidence": "כל בוקר אני עוברת על המיילים ומעדכנת כל הזמנה פעמיים",
                },
                {
                    "name": "מעקב מול ספקים",
                    "description": "בדיקת מועדי אספקה מול ספקים וטיפול בעיכובים",
                    "frequency": "daily",
                    "time_per_occurrence_minutes": 60,
                    "hours_per_week": 5,
                    "trigger": "רשימת הזמנות פתוחות",
                    "inputs": ["דוח הזמנות פתוחות"],
                    "steps": ["הפקת דוח", "שיחות ומיילים לספקים", "עדכון תאריכים"],
                    "systems": ["ERP", "WhatsApp", "Excel"],
                    "outputs": ["תאריכי אספקה מעודכנים"],
                    "recipients": ["תכנון ייצור", "שירות לקוחות"],
                    "exceptions": ["ספק שלא עונה – הסלמה למנהל הרכש אחרי יומיים"],
                    "workarounds": ["קבוצת WhatsApp עם ספקים"],
                    "pain_points": ["תשובות מפוזרות בין מייל לוואטסאפ"],
                    "sites": ["ישראל"], "location_fit": "partial", "location_ties": ["ספקים מקומיים שעונים רק בטלפון ובעברית", "לפעמים צריך לגשת למחסן לבדוק אם הסחורה הגיעה"],
                    "confidence": "medium",
                    "source": "interview",
                    "evidence": "חצי מהספקים עונים רק בוואטסאפ",
                },
                {
                    "name": "דוח שבועי למנהל הרכש",
                    "description": "סיכום הזמנות פתוחות ועיכובים",
                    "frequency": "weekly",
                    "time_per_occurrence_minutes": 120,
                    "hours_per_week": 2,
                    "trigger": "יום חמישי",
                    "inputs": ["קובץ המעקב"],
                    "steps": ["ייצוא נתונים", "עיצוב ב-Excel", "שליחה במייל"],
                    "systems": ["Excel", "Outlook"],
                    "outputs": ["דוח שבועי"],
                    "recipients": ["מנהל רכש"],
                    "exceptions": [],
                    "workarounds": [],
                    "pain_points": ["עבודה ידנית שחוזרת כל שבוע"],
                    "sites": [], "location_fit": "remote_ok", "location_ties": [],
                    "confidence": "medium",
                    "source": "interview",
                    "evidence": "כל חמישי אני מבזבזת שעתיים על הדוח",
                },
            ],
            "systems": [
                {
                    "name": "ERP",
                    "type": "ERP",
                    "purpose": "ניהול הזמנות ותאריכי אספקה",
                    "used_in_tasks": ["עדכון הזמנות ב-ERP", "מעקב מול ספקים"],
                    "hours_per_week": 8,
                    "manual_transfers": ["שינויים ממיילי לקוחות מוקלדים ידנית"],
                    "issues": ["מסך העדכון איטי"],
                },
                {
                    "name": "Excel",
                    "type": "spreadsheet",
                    "purpose": "קובץ מעקב מקביל ודוח שבועי",
                    "used_in_tasks": ["עדכון הזמנות ב-ERP", "דוח שבועי למנהל הרכש"],
                    "hours_per_week": 4,
                    "manual_transfers": ["העתקת נתונים מה-ERP לקובץ המעקב"],
                    "issues": ["גרסאות לא מסונכרנות"],
                },
                {
                    "name": "WhatsApp",
                    "type": "messaging",
                    "purpose": "תקשורת עם ספקים",
                    "used_in_tasks": ["מעקב מול ספקים"],
                    "hours_per_week": None,
                    "manual_transfers": ["תאריכי אספקה מוקלדים ידנית ל-ERP"],
                    "issues": [],
                },
            ],
            "stakeholders": [
                {"role": "תכנון ייצור", "interaction": "מקבלים עדכוני הזמנות ותאריכים"},
                {"role": "ספקים", "interaction": "אישור מועדי אספקה במייל ובוואטסאפ"},
            ],
            "key_knowledge": ["אילו ספקים נוטים לאחר ודורשים מעקב יומי"],
            "pain_points": ["הקלדה כפולה ב-ERP וב-Excel", "מידע מספקים מפוזר בין ערוצים"],
            "opportunities": [
                {
                    "task_name": "עדכון הזמנות ב-ERP",
                    "action": "ai_agent",
                    "description": "סוכן שקורא מיילי לקוחות ומכין טיוטת עדכון ב-ERP לאישור",
                    "value": "high",
                    "effort": "medium",
                    "est_hours_saved_per_week": 4,
                    "rationale": "מיילים לא מובנים, אך השינויים חוזרים על עצמם",
                },
                {
                    "task_name": "דוח שבועי למנהל הרכש",
                    "action": "automate",
                    "description": "דוח אוטומטי מה-ERP שנשלח כל חמישי",
                    "value": "medium",
                    "effort": "low",
                    "est_hours_saved_per_week": 2,
                    "rationale": "חוקים ברורים, אותו פורמט כל שבוע",
                },
                {
                    "task_name": "עדכון הזמנות ב-ERP",
                    "action": "eliminate",
                    "description": "לבטל את קובץ ה-Excel המקביל ולעבוד רק מה-ERP",
                    "value": "medium",
                    "effort": "low",
                    "est_hours_saved_per_week": 2,
                    "rationale": "הקובץ משכפל מידע שקיים ב-ERP",
                },
            ],
            "open_questions": ["האם יש דוח הזמנות פתוחות מוכן ב-ERP?", "כמה ספקים עובדים רק בוואטסאפ?"],
        }
    )


def make_llm(settings: Settings) -> LLM:
    return DemoLLM() if settings.demo else AnthropicLLM(settings)
