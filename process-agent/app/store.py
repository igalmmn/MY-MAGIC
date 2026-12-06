"""SQLite storage: interviews, their messages, and the role profiles built from them. Data stays on your server."""

import json
import secrets
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import BaselineMatch, Consolidation, LogMatch, RoleProfile
from .erp_log import LogSummary
from .survey import Survey

SCHEMA = """
CREATE TABLE IF NOT EXISTS interviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token TEXT UNIQUE NOT NULL,
    employee_name TEXT NOT NULL,
    role_title TEXT NOT NULL,
    department TEXT NOT NULL,
    notes TEXT NOT NULL,
    status TEXT NOT NULL,            -- new | active | completed | analyzed | in_review | validated
    created_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    interview_id INTEGER NOT NULL REFERENCES interviews(id),
    role TEXT NOT NULL,              -- user | assistant
    display_text TEXT NOT NULL,      -- what people see in the chat and the transcript
    api_content TEXT,                -- JSON sent to Claude on later turns; NULL = not sent
    visible INTEGER NOT NULL,        -- 0 for the hidden kickoff message
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    interview_id INTEGER NOT NULL REFERENCES interviews(id),
    profile_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    interview_id INTEGER NOT NULL REFERENCES interviews(id),
    author TEXT NOT NULL,            -- employee | manager
    question TEXT NOT NULL,          -- the open question answered; '' for a general comment
    answer TEXT NOT NULL,
    incorporated INTEGER NOT NULL DEFAULT 0,  -- 1 once the reviser folded it into a profile
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    interview_id INTEGER NOT NULL REFERENCES interviews(id),
    profile_id INTEGER NOT NULL REFERENCES profiles(id),
    role TEXT NOT NULL,              -- employee | manager
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS surveys (     -- the questionnaire before the interview
    interview_id INTEGER PRIMARY KEY REFERENCES interviews(id),
    answers_json TEXT NOT NULL,
    submitted_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS system_logs (  -- activity logs from the ERP and other systems; only a summary is kept
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    interview_id INTEGER NOT NULL REFERENCES interviews(id),
    filename TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS log_matches (  -- which logged actions belong to which task of a profile version
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    interview_id INTEGER NOT NULL REFERENCES interviews(id),
    profile_id INTEGER NOT NULL REFERENCES profiles(id),
    match_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS roles (       -- a role consolidated from several interviews
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    department TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS role_members (
    role_id INTEGER NOT NULL REFERENCES roles(id),
    interview_id INTEGER NOT NULL REFERENCES interviews(id),
    PRIMARY KEY (role_id, interview_id)
);
CREATE TABLE IF NOT EXISTS role_profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role_id INTEGER NOT NULL REFERENCES roles(id),
    consolidation_json TEXT NOT NULL,
    sources_json TEXT NOT NULL,      -- [{"interview_id", "profile_id", "label"}] the consolidation was built from
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS org_aliases (  -- role titles the manager linked to an interviewed role, for the org map
    alias TEXT PRIMARY KEY,          -- normalized title as it appears in a profile
    target TEXT NOT NULL             -- normalized title of the interviewed role
);
CREATE TABLE IF NOT EXISTS baseline_imports (  -- an occupational analysis the manager uploaded (Excel)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    warnings_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS baseline_people (   -- one person of that analysis, and the interview of the same person
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    import_id INTEGER NOT NULL REFERENCES baseline_imports(id),
    person_json TEXT NOT NULL,
    interview_id INTEGER REFERENCES interviews(id),
    match_json TEXT,                -- Claude's mapping of the analysis' tasks to the profile's tasks
    match_profile_id INTEGER,       -- the profile version that mapping was made for
    matched_at TEXT
);
CREATE TABLE IF NOT EXISTS functions (   -- a function of the organization (e.g. supply chain), with its own activity dictionary
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS activities (  -- the activity dictionary: one shared list of activities per function
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    function_id INTEGER NOT NULL REFERENCES functions(id),
    code TEXT NOT NULL,
    name TEXT NOT NULL,
    definition TEXT NOT NULL,
    kind TEXT NOT NULL,              -- core | support | waste
    status TEXT NOT NULL,            -- approved | proposed (by Claude or from the analysis, waiting for the manager)
    source TEXT NOT NULL,            -- where it came from: manager | analysis | claude | mapping
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS activity_maps (  -- an interview of the function, and its tasks mapped to the dictionary
    interview_id INTEGER PRIMARY KEY REFERENCES interviews(id),
    function_id INTEGER NOT NULL REFERENCES functions(id),
    profile_id INTEGER,              -- the profile version the mapping was made for; NULL = not mapped yet
    map_json TEXT NOT NULL,          -- {task name: [activity ids]}
    insights_json TEXT NOT NULL,
    mapped_at TEXT
);
CREATE TABLE IF NOT EXISTS api_usage (    -- tokens and estimated cost of every Claude call
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    interview_id INTEGER REFERENCES interviews(id),
    role_id INTEGER REFERENCES roles(id),
    kind TEXT NOT NULL,              -- interview | synthesize | revise | match_log | consolidate | match_baseline | propose_activities | map_activities
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cache_read INTEGER NOT NULL,
    cache_write INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    created_at TEXT NOT NULL
);
"""

# Columns added after the first release; added to existing databases on startup.
MIGRATIONS = [
    ("profiles", "author", "TEXT NOT NULL DEFAULT 'ai'"),  # ai | employee | manager
    ("profiles", "note", "TEXT NOT NULL DEFAULT ''"),
    ("messages", "via", "TEXT NOT NULL DEFAULT 'text'"),  # text | voice (transcribed from speech)
    ("interviews", "survey", "INTEGER NOT NULL DEFAULT 0"),  # 1 = questionnaire before the interview
    ("interviews", "feedback_score", "INTEGER"),  # the employee's 1-5 rating of the interview itself
    ("interviews", "feedback_text", "TEXT NOT NULL DEFAULT ''"),
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Interview:
    id: int
    token: str
    employee_name: str
    role_title: str
    department: str
    notes: str
    status: str
    created_at: str
    completed_at: str | None
    survey: int = 0
    feedback_score: int | None = None
    feedback_text: str = ""


@dataclass
class Message:
    role: str
    display_text: str
    api_content: Any
    visible: bool
    via: str = "text"


class Store:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)
            for table, column, decl in MIGRATIONS:
                existing = {r["name"] for r in self._db.execute(f"PRAGMA table_info({table})")}
                if column not in existing:
                    self._db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
            self._db.commit()

    def _one(self, sql: str, args: tuple) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(sql, args).fetchone()

    def _write(self, sql: str, args: tuple) -> int:
        with self._lock:
            cur = self._db.execute(sql, args)
            self._db.commit()
            return cur.lastrowid

    # interviews
    def create_interview(
        self, employee_name: str, role_title: str, department: str, notes: str, survey: bool = False
    ) -> Interview:
        token = secrets.token_urlsafe(16)
        new_id = self._write(
            "INSERT INTO interviews (token, employee_name, role_title, department, notes, status, created_at, survey)"
            " VALUES (?, ?, ?, ?, ?, 'new', ?, ?)",
            (token, employee_name.strip(), role_title.strip(), department.strip(), notes.strip(), _now(), int(survey)),
        )
        return self.get_interview(new_id)

    def get_interview(self, interview_id: int) -> Interview | None:
        row = self._one("SELECT * FROM interviews WHERE id = ?", (interview_id,))
        return Interview(**dict(row)) if row else None

    def get_by_token(self, token: str) -> Interview | None:
        row = self._one("SELECT * FROM interviews WHERE token = ?", (token,))
        return Interview(**dict(row)) if row else None

    def list_interviews(self) -> list[Interview]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM interviews ORDER BY id DESC").fetchall()
        return [Interview(**dict(r)) for r in rows]

    def set_status(self, interview_id: int, status: str) -> None:
        if status == "completed":
            self._write(
                "UPDATE interviews SET status = ?, completed_at = ? WHERE id = ?", (status, _now(), interview_id)
            )
        else:
            self._write("UPDATE interviews SET status = ? WHERE id = ?", (status, interview_id))

    # messages
    def add_message(
        self,
        interview_id: int,
        role: str,
        display_text: str,
        api_content: Any,
        visible: bool = True,
        via: str = "text",
    ) -> int:
        payload = None if api_content is None else json.dumps(api_content, ensure_ascii=False)
        return self._write(
            "INSERT INTO messages (interview_id, role, display_text, api_content, visible, created_at, via)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (interview_id, role, display_text, payload, int(visible), _now(), via),
        )

    def delete_message(self, message_id: int) -> None:
        self._write("DELETE FROM messages WHERE id = ?", (message_id,))

    def has_reply(self, interview_id: int) -> bool:
        return self._one("SELECT 1 FROM messages WHERE interview_id = ? AND role = 'assistant'", (interview_id,)) is not None

    def save_feedback(self, interview_id: int, score: int, text: str) -> None:
        self._write(
            "UPDATE interviews SET feedback_score = ?, feedback_text = ? WHERE id = ?", (score, text, interview_id)
        )

    # org map
    def aliases(self) -> dict[str, str]:
        with self._lock:
            rows = self._db.execute("SELECT alias, target FROM org_aliases ORDER BY alias").fetchall()
        return {r["alias"]: r["target"] for r in rows}

    def set_alias(self, alias: str, target: str) -> None:
        self._write("INSERT OR REPLACE INTO org_aliases (alias, target) VALUES (?, ?)", (alias, target))

    def delete_alias(self, alias: str) -> None:
        self._write("DELETE FROM org_aliases WHERE alias = ?", (alias,))

    # usage
    def add_usage(self, usage, kind: str, interview_id: int | None = None, role_id: int | None = None) -> None:
        self._write(
            "INSERT INTO api_usage (interview_id, role_id, kind, model, input_tokens, output_tokens, cache_read,"
            " cache_write, cost_usd, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                interview_id, role_id, kind, usage.model, usage.input_tokens, usage.output_tokens,
                usage.cache_read, usage.cache_write, usage.cost_usd, _now(),
            ),
        )

    def cost_by_interview(self) -> dict[int, float]:
        with self._lock:
            rows = self._db.execute(
                "SELECT interview_id, SUM(cost_usd) AS c FROM api_usage WHERE interview_id IS NOT NULL GROUP BY interview_id"
            ).fetchall()
        return {r["interview_id"]: r["c"] for r in rows}

    def usage_summary(self) -> dict[str, Any]:
        row = self._one(
            "SELECT COUNT(*) AS calls, COALESCE(SUM(cost_usd), 0) AS cost, COALESCE(SUM(input_tokens + cache_read"
            " + cache_write), 0) AS input, COALESCE(SUM(output_tokens), 0) AS output FROM api_usage",
            (),
        )
        return dict(row)

    def messages(self, interview_id: int) -> list[Message]:
        with self._lock:
            rows = self._db.execute(
                "SELECT role, display_text, api_content, visible, via FROM messages WHERE interview_id = ? ORDER BY id",
                (interview_id,),
            ).fetchall()
        return [
            Message(
                role=r["role"],
                display_text=r["display_text"],
                api_content=None if r["api_content"] is None else json.loads(r["api_content"]),
                visible=bool(r["visible"]),
                via=r["via"],
            )
            for r in rows
        ]

    def api_history(self, interview_id: int) -> list[dict[str, Any]]:
        return [{"role": m.role, "content": m.api_content} for m in self.messages(interview_id) if m.api_content is not None]

    def transcript(self, interview_id: int) -> str:
        def speaker(m: Message) -> str:
            if m.role == "assistant":
                return "מראיין"
            return "עובד/ת (בקול, תומלל)" if m.via == "voice" else "עובד/ת"

        return "\n\n".join(f"{speaker(m)}: {m.display_text}" for m in self.messages(interview_id) if m.visible)

    # profiles (every save is a new version; the latest is the current one)
    def save_profile(self, interview_id: int, profile: RoleProfile, author: str = "ai", note: str = "") -> int:
        return self._write(
            "INSERT INTO profiles (interview_id, profile_json, created_at, author, note) VALUES (?, ?, ?, ?, ?)",
            (interview_id, profile.model_dump_json(), _now(), author, note),
        )

    def latest_profile(self, interview_id: int) -> RoleProfile | None:
        version = self.latest_version(interview_id)
        return version.profile if version else None

    def latest_version(self, interview_id: int) -> "ProfileVersion | None":
        row = self._one("SELECT * FROM profiles WHERE interview_id = ? ORDER BY id DESC LIMIT 1", (interview_id,))
        return ProfileVersion.from_row(row) if row else None

    def get_version(self, profile_id: int) -> "ProfileVersion | None":
        row = self._one("SELECT * FROM profiles WHERE id = ?", (profile_id,))
        return ProfileVersion.from_row(row) if row else None

    def versions(self, interview_id: int) -> list["ProfileVersion"]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM profiles WHERE interview_id = ? ORDER BY id", (interview_id,)
            ).fetchall()
        return [ProfileVersion.from_row(r) for r in rows]

    # reviews: answers to open questions and general comments
    def add_review(self, interview_id: int, author: str, question: str, answer: str) -> None:
        self._write(
            "INSERT INTO reviews (interview_id, author, question, answer, created_at) VALUES (?, ?, ?, ?, ?)",
            (interview_id, author, question.strip(), answer.strip(), _now()),
        )

    def reviews(self, interview_id: int, pending_only: bool = False) -> list["Review"]:
        sql = "SELECT * FROM reviews WHERE interview_id = ?" + (" AND incorporated = 0" if pending_only else "")
        with self._lock:
            rows = self._db.execute(sql + " ORDER BY id", (interview_id,)).fetchall()
        return [Review(**{k: r[k] for k in ("id", "author", "question", "answer", "incorporated", "created_at")})
                for r in rows]

    def mark_incorporated(self, review_ids: list[int]) -> None:
        with self._lock:
            self._db.executemany("UPDATE reviews SET incorporated = 1 WHERE id = ?", [(i,) for i in review_ids])
            self._db.commit()

    # approvals: who approved which version
    def approve(self, interview_id: int, profile_id: int, role: str) -> None:
        self._write(
            "INSERT INTO approvals (interview_id, profile_id, role, created_at) VALUES (?, ?, ?, ?)",
            (interview_id, profile_id, role, _now()),
        )

    def last_approval(self, interview_id: int, role: str) -> "Approval | None":
        row = self._one(
            "SELECT profile_id, role, created_at FROM approvals WHERE interview_id = ? AND role = ?"
            " ORDER BY id DESC LIMIT 1",
            (interview_id, role),
        )
        return Approval(**dict(row)) if row else None

    # the questionnaire
    def save_survey(self, interview_id: int, survey: Survey) -> None:
        self._write(
            "INSERT OR REPLACE INTO surveys (interview_id, answers_json, submitted_at) VALUES (?, ?, ?)",
            (interview_id, survey.model_dump_json(), _now()),
        )

    def get_survey(self, interview_id: int) -> Survey | None:
        row = self._one("SELECT answers_json FROM surveys WHERE interview_id = ?", (interview_id,))
        return Survey.model_validate_json(row["answers_json"]) if row else None

    def profiled_ids(self) -> set[int]:
        with self._lock:
            return {r[0] for r in self._db.execute("SELECT DISTINCT interview_id FROM profiles")}

    def surveyed_ids(self) -> set[int]:
        with self._lock:
            return {r[0] for r in self._db.execute("SELECT interview_id FROM surveys")}

    # system logs and their match to a profile
    def add_log(self, interview_id: int, filename: str, summary: LogSummary) -> int:
        return self._write(
            "INSERT INTO system_logs (interview_id, filename, summary_json, created_at) VALUES (?, ?, ?, ?)",
            (interview_id, filename, summary.model_dump_json(), _now()),
        )

    def logs(self, interview_id: int) -> list[tuple[int, str, LogSummary]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, filename, summary_json FROM system_logs WHERE interview_id = ? ORDER BY id", (interview_id,)
            ).fetchall()
        return [(r["id"], r["filename"], LogSummary.model_validate_json(r["summary_json"])) for r in rows]

    def delete_log(self, interview_id: int, log_id: int) -> None:
        self._write("DELETE FROM system_logs WHERE interview_id = ? AND id = ?", (interview_id, log_id))

    def save_log_match(self, interview_id: int, profile_id: int, match: LogMatch) -> None:
        self._write(
            "INSERT INTO log_matches (interview_id, profile_id, match_json, created_at) VALUES (?, ?, ?, ?)",
            (interview_id, profile_id, match.model_dump_json(), _now()),
        )

    def latest_log_match(self, interview_id: int) -> tuple[int, LogMatch, str] | None:
        row = self._one(
            "SELECT profile_id, match_json, created_at FROM log_matches WHERE interview_id = ? ORDER BY id DESC LIMIT 1",
            (interview_id,),
        )
        return (row["profile_id"], LogMatch.model_validate_json(row["match_json"]), row["created_at"]) if row else None

    # an occupational analysis (the manager's Excel)
    def add_baseline(self, filename: str, people: list, warnings: list[str], links: list[int | None]) -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO baseline_imports (filename, warnings_json, created_at) VALUES (?, ?, ?)",
                (filename, json.dumps(warnings, ensure_ascii=False), _now()),
            )
            self._db.executemany(
                "INSERT INTO baseline_people (import_id, person_json, interview_id) VALUES (?, ?, ?)",
                [(cur.lastrowid, p.model_dump_json(), link) for p, link in zip(people, links)],
            )
            self._db.commit()
            return cur.lastrowid

    def baseline_imports(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM baseline_imports ORDER BY id").fetchall()
        return [{**dict(r), "warnings": json.loads(r["warnings_json"])} for r in rows]

    def baseline_people(self) -> list["BaselineRow"]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM baseline_people ORDER BY id").fetchall()
        return [BaselineRow.from_row(r) for r in rows]

    def get_baseline_person(self, person_id: int) -> "BaselineRow | None":
        row = self._one("SELECT * FROM baseline_people WHERE id = ?", (person_id,))
        return BaselineRow.from_row(row) if row else None

    def link_baseline(self, person_id: int, interview_id: int | None) -> None:
        self._write(
            "UPDATE baseline_people SET interview_id = ?, match_json = NULL, match_profile_id = NULL, matched_at = NULL"
            " WHERE id = ?",
            (interview_id, person_id),
        )

    def save_baseline_match(self, person_id: int, profile_id: int, match: BaselineMatch) -> None:
        self._write(
            "UPDATE baseline_people SET match_json = ?, match_profile_id = ?, matched_at = ? WHERE id = ?",
            (match.model_dump_json(), profile_id, _now(), person_id),
        )

    def delete_baseline_import(self, import_id: int) -> None:
        with self._lock:
            self._db.execute("DELETE FROM baseline_people WHERE import_id = ?", (import_id,))
            self._db.execute("DELETE FROM baseline_imports WHERE id = ?", (import_id,))
            self._db.commit()

    # functions and their activity dictionaries
    def create_function(self, name: str) -> int:
        return self._write("INSERT INTO functions (name, created_at) VALUES (?, ?)", (name, _now()))

    def functions(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute("SELECT * FROM functions ORDER BY name").fetchall()]

    def get_function(self, function_id: int) -> dict | None:
        row = self._one("SELECT * FROM functions WHERE id = ?", (function_id,))
        return dict(row) if row else None

    def rename_function(self, function_id: int, name: str) -> None:
        self._write("UPDATE functions SET name = ? WHERE id = ?", (name, function_id))

    def delete_function(self, function_id: int) -> None:
        with self._lock:
            for table in ("activity_maps", "activities"):
                self._db.execute(f"DELETE FROM {table} WHERE function_id = ?", (function_id,))
            self._db.execute("DELETE FROM functions WHERE id = ?", (function_id,))
            self._db.commit()

    def activities(self, function_id: int) -> list["Activity"]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM activities WHERE function_id = ? ORDER BY code, id", (function_id,)
            ).fetchall()
        return [Activity(**dict(r)) for r in rows]

    def add_activity(self, function_id: int, name: str, definition: str, kind: str, status: str, source: str) -> int:
        with self._lock:
            codes = [r[0] for r in self._db.execute("SELECT code FROM activities WHERE function_id = ?", (function_id,))]
            code = f"{max([int(c) for c in codes if c.isdigit()] or [0]) + 1:02d}"
            cur = self._db.execute(
                "INSERT INTO activities (function_id, code, name, definition, kind, status, source, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (function_id, code, name, definition, kind, status, source, _now()),
            )
            self._db.commit()
            return cur.lastrowid

    def update_activity(self, activity_id: int, **fields) -> None:
        allowed = {k: v for k, v in fields.items() if k in ("name", "definition", "kind", "status")}
        if allowed:
            sets = ", ".join(f"{k} = ?" for k in allowed)
            self._write(f"UPDATE activities SET {sets} WHERE id = ?", (*allowed.values(), activity_id))

    def approve_all_activities(self, function_id: int) -> None:
        self._write("UPDATE activities SET status = 'approved' WHERE function_id = ?", (function_id,))

    def delete_activity(self, activity_id: int, merge_into: int | None = None) -> None:
        """Removes an activity; tasks mapped to it move to merge_into, or become unmapped."""
        row = self._one("SELECT function_id FROM activities WHERE id = ?", (activity_id,))
        if row is None:
            return
        with self._lock:
            maps = self._db.execute(
                "SELECT interview_id, map_json FROM activity_maps WHERE function_id = ?", (row["function_id"],)
            ).fetchall()
            for m in maps:
                mapping = json.loads(m["map_json"])
                for task, ids in mapping.items():
                    if activity_id in ids:
                        ids = [merge_into if i == activity_id else i for i in ids if merge_into or i != activity_id]
                        mapping[task] = list(dict.fromkeys(ids))
                self._db.execute(
                    "UPDATE activity_maps SET map_json = ? WHERE interview_id = ?",
                    (json.dumps(mapping, ensure_ascii=False), m["interview_id"]),
                )
            self._db.execute("DELETE FROM activities WHERE id = ?", (activity_id,))
            self._db.commit()

    def function_members(self, function_id: int) -> list["ActivityMap"]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM activity_maps WHERE function_id = ? ORDER BY interview_id", (function_id,)
            ).fetchall()
        return [ActivityMap.from_row(r) for r in rows]

    def member_functions(self) -> dict[int, int]:
        """interview id -> the function it belongs to"""
        with self._lock:
            return {r[0]: r[1] for r in self._db.execute("SELECT interview_id, function_id FROM activity_maps")}

    def add_function_member(self, function_id: int, interview_id: int) -> None:
        """An interview belongs to one function; moving it to another drops its mapping."""
        current = self.member_functions().get(interview_id)
        if current == function_id:
            return
        self._write(
            "INSERT OR REPLACE INTO activity_maps (interview_id, function_id, profile_id, map_json, insights_json)"
            " VALUES (?, ?, NULL, '{}', '[]')",
            (interview_id, function_id),
        )

    def remove_function_member(self, function_id: int, interview_id: int) -> None:
        self._write(
            "DELETE FROM activity_maps WHERE function_id = ? AND interview_id = ?", (function_id, interview_id)
        )

    def save_activity_map(
        self, interview_id: int, profile_id: int, mapping: dict[str, list[int]], insights: list[str]
    ) -> None:
        self._write(
            "UPDATE activity_maps SET profile_id = ?, map_json = ?, insights_json = ?, mapped_at = ? WHERE interview_id = ?",
            (profile_id, json.dumps(mapping, ensure_ascii=False), json.dumps(insights, ensure_ascii=False), _now(),
             interview_id),
        )

    # roles consolidated from several interviews
    def create_role(self, title: str, department: str, interview_ids: list[int]) -> int:
        role_id = self._write(
            "INSERT INTO roles (title, department, created_at) VALUES (?, ?, ?)",
            (title.strip(), department.strip(), _now()),
        )
        self.add_role_members(role_id, interview_ids)
        return role_id

    def add_role_members(self, role_id: int, interview_ids: list[int]) -> None:
        with self._lock:
            self._db.executemany(
                "INSERT OR IGNORE INTO role_members (role_id, interview_id) VALUES (?, ?)",
                [(role_id, i) for i in interview_ids],
            )
            self._db.commit()

    def remove_role_member(self, role_id: int, interview_id: int) -> None:
        self._write("DELETE FROM role_members WHERE role_id = ? AND interview_id = ?", (role_id, interview_id))

    def get_role(self, role_id: int) -> "Role | None":
        row = self._one("SELECT * FROM roles WHERE id = ?", (role_id,))
        return Role(**dict(row)) if row else None

    def list_roles(self) -> list["Role"]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM roles ORDER BY id DESC").fetchall()
        return [Role(**dict(r)) for r in rows]

    def role_members(self, role_id: int) -> list[Interview]:
        with self._lock:
            rows = self._db.execute(
                "SELECT i.* FROM interviews i JOIN role_members m ON m.interview_id = i.id"
                " WHERE m.role_id = ? ORDER BY i.id",
                (role_id,),
            ).fetchall()
        return [Interview(**dict(r)) for r in rows]

    def save_role_profile(self, role_id: int, consolidation: Consolidation, sources: list[dict]) -> int:
        return self._write(
            "INSERT INTO role_profiles (role_id, consolidation_json, sources_json, created_at) VALUES (?, ?, ?, ?)",
            (role_id, consolidation.model_dump_json(), json.dumps(sources, ensure_ascii=False), _now()),
        )

    def latest_role_profile(self, role_id: int) -> "RoleProfileVersion | None":
        row = self._one("SELECT * FROM role_profiles WHERE role_id = ? ORDER BY id DESC LIMIT 1", (role_id,))
        if not row:
            return None
        return RoleProfileVersion(
            id=row["id"],
            consolidation=Consolidation.model_validate_json(row["consolidation_json"]),
            sources=json.loads(row["sources_json"]),
            created_at=row["created_at"],
        )


@dataclass
class Role:
    id: int
    title: str
    department: str
    created_at: str


@dataclass
class RoleProfileVersion:
    id: int
    consolidation: Consolidation
    sources: list[dict]
    created_at: str


@dataclass
class ProfileVersion:
    id: int
    profile: RoleProfile
    author: str
    note: str
    created_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "ProfileVersion":
        return cls(
            id=row["id"],
            profile=RoleProfile.model_validate_json(row["profile_json"]),
            author=row["author"],
            note=row["note"],
            created_at=row["created_at"],
        )


@dataclass
class Review:
    id: int
    author: str
    question: str
    answer: str
    incorporated: int
    created_at: str


@dataclass
class Approval:
    profile_id: int
    role: str
    created_at: str


@dataclass
class Activity:
    id: int
    function_id: int
    code: str
    name: str
    definition: str
    kind: str
    status: str
    source: str
    created_at: str


@dataclass
class ActivityMap:
    interview_id: int
    function_id: int
    profile_id: int | None
    mapping: dict[str, list[int]]  # task name -> activity ids
    insights: list[str]
    mapped_at: str | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "ActivityMap":
        return cls(
            interview_id=row["interview_id"],
            function_id=row["function_id"],
            profile_id=row["profile_id"],
            mapping=json.loads(row["map_json"]),
            insights=json.loads(row["insights_json"]),
            mapped_at=row["mapped_at"],
        )


@dataclass
class BaselineRow:
    id: int
    import_id: int
    person: Any  # baseline.BaselinePerson
    interview_id: int | None
    match: BaselineMatch | None
    match_profile_id: int | None
    matched_at: str | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "BaselineRow":
        from .baseline import BaselinePerson

        return cls(
            id=row["id"],
            import_id=row["import_id"],
            person=BaselinePerson.model_validate_json(row["person_json"]),
            interview_id=row["interview_id"],
            match=BaselineMatch.model_validate_json(row["match_json"]) if row["match_json"] else None,
            match_profile_id=row["match_profile_id"],
            matched_at=row["matched_at"],
        )
