"""Web app: admin dashboard, the employee's interview chat, and the role report."""

import re
import secrets
import time
from contextlib import contextmanager
from pathlib import Path

from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from . import activities, baseline, consolidate, editing, erp_log, org, prompts, report, speech, survey
from .config import Settings
from .llm import LLM, LLMError, make_llm
from .store import Interview, Role, Store

REVIEW_STATUSES = ("in_review", "validated")
PROFILE_STATUSES = ("analyzed", "in_review", "validated")  # an interview with a profile

HERE = Path(__file__).parent
MAX_MESSAGE_CHARS = 4000


class ChatIn(BaseModel):
    text: str
    via: Literal["text", "voice"] = "text"  # voice = transcribed from speech


class FeedbackIn(BaseModel):
    score: int = Field(ge=1, le=5)
    text: str = ""


def create_app(
    settings: Settings | None = None, llm: LLM | None = None, transcriber: speech.Transcriber | None = None
) -> FastAPI:
    settings = settings or Settings.from_env()
    llm = llm or make_llm(settings)
    if settings.stt == "whisper" and transcriber is None:
        transcriber = speech.WhisperTranscriber(settings.whisper_model)
    store = Store(settings.db_path)

    app = FastAPI(title="סוכן ניתוח תהליכי עבודה")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals.update(
        FREQUENCY=report.FREQUENCY,
        CONFIDENCE=report.CONFIDENCE,
        LEVEL=report.LEVEL,
        ACTION=report.ACTION,
        SYSTEM_TYPE=report.SYSTEM_TYPE,
        STATUS=report.STATUS,
        AUTHOR=report.AUTHOR,
        LOCATION=report.LOCATION,
        LOCATION_ORDER=report.LOCATION_ORDER,
        driver_line=editing.driver_line,
        GAP_POINTS=baseline.GAP_POINTS,
        KIND=activities.KIND,
        KIND_ORDER=activities.KIND_ORDER,
        ACTIVITY_SOURCE=activities.SOURCE,
        REPETITIVE_LABEL=survey.REPETITIVE,
        report_line=editing.report_line,
        demo=settings.demo,
    )
    basic = HTTPBasic(auto_error=False)

    def admin(credentials: HTTPBasicCredentials | None = Depends(basic)) -> None:
        if not settings.admin_password:
            return
        ok = credentials is not None and secrets.compare_digest(
            credentials.password.encode(), settings.admin_password.encode()
        )
        if not ok:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, headers={"WWW-Authenticate": 'Basic realm="admin"'}
            )

    def interview_or_404(interview_id: int) -> Interview:
        found = store.get_interview(interview_id)
        if not found:
            raise HTTPException(404, "הראיון לא נמצא")
        return found

    def by_token_or_404(token: str) -> Interview:
        found = store.get_by_token(token)
        if not found:
            raise HTTPException(404, "הקישור לא תקין")
        return found

    def context_of(iv: Interview) -> str:
        answers = store.get_survey(iv.id)
        return prompts.interview_context(
            iv.employee_name, iv.role_title, iv.department, iv.notes, survey.to_text(answers) if answers else ""
        )

    def logs_text(iv: Interview) -> str:
        return "\n\n".join(erp_log.to_text(summary) for _, _, summary in store.logs(iv.id))

    def visible_messages(iv: Interview) -> list[dict]:
        return [{"role": m.role, "text": m.display_text, "via": m.via} for m in store.messages(iv.id) if m.visible]

    @contextmanager
    def claude(kind: str, interview_id: int | None = None, role_id: int | None = None):
        """A Claude call from a request: records its usage (also when it fails) and turns errors into a 502."""
        try:
            yield
        except LLMError as e:
            raise HTTPException(502, str(e)) from e
        finally:
            for usage in llm.pop_usage():
                store.add_usage(usage, kind, interview_id, role_id)

    def run_turn(iv: Interview) -> dict:
        with claude("interview", interview_id=iv.id):
            turn = llm.interview_turn(context_of(iv), store.api_history(iv.id))
        store.add_message(iv.id, "assistant", turn.text, turn.api_content)
        if turn.finished:
            store.set_status(iv.id, "completed")
        return {"reply": turn.text, "finished": turn.finished}

    # ---- admin -------------------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def dashboard(request: Request):
        interviews = store.list_interviews()
        roles = [(r, store.role_members(r.id)) for r in store.list_roles()]
        return templates.TemplateResponse(
            request,
            "dashboard.html",
            {
                "interviews": interviews,
                "roles": roles,
                "suggestions": role_suggestions(interviews, roles),
                "PROFILE_STATUSES": PROFILE_STATUSES,
                "surveyed": store.surveyed_ids(),
                "profiled": store.profiled_ids(),
                "costs": store.cost_by_interview(),
                "usage": store.usage_summary(),
            },
        )

    def role_suggestions(interviews: list[Interview], roles) -> list[tuple[str, list[Interview]]]:
        """Interviews with a profile and the same role title, not yet consolidated together."""
        groups: dict[str, list[Interview]] = {}
        for iv in interviews:
            if iv.status in PROFILE_STATUSES:
                groups.setdefault(" ".join(iv.role_title.split()), []).append(iv)
        member_sets = [{m.id for m in members} for _, members in roles]
        return [
            (title, sorted(ivs, key=lambda i: i.id))
            for title, ivs in groups.items()
            if len(ivs) >= 2 and not any({i.id for i in ivs} <= ms for ms in member_sets)
        ]

    @app.post("/interviews", dependencies=[Depends(admin)])
    def create_interview(
        employee_name: str = Form(""),
        role_title: str = Form(...),
        department: str = Form(""),
        notes: str = Form(""),
        with_survey: str = Form(""),
    ):
        store.create_interview(employee_name, role_title, department, notes, survey=bool(with_survey))
        return RedirectResponse("/", status_code=303)

    @app.post("/interviews/{interview_id}/analyze", dependencies=[Depends(admin)])
    def analyze(interview_id: int):
        iv = interview_or_404(interview_id)
        transcript = store.transcript(iv.id)
        if not transcript.strip() and store.get_survey(iv.id) is None:
            raise HTTPException(400, "אין עדיין ראיון או שאלון לנתח")
        with claude("synthesize", interview_id=iv.id):
            profile = llm.synthesize(context_of(iv), transcript, logs_text(iv))
        note = "נבנה מהראיון" if transcript.strip() else "נבנה מהשאלון בלבד"
        store.save_profile(iv.id, profile, author="ai", note=note + (" ונתוני המערכת" if store.logs(iv.id) else ""))
        if iv.status != "new":  # a profile from the questionnaire alone leaves the interview open for the employee
            store.set_status(iv.id, "analyzed")
        return RedirectResponse(f"/interviews/{iv.id}/report", status_code=303)

    @app.get("/interviews/{interview_id}/report", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def report_page(request: Request, interview_id: int):
        iv = interview_or_404(interview_id)
        profile = store.latest_profile(iv.id)
        if profile is None:
            raise HTTPException(404, "עדיין אין דוח לראיון הזה")
        view = report.build_view(profile)
        return templates.TemplateResponse(
            request,
            "report.html",
            {
                "iv": iv,
                "v": view,
                "val": validation(iv),
                "review_link": f"{request.base_url}i/{iv.token}/review",
                "transcript": visible_messages(iv),
                "answers": store.get_survey(iv.id),
                "logs": log_view(iv),
                "baseline_row": next((r for r in store.baseline_people() if r.interview_id == iv.id), None),
            },
        )

    @app.get("/interviews/{interview_id}/profile.json", dependencies=[Depends(admin)])
    def profile_json(interview_id: int):
        iv = interview_or_404(interview_id)
        profile = store.latest_profile(iv.id)
        if profile is None:
            raise HTTPException(404, "עדיין אין אפיון")
        return Response(
            profile.model_dump_json(indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="role-profile-{iv.id}.json"'},
        )

    def validation(iv: Interview) -> dict:
        latest = store.latest_version(iv.id)
        emp = store.last_approval(iv.id, "employee")
        mgr = store.last_approval(iv.id, "manager")
        return {
            "latest": latest,
            "versions": store.versions(iv.id),
            "employee": emp,
            "manager": mgr,
            "employee_current": bool(emp and latest and emp.profile_id == latest.id),
            "manager_current": bool(mgr and latest and mgr.profile_id == latest.id),
            "reviews": store.reviews(iv.id),
            "pending": store.reviews(iv.id, pending_only=True),
        }

    async def save_edits(request: Request, iv: Interview, author: str) -> None:
        form = {k: v for k, v in (await request.form()).items() if isinstance(v, str)}
        current = store.latest_profile(iv.id)
        if current is None:
            raise HTTPException(404, "עדיין אין אפיון")
        try:
            updated = editing.apply_form(current, form, manager=author == "manager")
        except editing.EditError as e:
            raise HTTPException(400, str(e)) from e
        for question, answer in editing.answers_from_form(current, form):
            store.add_review(iv.id, author, question, answer)
        if editing.changed(current, updated):
            who = "העובד/ת" if author == "employee" else "המנהל/ת"
            store.save_profile(iv.id, updated, author=author, note=f"נערך על ידי {who}")
            if iv.status == "validated":
                store.set_status(iv.id, "in_review")  # a change after final approval needs approval again

    def edit_page(request: Request, iv: Interview, manager: bool, action: str, **extra):
        v = validation(iv)
        if v["latest"] is None:
            raise HTTPException(404, "עדיין אין אפיון")
        return templates.TemplateResponse(
            request,
            "edit.html",
            {"iv": iv, "p": v["latest"].profile, "v": v, "manager": manager, "action": action, **extra},
        )

    # ---- validation: manager -----------------------------------------------------------------
    @app.get("/interviews/{interview_id}/edit", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def manager_edit_page(request: Request, interview_id: int):
        iv = interview_or_404(interview_id)
        return edit_page(request, iv, True, f"/interviews/{iv.id}/edit")

    @app.post("/interviews/{interview_id}/edit", dependencies=[Depends(admin)])
    async def manager_edit(request: Request, interview_id: int):
        iv = interview_or_404(interview_id)
        await save_edits(request, iv, "manager")
        return RedirectResponse(f"/interviews/{iv.id}/report", status_code=303)

    @app.post("/interviews/{interview_id}/send-review", dependencies=[Depends(admin)])
    def send_review(interview_id: int):
        iv = interview_or_404(interview_id)
        if store.latest_profile(iv.id) is None:
            raise HTTPException(400, "צריך קודם לנתח את הראיון")
        if iv.status in ("new", "active"):
            raise HTTPException(400, "אפשר לשלוח לאימות אחרי שהראיון הסתיים")
        if iv.status != "validated":
            store.set_status(iv.id, "in_review")
        return RedirectResponse(f"/interviews/{iv.id}/report", status_code=303)

    @app.post("/interviews/{interview_id}/incorporate", dependencies=[Depends(admin)])
    def incorporate(interview_id: int):
        iv = interview_or_404(interview_id)
        pending = store.reviews(iv.id, pending_only=True)
        current = store.latest_profile(iv.id)
        if not pending or current is None:
            return RedirectResponse(f"/interviews/{iv.id}/report", status_code=303)
        feedback = [(r.author, r.question, r.answer) for r in pending]
        with claude("revise", interview_id=iv.id):
            revised = llm.revise(context_of(iv), current, feedback)
        store.save_profile(iv.id, revised, author="ai", note="עודכן לפי תשובות האימות")
        store.mark_incorporated([r.id for r in pending])
        if iv.status == "validated":
            store.set_status(iv.id, "in_review")
        return RedirectResponse(f"/interviews/{iv.id}/report", status_code=303)

    @app.post("/interviews/{interview_id}/approve", dependencies=[Depends(admin)])
    def manager_approve(interview_id: int):
        iv = interview_or_404(interview_id)
        latest = store.latest_version(iv.id)
        if latest is None:
            raise HTTPException(400, "עדיין אין אפיון")
        store.approve(iv.id, latest.id, "manager")
        store.set_status(iv.id, "validated")
        return RedirectResponse(f"/interviews/{iv.id}/report", status_code=303)

    # ---- the questionnaire before the interview -----------------------------------------------
    def survey_open(iv: Interview) -> bool:
        return bool(iv.survey) and iv.status == "new"

    @app.get("/i/{token}/survey", response_class=HTMLResponse)
    def survey_page(request: Request, token: str):
        iv = by_token_or_404(token)
        if not survey_open(iv):
            return RedirectResponse(f"/i/{token}", status_code=303)
        return templates.TemplateResponse(
            request,
            "survey.html",
            {
                "iv": iv,
                "answers": store.get_survey(iv.id),
                "SYSTEM_CHOICES": survey.SYSTEM_CHOICES,
                "CHANNELS": sorted(survey.CHANNELS),
                "REPETITIVE": survey.REPETITIVE,
            },
        )

    @app.post("/i/{token}/survey")
    async def submit_survey(request: Request, token: str):
        iv = by_token_or_404(token)
        if not survey_open(iv):
            raise HTTPException(409, "השאלון כבר נסגר, כי הראיון התחיל")
        try:
            answers = survey.parse_form(await request.form())
        except survey.SurveyError as e:
            raise HTTPException(400, str(e)) from e
        store.save_survey(iv.id, answers)
        return RedirectResponse(f"/i/{token}?survey=1", status_code=303)

    # ---- system logs (ERP etc.) ----------------------------------------------------------------
    uploads = Path(settings.db_path).resolve().parent / "uploads" if settings.db_path != ":memory:" else Path("/tmp/pa-uploads")
    STASH_ID = re.compile(r"^[0-9a-f]{16}\.(xlsx|xlsm|csv|txt|tsv)$")

    def stash(data: bytes, filename: str) -> str:
        """Keeps an upload between the column-mapping step and the summary; deleted after, or within an hour."""
        uploads.mkdir(parents=True, exist_ok=True)
        for old in uploads.iterdir():
            if old.stat().st_mtime < time.time() - 3600:
                old.unlink(missing_ok=True)
        name = secrets.token_hex(8) + (Path(filename).suffix.lower() or ".csv")
        (uploads / name).write_bytes(data)
        return name

    def log_view(iv: Interview):
        logs = store.logs(iv.id)
        profile_version = store.latest_version(iv.id)
        found = store.latest_log_match(iv.id)
        view = None
        if logs and profile_version and found:
            view = erp_log.compare(profile_version.profile, [s for _, _, s in logs], found[1])
        return {
            "logs": logs,
            "view": view,
            "matched_at": found[2] if found else None,
            "stale": bool(found and profile_version and found[0] != profile_version.id),
        }

    @app.get("/interviews/{interview_id}/logs", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def logs_page(request: Request, interview_id: int):
        iv = interview_or_404(interview_id)
        return templates.TemplateResponse(
            request, "logs.html", {"iv": iv, "logs": store.logs(iv.id), "step": "upload", "has_profile": store.latest_profile(iv.id) is not None}
        )

    @app.post("/interviews/{interview_id}/logs", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def upload_log(request: Request, interview_id: int, file: UploadFile = File(...), system: str = Form("ERP")):
        iv = interview_or_404(interview_id)
        data = file.file.read(erp_log.MAX_BYTES + 1)
        filename = Path(file.filename or "log.csv").name
        try:
            table = erp_log.read_table(filename, data)
        except erp_log.LogError as e:
            raise HTTPException(400, str(e)) from e
        mapping = erp_log.guess_mapping(table.headers)
        return templates.TemplateResponse(
            request,
            "logs.html",
            {
                "iv": iv,
                "step": "map",
                "stash": stash(data, filename),
                "filename": filename,
                "system": system.strip() or "ERP",
                "table": table,
                "preview": table.rows[:5],
                "mapping": mapping,
                "ROLES": erp_log.ROLES,
                "users": erp_log.users(table, mapping),
            },
        )

    @app.post("/interviews/{interview_id}/logs/confirm", dependencies=[Depends(admin)])
    async def confirm_log(request: Request, interview_id: int):
        iv = interview_or_404(interview_id)
        form = await request.form()
        name = str(form.get("stash") or "")
        if not STASH_ID.match(name) or not (uploads / name).exists():
            raise HTTPException(400, "הקובץ כבר לא זמין. העלו אותו שוב.")
        path = uploads / name
        try:
            table = erp_log.read_table(name, path.read_bytes())
            mapping = {
                role: int(form[role]) if str(form.get(role) or "").isdigit() else None for role in erp_log.ROLES
            }
            if mapping["user"] is not None and not form.get("log_user"):
                raise erp_log.LogError("בחרו את המשתמש של העובד/ת.")
            summary = erp_log.summarize(
                table, mapping, str(form.get("log_user") or ""), str(form.get("system") or "ERP")
            )
        except erp_log.LogError as e:
            raise HTTPException(400, str(e)) from e
        path.unlink(missing_ok=True)
        store.add_log(iv.id, str(form.get("filename") or name), summary)
        return RedirectResponse(f"/interviews/{iv.id}/logs", status_code=303)

    @app.post("/interviews/{interview_id}/logs/{log_id}/delete", dependencies=[Depends(admin)])
    def delete_log(interview_id: int, log_id: int):
        iv = interview_or_404(interview_id)
        store.delete_log(iv.id, log_id)
        return RedirectResponse(f"/interviews/{iv.id}/logs", status_code=303)

    @app.post("/interviews/{interview_id}/logs/match", dependencies=[Depends(admin)])
    def match_logs(interview_id: int):
        iv = interview_or_404(interview_id)
        latest = store.latest_version(iv.id)
        if latest is None or not store.logs(iv.id):
            raise HTTPException(400, "צריך אפיון ולוג אחד לפחות")
        with claude("match_log", interview_id=iv.id):
            match = llm.match_log(context_of(iv), latest.profile, logs_text(iv))
        store.save_log_match(iv.id, latest.id, match)
        return RedirectResponse(f"/interviews/{iv.id}/report#logs", status_code=303)

    @app.post("/interviews/{interview_id}/logs/to-review", dependencies=[Depends(admin)])
    def log_insights_to_review(interview_id: int):
        """The findings become manager comments, which "שלב באפיון עם Claude" folds into the profile."""
        iv = interview_or_404(interview_id)
        found = store.latest_log_match(iv.id)
        if found:
            for insight in found[1].insights:
                store.add_review(iv.id, "manager", "", f"מנתוני המערכת: {insight}")
        return RedirectResponse(f"/interviews/{iv.id}/report", status_code=303)

    # ---- the organization: all interviews together ----------------------------------------------
    def org_sources() -> list[org.Source]:
        """A consolidated role stands for its members; other interviews with a profile stand for themselves."""
        sources, covered = [], set()
        for r in store.list_roles():
            version = store.latest_role_profile(r.id)
            if version:
                ids = [x["interview_id"] for x in version.sources]
                sources.append(org.Source(r.title, version.consolidation.profile, ids, role_id=r.id))
                covered.update(ids)
        for iv in store.list_interviews():
            version = store.latest_version(iv.id) if iv.id not in covered else None
            if version:
                sources.append(org.Source(iv.role_title, version.profile, [iv.id], validated=iv.status == "validated"))
        return sources

    @app.get("/org", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def org_page(request: Request):
        aliases = store.aliases()
        view = org.build(org_sources(), aliases)
        return templates.TemplateResponse(request, "org.html", {"view": view, "aliases": aliases})

    @app.post("/org/aliases", dependencies=[Depends(admin)])
    def add_alias(alias: str = Form(...), target: str = Form("")):
        if target and target != alias:
            store.set_alias(alias, target)
        return RedirectResponse("/org#unmatched", status_code=303)

    @app.post("/org/aliases/delete", dependencies=[Depends(admin)])
    def remove_alias(alias: str = Form(...)):
        store.delete_alias(alias)
        return RedirectResponse("/org#unmatched", status_code=303)

    # ---- an occupational analysis (the manager's Excel) as a baseline --------------------------
    def baseline_or_404(person_id: int):
        found = store.get_baseline_person(person_id)
        if not found:
            raise HTTPException(404, "העובד/ת לא נמצא/ה בניתוח העיסוקים")
        return found

    def baseline_state(row) -> dict:
        iv = store.get_interview(row.interview_id) if row.interview_id else None
        version = store.latest_version(iv.id) if iv else None
        return {
            "row": row,
            "iv": iv,
            "version": version,
            "stale": bool(row.match and version and row.match_profile_id != version.id),
        }

    @app.get("/baseline", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def baseline_page(request: Request):
        rows = [baseline_state(r) for r in store.baseline_people()]
        interviewed_roles = {org.norm(s["iv"].role_title) for s in rows if s["iv"]}
        return templates.TemplateResponse(
            request,
            "baseline.html",
            {
                "imports": store.baseline_imports(),
                "rows": rows,
                "interviews": store.list_interviews(),
                # whom to interview next: people of roles nobody was interviewed in yet come first
                "next_up": sorted(
                    (s for s in rows if not s["iv"]),
                    key=lambda s: (org.norm(s["row"].person.role) in interviewed_roles, s["row"].person.role),
                ),
            },
        )

    @app.post("/baseline", dependencies=[Depends(admin)])
    def upload_baseline(file: UploadFile = File(...)):
        data = file.file.read(baseline.MAX_BYTES + 1)
        filename = Path(file.filename or "analysis.xlsx").name
        try:
            parsed = baseline.read(filename, data)
        except baseline.BaselineError as e:
            raise HTTPException(400, str(e)) from e
        interviews = store.list_interviews()
        taken = {r.interview_id for r in store.baseline_people() if r.interview_id}
        links = []
        for person in parsed.people:
            guess = baseline.guess_interview(person, parsed.people, interviews)
            links.append(guess if guess not in taken else None)
            taken.add(guess)
        store.add_baseline(filename, parsed.people, parsed.warnings, links)
        return RedirectResponse("/baseline", status_code=303)

    @app.post("/baseline/imports/{import_id}/delete", dependencies=[Depends(admin)])
    def delete_baseline(import_id: int):
        store.delete_baseline_import(import_id)
        return RedirectResponse("/baseline", status_code=303)

    @app.post("/baseline/{person_id}/link", dependencies=[Depends(admin)])
    def link_baseline(person_id: int, interview_id: str = Form("")):
        row = baseline_or_404(person_id)
        target = int(interview_id) if interview_id.isdigit() and store.get_interview(int(interview_id)) else None
        store.link_baseline(row.id, target)
        return RedirectResponse(f"/baseline#p{row.id}", status_code=303)

    @app.post("/baseline/{person_id}/interview", dependencies=[Depends(admin)])
    def interview_from_baseline(person_id: int, survey_first: str = Form("")):
        """A new interview of this person, with the analysis' task list as the manager's background."""
        row = baseline_or_404(person_id)
        if row.interview_id:
            raise HTTPException(409, "כבר יש ראיון מקושר")
        p = row.person
        iv = store.create_interview(p.name, p.role, p.department, baseline.interview_notes(p), survey=survey_first == "1")
        store.link_baseline(row.id, iv.id)
        return RedirectResponse(f"/baseline#p{row.id}", status_code=303)

    @app.get("/baseline/{person_id}", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def baseline_person_page(request: Request, person_id: int):
        state = baseline_state(baseline_or_404(person_id))
        row, version = state["row"], state["version"]
        if row.match and version:
            state["cmp"] = baseline.compare(row.person, version.profile, row.match)
        return templates.TemplateResponse(request, "baseline_person.html", state)

    @app.post("/baseline/{person_id}/compare", dependencies=[Depends(admin)])
    def compare_baseline(person_id: int):
        row = baseline_or_404(person_id)
        version = store.latest_version(row.interview_id) if row.interview_id else None
        if version is None:
            raise HTTPException(400, "צריך ראיון מנותח מקושר כדי להשוות")
        with claude("match_baseline", interview_id=row.interview_id):
            match = llm.match_baseline(baseline.to_text(row.person), version.profile)
        store.save_baseline_match(row.id, version.id, match)
        return RedirectResponse(f"/baseline/{row.id}", status_code=303)

    # ---- functions: an activity dictionary per function, and every interview mapped to it ----------
    def function_or_404(function_id: int) -> dict:
        found = store.get_function(function_id)
        if not found:
            raise HTTPException(404, "הפונקציה לא נמצאה")
        return found

    def activity_or_404(function_id: int, activity_id: int):
        found = next((a for a in store.activities(function_id) if a.id == activity_id), None)
        if not found:
            raise HTTPException(404, "הפעילות לא נמצאה")
        return found

    def baseline_groups() -> list[tuple[str, str]]:
        """Groups of people of the imported analyses to build a dictionary from: (value, label)."""
        groups = []
        people = store.baseline_people()
        for imp in store.baseline_imports():
            mine = [r.person for r in people if r.import_id == imp["id"]]
            groups.append((f"{imp['id']}|all|", f"{imp['filename']}: כל העובדים ({len(mine)})"))
            for kind, label in (("department", "מחלקה"), ("role", "תפקיד")):
                for value in sorted({getattr(p, kind) for p in mine if getattr(p, kind)}):
                    n = sum(1 for p in mine if getattr(p, kind) == value)
                    groups.append((f"{imp['id']}|{kind}|{value}", f"{imp['filename']}: {label} {value} ({n})"))
        return groups

    def baseline_group(value: str) -> list[baseline.BaselinePerson]:
        import_id, kind, wanted = (value.split("|", 2) + ["", ""])[:3]
        if not import_id.isdigit():
            return []
        people = [r.person for r in store.baseline_people() if r.import_id == int(import_id)]
        if kind in ("department", "role"):
            people = [p for p in people if getattr(p, kind) == wanted]
        return people

    def function_members(function_id: int) -> list[tuple]:
        """(interview, mapping, the profile it was mapped on, stale, latest version) for each member."""
        out = []
        for amap in store.function_members(function_id):
            iv = store.get_interview(amap.interview_id)
            if iv is None:
                continue
            latest = store.latest_version(iv.id)
            mapped = store.get_version(amap.profile_id) if amap.profile_id else None
            stale = bool(mapped and latest and latest.id != mapped.id)
            out.append((iv, amap, mapped.profile if mapped else None, stale, latest))
        return out

    def add_drafts(function_id: int, drafts, source: str) -> int:
        known = {activities.key(a.name) for a in store.activities(function_id)}
        added = 0
        for d in drafts:
            if d.name.strip() and activities.key(d.name) not in known:
                store.add_activity(function_id, d.name.strip(), d.definition.strip(), d.kind, "proposed", source)
                known.add(activities.key(d.name))
                added += 1
        return added

    @app.get("/functions", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def functions_page(request: Request):
        rows = []
        for f in store.functions():
            acts = store.activities(f["id"])
            members = store.function_members(f["id"])
            rows.append({
                "function": f,
                "activities": len(acts),
                "proposed": sum(1 for a in acts if a.status == "proposed"),
                "members": len(members),
                "mapped": sum(1 for m in members if m.profile_id),
            })
        taken = {org.norm(f["name"]) for f in store.functions()}
        departments = [iv.department for iv in store.list_interviews() if iv.department.strip()]
        departments += [r.person.department for r in store.baseline_people() if r.person.department.strip()]
        suggestions = sorted({d.strip() for d in departments if org.norm(d) not in taken})
        return templates.TemplateResponse(request, "functions.html", {"rows": rows, "suggestions": suggestions})

    @app.post("/functions", dependencies=[Depends(admin)])
    def create_function(name: str = Form(...)):
        name = " ".join(name.split())
        if not name:
            raise HTTPException(400, "צריך שם לפונקציה")
        function_id = store.create_function(name)
        # interviews of a department with the function's name join it
        member_of = store.member_functions()
        for iv in store.list_interviews():
            if iv.status in PROFILE_STATUSES and iv.id not in member_of and org.norm(iv.department) == org.norm(name):
                store.add_function_member(function_id, iv.id)
        return RedirectResponse(f"/functions/{function_id}", status_code=303)

    @app.get("/functions/{function_id}", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def function_page(request: Request, function_id: int, added: int = -1):
        func = function_or_404(function_id)
        acts = store.activities(function_id)
        members = function_members(function_id)
        matrix = activities.build_matrix(acts, [(iv, m, p, stale) for iv, m, p, stale, _ in members])
        member_of = store.member_functions()
        names = {f["id"]: f["name"] for f in store.functions()}
        candidates = [
            (iv, names.get(member_of.get(iv.id)), org.norm(iv.department) == org.norm(func["name"]))
            for iv in store.list_interviews()
            if iv.status in PROFILE_STATUSES and member_of.get(iv.id) != function_id
        ]
        return templates.TemplateResponse(
            request,
            "function.html",
            {
                "function": func,
                "activities": acts,
                "matrix": matrix,
                "members": members,
                "candidates": candidates,
                "groups": baseline_groups(),
                "to_map": [iv.id for iv, m, p, stale, latest in members if latest and (p is None or stale)],
                "added": added,
            },
        )

    @app.post("/functions/{function_id}/rename", dependencies=[Depends(admin)])
    def rename_function(function_id: int, name: str = Form(...)):
        function_or_404(function_id)
        if " ".join(name.split()):
            store.rename_function(function_id, " ".join(name.split()))
        return RedirectResponse(f"/functions/{function_id}", status_code=303)

    @app.post("/functions/{function_id}/delete", dependencies=[Depends(admin)])
    def delete_function(function_id: int):
        function_or_404(function_id)
        store.delete_function(function_id)
        return RedirectResponse("/functions", status_code=303)

    @app.post("/functions/{function_id}/members", dependencies=[Depends(admin)])
    async def add_function_members(request: Request, function_id: int):
        function_or_404(function_id)
        form = await request.form()
        for x in form.getlist("interview_ids"):
            iv = store.get_interview(int(x)) if str(x).isdigit() else None
            if iv and iv.status in PROFILE_STATUSES:
                store.add_function_member(function_id, iv.id)
        return RedirectResponse(f"/functions/{function_id}#people", status_code=303)

    @app.post("/functions/{function_id}/members/{interview_id}/remove", dependencies=[Depends(admin)])
    def remove_function_member(function_id: int, interview_id: int):
        store.remove_function_member(function_id, interview_id)
        return RedirectResponse(f"/functions/{function_id}#people", status_code=303)

    @app.post("/functions/{function_id}/activities", dependencies=[Depends(admin)])
    def add_activity(
        function_id: int, name: str = Form(...), definition: str = Form(""), kind: str = Form("core")
    ):
        function_or_404(function_id)
        name = " ".join(name.split())
        if not name or kind not in activities.KIND:
            raise HTTPException(400, "צריך שם וסוג פעילות")
        if any(activities.key(a.name) == activities.key(name) for a in store.activities(function_id)):
            raise HTTPException(409, "כבר יש פעילות בשם הזה")
        store.add_activity(function_id, name, definition.strip(), kind, "approved", "manager")
        return RedirectResponse(f"/functions/{function_id}#dictionary", status_code=303)

    @app.post("/functions/{function_id}/activities/{activity_id}", dependencies=[Depends(admin)])
    def edit_activity(
        function_id: int,
        activity_id: int,
        name: str = Form(...),
        definition: str = Form(""),
        kind: str = Form("core"),
        approve: str = Form(""),
    ):
        act = activity_or_404(function_id, activity_id)
        name = " ".join(name.split()) or act.name
        clash = any(a.id != act.id and activities.key(a.name) == activities.key(name) for a in store.activities(function_id))
        if clash:
            raise HTTPException(409, "כבר יש פעילות בשם הזה. אפשר לאחד אותן במקום.")
        fields = {"name": name, "definition": definition.strip(), "kind": kind if kind in activities.KIND else act.kind}
        if approve:
            fields["status"] = "approved"
        store.update_activity(act.id, **fields)
        return RedirectResponse(f"/functions/{function_id}#a{act.id}", status_code=303)

    @app.post("/functions/{function_id}/activities/{activity_id}/delete", dependencies=[Depends(admin)])
    def delete_activity(function_id: int, activity_id: int, merge_into: str = Form("")):
        act = activity_or_404(function_id, activity_id)
        target = activity_or_404(function_id, int(merge_into)) if merge_into.isdigit() else None
        if target and target.id == act.id:
            target = None
        store.delete_activity(act.id, target.id if target else None)
        return RedirectResponse(f"/functions/{function_id}#dictionary", status_code=303)

    @app.post("/functions/{function_id}/approve-all", dependencies=[Depends(admin)])
    def approve_all_activities(function_id: int):
        function_or_404(function_id)
        store.approve_all_activities(function_id)
        return RedirectResponse(f"/functions/{function_id}#dictionary", status_code=303)

    @app.post("/functions/{function_id}/from-baseline", dependencies=[Depends(admin)])
    def activities_from_baseline(function_id: int, group: str = Form("")):
        function_or_404(function_id)
        people = baseline_group(group)
        if not people:
            raise HTTPException(400, "בחרו קבוצה מניתוח עיסוקים שיובא")
        existing = [a.name for a in store.activities(function_id)]
        added = add_drafts(function_id, activities.from_baseline(people, existing), "analysis")
        return RedirectResponse(f"/functions/{function_id}?added={added}#dictionary", status_code=303)

    @app.post("/functions/{function_id}/propose", dependencies=[Depends(admin)])
    def propose_activities(function_id: int, group: str = Form("")):
        func = function_or_404(function_id)
        profiles = [
            (iv.role_title, latest.profile) for iv, _, _, _, latest in function_members(function_id) if latest
        ]
        people = baseline_group(group)
        if not profiles and not people:
            raise HTTPException(400, "צריך ראיונות מנותחים בפונקציה, או קבוצה מניתוח העיסוקים")
        text = activities.sources_text(profiles, people)
        with claude("propose_activities"):
            proposal = llm.propose_activities(
                func["name"], activities.dictionary_text(store.activities(function_id)), text
            )
        added = add_drafts(function_id, proposal.activities, "claude")
        return RedirectResponse(f"/functions/{function_id}?added={added}#dictionary", status_code=303)

    @app.post("/functions/{function_id}/map", dependencies=[Depends(admin)])
    def map_activities(function_id: int, interview_id: str = Form("")):
        """Maps each member's latest profile to the dictionary: one interview, or every one not mapped or stale."""
        function_or_404(function_id)
        members = function_members(function_id)
        if interview_id.isdigit():
            todo = [(iv, latest) for iv, _, _, _, latest in members if iv.id == int(interview_id) and latest]
        else:
            todo = [(iv, latest) for iv, _, p, stale, latest in members if latest and (p is None or stale)]
        if not todo:
            raise HTTPException(400, "אין ראיון מנותח לשיוך")
        for iv, latest in todo:
            acts = store.activities(function_id)
            with claude("map_activities", interview_id=iv.id):
                match = llm.map_activities(activities.dictionary_text(acts), latest.profile)
            add = lambda d: store.add_activity(function_id, d.name.strip(), d.definition.strip(), d.kind, "proposed", "mapping")
            mapping = activities.resolve(match, acts, latest.profile, add)
            store.save_activity_map(iv.id, latest.id, mapping, match.insights)
        return RedirectResponse(f"/functions/{function_id}#matrix", status_code=303)

    @app.get("/functions/{function_id}/matrix.csv", dependencies=[Depends(admin)])
    def function_csv(function_id: int):
        function_or_404(function_id)
        members = function_members(function_id)
        matrix = activities.build_matrix(store.activities(function_id), [(iv, m, p, s) for iv, m, p, s, _ in members])
        return Response(
            activities.to_csv(matrix),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="activities-{function_id}.csv"'},
        )

    # ---- roles: several interviews of one role, consolidated ---------------------------------
    def role_or_404(role_id: int) -> Role:
        found = store.get_role(role_id)
        if not found:
            raise HTTPException(404, "התפקיד לא נמצא")
        return found

    def build_role(role: Role) -> None:
        members = [iv for iv in store.role_members(role.id) if iv.status in PROFILE_STATUSES]
        if len(members) < 2:
            raise HTTPException(400, "צריך לפחות שני ראיונות עם אפיון כדי לאחד")
        versions = [store.latest_version(iv.id) for iv in members]
        labels = [consolidate.label(i) for i in range(len(members))]
        sources = [(lbl, ver.profile, iv.status == "validated") for lbl, ver, iv in zip(labels, versions, members)]
        with claude("consolidate", role_id=role.id):
            result = llm.consolidate(role.title, role.department, sources)
        view = consolidate.compare(result, [ver.profile for ver in versions])
        result = result.model_copy(update={"profile": view.report.profile})  # hours computed from the sources
        store.save_role_profile(
            role.id,
            result,
            [{"interview_id": iv.id, "profile_id": ver.id, "label": lbl} for iv, ver, lbl in zip(members, versions, labels)],
        )

    @app.post("/roles", dependencies=[Depends(admin)])
    async def create_role(request: Request):
        form = await request.form()
        ids = sorted({int(x) for x in form.getlist("interview_ids") if str(x).isdigit()})
        members = [iv for iv in map(store.get_interview, ids) if iv and iv.status in PROFILE_STATUSES]
        if len(members) < 2:
            raise HTTPException(400, "בחרו לפחות שני ראיונות שכבר נותחו")
        title = str(form.get("title") or "").strip() or most_common([iv.role_title for iv in members])
        department = most_common([iv.department for iv in members])
        role = store.get_role(store.create_role(title, department, [iv.id for iv in members]))
        build_role(role)
        return RedirectResponse(f"/roles/{role.id}", status_code=303)

    def most_common(values: list[str]) -> str:
        values = [v.strip() for v in values if v.strip()]
        return max(values, key=values.count) if values else ""

    @app.get("/roles/{role_id}", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def role_page(request: Request, role_id: int, names: int = 0):
        role = role_or_404(role_id)
        members = store.role_members(role.id)
        latest = store.latest_role_profile(role.id)
        ctx = {"role": role, "members": members, "latest": latest, "names": names, "view": None}
        if latest:
            versions = [store.get_version(s["profile_id"]) for s in latest.sources]
            ctx["view"] = consolidate.compare(latest.consolidation, [v.profile for v in versions])
            ctx["sources"] = [(s, store.get_interview(s["interview_id"])) for s in latest.sources]
            current = {iv.id: store.latest_version(iv.id) for iv in members if iv.status in PROFILE_STATUSES}
            used = {s["interview_id"]: s["profile_id"] for s in latest.sources}
            ctx["stale"] = set(used) != set(current) or any(
                current[i] and current[i].id != used[i] for i in current
            )
        member_ids = {iv.id for iv in members}
        ctx["candidates"] = [
            iv for iv in store.list_interviews() if iv.status in PROFILE_STATUSES and iv.id not in member_ids
        ]
        return templates.TemplateResponse(request, "role.html", ctx)

    @app.post("/roles/{role_id}/rebuild", dependencies=[Depends(admin)])
    def rebuild_role(role_id: int):
        role = role_or_404(role_id)
        build_role(role)
        return RedirectResponse(f"/roles/{role.id}", status_code=303)

    @app.post("/roles/{role_id}/members", dependencies=[Depends(admin)])
    def add_role_member(role_id: int, interview_id: int = Form(...)):
        role = role_or_404(role_id)
        iv = interview_or_404(interview_id)
        if iv.status not in PROFILE_STATUSES:
            raise HTTPException(400, "אפשר לצרף רק ראיון שכבר נותח")
        store.add_role_members(role.id, [iv.id])
        return RedirectResponse(f"/roles/{role.id}", status_code=303)

    @app.post("/roles/{role_id}/members/{interview_id}/remove", dependencies=[Depends(admin)])
    def remove_role_member(role_id: int, interview_id: int):
        role = role_or_404(role_id)
        store.remove_role_member(role.id, interview_id)
        return RedirectResponse(f"/roles/{role.id}", status_code=303)

    @app.get("/roles/{role_id}/profile.json", dependencies=[Depends(admin)])
    def role_json(role_id: int):
        role = role_or_404(role_id)
        latest = store.latest_role_profile(role.id)
        if latest is None:
            raise HTTPException(404, "עדיין אין אפיון מאוחד")
        return Response(
            latest.consolidation.model_dump_json(indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="role-{role.id}-consolidated.json"'},
        )

    # ---- validation: employee ----------------------------------------------------------------
    def review_or_404(token: str) -> Interview:
        iv = by_token_or_404(token)
        if iv.status not in REVIEW_STATUSES:
            raise HTTPException(404, "האפיון עדיין לא נשלח לאימות")
        return iv

    @app.get("/i/{token}/review", response_class=HTMLResponse)
    def employee_review_page(request: Request, token: str, saved: int = 0, approved: int = 0):
        iv = review_or_404(token)
        return edit_page(request, iv, False, f"/i/{token}/review", saved=saved, approved=approved)

    @app.post("/i/{token}/review")
    async def employee_review(request: Request, token: str):
        iv = review_or_404(token)
        await save_edits(request, iv, "employee")
        return RedirectResponse(f"/i/{token}/review?saved=1", status_code=303)

    @app.post("/i/{token}/approve")
    def employee_approve(token: str):
        iv = review_or_404(token)
        latest = store.latest_version(iv.id)
        store.approve(iv.id, latest.id, "employee")
        return RedirectResponse(f"/i/{token}/review?approved=1", status_code=303)

    # ---- employee ----------------------------------------------------------------------------
    @app.get("/i/{token}", response_class=HTMLResponse)
    def interview_page(request: Request, token: str):
        iv = by_token_or_404(token)
        if iv.status in REVIEW_STATUSES:
            return RedirectResponse(f"/i/{token}/review", status_code=303)
        if survey_open(iv) and store.get_survey(iv.id) is None:
            return RedirectResponse(f"/i/{token}/survey", status_code=303)
        stt = settings.stt if settings.stt in ("browser", "whisper") else "off"
        return templates.TemplateResponse(
            request, "interview.html", {"iv": iv, "stt": stt, "surveyed": store.get_survey(iv.id) is not None}
        )

    @app.get("/api/i/{token}/messages")
    def get_messages(token: str):
        iv = by_token_or_404(token)
        return {"status": iv.status, "messages": visible_messages(iv)}

    @app.post("/api/i/{token}/start")
    def start(token: str):
        iv = by_token_or_404(token)
        retry = iv.status == "active" and not store.has_reply(iv.id)  # the first question failed before
        if iv.status != "new" and not retry:
            return {"status": iv.status, "messages": visible_messages(iv)}
        if not retry:
            store.set_status(iv.id, "active")
            store.add_message(iv.id, "user", prompts.KICKOFF_MESSAGE, prompts.KICKOFF_MESSAGE, visible=False)
        result = run_turn(iv)
        return {"status": "completed" if result["finished"] else "active", "messages": visible_messages(iv)}

    @app.post("/api/i/{token}/message")
    def message(token: str, body: ChatIn):
        iv = by_token_or_404(token)
        if iv.status != "active":
            raise HTTPException(409, "הראיון אינו פעיל")
        text = body.text.strip()
        if not text:
            raise HTTPException(400, "הודעה ריקה")
        text = text[:MAX_MESSAGE_CHARS]
        sent = store.add_message(iv.id, "user", text, prompts.user_content(text, body.via), via=body.via)
        try:
            return run_turn(iv)
        except HTTPException:
            store.delete_message(sent)  # the employee sends it again; it must not stay unanswered in the history
            raise

    @app.post("/api/i/{token}/transcribe")
    def transcribe(token: str, audio: UploadFile = File(...)):
        iv = by_token_or_404(token)
        if transcriber is None:
            raise HTTPException(404, "תמלול בשרת אינו מופעל")
        if iv.status != "active":
            raise HTTPException(409, "הראיון אינו פעיל")
        data = audio.file.read(speech.MAX_AUDIO_BYTES + 1)
        if len(data) > speech.MAX_AUDIO_BYTES:
            raise HTTPException(413, "ההקלטה ארוכה מדי. נסו לחלק לכמה תשובות.")
        if not data:
            raise HTTPException(400, "ההקלטה ריקה")
        suffix = Path(audio.filename or "").suffix[:8] or ".webm"
        try:
            text = transcriber.transcribe(data, suffix)
        except speech.SpeechError as e:
            raise HTTPException(503, str(e)) from e
        return {"text": text}

    @app.post("/api/i/{token}/feedback")
    def feedback(token: str, body: FeedbackIn):
        iv = by_token_or_404(token)
        if iv.status in ("new", "active"):
            raise HTTPException(409, "אפשר לדרג אחרי סיום הראיון")
        store.save_feedback(iv.id, body.score, " ".join(body.text.split())[:1000])
        return {"ok": True}

    @app.post("/api/i/{token}/finish")
    def finish(token: str):
        iv = by_token_or_404(token)
        if iv.status in ("new", "active"):
            store.set_status(iv.id, "completed")
        return JSONResponse({"status": "completed"})

    return app
