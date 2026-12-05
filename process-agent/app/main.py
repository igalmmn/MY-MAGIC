"""Web app: admin dashboard, the employee's interview chat, and the role report."""

import secrets
from pathlib import Path

from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from . import consolidate, editing, prompts, report, speech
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
        return prompts.interview_context(iv.employee_name, iv.role_title, iv.department, iv.notes)

    def visible_messages(iv: Interview) -> list[dict]:
        return [{"role": m.role, "text": m.display_text, "via": m.via} for m in store.messages(iv.id) if m.visible]

    def run_turn(iv: Interview) -> dict:
        try:
            turn = llm.interview_turn(context_of(iv), store.api_history(iv.id))
        except LLMError as e:
            raise HTTPException(502, str(e)) from e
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
    ):
        store.create_interview(employee_name, role_title, department, notes)
        return RedirectResponse("/", status_code=303)

    @app.post("/interviews/{interview_id}/analyze", dependencies=[Depends(admin)])
    def analyze(interview_id: int):
        iv = interview_or_404(interview_id)
        transcript = store.transcript(iv.id)
        if not transcript.strip():
            raise HTTPException(400, "אין עדיין תמליל לנתח")
        try:
            profile = llm.synthesize(context_of(iv), transcript)
        except LLMError as e:
            raise HTTPException(502, str(e)) from e
        store.save_profile(iv.id, profile, author="ai", note="נבנה מהראיון")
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
        try:
            revised = llm.revise(context_of(iv), current, feedback)
        except LLMError as e:
            raise HTTPException(502, str(e)) from e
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
        try:
            result = llm.consolidate(role.title, role.department, sources)
        except LLMError as e:
            raise HTTPException(502, str(e)) from e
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
        stt = settings.stt if settings.stt in ("browser", "whisper") else "off"
        return templates.TemplateResponse(request, "interview.html", {"iv": iv, "stt": stt})

    @app.get("/api/i/{token}/messages")
    def get_messages(token: str):
        iv = by_token_or_404(token)
        return {"status": iv.status, "messages": visible_messages(iv)}

    @app.post("/api/i/{token}/start")
    def start(token: str):
        iv = by_token_or_404(token)
        if iv.status != "new":
            return {"status": iv.status, "messages": visible_messages(iv)}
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
        store.add_message(iv.id, "user", text, prompts.user_content(text, body.via), via=body.via)
        return run_turn(iv)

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

    @app.post("/api/i/{token}/finish")
    def finish(token: str):
        iv = by_token_or_404(token)
        if iv.status in ("new", "active"):
            store.set_status(iv.id, "completed")
        return JSONResponse({"status": "completed"})

    return app
