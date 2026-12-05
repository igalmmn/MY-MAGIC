"""Web app: admin dashboard, the employee's interview chat, and the role report."""

import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from . import editing, prompts, report
from .config import Settings
from .llm import LLM, LLMError, make_llm
from .store import Interview, Store

REVIEW_STATUSES = ("in_review", "validated")

HERE = Path(__file__).parent
MAX_MESSAGE_CHARS = 4000


class ChatIn(BaseModel):
    text: str


def create_app(settings: Settings | None = None, llm: LLM | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    llm = llm or make_llm(settings)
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
        return [{"role": m.role, "text": m.display_text} for m in store.messages(iv.id) if m.visible]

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
        return templates.TemplateResponse(request, "dashboard.html", {"interviews": interviews})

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
        return templates.TemplateResponse(request, "interview.html", {"iv": iv})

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
        store.add_message(iv.id, "user", text, text)
        return run_turn(iv)

    @app.post("/api/i/{token}/finish")
    def finish(token: str):
        iv = by_token_or_404(token)
        if iv.status in ("new", "active"):
            store.set_status(iv.id, "completed")
        return JSONResponse({"status": "completed"})

    return app
