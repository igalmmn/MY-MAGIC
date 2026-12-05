from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import AnthropicLLM, DemoLLM, LLMError, demo_profile
from app.main import create_app
from app.report import build_view


@pytest.fixture
def client(tmp_path):
    settings = Settings(demo=True, db_path=str(tmp_path / "test.db"))
    return TestClient(create_app(settings, DemoLLM()))


def make_interview(client) -> str:
    r = client.post(
        "/interviews",
        data={"employee_name": "דנה", "role_title": "מתאמת הזמנות", "department": "רכש", "notes": "ERP"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    page = client.get("/").text
    return page.split('href="/i/')[1].split('"')[0]


def test_full_flow(client):
    token = make_interview(client)
    assert "דנה" in client.get(f"/i/{token}").text

    started = client.post(f"/api/i/{token}/start").json()
    assert started["status"] == "active"
    assert len(started["messages"]) == 1  # the hidden kickoff message is not shown

    finished = False
    for _ in range(20):
        reply = client.post(f"/api/i/{token}/message", json={"text": "תשובה לדוגמה"}).json()
        if reply["finished"]:
            finished = True
            break
    assert finished
    assert client.post(f"/api/i/{token}/message", json={"text": "עוד"}).status_code == 409

    r = client.post("/interviews/1/analyze", follow_redirects=False)
    assert r.status_code == 303
    report = client.get("/interviews/1/report").text
    assert "לאן הולך הזמן" in report and "עדכון הזמנות ב-ERP" in report
    assert client.get("/interviews/1/profile.json").json()["role_title"] == "מתאם/ת הזמנות"


def test_employee_can_finish_early(client):
    token = make_interview(client)
    client.post(f"/api/i/{token}/start")
    assert client.post(f"/api/i/{token}/finish").json()["status"] == "completed"
    assert client.get(f"/api/i/{token}/messages").json()["status"] == "completed"


def test_bad_token_and_empty_message(client):
    assert client.get("/i/nope").status_code == 404
    token = make_interview(client)
    client.post(f"/api/i/{token}/start")
    assert client.post(f"/api/i/{token}/message", json={"text": "  "}).status_code == 400


def test_admin_password(tmp_path):
    settings = Settings(demo=True, db_path=str(tmp_path / "a.db"), admin_password="secret")
    c = TestClient(create_app(settings, DemoLLM()))
    assert c.get("/").status_code == 401
    assert c.get("/", auth=("admin", "secret")).status_code == 200


def test_report_view_math():
    view = build_view(demo_profile())
    assert view.total_hours == pytest.approx(14.5)
    assert view.task_rows[0].task.name == "עדכון הזמנות ב-ERP"
    assert view.task_rows[-1].cumulative == pytest.approx(100)
    assert view.hours_saved == pytest.approx(8)
    assert ("medium", "low") in view.matrix


# ---- AnthropicLLM response handling, with a fake client ---------------------------------------

def block(**kw):
    return SimpleNamespace(**kw, to_dict=lambda: dict(kw))


class FakeClient:
    def __init__(self, response):
        self.calls = []
        create = lambda **kw: (self.calls.append(kw), response)[1]
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


def test_interview_turn_replays_all_blocks():
    resp = SimpleNamespace(
        stop_reason="end_turn",
        content=[block(type="thinking", thinking="", signature="sig"), block(type="text", text="שאלה?")],
    )
    fake = FakeClient(resp)
    turn = AnthropicLLM(Settings(), client=fake).interview_turn("ctx", [{"role": "user", "content": "hi"}])
    assert turn.text == "שאלה?" and not turn.finished
    assert [b["type"] for b in turn.api_content] == ["thinking", "text"]
    call = fake.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["fallbacks"] == "default"


def test_interview_turn_finish_and_refusal():
    finish = SimpleNamespace(
        stop_reason="tool_use",
        content=[
            block(type="text", text="תודה!"),
            block(type="tool_use", name="finish_interview", input={"reason": "completed"}),
        ],
    )
    turn = AnthropicLLM(Settings(), client=FakeClient(finish)).interview_turn("ctx", [])
    assert turn.finished and turn.text == "תודה!" and turn.api_content is None

    refusal = SimpleNamespace(stop_reason="refusal", content=[])
    turn = AnthropicLLM(Settings(fallbacks=False), client=FakeClient(refusal)).interview_turn("ctx", [])
    assert not turn.finished and turn.api_content is None


def test_truncated_turn_raises():
    resp = SimpleNamespace(stop_reason="max_tokens", content=[block(type="thinking", thinking="", signature="s")])
    with pytest.raises(LLMError):
        AnthropicLLM(Settings(), client=FakeClient(resp)).interview_turn("ctx", [])


# ---- validation and editing -----------------------------------------------------------------

from app.editing import EditError, apply_form, answers_from_form


def analyzed_interview(client) -> str:
    token = make_interview(client)
    client.post(f"/api/i/{token}/start")
    client.post(f"/api/i/{token}/message", json={"text": "תשובה"})
    client.post("/interviews/1/analyze")
    return token


def employee_form(profile, **overrides):
    """The form the employee's page posts, built from a profile, with some fields changed."""
    form = {"responsibilities": "\n".join(profile.responsibilities), "comment": ""}
    for i, t in enumerate(profile.tasks):
        form.update({
            f"tasks-{i}-orig": str(i), f"tasks-{i}-name": t.name, f"tasks-{i}-frequency": t.frequency,
            f"tasks-{i}-minutes": "" if t.time_per_occurrence_minutes is None else str(t.time_per_occurrence_minutes),
            f"tasks-{i}-hours": str(t.hours_per_week), f"tasks-{i}-systems": ", ".join(t.systems),
            f"tasks-{i}-description": t.description, f"tasks-{i}-steps": "\n".join(t.steps),
            f"tasks-{i}-pain_points": "\n".join(t.pain_points),
        })
    for i, s in enumerate(profile.systems):
        form.update({
            f"systems-{i}-orig": str(i), f"systems-{i}-name": s.name, f"systems-{i}-type": s.type,
            f"systems-{i}-purpose": s.purpose,
            f"systems-{i}-hours": "" if s.hours_per_week is None else str(s.hours_per_week),
            f"systems-{i}-manual_transfers": "\n".join(s.manual_transfers),
        })
    form.update(overrides)
    return form


def test_unchanged_form_keeps_profile():
    p = demo_profile()
    assert apply_form(p, employee_form(p), manager=False) == p


def test_edit_keeps_hidden_fields_adds_and_removes_rows():
    p = demo_profile()
    form = employee_form(p, **{"tasks-0-hours": "10", "tasks-0-name": "עדכון הזמנות"})
    for key in [k for k in form if k.startswith("tasks-2-")]:
        del form[key]  # removed in the form
    form.update({"tasks-7-orig": "-1", "tasks-7-name": "ישיבת צוות", "tasks-7-frequency": "weekly",
                 "tasks-7-hours": "1", "tasks-7-systems": "Teams"})
    out = apply_form(p, form, manager=False)
    assert [t.name for t in out.tasks] == ["עדכון הזמנות", "מעקב מול ספקים", "ישיבת צוות"]
    assert out.tasks[0].hours_per_week == 10
    assert out.tasks[0].evidence == p.tasks[0].evidence  # not in the form, kept
    assert out.tasks[2].confidence == "high" and out.tasks[2].systems == ["Teams"]
    assert out.opportunities == p.opportunities  # employees don't edit opportunities


def test_bad_input_is_rejected():
    p = demo_profile()
    with pytest.raises(EditError):
        apply_form(p, employee_form(p, **{"tasks-0-hours": "abc"}), manager=False)
    with pytest.raises(EditError):
        apply_form(p, employee_form(p, **{"tasks-0-frequency": "hourly"}), manager=False)


def test_answers_and_comment():
    p = demo_profile()
    pairs = answers_from_form(p, {"answer-1": " כ-5 ספקים ", "answer-0": "", "comment": "חסרה משימת מלאי"})
    assert pairs == [(p.open_questions[1], "כ-5 ספקים"), ("", "חסרה משימת מלאי")]


def test_validation_cycle(client):
    token = analyzed_interview(client)
    assert client.get(f"/i/{token}/review").status_code == 404  # not sent yet

    client.post("/interviews/1/send-review")
    assert client.get(f"/i/{token}", follow_redirects=False).headers["location"] == f"/i/{token}/review"
    page = client.get(f"/i/{token}/review").text
    assert "שאלות פתוחות" in page and "הזדמנויות" not in page  # manager-only section hidden

    profile = demo_profile()
    form = employee_form(profile, **{"tasks-0-hours": "9", "answer-0": "כן, יש דוח", "comment": "תודה"})
    assert client.post(f"/i/{token}/review", data=form, follow_redirects=False).status_code == 303
    client.post(f"/i/{token}/approve")

    report = client.get("/interviews/1/report").text
    assert "אישר/ה את הגרסה הנוכחית" in report and "2 ממתינות לשילוב" in report

    client.post("/interviews/1/incorporate")  # demo reviser drops the answered question
    data = client.get("/interviews/1/profile.json").json()
    assert data["tasks"][0]["hours_per_week"] == 9
    assert profile.open_questions[0] not in data["open_questions"]
    report = client.get("/interviews/1/report").text
    assert "הכול שולב" in report and "אישר/ה גרסה קודמת" in report  # the AI update needs re-approval

    client.post(f"/i/{token}/approve")
    client.post("/interviews/1/approve")
    assert "אומת" in client.get("/").text

    # an edit after final approval sends it back to review
    client.post("/interviews/1/edit", data={**employee_form(profile), **manager_fields(data, summary="חדש")})
    assert "באימות" in client.get("/").text


def manager_fields(data, **overrides):
    fields = {
        "summary": data["summary"], "purpose": data["purpose"],
        "pain_points": "\n".join(data["pain_points"]), "key_knowledge": "\n".join(data["key_knowledge"]),
        "open_questions": "\n".join(data["open_questions"]),
    }
    for i, o in enumerate(data["opportunities"]):
        fields.update({
            f"opps-{i}-orig": str(i), f"opps-{i}-task_name": o["task_name"], f"opps-{i}-action": o["action"],
            f"opps-{i}-description": o["description"], f"opps-{i}-value": o["value"], f"opps-{i}-effort": o["effort"],
            f"opps-{i}-hours_saved": "" if o["est_hours_saved_per_week"] is None else str(o["est_hours_saved_per_week"]),
        })
    fields.update(overrides)
    return fields
