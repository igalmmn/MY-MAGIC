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
