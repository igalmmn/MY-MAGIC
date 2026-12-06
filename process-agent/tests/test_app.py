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

from app.editing import EditError, answers_from_form, apply_form, report_line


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
    o = profile.org
    form.update({
        "org_reports_to": o.reports_to, "org_dotted": "\n".join(o.dotted_line_to),
        "org_reports": "\n".join(report_line(g) for g in o.direct_reports),
        "org_mgmt_hours": "" if o.management_hours_per_week is None else str(o.management_hours_per_week),
        "org_decides": "\n".join(o.decides_alone), "org_approval": "\n".join(o.needs_approval),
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


# ---- consolidating several interviews of one role ---------------------------------------------

from contextlib import contextmanager

from app.consolidate import compare
from app.schema import Consolidation, TaskMapping, TaskVariant


def two_profiles():
    a, b = demo_profile(), demo_profile(variant=2)  # b: hours x0.6
    b.tasks.append(a.tasks[0].model_copy(update={"name": "ספירת מלאי", "hours_per_week": 3}))
    return a, b


def test_compare_hours_come_from_the_sources():
    a, b = two_profiles()
    c = DemoLLM().consolidate("מתאם/ת הזמנות", "רכש", [("עובד/ת 1", a, True), ("עובד/ת 2", b, False)])
    view = compare(c, [a, b])
    rows = {r.task.name: r for r in view.tasks}
    erp = rows["עדכון הזמנות ב-ERP"]
    assert erp.hours == [7.5, 4.5] and erp.average == pytest.approx(6) and erp.high_variation
    assert not rows["דוח שבועי למנהל הרכש"].high_variation  # 2 vs 1.2: under an hour apart
    stock = rows["ספירת מלאי"]
    assert stock.hours == [None, 3] and stock.performers == 1 and stock.average == pytest.approx(1.5)
    assert view.shared_tasks == 3 and view.unmapped == []
    assert view.report.profile.tasks[0].hours_per_week == 6  # the merged profile gets the computed average
    assert view.totals == [pytest.approx(14.5), pytest.approx(11.7)]


def test_compare_ignores_bad_mapping_and_reports_unmapped_tasks():
    a, b = two_profiles()
    c = DemoLLM().consolidate("x", "", [("עובד/ת 1", a, False), ("עובד/ת 2", b, False)])
    c.task_map = [
        TaskMapping(task_name="עדכון הזמנות ב-ERP", variants=[
            TaskVariant(employee="עובד/ת 1", task_name="עדכון הזמנות ב-ERP"),
            TaskVariant(employee="עובד/ת 1", task_name="עדכון הזמנות ב-ERP"),  # duplicate: counted once
            TaskVariant(employee="עובד/ת 9", task_name="עדכון הזמנות ב-ERP"),  # no such employee
            TaskVariant(employee="עובד/ת 2", task_name="משימה שלא קיימת"),
        ]),
    ]
    view = compare(c, [a, b])
    erp = next(r for r in view.tasks if r.task.name == "עדכון הזמנות ב-ERP")
    assert erp.hours == [7.5, None]
    assert ("עובד/ת 2", "ספירת מלאי") in view.unmapped and len(view.unmapped) == 2 + 4


def analyzed(client, name: str) -> str:
    client.post("/interviews", data={"employee_name": name, "role_title": "מתאמת הזמנות", "department": "רכש"})
    token = client.get("/").text.split('href="/i/')[1].split('"')[0]  # newest first
    client.post(f"/api/i/{token}/start")
    client.post(f"/api/i/{token}/message", json={"text": "תשובה"})
    iv_id = len(client.get("/").text.split('href="/i/')) - 1
    client.post(f"/interviews/{iv_id}/analyze")
    return token


def test_role_flow(client):
    analyzed(client, "דנה")
    assert "אחד לאפיון תפקיד" not in client.get("/").text  # one interview is not enough
    analyzed(client, "יוסי")
    assert "יש 2 ראיונות מנותחים לתפקיד" in client.get("/").text

    r = client.post("/roles", data={"interview_ids": ["1", "2"]}, follow_redirects=False)
    assert r.headers["location"] == "/roles/1"
    page = client.get("/roles/1").text
    assert "השוואה בין העובדים" in page and "הבדלים בדרכי העבודה" in page and "עובד/ת 2" in page
    assert "יוסי" not in page and "יוסי" in client.get("/roles/1?names=1").text  # names hidden by default
    assert "אחד לאפיון תפקיד" not in client.get("/").text  # suggestion gone once consolidated
    assert client.get("/roles/1/profile.json").json()["profile"]["role_title"] == "מתאם/ת הזמנות"
    assert "אחד מחדש" not in page

    # a change in a source profile marks the consolidation stale, until it is rebuilt
    data = client.get("/interviews/1/profile.json").json()
    client.post("/interviews/1/edit", data={**employee_form(demo_profile(), **{"tasks-0-hours": "20"}), **manager_fields(data)})
    assert "אחד מחדש" in client.get("/roles/1").text
    client.post("/roles/1/rebuild")
    page = client.get("/roles/1").text
    assert "אחד מחדש" not in page and "20.0" in page

    assert client.post("/roles", data={"interview_ids": ["1"]}).status_code == 400
    client.post("/roles/1/members/2/remove")
    assert client.post("/roles/1/rebuild").status_code == 400


def test_consolidate_sends_labels_not_names():
    final = SimpleNamespace(stop_reason="end_turn", parsed_output="parsed")
    calls = []

    @contextmanager
    def stream(**kw):
        calls.append(kw)
        yield SimpleNamespace(get_final_message=lambda: final)

    fake = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))
    llm = AnthropicLLM(Settings(), client=fake)
    assert llm.consolidate("מתאם/ת", "רכש", [("עובד/ת 1", demo_profile(), True)]) == "parsed"
    assert calls[0]["output_format"] is Consolidation
    request = calls[0]["messages"][0]["content"]
    assert 'employee="עובד/ת 1" status="אומת"' in request


# ---- voice interview ----------------------------------------------------------------------------

from app import speech
from app.store import Store


def test_voice_answer_is_marked_for_claude_but_not_for_people(client, tmp_path):
    token = make_interview(client)
    client.post(f"/api/i/{token}/start")
    client.post(f"/api/i/{token}/message", json={"text": "אני עובדת בסאפ", "via": "voice"})
    client.post(f"/api/i/{token}/message", json={"text": "בכתב"})
    shown = client.get(f"/api/i/{token}/messages").json()["messages"]
    assert [m["via"] for m in shown if m["role"] == "user"] == ["voice", "text"]
    assert shown[1]["text"] == "אני עובדת בסאפ"  # no marker in the chat

    db = Store(str(tmp_path / "test.db"))  # the client fixture's database
    history = [m["content"] for m in db.api_history(1) if m["role"] == "user"]
    assert history[1] == "[תומלל מדיבור] אני עובדת בסאפ" and history[2] == "בכתב"
    assert "עובד/ת (בקול, תומלל): אני עובדת בסאפ" in db.transcript(1)
    assert client.post(f"/api/i/{token}/message", json={"text": "x", "via": "fax"}).status_code == 422


class FakeTranscriber:
    def __init__(self, text="שלום", error=None):
        self.text, self.error, self.calls = text, error, []

    def transcribe(self, audio, suffix):
        self.calls.append((audio, suffix))
        if self.error:
            raise speech.SpeechError(self.error)
        return self.text


def whisper_client(tmp_path, transcriber):
    settings = Settings(demo=True, db_path=str(tmp_path / "w.db"), stt="whisper")
    return TestClient(create_app(settings, DemoLLM(), transcriber))


def test_server_transcription(tmp_path, monkeypatch):
    fake = FakeTranscriber("כ-20 הזמנות ביום")
    c = whisper_client(tmp_path, fake)
    token = make_interview(c)
    audio = {"audio": ("answer.webm", b"x" * 2000, "audio/webm")}
    assert c.post(f"/api/i/{token}/transcribe", files=audio).status_code == 409  # not started
    c.post(f"/api/i/{token}/start")
    assert c.get(f"/i/{token}").text.count('data-stt="whisper"') == 1
    r = c.post(f"/api/i/{token}/transcribe", files=audio)
    assert r.json() == {"text": "כ-20 הזמנות ביום"} and fake.calls == [(b"x" * 2000, ".webm")]
    assert c.post(f"/api/i/{token}/transcribe", files={"audio": ("a.webm", b"", "audio/webm")}).status_code == 400
    monkeypatch.setattr(speech, "MAX_AUDIO_BYTES", 100)
    assert c.post(f"/api/i/{token}/transcribe", files=audio).status_code == 413
    fake.error = "אין מודל"
    monkeypatch.setattr(speech, "MAX_AUDIO_BYTES", 10_000)
    r = c.post(f"/api/i/{token}/transcribe", files=audio)
    assert r.status_code == 503 and r.json()["detail"] == "אין מודל"


def test_transcription_off_by_default_and_stt_off_hides_voice(client, tmp_path):
    token = make_interview(client)
    client.post(f"/api/i/{token}/start")
    files = {"audio": ("a.webm", b"x" * 2000, "audio/webm")}
    assert client.post(f"/api/i/{token}/transcribe", files=files).status_code == 404  # browser mode
    assert 'data-stt="browser"' in client.get(f"/i/{token}").text

    off = TestClient(create_app(Settings(demo=True, db_path=str(tmp_path / "o.db"), stt="off"), DemoLLM()))
    token = make_interview(off)
    page = off.get(f"/i/{token}").text
    assert 'data-stt="off"' in page and "בדיבור" not in page.split('id="consent"')[1].split("</section>")[0]


# ---- questionnaire before the interview ---------------------------------------------------------

from pathlib import Path

from starlette.datastructures import FormData

from app import erp_log, survey
from app.schema import ActionRef, LogMatch, TaskActions

SAMPLE_LOG = Path(__file__).parent.parent / "samples" / "erp_log_sample.csv"


def survey_form(**extra):
    items = [
        ("purpose", "שההזמנות יסופקו בזמן"),
        ("tasks-0-name", "עדכון הזמנות"), ("tasks-0-frequency", "daily"), ("tasks-0-minutes", "90"),
        ("tasks-0-systems", "ERP"), ("tasks-0-systems", "Excel"), ("tasks-0-frustration", "4"), ("tasks-0-repetitive", "yes"),
        ("tasks-3-name", "ספירת מלאי"), ("tasks-3-frequency", "ad_hoc"), ("tasks-3-times", "2"), ("tasks-3-minutes", "120"),
        ("tasks-5-name", ""), ("tasks-5-frequency", "daily"),  # an empty row is ignored
        ("systems", "ERP"), ("systems", "Excel"), ("systems", "WhatsApp"), ("systems", "לא קיים"), ("systems_other", "Priority, ERP"),
        ("sys-0-copy", "yes"), ("sys-0-copy_detail", "תאריכים מהמייל"), ("sys-2-channel", "אישורי ספקים"),
        ("time_waster", "העתקות"),
    ]
    items += list(extra.items())
    return FormData(items)


def test_survey_parse_and_hours():
    s = survey.parse_form(survey_form())
    assert [t.name for t in s.tasks] == ["עדכון הזמנות", "ספירת מלאי"]
    assert s.tasks[0].hours_per_week == pytest.approx(7.5)
    assert s.tasks[1].hours_per_week == pytest.approx(2 * 12 / 52 * 2)  # twice a month, 2 hours each
    assert [x.name for x in s.systems] == ["ERP", "Excel", "WhatsApp", "Priority"]
    assert s.systems[0].manual_copy and s.systems[2].channel_detail == "אישורי ספקים"
    text = survey.to_text(s)
    assert "עדכון הזמנות: יומי, 90 דקות לפעם ≈ 7.5 שעות בשבוע" in text and "כדאי להעמיק במיוחד ב: עדכון הזמנות" in text


def test_survey_asks_how_often_for_as_needed_tasks():
    with pytest.raises(survey.SurveyError, match="פעמים בחודש"):
        survey.parse_form(survey_form(**{"tasks-3-times": ""}))
    with pytest.raises(survey.SurveyError):
        survey.parse_form(FormData([("tasks-0-name", "")]))


class RecordingLLM(DemoLLM):
    def __init__(self):
        self.contexts, self.synth = [], []

    def interview_turn(self, context, history):
        self.contexts.append(context)
        return super().interview_turn(context, history)

    def synthesize(self, context, transcript, logs_text=""):
        self.synth.append((context, transcript, logs_text))
        return super().synthesize(context, transcript, logs_text)


def test_survey_flow(tmp_path):
    llm = RecordingLLM()
    c = TestClient(create_app(Settings(demo=True, db_path=str(tmp_path / "s.db")), llm))
    c.post("/interviews", data={"employee_name": "דנה", "role_title": "מתאמת", "with_survey": "1"})
    token = c.get("/").text.split('href="/i/')[1].split('"')[0]
    assert c.get(f"/i/{token}", follow_redirects=False).headers["location"] == f"/i/{token}/survey"
    assert "שאלון…" in c.get("/").text

    form = {}
    for k, v in survey_form().multi_items():
        form.setdefault(k, []).append(v)
    assert c.post(f"/i/{token}/survey", data={"tasks-0-name": "x", "tasks-0-frequency": "daily"}).status_code == 400
    assert c.post(f"/i/{token}/survey", data=form, follow_redirects=False).status_code == 303
    assert "תודה על השאלון" in c.get(f"/i/{token}").text and "שאלון ✓" in c.get("/").text

    # the manager can build a first profile from the questionnaire alone
    assert c.post("/interviews/1/analyze", follow_redirects=False).status_code == 303
    assert llm.synth[-1][1] == "" and "<survey>" in llm.synth[-1][0]
    assert "השאלון המקדים" in c.get("/interviews/1/report").text
    assert "/interviews/1/report" in c.get("/").text
    assert c.get(f"/api/i/{token}/messages").json()["status"] == "new"  # the interview is still open
    assert c.post("/interviews/1/send-review").status_code == 400  # not before the interview

    c.post(f"/api/i/{token}/start")
    assert "<survey>" in llm.contexts[-1] and "עדכון הזמנות" in llm.contexts[-1]
    assert c.post(f"/i/{token}/survey", data=form).status_code == 409  # closed once the interview started


# ---- ERP logs ------------------------------------------------------------------------------------

def test_log_summary_from_sample():
    table = erp_log.read_table("log.csv", SAMPLE_LOG.read_bytes())
    mapping = erp_log.guess_mapping(table.headers)
    assert mapping == {"timestamp": None, "user": 2, "action": 3, "date": 0, "time": 1, "detail": 4}
    assert erp_log.users(table, mapping)[0][0] == "DANAK"
    s = erp_log.summarize(table, mapping, "DANAK", "SAP")
    assert s.events == 881 and s.active_days == 15
    assert {a.action for a in s.actions} == {"VA02", "VA03", "ME22N", "ME23N", "MB52", "ZREP_WEEKLY"}  # others filtered
    assert (s.sequences[0].first, s.sequences[0].then) == ("VA03", "VA02")
    text = erp_log.to_text(s)
    assert "DANAK" not in text and "4500" not in text  # no user name or document numbers go to Claude


def test_time_estimate_and_xlsx(tmp_path):
    from datetime import datetime
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(["Timestamp", "User", "Transaction"])
    # five actions 2 minutes apart, then a long break: 4 gaps of 2 min + 1 min for the last = 9 min
    for day in range(1, 3):
        for i in range(5):
            ws.append([datetime(2026, 11, day, 9, 2 * i), "U1", "VA02"])
        ws.append([datetime(2026, 11, day, 15, 0), "U2", "MB52"])
    path = tmp_path / "log.xlsx"
    wb.save(path)
    table = erp_log.read_table("log.xlsx", path.read_bytes())
    mapping = erp_log.guess_mapping(table.headers)
    assert mapping["timestamp"] == 0 and mapping["date"] is None
    s = erp_log.summarize(table, mapping, "U1", "ERP")
    assert s.events == 10 and s.actions[0].hours_per_week == pytest.approx(2 * 9 / 60, abs=0.01)
    with pytest.raises(erp_log.LogError):
        erp_log.summarize(table, mapping, "U2", "ERP")  # too few events
    with pytest.raises(erp_log.LogError):
        erp_log.read_table("log.pdf", b"x")


def test_log_compare_counts_each_action_once():
    s = erp_log.summarize(
        erp_log.read_table("log.csv", SAMPLE_LOG.read_bytes()),
        {"timestamp": None, "user": 2, "action": 3, "date": 0, "time": 1, "detail": 4}, "DANAK", "SAP",
    )
    p = demo_profile()
    match = LogMatch(
        matches=[
            TaskActions(task_name=p.tasks[0].name, actions=[ActionRef(system="SAP", action="VA02"), ActionRef(system="SAP", action="VA03")]),
            TaskActions(task_name=p.tasks[1].name, actions=[ActionRef(system="SAP", action="VA02"), ActionRef(system="SAP", action="NOPE")]),
        ],
        other_activity=[], insights=["x"],
    )
    view = erp_log.compare(p, [s], match)
    assert view.tasks[0].actions == ["VA02", "VA03"] and view.tasks[1].actions == []  # VA02 already used
    assert view.tasks[0].logged == pytest.approx(7.5)
    assert [o[1] for o in view.other] == ["ME23N", "MB52", "ME22N", "ZREP_WEEKLY"]


def test_log_flow(client, tmp_path):
    analyzed_interview(client)
    r = client.post("/interviews/1/logs", data={"system": "SAP"},
                    files={"file": ("erp.csv", SAMPLE_LOG.read_bytes(), "text/csv")})
    assert r.status_code == 200 and "DANAK (881 שורות)" in r.text
    stash = r.text.split('name="stash" value="')[1].split('"')[0]
    form = {"stash": stash, "filename": "erp.csv", "system": "SAP", "date": "0", "time": "1", "user": "2",
            "action": "3", "detail": "4", "timestamp": ""}
    assert client.post("/interviews/1/logs/confirm", data=form).status_code == 400  # no user picked
    client.post("/interviews/1/logs/confirm", data={**form, "log_user": "DANAK"})
    assert not (tmp_path / "uploads" / stash).exists()  # the file is gone, only the summary stays
    assert client.post("/interviews/1/logs/confirm", data={**form, "log_user": "DANAK"}).status_code == 400
    page = client.get("/interviews/1/logs").text
    assert "881" in page and "MB52" in page

    client.post("/interviews/1/logs/match")
    report = client.get("/interviews/1/report").text
    assert "דיווח מול נתוני מערכת" in report and "פעילות במערכת שלא שויכה" in report and "MB52" in report
    client.post("/interviews/1/logs/to-review")
    assert "מנתוני המערכת" in client.get("/interviews/1/report").text

    client.post("/interviews/1/analyze")  # a new profile version: the comparison is stale, and the log fed the analysis
    assert "השווה מחדש" in client.get("/interviews/1/report").text
    assert client.post("/interviews/1/logs", files={"file": ("x.pdf", b"x", "application/pdf")}).status_code == 400


# ---- pilot readiness: usage, API errors, employee feedback --------------------------------------

def test_usage_is_recorded_with_cost():
    resp = SimpleNamespace(
        stop_reason="end_turn",
        model="claude-opus-5-5",
        usage=SimpleNamespace(
            input_tokens=1_000_000, output_tokens=100_000, cache_read_input_tokens=0, cache_creation_input_tokens=0
        ),
        content=[block(type="text", text="שאלה?")],
    )
    llm = AnthropicLLM(Settings(), client=FakeClient(resp))
    llm.interview_turn("ctx", [])
    [usage] = llm.pop_usage()
    assert usage.cost_usd == pytest.approx(4.0 + 2.0)
    assert llm.pop_usage() == []


def _raising_client(error):
    def create(**kw):
        raise error
    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))


def test_api_errors_become_hebrew_messages():
    import anthropic
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    auth = anthropic.AuthenticationError(
        "bad key", response=httpx2.Response(401, request=request), body=None
    )
    with pytest.raises(LLMError, match="מפתח ה-API"):
        AnthropicLLM(Settings(), client=_raising_client(auth)).interview_turn("ctx", [])
    with pytest.raises(LLMError, match="אין חיבור"):
        AnthropicLLM(Settings(), client=_raising_client(anthropic.APIConnectionError(request=request))).interview_turn(
            "ctx", []
        )
    busy = anthropic.InternalServerError("overloaded", response=httpx2.Response(529, request=request), body=None)
    with pytest.raises(LLMError, match="עמוס"):
        AnthropicLLM(Settings(), client=_raising_client(busy)).interview_turn("ctx", [])


class FlakyLLM(DemoLLM):
    """Fails the next interview turn when told to."""

    fail = False

    def interview_turn(self, context, history):
        if self.fail:
            raise LLMError("השירות של Claude עמוס כרגע. נסו שוב בעוד רגע.")
        return super().interview_turn(context, history)


def test_failed_turn_keeps_the_interview_consistent(tmp_path):
    llm = FlakyLLM()
    c = TestClient(create_app(Settings(demo=True, db_path=str(tmp_path / "f.db")), llm))
    token = make_interview(c)

    llm.fail = True  # the first question fails: the employee can press start again
    assert c.post(f"/api/i/{token}/start").status_code == 502
    llm.fail = False
    started = c.post(f"/api/i/{token}/start").json()
    assert started["status"] == "active" and len(started["messages"]) == 1

    llm.fail = True  # an answer that fails is not kept, so sending it again leaves no duplicate
    r = c.post(f"/api/i/{token}/message", json={"text": "תשובה"})
    assert r.status_code == 502 and "עמוס" in r.json()["detail"]
    assert len(c.get(f"/api/i/{token}/messages").json()["messages"]) == 1
    llm.fail = False
    c.post(f"/api/i/{token}/message", json={"text": "תשובה"})
    assert [m["role"] for m in c.get(f"/api/i/{token}/messages").json()["messages"]] == ["assistant", "user", "assistant"]


def test_employee_feedback(client):
    token = make_interview(client)
    client.post(f"/api/i/{token}/start")
    assert client.post(f"/api/i/{token}/feedback", json={"score": 5}).status_code == 409  # not during the interview
    client.post(f"/api/i/{token}/finish")
    assert client.post(f"/api/i/{token}/feedback", json={"score": 9}).status_code == 422
    assert client.post(f"/api/i/{token}/feedback", json={"score": 4, "text": "קצת ארוך"}).status_code == 200
    assert "דירוג 4/5" in client.get("/").text
    assert 'id="feedback" class="feedback" hidden' in client.get(f"/i/{token}").text


# ---- position in the organization -----------------------------------------------------------------

def test_org_edit_parses_reporting_lines():
    p = demo_profile()
    form = employee_form(p, org_reports_to="מנהלת הרכש", org_reports="קניין – 2\n3 רכזות\nמתמחה", org_mgmt_hours="4")
    org = apply_form(p, form, manager=False).org
    assert org.reports_to == "מנהלת הרכש"
    assert [(g.role, g.count) for g in org.direct_reports] == [("קניין", 2), ("רכזות", 3), ("מתמחה", None)]
    assert org.team_size == 5 and org.management_hours_per_week == 4
    assert org.dotted_line_to == p.org.dotted_line_to  # unchanged fields stay
    no_reports = apply_form(p, employee_form(p, org_reports="", org_mgmt_hours="4"), manager=False).org
    assert no_reports.direct_reports == [] and no_reports.management_hours_per_week is None


def test_profile_saved_before_org_loads():
    from app.schema import RoleProfile

    old = demo_profile().model_dump()
    del old["org"]
    loaded = RoleProfile.model_validate(old)
    assert loaded.org.is_empty
    assert "org" in RoleProfile.model_json_schema()["required"]  # Claude must always fill it


def test_org_in_survey_and_report(client):
    s = survey.parse_form(survey_form(reports_to="מנהלת רכש", has_reports="yes", reports_count="2", reports_roles="קניינים"))
    assert (s.reports_to, s.has_reports, s.reports_count, s.reports_roles) == ("מנהלת רכש", True, 2, "קניינים")
    text = survey.to_text(s)
    assert "מדווח/ת ל: מנהלת רכש" in text and "עובדים שמדווחים אליו/ה: 2 (קניינים)" in text
    assert not survey.parse_form(survey_form(has_reports="no", reports_count="2")).reports_count

    analyzed_interview(client)
    page = client.get("/interviews/1/report").text
    assert 'id="org"' in page and "מנהל/ת רכש ולוגיסטיקה" in page and "צריך אישור" in page
    assert "אין עובדים שמדווחים לתפקיד" in page
    assert 'name="org_reports_to"' in client.get("/interviews/1/edit").text


# ---- the org map ------------------------------------------------------------------------------------

from app import org as orgmap
from app.schema import ReportGroup


def role(title, reports_to="", reports=(), approvals=(), recipients=None, dotted=()):
    p = demo_profile()
    tasks = p.tasks
    if recipients is not None:
        tasks = [t.model_copy(update={"recipients": recipients}) for t in p.tasks]
    return p.model_copy(update={
        "role_title": title,
        "tasks": tasks,
        "org": p.org.model_copy(update={
            "reports_to": reports_to, "dotted_line_to": list(dotted), "needs_approval": list(approvals),
            "direct_reports": [ReportGroup(role=r, count=c) for r, c in reports],
        }),
    })


def test_norm_ignores_spelling():
    assert orgmap.norm("מנהל/ת הרכש") == orgmap.norm("מנהל רכש") == orgmap.norm("מנהל/ת  רכש.")
    assert orgmap.split_approval("שינוי מחיר בהזמנה – מנהל/ת רכש") == ("שינוי מחיר בהזמנה", "מנהל/ת רכש")
    assert orgmap.split_approval("הנחה ללקוח") == ("הנחה ללקוח", "")


def test_org_map_tree_issues_and_approvals():
    sources = [
        orgmap.Source("מתאם/ת הזמנות", role("מתאם/ת הזמנות", "מנהל/ת הרכש", approvals=["שינוי מחיר – מנהל רכש"],
                                              recipients=["מנהל/ת הרכש"]), [1], validated=True),
        orgmap.Source("מתאם/ת הזמנות", role("מתאם/ת הזמנות", "סמנכ\"ל תפעול"), [2]),
        orgmap.Source("מנהל רכש", role("מנהל רכש", "סמנכ\"ל תפעול", reports=[("קניין", 2)],
                                       approvals=["ספק חדש – סמנכ\"ל תפעול", "תקציב"], recipients=[]), [3]),
    ]
    view = orgmap.build(sources)
    manager, coordinator = view.nodes[orgmap.norm("מנהל רכש")], view.nodes[orgmap.norm("מתאם הזמנות")]
    assert coordinator.parent == manager.key and coordinator.interview_ids == [1, 2]
    assert [r.title for r in view.roots] == ['סמנכ"ל תפעול'] and not view.roots[0].interviewed
    assert manager.expected_reports == [("קניין", 2)]
    assert any("מנהלים שונים" in i for i in view.issues)  # the two coordinators disagree
    assert any("לא מונה את התפקיד בין הכפופים" in i for i in view.issues)
    assert [(view.title(a.key), len(a.items)) for a in view.approvers] == [("מנהל רכש", 1), ('סמנכ"ל תפעול', 1)]
    assert view.unknown_approvals == [(manager.key, "תקציב")]
    assert [(view.title(f.source), view.title(f.target)) for f in view.flows] == [("מתאם/ת הזמנות", "מנהל רכש")]
    assert view.interview_count == 3
    assert view.suggestions == {}  # every unmatched title is either one word or matches no role


def test_org_map_suggests_links():
    sources = [
        orgmap.Source("מנהל/ת רכש ולוגיסטיקה", role("מנהל/ת רכש ולוגיסטיקה", recipients=[]), [1]),
        orgmap.Source("מתאם/ת הזמנות", role("מתאם/ת הזמנות", "מנהל רכש", recipients=["מחסן"]), [2]),
    ]
    view = orgmap.build(sources)
    assert view.suggestions == {orgmap.norm("מנהל רכש"): orgmap.norm("מנהל רכש ולוגיסטיקה")}  # not "מחסן": one word


def test_org_map_aliases_and_cycles():
    sources = [
        orgmap.Source("קניינית", role("קניינית", "מנהלת הרכש"), [1]),
        orgmap.Source("מנהל רכש", role("מנהל רכש", "קניינית"), [2]),
    ]
    plain = orgmap.build(sources)
    assert orgmap.norm("מנהלת הרכש") in plain.unmatched  # spelled differently: not matched on its own
    linked = orgmap.build(sources, {orgmap.norm("מנהלת הרכש"): orgmap.norm("מנהל רכש")})
    assert any("חוזר אל עצמו" in i for i in linked.issues)  # each reports to the other
    assert sum(1 + len(r.children) for r in linked.roots) == 2  # still drawn, each once


def test_org_page(client):
    assert "עדיין אין אפיונים" in client.get("/org").text
    analyzed_interview(client)
    page = client.get("/org").text
    assert "מבנה הדיווח" in page and "מנהל/ת רכש ולוגיסטיקה" in page and "מי מאשר מה" in page
    assert "/org" in client.get("/").text
    key = orgmap.norm("מנהל/ת שירות לקוחות")
    assert client.post("/org/aliases", data={"alias": key, "target": orgmap.norm("מתאמת הזמנות")},
                       follow_redirects=False).status_code == 303
    assert "קישורים שהוגדרו" in client.get("/org").text
    client.post("/org/aliases/delete", data={"alias": key})
    assert "קישורים שהוגדרו" not in client.get("/org").text


# ---- workload drivers and location fit (lessons from an occupational analysis) ------------------------

from app.editing import _driver, driver_line
from app.schema import RoleProfile, Task


def location_form(profile, **overrides):
    """The edit form with the location fields and the workload drivers, as the current edit page posts it."""
    form = employee_form(profile)
    for i, t in enumerate(profile.tasks):
        form.update({
            f"tasks-{i}-location_fit": t.location_fit, f"tasks-{i}-sites": ", ".join(t.sites),
            f"tasks-{i}-location_ties": "\n".join(t.location_ties),
        })
    form["workload_drivers"] = "\n".join(driver_line(d) for d in profile.workload_drivers)
    form.update(overrides)
    return form


def test_profiles_saved_before_location_fields_load():
    old = demo_profile().model_dump()
    del old["workload_drivers"]
    for t in old["tasks"]:
        del t["sites"], t["location_fit"], t["location_ties"]
    loaded = RoleProfile.model_validate(old)
    assert loaded.workload_drivers == []
    assert {t.location_fit for t in loaded.tasks} == {"unknown"} and not build_view(loaded).location_known
    # Claude must always fill them in
    assert "workload_drivers" in RoleProfile.model_json_schema()["required"]
    assert {"sites", "location_fit", "location_ties"} <= set(Task.model_json_schema()["required"])


def test_location_view():
    v = build_view(demo_profile())
    assert v.location_known
    assert v.location_hours == {"remote_ok": 9.5, "partial": 5.0, "on_site": 0.0, "unknown": 0.0}
    assert round(v.location_share("partial")) == 34
    assert v.location_ties[0][1] == ["מעקב מול ספקים"]
    p = demo_profile()
    p.tasks[0].sites = ["ישראל", "אסיה"]  # a task that serves two sites counts half for each
    assert dict(build_view(p).site_hours) == {"ישראל": 8.75, "אסיה": 3.75}


def test_driver_lines_round_trip():
    for line, expected in [
        ("לקוחות פעילים: 11 – אורגל, תמר-טק", ("לקוחות פעילים", 11, "אורגל, תמר-טק")),
        ("שורות הזמנה: 2,400", ("שורות הזמנה", 2400, "")),
        ("לקוחות מרכזיים – נובה", ("לקוחות מרכזיים", None, "נובה")),
    ]:
        d = _driver(line)
        assert (d.name, d.value, d.note) == expected
        assert _driver(driver_line(d)) == d


def test_edit_location_and_drivers():
    p = demo_profile()
    assert apply_form(p, location_form(p), manager=False) == p  # the fields round-trip unchanged
    out = apply_form(p, location_form(p, **{
        "tasks-0-location_fit": "on_site", "tasks-0-sites": "ישראל, אירופה",
        "tasks-0-location_ties": "קליטת סחורה במחסן\nפגישות עם הלקוח",
        "workload_drivers": "לקוחות: 21 – נובה\nשורות הזמנה: 520",
    }), manager=False)
    t = out.tasks[0]
    assert (t.location_fit, t.sites, t.location_ties) == ("on_site", ["ישראל", "אירופה"], ["קליטת סחורה במחסן", "פגישות עם הלקוח"])
    assert [(d.name, d.value) for d in out.workload_drivers] == [("לקוחות", 21), ("שורות הזמנה", 520)]
    with pytest.raises(EditError):
        apply_form(p, location_form(p, **{"tasks-0-location_fit": "abroad"}), manager=False)
    # a form from before these fields (no location inputs) keeps what the profile had
    assert apply_form(p, employee_form(p), manager=False).tasks[1].location_ties == p.tasks[1].location_ties


def test_location_and_volume_in_pages(client):
    s = survey.parse_form(survey_form(volume="11 לקוחות, 600 שורות"))
    assert "היקף העבודה (לקוחות, ספקים, שורות הזמנה): 11 לקוחות, 600 שורות" in survey.to_text(s)

    analyzed_interview(client)
    report = client.get("/interviews/1/report").text
    assert "מה קובע את היקף העבודה" in report and "שורות הזמנה פתוחות" in report
    assert 'id="location"' in report and "ספקים מקומיים שעונים רק בטלפון ובעברית" in report
    edit = client.get("/interviews/1/edit").text
    assert 'name="tasks-0-location_fit"' in edit and 'name="workload_drivers"' in edit
    org = client.get("/org").text
    assert "מה אפשר לבצע מאתר אחר" in org and "אפשר מאתר אחר" in org


def test_role_compare_shows_each_employees_volume():
    from app.consolidate import compare
    from app.llm import DemoLLM
    from app.schema import WorkloadDriver

    a, b = demo_profile(), demo_profile(1)
    b.workload_drivers = [WorkloadDriver(name="שורות הזמנה פתוחות", value=2400, note="נובה")]
    cons = DemoLLM().consolidate("מתאם/ת", "רכש", [("עובד/ת 1", a, False), ("עובד/ת 2", b, False)])
    view = compare(cons, [a, b])
    rows = {name: [d.value if d else None for d in values] for name, values in view.drivers}
    assert rows["שורות הזמנה פתוחות"] == [450, 2400]
    assert rows["לקוחות פעילים"] == [12, None]


# ---- importing an occupational analysis (the manager's Excel) ------------------------------------------

import io as _io

from app import baseline
from app.schema import BaselineMatch, BaselineTaskMatch


def analysis_xlsx() -> bytes:
    """Both layouts, with the quirks of a real file: a repeated header block with an unnamed column, people listed
    before their details, site headings, bullet steps, shares written inside the text."""
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "לוגיסטיקה"
    ws.append(["אינדקס", "מחלקה", "שם העובד", "תפקיד", "מס' לקוחות", "לקוחות מרכזיים", "מס שורות",
               "הקלדת הזמנות", "מעקב חומר אתר אסיה", "ממשק מול הלקוח", "מה מונע את העברת התפקיד לאתר מרוחק"])
    ws.append([1, "לוגיסטיקה", "רון לוי", "פרויקטור\\ית", 11, "אורגל/נובה", 600, 0.1, 0.4, 0.5, "ממשק יומי עם הלקוח"])
    ws.append([2, "לוגיסטיקה", "גל כהן", "פרויקטור\\ית", 18, "-", 2400, 0.2, 0, 0.8, "מעל 300 מק\"טים"])
    ws.append([None] * 11)
    ws.append(["אינדקס", "מחלקה", "שם העובד", "תפקיד", "מס' לקוחות", "לקוחות מרכזיים", "מס שורות",
               "Express shipments", "Reports", None, None])
    ws.append([3, "לוגיסטיקה", "מאיה רז", "פרויקטור\\ית", 8, None, 40, 0.5, 0.3, 0.2, "אחריות גלובלית"])
    ws2 = wb.create_sheet("כל השאר")
    ws2.append(["אינדקס", "מחלקה", "שם העובד", "תפקיד", "משימות", "אחוז משרה", "האם ניתן להעביר פעילות"])
    ws2.append([None, "ייבוא ייצוא", "שירן", "ייבוא\\ייצוא", None, None, None])  # listed first, detailed below
    ws2.append([None, "לוגיסטיקה", "עומר", "ראש צוות", None, None, None])
    ws2.append([None, None, None, None, "ניהול לקוח מרכזי", 0.6, "לא - ממשק יומיומי"])
    ws2.append([None, None, None, None, "דוחות 40%", None, "לא"])
    ws2.append([None, "תכנון", "צוות תכנון", "תכנון חומר", "כללי\\ארץ", 2, "חייב להישאר בארץ"])
    ws2.append([None, None, None, None, "ניתוח דרישות חומר", None, None])
    ws2.append([None, None, None, None, "אסיה", None, None])
    ws2.append([None, None, None, None, "ניתוח מלאים עודפים באסיה", None, None])
    ws2.append([None, "ייבוא ייצוא", "שירן", "ייבוא\\ייצוא", "יצוא לאירופה", 0.7, "פונקציה גלובלית"])
    ws2.append([None, None, None, None, "* הכנת מסמכי יצוא", None, None])
    ws2.append([None, None, None, None, "* תיאום משלחים", None, None])
    ws2.append([None, None, None, None, "יבוא מאירופה", 0.2, None])
    buf = _io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_baseline_reads_both_layouts():
    parsed = baseline.read("analysis.xlsx", analysis_xlsx())
    people = {p.name: p for p in parsed.people}
    assert list(people) == ["רון לוי", "גל כהן", "מאיה רז", "שירן", "עומר", "צוות תכנון"]

    ron = people["רון לוי"]
    assert [(t.name, t.share, t.site) for t in ron.tasks] == [
        ("הקלדת הזמנות", 0.1, ""), ("מעקב חומר אתר אסיה", 0.4, "אסיה"), ("ממשק מול הלקוח", 0.5, "")]
    assert [(d.name, d.value, d.note) for d in ron.drivers] == [
        ("לקוחות", 11, ""), ("לקוחות מרכזיים", None, "אורגל/נובה"), ("שורות", 600, "")]
    assert ron.transfer == "ממשק יומי עם הלקוח"
    assert [t.name for t in people["גל כהן"].tasks] == ["הקלדת הזמנות", "ממשק מול הלקוח"]  # a 0 share is no task
    maya = people["מאיה רז"]  # the second header block: an unnamed share column, and the transfer column inherited
    assert [(t.name, t.share) for t in maya.tasks] == [("Express shipments", 0.5), ("Reports", 0.3), ("עמודה 10", 0.2)]
    assert maya.transfer == "אחריות גלובלית"

    omer = people["עומר"]
    assert [(t.name, t.share, t.transfer) for t in omer.tasks] == [
        ("ניהול לקוח מרכזי", 0.6, "לא - ממשק יומיומי"), ("דוחות 40%", 0.4, "לא")]
    team = people["צוות תכנון"]
    assert [(t.name, t.site, t.share) for t in team.tasks] == [
        ("ניתוח דרישות חומר", "כללי/ארץ", None), ("ניתוח מלאים עודפים באסיה", "אסיה", None)]
    assert team.transfer == "חייב להישאר בארץ" and not team.has_shares
    shiran = people["שירן"]  # listed first without tasks, detailed later: one record
    assert [(t.name, t.details) for t in shiran.tasks] == [
        ("יצוא לאירופה", ["הכנת מסמכי יצוא", "תיאום משלחים"]), ("יבוא מאירופה", [])]
    assert shiran.transfer == "פונקציה גלובלית"
    assert not parsed.warnings  # שירן's 90% is within range


def test_baseline_percent_numbers_csv_and_errors():
    csv_data = "שם,תפקיד,מס' ספקים,טיפול בספקים,איסופים\nנועה,מתאמת אספקה,40,55,45\n".encode()
    noa = baseline.read("a.csv", csv_data).people[0]
    assert [(t.name, t.share) for t in noa.tasks] == [("טיפול בספקים", 0.55), ("איסופים", 0.45)]
    assert [(d.name, d.value) for d in noa.drivers] == [("ספקים", 40)]
    with pytest.raises(baseline.BaselineError):
        baseline.read("a.csv", "a,b\n1,2\n".encode())
    with pytest.raises(baseline.BaselineError):
        baseline.read("a.pdf", b"x")
    over = baseline.read("a.csv", "שם,תפקיד,א,ב\nדן,קניין,0.9,0.5\n".encode())
    assert over.warnings == ["דן: סך אחוזי המשרה הוא 140% ולא 100%."]


def test_baseline_guess_interview():
    people = baseline.read("analysis.xlsx", analysis_xlsx()).people
    ron, omer = people[0], people[4]
    ivs = [SimpleNamespace(id=1, employee_name="רון לוי", role_title="מנהל"),
           SimpleNamespace(id=2, employee_name="עומר כץ", role_title="ראש צוות לוגיסטיקה"),
           SimpleNamespace(id=3, employee_name="רון", role_title="פרויקטור")]
    assert baseline.guess_interview(ron, people, ivs) == 1  # the full name decides
    assert baseline.guess_interview(omer, people, ivs) == 2  # first name and role
    other_role = [SimpleNamespace(id=4, employee_name="עומר כץ", role_title="מנהל רכש")]
    assert baseline.guess_interview(omer, people, other_role) is None
    assert baseline.guess_interview(people[1], people, ivs) is None  # גל: no interview


def test_baseline_compare_shares():
    person = baseline.BaselinePerson(name="דנה", role="מתאמת", department="", sheet="", tasks=[
        baseline.BaselineTask(name="הזמנות", share=0.2),
        baseline.BaselineTask(name="ספקים", share=0.3),
        baseline.BaselineTask(name="החזרות", share=0.5),
    ])
    profile = demo_profile()  # 7.5 + 5 + 2 = 14.5 hours
    match = BaselineMatch(matches=[
        BaselineTaskMatch(baseline_task="הזמנות", profile_tasks=["עדכון הזמנות ב-ERP", "דוח שבועי למנהל הרכש"]),
        BaselineTaskMatch(baseline_task="ספקים", profile_tasks=["מעקב מול ספקים", "דוח שבועי למנהל הרכש", "לא קיים"]),
    ], insights=["x"])
    cmp = baseline.compare(person, profile, match)
    orders, suppliers, returns = cmp.rows
    assert round(100 * orders.interview_share) == round(100 * (7.5 + 1) / 14.5)  # the report is split between two
    assert round(100 * suppliers.interview_share) == round(100 * (5 + 1) / 14.5)
    assert orders.big_gap and round(orders.gap) == 39
    assert returns.interview_share is None and cmp.missing_from_interview == [returns]
    assert cmp.unmatched_profile == []
    only_orders = baseline.compare(person, profile, BaselineMatch(matches=match.matches[:1], insights=[]))
    assert [n for n, _ in only_orders.unmatched_profile] == ["מעקב מול ספקים"]
    assert "<task name=\"הזמנות\"> 20%" in baseline.to_text(person) and "דנה" not in baseline.to_text(person)


def test_baseline_flow(client):
    analyzed_interview(client)  # interview 1: דנה
    files = {"file": ("analysis.xlsx", analysis_xlsx(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    assert client.post("/baseline", files=files, follow_redirects=False).status_code == 303
    page = client.get("/baseline").text
    assert "רון לוי" in page and "את מי כדאי לראיין" in page and "/baseline" in client.get("/").text

    rows = {r["name"]: r for r in [
        {"name": s.split("<strong>")[1].split("<")[0], "id": int(s.split('"')[0])}
        for s in page.split('href="/baseline/')[1:] if "<strong>" in s.split("</a>")[0]]}
    ron = rows["רון לוי"]["id"]
    # link רון to the analyzed interview and compare
    assert client.post(f"/baseline/{ron}/link", data={"interview_id": "1"}, follow_redirects=False).status_code == 303
    assert "השווה עם Claude" in client.get(f"/baseline/{ron}").text
    assert client.post(f"/baseline/{ron}/compare", follow_redirects=False).status_code == 303
    person_page = client.get(f"/baseline/{ron}").text
    assert "ניתוח מול ראיון" in person_page and "(הדגמה)" in person_page
    assert f'href="/baseline/{ron}"' in client.get("/interviews/1/report").text

    # a new interview from the analysis, with its task list as background
    gal = rows["גל כהן"]["id"]
    client.post(f"/baseline/{gal}/interview")
    assert client.post(f"/baseline/{gal}/interview").status_code == 409
    new = [line for line in client.get("/").text.splitlines() if "גל כהן" in line]
    assert new
    assert client.post(f"/baseline/{gal}/compare").status_code == 400  # not analyzed yet

    bad = {"file": ("x.csv", "a,b\n1,2\n".encode(), "text/csv")}
    assert client.post("/baseline", files=bad).status_code == 400
    client.post("/baseline/imports/1/delete")
    assert "רון לוי" not in client.get("/baseline").text


def test_env_file(tmp_path, monkeypatch):
    import run

    env = tmp_path / ".env"
    env.write_text('﻿# comment\nANTHROPIC_API_KEY="sk-test"\nPA_DB=data/x.db\nPA_ADMIN_PASSWORD=\nPA_DEMO=0\n', encoding="utf-8")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("PA_DB", raising=False)
    monkeypatch.setenv("PA_DEMO", "1")  # already set: the file does not override it
    loaded = run.load_env(env)
    import os
    assert loaded == ["ANTHROPIC_API_KEY", "PA_DB"]
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-test" and os.environ["PA_DEMO"] == "1"
    assert "PA_ADMIN_PASSWORD" not in loaded  # empty values are skipped
    assert run.load_env(tmp_path / "missing") == []


# ---- the activity dictionary --------------------------------------------------------------------------

def _activity(i, name, kind="core"):
    from app.store import Activity

    return Activity(id=i, function_id=1, code=f"{i:02d}", name=name, definition="", kind=kind, status="approved",
                    source="manager", created_at="")


def test_activity_resolve_and_matrix():
    from app import activities
    from app.schema import ActivityMatch
    from app.store import ActivityMap

    profile = demo_profile()  # עדכון הזמנות ב-ERP 7.5, מעקב מול ספקים 5, דוח שבועי למנהל הרכש 2
    acts = [_activity(1, "קליטת הזמנות"), _activity(2, "מעקב ספקים", "support"), _activity(3, "דוחות", "support")]
    added = []

    def add(draft):
        added.append(draft.name)
        acts.append(_activity(10 + len(added), draft.name, draft.kind))
        return acts[-1].id

    match = ActivityMatch.model_validate({
        "assignments": [
            {"task_name": "עדכון הזמנות ב-ERP", "activities": ["קליטת  הזמנות", "תיקון טעויות"]},
            {"task_name": "מעקב מול ספקים", "activities": ["מעקב ספקים", "לא במילון"]},
            {"task_name": "משימה שלא קיימת", "activities": ["דוחות"]},
        ],
        "new_activities": [{"name": "תיקון טעויות", "definition": "", "kind": "waste", "examples": []},
                           {"name": "דוחות", "definition": "", "kind": "support", "examples": []}],
        "insights": ["הערה"],
    })
    mapping = activities.resolve(match, acts[:3], profile, add)
    assert added == ["תיקון טעויות"]  # an existing name is not added again
    assert mapping == {"עדכון הזמנות ב-ERP": [1, 11], "מעקב מול ספקים": [2]}

    amap = ActivityMap(interview_id=1, function_id=1, profile_id=5, mapping=mapping, insights=["הערה"], mapped_at="")
    iv = SimpleNamespace(employee_name="דנה", role_title="מתאמת הזמנות")
    m = activities.build_matrix(acts, [(iv, amap, profile, False)])
    row = m.rows[0]
    assert row.total_hours == 14.5 and row.unmapped == [("דוח שבועי למנהל הרכש", 2)]
    assert m.totals[1].hours == 3.75 and m.totals[11].hours == 3.75 and m.totals[2].hours == 5
    assert m.kind_hours == {"core": 3.75, "support": 5, "waste": 3.75}
    assert round(row.share(2)) == 34 and [a.id for a in m.used] == [1, 2, 11]
    assert m.totals[1].remote_ok == 3.75 and m.totals[2].partial == 5
    csv_text = activities.to_csv(m).decode("utf-8-sig")
    assert "01 קליטת הזמנות" in csv_text and "26%" in csv_text and "בזבוז" in csv_text


def test_activities_from_baseline_and_sources_without_names():
    from app import activities, baseline

    people = baseline.read("a.xlsx", analysis_xlsx()).people
    drafts = activities.from_baseline(people, existing=["ממשק מול  הלקוח"])
    names = [d.name for d in drafts]
    assert names[:2] == ["יצוא לאירופה", "ניהול לקוח מרכזי"]  # the biggest share of the job first
    assert "ממשק מול הלקוח" not in names and "דוחות" in names and "עמודה 10" not in names
    export = next(d for d in drafts if d.name == "יצוא לאירופה")
    assert "הכנת מסמכי יצוא" in export.definition

    text = activities.sources_text([("מתאמת הזמנות", demo_profile())], people)
    assert '<task name="עדכון הזמנות ב-ERP" hours_per_week="7.5">' in text and 'share="70%"' in text
    assert not any(p.name in text for p in people)


def test_function_flow(client):
    analyzed_interview(client)  # interview 1: דנה, department רכש
    assert "/functions" in client.get("/").text
    assert "+ רכש" in client.get("/functions").text  # the department is suggested
    r = client.post("/functions", data={"name": "רכש"}, follow_redirects=False)
    assert r.headers["location"] == "/functions/1"
    page = client.get("/functions/1").text
    assert "שייך 1 ראיונות" in page  # joined by its department

    # Claude proposes activities from the interview (demo: a task with no word in the dictionary is an activity)
    client.post("/functions/1/activities", data={"name": "מעקב ספקים", "definition": "", "kind": "support"})
    assert client.post("/functions/1/activities", data={"name": "מעקב  ספקים"}).status_code == 409
    r = client.post("/functions/1/propose", follow_redirects=False)
    assert r.headers["location"].startswith("/functions/1?added=2")
    page = client.get("/functions/1").text
    assert "עדכון הזמנות ב-ERP" in page and "ממתינה" in page and "דוח שבועי" in page

    # the analysis' task names
    files = {"file": ("analysis.xlsx", analysis_xlsx(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    client.post("/baseline", files=files)
    assert "1|role|ראש צוות" in client.get("/functions/1").text
    r = client.post("/functions/1/from-baseline", data={"group": "1|role|ראש צוות"}, follow_redirects=False)
    assert r.headers["location"].startswith("/functions/1?added=2")  # ניהול לקוח מרכזי, דוחות
    assert client.post("/functions/1/from-baseline", data={"group": ""}).status_code == 400
    client.post("/functions/1/approve-all")
    assert "ממתינה ·" not in client.get("/functions/1").text

    # map the interview: the matrix and the CSV
    assert client.post("/functions/1/map", follow_redirects=False).status_code == 303
    page = client.get("/functions/1").text
    assert "מפת הפעילויות" in page and "52%" in page  # עדכון הזמנות 7.5 of 14.5 hours
    csv_text = client.get("/functions/1/matrix.csv").content.decode("utf-8-sig")
    assert "דנה" in csv_text and "52%" in csv_text
    assert client.post("/functions/1/map").status_code == 400  # nothing left to map

    # merge "דוחות" (from the analysis) into the activity the weekly report was mapped to
    page = client.get("/functions/1").text
    ids = {s.split("<strong>")[1].split("<")[0]: int(s.split('"')[0]) for s in page.split('<tr id="a')[1:]}
    report_id, reports_id = ids["דוח שבועי למנהל הרכש"], ids["דוחות"]
    client.post(f"/functions/1/activities/{report_id}/delete", data={"merge_into": str(reports_id)})
    page = client.get("/functions/1").text
    assert "דוח שבועי למנהל הרכש</strong>" not in page and "לא משויך:" not in page
    client.post(f"/functions/1/activities/{reports_id}", data={"name": "דוחות להנהלה", "definition": "", "kind": "support"})
    assert "דוחות להנהלה" in client.get("/functions/1/matrix.csv").content.decode("utf-8-sig")
    client.post(f"/functions/1/activities/{reports_id}/delete", data={"merge_into": ""})
    assert "לא משויך: דוח שבועי למנהל הרכש" in client.get("/functions/1").text

    # a second function takes the interview over; deleting a function keeps the interviews
    client.post("/functions", data={"name": "לוגיסטיקה"})
    assert "יעבור לכאן" in client.get("/functions/2").text
    client.post("/functions/2/members", data={"interview_ids": ["1"]})
    assert "שייך 1 ראיונות" in client.get("/functions/2").text and "עוד לא שויך" not in client.get("/functions/1").text
    client.post("/functions/2/members/1/remove")
    client.post("/functions/1/delete")
    assert "/functions/1\"" not in client.get("/functions").text and client.get("/interviews/1/report").status_code == 200
