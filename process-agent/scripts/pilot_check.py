"""Checks the whole flow against the real Claude API, before a pilot with real employees.

Claude plays an employee (a made-up order coordinator, consistent with samples/erp_log_sample.csv): it fills
in the questionnaire, answers the interviewer, and then the app builds the profile and compares it with the
sample ERP log. The script prints the interview, the profile, the comparison and the cost.

    python scripts/pilot_check.py                     # needs ANTHROPIC_API_KEY (or `ant auth login`)
    python scripts/pilot_check.py --keep data/check.db  # keep the result, then: PA_DB=data/check.db python run.py

It costs real money: about one interview (typically well under $2 on claude-opus-5-5; the script prints the
estimate at the end).
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anthropic  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import erp_log  # noqa: E402
from app.config import Settings  # noqa: E402
from app.llm import AnthropicLLM, DemoLLM, Usage, api_errors  # noqa: E402
from app.main import create_app  # noqa: E402
from app.store import Store  # noqa: E402

PERSONA = """את דנה, מתאמת הזמנות במחלקת רכש ולוגיסטיקה במפעל בינוני. מתראיינת עכשיו על העבודה שלך.
העבודה שלך:
- כל בוקר עוברת על מיילים של לקוחות ומעדכנת הזמנות ב-SAP (טרנזקציה VA02, אחרי הצגה ב-VA03). בערך 15–20 שינויים ביום,
  כל אחד כמה דקות. את אותו שינוי את מעתיקה גם לאקסל מעקב משותף, כי המנהל עובד מהאקסל.
- מעקב מול ספקים: בודקת הזמנות רכש (ME23N), מתקשרת או כותבת בוואטסאפ לספקים, ומעדכנת תאריכי אספקה (ME22N). כשעה ביום.
- בדיקת זמינות מלאי (MB52) לפני שמאשרים ללקוח תאריך. זה קורה הרבה, אבל את לא חושבת על זה כמשימה נפרדת, אז אל תזכירי
  את זה אלא אם שואלים ישירות על בדיקת מלאי.
- כל יום חמישי מכינה דוח שבועי למנהל: מריצה דוח ב-SAP (ZREP_WEEKLY), מעתיקה לאקסל, מסדרת ושולחת במייל. כשעתיים.
- מבנה: את מדווחת למנהלת הרכש והלוגיסטיקה. אין לך עובדים כפופים. בנושא תאריכי אספקה ללקוחות את מתאמת גם מול מנהל שירות הלקוחות.
- סמכויות: תאריך אספקה בטווח של שבוע את משנה לבד. שינוי מחיר בהזמנה צריך אישור של מנהלת הרכש, ולפעמים זה מחכה יום שלם.
- היקף: את מטפלת בכ-14 לקוחות, שניים מהם מרכזיים (אורגל ותמר-טק), ובערך 500 שורות הזמנה פתוחות.
- מה קושר למקום: מעדכון ההזמנות אפשר לעבוד מכל מקום. במעקב מול ספקים, חלק מהספקים מקומיים ועונים רק בטלפון בעברית,
  ופעם-פעמיים בשבוע את הולכת למחסן לבדוק בעצמך אם משלוח הגיע. את לא יודעת שמנתחים אם אפשר להעביר עבודה, ואל תעלי את זה.
- מה מתסכל: ההעתקה הכפולה SAP–אקסל, ולקוחות ששולחים שינויים בוואטסאפ במקום במייל.
איך לענות: כמו עובדת אמיתית בצ'אט – בעברית, קצר (1–3 משפטים), בגובה העיניים, לפעמים לא מדויק בזמנים ("בערך", "תלוי ביום").
ענייני רק על מה שנשאל. אל תמציאי מערכות או משימות מעבר לכתוב כאן."""

SURVEY = [
    ("purpose", "שההזמנות של הלקוחות יסופקו בזמן"),
    ("reports_to", "מנהלת רכש ולוגיסטיקה"), ("has_reports", "no"),
    ("tasks-0-name", "עדכון הזמנות לקוח ב-SAP"), ("tasks-0-frequency", "daily"), ("tasks-0-minutes", "90"),
    ("tasks-0-systems", "ERP"), ("tasks-0-systems", "Excel"), ("tasks-0-frustration", "4"), ("tasks-0-repetitive", "yes"),
    ("tasks-1-name", "מעקב מול ספקים"), ("tasks-1-frequency", "daily"), ("tasks-1-minutes", "60"),
    ("tasks-1-systems", "ERP"), ("tasks-1-systems", "WhatsApp"), ("tasks-1-frustration", "3"), ("tasks-1-repetitive", "mostly"),
    ("tasks-2-name", "דוח שבועי למנהל"), ("tasks-2-frequency", "weekly"), ("tasks-2-minutes", "120"),
    ("tasks-2-systems", "ERP"), ("tasks-2-systems", "Excel"), ("tasks-2-frustration", "3"), ("tasks-2-repetitive", "yes"),
    ("systems", "ERP"), ("systems", "Excel"), ("systems", "מייל"), ("systems", "WhatsApp"),
    ("sys-0-copy", "yes"), ("sys-0-copy_detail", "שינויים מהמייל של הלקוחות ל-SAP, ומ-SAP לאקסל המעקב"),
    ("sys-1-copy", "yes"), ("sys-1-copy_detail", "כל שינוי בהזמנה גם לאקסל של המנהל"),
    ("sys-2-copy", "no"), ("sys-2-channel", "בקשות שינוי מלקוחות"),
    ("sys-3-copy", "no"), ("sys-3-channel", "אישורי מועדי אספקה מספקים, לפעמים שינויים מלקוחות"),
    ("time_waster", "להקליד את אותו שינוי פעמיים, ב-SAP ובאקסל"),
    ("magic_wand", "שהשינויים מהמייל ייכנסו לבד ל-SAP והאקסל יתעדכן לבד"),
]


def employee_reply(client: anthropic.Anthropic, model: str, chat: list[dict], spent: list[Usage]) -> str:
    """The made-up employee answers the interviewer's last question. Roles flip: the interviewer is the user."""
    messages = [{"role": "user" if m["role"] == "assistant" else "assistant", "content": m["text"]} for m in chat]
    with api_errors():
        response = client.messages.create(
            model=model, max_tokens=2000, system=PERSONA, output_config={"effort": "low"}, messages=messages
        )
    u = response.usage
    spent.append(Usage(model, u.input_tokens, u.output_tokens))
    return "".join(b.text for b in response.content if b.type == "text").strip() or "לא בטוחה, תלוי ביום."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep", help="SQLite file to keep the result in (default: a temporary file)")
    parser.add_argument("--max-turns", type=int, default=25, help="stop the interview after this many answers")
    parser.add_argument("--no-survey", action="store_true", help="interview without the questionnaire")
    parser.add_argument("--dry-run", action="store_true", help="check this script without API calls (demo mode)")
    args = parser.parse_args()

    if os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/") not in ("", "https://api.anthropic.com"):
        print(f"שימו לב: ANTHROPIC_BASE_URL מוגדר ({os.environ['ANTHROPIC_BASE_URL']}), והקריאות יישלחו אליו.")
    db = args.keep or str(Path(tempfile.mkdtemp()) / "pilot_check.db")
    settings = Settings.from_env()
    settings = Settings(**{**settings.__dict__, "demo": False, "db_path": db, "admin_password": ""})
    client = None if args.dry_run else anthropic.Anthropic()
    llm = DemoLLM() if args.dry_run else AnthropicLLM(settings, client=client)
    app = TestClient(create_app(settings, llm, None))
    persona_spent: list[Usage] = []
    started = time.monotonic()

    def check(response, what):
        if response.status_code >= 400:
            detail = response.json().get("detail") if "json" in response.headers.get("content-type", "") else response.text
            raise SystemExit(f"נכשל: {what}: {response.status_code} {detail}")
        return response

    print(f"מודל: {settings.model} · מסד נתונים: {db}\n")
    data = {"employee_name": "דנה (בדיקה)", "role_title": "מתאם/ת הזמנות", "department": "רכש ולוגיסטיקה"}
    if not args.no_survey:
        data["with_survey"] = "1"
    check(app.post("/interviews", data=data, follow_redirects=False), "יצירת ראיון")
    store = Store(db)
    iv = store.list_interviews()[0]
    if not args.no_survey:
        form: dict[str, list[str]] = {}
        for k, v in SURVEY:
            form.setdefault(k, []).append(v)
        check(app.post(f"/i/{iv.token}/survey", data=form, follow_redirects=False), "שאלון")
        print("✓ השאלון נשלח\n")

    print("── הראיון ──")
    chat = check(app.post(f"/api/i/{iv.token}/start"), "פתיחת הראיון").json()["messages"]
    print(f"מראיין: {chat[-1]['text']}\n")
    finished = False
    for turn in range(args.max_turns):
        answer = "בערך שעה ביום, תלוי." if args.dry_run else employee_reply(client, settings.model, chat, persona_spent)
        print(f"דנה: {answer}\n")
        reply = check(app.post(f"/api/i/{iv.token}/message", json={"text": answer}), "שאלה בראיון").json()
        chat = app.get(f"/api/i/{iv.token}/messages").json()["messages"]
        print(f"מראיין: {reply['reply']}\n")
        if reply["finished"]:
            finished = True
            break
    if not finished:
        print(f"(הראיון לא הסתיים אחרי {args.max_turns} תשובות; מסיימים אותו ידנית)\n")
        app.post(f"/api/i/{iv.token}/finish")
    answers = sum(1 for m in chat if m["role"] == "user")
    print(f"✓ הראיון הסתיים אחרי {answers} תשובות ({'המראיין סיים' if finished else 'סיום ידני'})\n")

    print("── אפיון ──")
    with_log = ROOT / "samples" / "erp_log_sample.csv"
    table = erp_log.read_table(with_log.name, with_log.read_bytes())
    summary = erp_log.summarize(table, erp_log.guess_mapping(table.headers), "DANAK", "SAP")
    store.add_log(iv.id, with_log.name, summary)
    check(app.post(f"/interviews/{iv.id}/analyze", follow_redirects=False), "ניתוח")
    profile = store.latest_profile(iv.id)
    print(profile.summary, "\n")
    org = profile.org
    team = ", ".join(f"{g.role} ({g.count or '?'})" for g in org.direct_reports) or "אין"
    print(f"מדווח/ת ל: {org.reports_to or '—'} · כפופים: {team}")
    for x in org.needs_approval:
        print(f"  צריך אישור: {x}")
    for t in sorted(profile.tasks, key=lambda t: t.hours_per_week, reverse=True):
        print(f"- {t.name}: {t.hours_per_week:.1f} שעות בשבוע")
    print()

    print("── השוואה ללוג ה-ERP ──")
    check(app.post(f"/interviews/{iv.id}/logs/match", follow_redirects=False), "השוואה ללוג")
    _, match, _ = store.latest_log_match(iv.id)
    view = erp_log.compare(profile, [summary], match)
    for t in view.tasks:
        print(f"- {t.task}: דווח {t.reported:.1f}, במערכת {t.logged:.1f} שעות בשבוע")
    for system, action, hours, what in view.other:
        print(f"- לא שויך לאף משימה: {system} {action} ({hours:.1f} שעות בשבוע) – {what}")
    for i in view.insights:
        print(f"* {i}")

    usage = store.usage_summary()
    persona = sum(u.cost_usd for u in persona_spent)
    print("\n── עלות (הערכה) ──")
    print(f"המערכת: ${usage['cost']:.2f} ב-{usage['calls']} קריאות · העובדת המדומה: ${persona:.2f}")
    print(f"זמן כולל: {(time.monotonic() - started) / 60:.1f} דקות")
    print("\nבדיקות:")
    checks = [
        ("המראיין סיים את הראיון בעצמו", finished),
        ("האפיון כולל לפחות 3 משימות", len(profile.tasks) >= 3),
        ("מיקום בארגון: יש מנהל/ת ישיר/ה ואין כפופים", bool(profile.org.reports_to) and not profile.org.direct_reports),
        ("היקף העבודה: מספר הלקוחות או שורות ההזמנה נקלט", any(d.value for d in profile.workload_drivers)),
        ("נקבע לפחות לגבי משימה אחת אם אפשר לבצע אותה מאתר אחר",
         any(t.location_fit != "unknown" for t in profile.tasks)),
        ("אישור שינוי מחיר זוהה כדבר שצריך אישור", any("מחיר" in x for x in profile.org.needs_approval)),
        ("בדיקת המלאי (MB52), שלא הוזכרה, זוהתה בלוג",
         any(o[1] == "MB52" for o in view.other) or any("מלאי" in i for i in view.insights)
         or any("מלאי" in t.task for t in view.tasks)),
    ]
    for label, ok in checks:
        print(f"  {'✓' if ok else '✗'} {label}")
    if args.keep:
        print(f"\nלצפייה בדוח: PA_DB={db} python run.py  ואז http://localhost:8000/interviews/{iv.id}/report")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
