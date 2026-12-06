"""Fills a database with made-up interviews of several roles in one department, to try the org map and the
role pages without running interviews:

    python scripts/seed_demo.py data/demo.db
    PA_DEMO=1 PA_DB=data/demo.db python run.py      # then open http://localhost:8000/org

The profiles are variations of the demo profile; names and numbers are invented.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.llm import demo_profile  # noqa: E402
from app.schema import ReportGroup  # noqa: E402
from app.store import Store  # noqa: E402

MANAGER = "מנהל/ת רכש ולוגיסטיקה"

ROLES = [
    # (employee, title, reports_to, direct reports, needs approval, receives the main task's output, variant)
    ("דנה", "מתאם/ת הזמנות", MANAGER, [], ["שינוי מחיר בהזמנה – מנהל/ת רכש ולוגיסטיקה",
                                            "דחיית אספקה ללקוח אסטרטגי – מנהל/ת שירות לקוחות"],
     ["שירות לקוחות", "תכנון ייצור"], 0),
    ("יוסי", "מתאם/ת הזמנות", MANAGER, [], ["שינוי מחיר בהזמנה – מנהל/ת רכש ולוגיסטיקה"], ["שירות לקוחות"], 1),
    ("מיכל", "קניין/ית", MANAGER, [], ["הזמנה מעל 20,000 ₪ – מנהל/ת רכש ולוגיסטיקה",
                                        "ספק חדש – מנהל/ת רכש ולוגיסטיקה", "ספק חדש – מנהל/ת איכות"],
     ["מתאם/ת הזמנות", "מחסן"], 2),
    ("אבי", "מנהל/ת רכש ולוגיסטיקה", 'סמנכ"ל/ית תפעול', [("מתאם/ת הזמנות", 2), ("קניין/ית", 2), ("מחסנאי/ת", 3)],
     ['תקציב רכש רבעוני – סמנכ"ל/ית תפעול', 'ספק אסטרטגי חדש – סמנכ"ל/ית תפעול'], ['סמנכ"ל/ית תפעול'], 0),
    ("רונית", "מתכנן/ת ייצור", "מנהל/ת ייצור", [], ["שינוי סדר עדיפויות בייצור – מנהל/ת ייצור"],
     ["רצפת ייצור", "מתאם/ת הזמנות"], 1),
]


def main(path: str) -> None:
    store = Store(path)
    for employee, title, reports_to, reports, approvals, recipients, variant in ROLES:
        iv = store.create_interview(employee, title, "רכש ולוגיסטיקה", "")
        base = demo_profile(variant)
        tasks = [t.model_copy(update={"recipients": recipients if i == 0 else t.recipients}) for i, t in enumerate(base.tasks)]
        profile = base.model_copy(update={
            "role_title": title,
            "tasks": tasks,
            "org": base.org.model_copy(update={
                "reports_to": reports_to,
                "dotted_line_to": [],
                "direct_reports": [ReportGroup(role=r, count=c) for r, c in reports],
                "management_hours_per_week": 8.0 if reports else None,
                "needs_approval": approvals,
            }),
        })
        store.save_profile(iv.id, profile, author="ai", note="נתוני הדגמה")
        store.set_status(iv.id, "analyzed")
    print(f"נוצרו {len(ROLES)} ראיונות לדוגמה ב-{path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/demo.db")
