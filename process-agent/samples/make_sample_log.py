"""Writes samples/erp_log_sample.csv: three weeks of a made-up ERP transaction log, for the demo and the tests.

Run: python samples/make_sample_log.py
"""

import csv
import random
from datetime import date, datetime, timedelta
from pathlib import Path

ACTIONS = {
    "VA02": "שינוי הזמנות לקוח",
    "VA03": "הצגת הזמנות לקוח",
    "ME23N": "הצגת הזמנת רכש מול ספקים",
    "ME22N": "שינוי הזמנת רכש מול ספקים",
    "MB52": "בדיקת מלאי במחסן",
    "MIGO": "קבלת סחורה",
    "ZREP_WEEKLY": "דוח שבועי רכש",
    "FB03": "הצגת מסמך הנהלת חשבונות",
}


def burst(rows, user, day, start_hour, minutes, actions, gap=(1, 4)):
    at = datetime.combine(day, datetime.min.time()) + timedelta(hours=start_hour, minutes=random.randint(0, 20))
    end = at + timedelta(minutes=minutes)
    while at < end:
        for a in actions:
            rows.append((at, user, a))
            at += timedelta(minutes=random.uniform(*gap))


def main():
    random.seed(7)
    rows = []
    first = date(2026, 11, 1)  # a Sunday
    for d in range(21):
        day = first + timedelta(days=d)
        if day.weekday() in (4, 5):  # Friday, Saturday
            continue
        # the employee we interviewed
        burst(rows, "DANAK", day, 8, 80, ["VA03", "VA02"])  # order changes from customer mail, every morning
        burst(rows, "DANAK", day, 10, 50, ["ME23N", "ME22N"], gap=(2, 5))  # supplier dates: look, then change
        burst(rows, "DANAK", day, 13, 25, ["MB52"], gap=(2, 4))  # stock checks: not mentioned in the interview
        if day.weekday() == 3:  # Thursday
            burst(rows, "DANAK", day, 14, 30, ["ZREP_WEEKLY"], gap=(3, 6))
        # other users, to filter out
        burst(rows, "YOSSIL", day, 9, 60, ["MIGO", "MB52"])
        burst(rows, "MICHALR", day, 11, 40, ["FB03"])
    rows.sort()
    out = Path(__file__).with_name("erp_log_sample.csv")
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["תאריך", "שעה", "משתמש", "טרנזקציה", "תיאור", "מסמך"])
        for at, user, a in rows:
            w.writerow([at.strftime("%d/%m/%Y"), at.strftime("%H:%M:%S"), user, a, ACTIONS[a], random.randint(4500000000, 4599999999)])
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
