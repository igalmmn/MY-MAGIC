"""Start the app: python run.py  (then open http://localhost:8000)"""

import os
import sys

import uvicorn

from app.config import Settings


def preflight(settings: Settings, host: str) -> None:
    """Warnings worth seeing before employees get a link."""
    warn = lambda text: print(f"⚠  {text}", file=sys.stderr)
    if settings.demo:
        warn("מצב הדגמה (PA_DEMO=1): אין קריאות ל-Claude, הראיון והדוח מתסריט קבוע.")
        return
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        warn("ANTHROPIC_API_KEY לא מוגדר. אם לא התחברתם עם `ant auth login`, הראיונות ייכשלו.")
    if os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/") not in ("", "https://api.anthropic.com"):
        warn(f"ANTHROPIC_BASE_URL מוגדר ({os.environ['ANTHROPIC_BASE_URL']}): הקריאות ל-Claude יישלחו לשם.")
    if host not in ("127.0.0.1", "localhost") and not settings.admin_password:
        warn("השרת פתוח לרשת בלי PA_ADMIN_PASSWORD: כל מי שמגיע לכתובת רואה את כל הראיונות. הגדירו סיסמה.")


if __name__ == "__main__":
    host = os.environ.get("PA_HOST", "127.0.0.1")
    preflight(Settings.from_env(), host)
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=host,
        port=int(os.environ.get("PA_PORT", "8000")),
    )
