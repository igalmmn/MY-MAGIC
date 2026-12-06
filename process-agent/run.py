"""Start the app: python run.py  (then open http://localhost:8000)

    python run.py --open     also opens the browser once the server is up (the Windows launchers use it)

Settings come from environment variables, or from a .env file next to this script (KEY=value lines);
a variable already set in the environment wins over the file.
"""

import os
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.config import Settings  # noqa: E402


def load_env(path: Path) -> list[str]:
    """Reads KEY=value lines into the environment, without overriding what is already set. Returns the keys set."""
    if not path.exists():
        return []
    loaded = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        value = value.strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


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
    load_env(Path(__file__).resolve().parent / ".env")
    host = os.environ.get("PA_HOST", "127.0.0.1")
    port = int(os.environ.get("PA_PORT", "8000"))
    preflight(Settings.from_env(), host)
    if "--open" in sys.argv:
        threading.Timer(2.0, webbrowser.open, [f"http://localhost:{port}"]).start()
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=host,
        port=port,
    )
