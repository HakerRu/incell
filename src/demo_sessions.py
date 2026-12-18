"""First-party, in-memory browser sessions for the local demo, not browser fingerprints."""
from dataclasses import dataclass
from http.cookies import CookieError, SimpleCookie
import secrets
from threading import Lock
from time import monotonic

COOKIE = "incell_demo_session"
MAX_QUESTIONS = 4
WINDOW_SECONDS = 24 * 60 * 60


@dataclass
class Session:
    expires: float
    used: int = 0
    test_mode: bool = False


class DemoSessions:
    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}
        self.lock = Lock()

    def update(self, header: str, test_available: bool, action: str = "read",
               requested_mode: bool = False) -> tuple[dict, str | None, bool]:
        cookies = SimpleCookie()
        try:
            cookies.load(header)
        except CookieError:
            pass
        key = cookies[COOKIE].value if COOKIE in cookies else ""
        now = monotonic()
        new_cookie = None
        with self.lock:
            for expired in [identifier for identifier, session in self.sessions.items() if session.expires <= now]:
                del self.sessions[expired]
            if key not in self.sessions:
                key = secrets.token_urlsafe(24)
                self.sessions[key] = Session(expires=now + WINDOW_SECONDS)
                new_cookie = f"{COOKIE}={key}; Max-Age={WINDOW_SECONDS}; Path=/; HttpOnly; SameSite=Strict"
            session = self.sessions[key]
            if action == "toggle" and test_available:
                session.test_mode = requested_mode
            if action == "reset":  # jury demo "Сбросить сессию": a fresh question limit for this browser
                session.used = 0
            test_mode = test_available and session.test_mode
            allowed = action != "consume" or test_mode or session.used < MAX_QUESTIONS
            if action == "consume" and allowed and not test_mode:
                session.used += 1
            return {
                "test_available": test_available,
                "test_mode": test_mode,
                "remaining": MAX_QUESTIONS - session.used,
                "limit": MAX_QUESTIONS,
                "window_hours": 24,
            }, new_cookie, allowed
