from __future__ import annotations

import argparse
import json
import logging
import os
import stat
from io import StringIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src import user_feedback
from src.demo_followup import followup
from src.demo_sessions import DemoSessions
from src.ui_adapter import score


ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/frontend/index.html": ("index.html", "text/html; charset=utf-8"),
    "/frontend/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/frontend/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/frontend/sber-demo-mark.png": ("sber-demo-mark.png", "image/png"),
}
MAX_BODY_BYTES = 16_384
def configure_gigachat(config: Path, ca: Path) -> None:
    """Load only the key/scope into this process from the private project config."""
    from dotenv import dotenv_values

    names = {"GIGACHAT_CREDENTIALS", "GIGACHAT_SCOPE"}
    with os.fdopen(os.open(config, os.O_RDONLY | os.O_NOFOLLOW), encoding="utf-8") as file:
        permissions = os.fstat(file.fileno())
        if not stat.S_ISREG(permissions.st_mode) or permissions.st_uid != os.getuid() or permissions.st_mode & 0o077:
            raise ValueError("GigaChat config should be owned by this user with mode 0600.")
        selected = "".join(line for line in file if line.partition("=")[0].strip().removeprefix("export ") in names)
    values = dotenv_values(stream=StringIO(selected), interpolate=False)
    key = values.get("GIGACHAT_CREDENTIALS")
    if not key or not ca.is_file():
        raise ValueError("An existing project key and verified local CA are required.")
    os.environ["GIGACHAT_CREDENTIALS"] = key
    scope = values.get("GIGACHAT_SCOPE")
    if scope in {"GIGACHAT_API_PERS", "GIGACHAT_API_B2B", "GIGACHAT_API_CORP"}:
        os.environ["GIGACHAT_SCOPE"] = scope
    os.environ["GIGACHAT_CA_BUNDLE_FILE"] = str(ca.resolve())


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200, cookie: str | None = None) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if cookie is not None:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise ValueError("JSON body required")
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= MAX_BODY_BYTES:
            raise ValueError("invalid body length")
        payload = json.loads(self.rfile.read(length))
        if not isinstance(payload, dict):
            raise ValueError("JSON object required")
        return payload

    def _loopback_origin(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}"

    def _host_matches(self) -> bool:
        return (self.server.server_address[0] == "127.0.0.1"
                and self.headers.get("Host") == self._loopback_origin().removeprefix("http://")
                and self.client_address[0] == "127.0.0.1")

    def _session(self, action="read", requested_mode=False):
        if not hasattr(self.server, "demo_sessions"):
            # Support isolated local test servers constructed without the command-line wrapper.
            self.server.demo_sessions = DemoSessions()
        return self.server.demo_sessions.update(
            self.headers.get("Cookie", ""), self._host_matches() and getattr(self.server, "enable_test_mode", False),
            action=action, requested_mode=requested_mode,
        )

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._body()
            if self.path in {"/api/score", "/api/ask", "/api/feedback", "/api/test-mode"}:
                if not self._host_matches() or self.headers.get("Origin") not in {None, self._loopback_origin()}:
                    self._send_json({"error": "forbidden"}, 403)
                    return
            if self.path == "/api/score":
                self._send_json(score(body, use_llm=False))
                return
            if self.path == "/api/test-mode":
                if (not getattr(self.server, "enable_test_mode", False)
                        or self.headers.get("Origin") != self._loopback_origin()
                        or self.headers.get("Sec-Fetch-Site") not in {None, "same-origin"}):
                    self._send_json({"error": "forbidden"}, 403)
                    return
                if type(body.get("enabled")) is not bool:
                    self._send_json({"error": "invalid mode"}, 400)
                    return
                state, cookie, _ = self._session("toggle", body["enabled"])
                self._send_json(state, cookie=cookie)
                return
            if self.path == "/api/feedback":  # user testing form; the client address is not stored
                try:
                    self._send_json(user_feedback.save_feedback(body))
                except ValueError:
                    self._send_json({"error": "invalid feedback"}, 400)
                return
            if self.path == "/api/ask":
                application = body.get("application")
                if not isinstance(application, dict):
                    self._send_json({"error": "application is required"}, 400)
                    return
                question = body.get("question")
                if not isinstance(question, str) or not 1 <= len(question.strip()) <= 400:
                    self._send_json({"error": "invalid question"}, 400)
                    return
                state, cookie, allowed = self._session("consume")
                if not allowed:
                    self._send_json({"error": "question limit reached", "session": state}, 429, cookie)
                    return
                answer = followup(application, question.strip(), live=getattr(self.server, "live_followup", False))
                self._send_json({**answer, "session": state}, cookie=cookie)
                return
            self._send_json({"error": "not found"}, 404)
        except (ValueError, TypeError):
            self._send_json({"error": "bad request"}, 400)
        except Exception as error:
            # Log the category, not values supplied by the browser or external API.
            logging.error("Unable to process local demo request: %s", type(error).__name__)
            self._send_json({"error": "service unavailable"}, 503)

    def do_GET(self) -> None:  # noqa: N802
        requested = self.path.split("?", 1)[0]
        if not self._host_matches():
            self.send_error(403)
            return
        if requested == "/api/session":
            if self.headers.get("Origin") not in {None, self._loopback_origin()}:
                self._send_json({"error": "forbidden"}, 403)
                return
            state, cookie, _ = self._session()
            self._send_json(state, cookie=cookie)
            return
        if requested.startswith("/api/"):
            self._send_json({"error": "method not allowed"}, 405)
            return
        asset = ASSETS.get(requested)
        if asset is None:
            self.send_error(404)
            return
        filename, content_type = asset
        path = (FRONTEND / filename).resolve()
        if path.parent != FRONTEND or not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the incell demo on this computer only.")
    parser.add_argument("--port", type=int, default=8000, help="Local port, or 0 to choose a free port.")
    parser.add_argument("--enable-test-mode", action="store_true", help="Allow the browser switch only in this loopback demo.")
    parser.add_argument("--gigachat-config", type=Path, help="Explicit path to the project's protected local config.")
    parser.add_argument("--gigachat-ca", type=Path, help="Path to the verified CA bundle used only for GigaChat.")
    args = parser.parse_args()
    if bool(args.gigachat_config) != bool(args.gigachat_ca):
        parser.error("--gigachat-config and --gigachat-ca must be supplied together")
    if args.gigachat_config:
        try:
            configure_gigachat(args.gigachat_config, args.gigachat_ca)
        except (ValueError, OSError):
            parser.error("GigaChat needs a protected project config with a key and a verified CA bundle")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.demo_sessions = DemoSessions()
        server.enable_test_mode = args.enable_test_mode
        server.live_followup = bool(args.gigachat_config)
        print(f"Demo: http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
