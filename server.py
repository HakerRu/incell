"""Local web demo: serves frontend/ and the JSON API on 127.0.0.1 only.

Every decision, explanation and answer comes from run_pipeline() through src/ui_adapter.py
(Input Guard -> Scoring -> Policy -> Explanation -> Auditor -> Police Agent), with the client
address as client_id, so the probing defence of the Police Agent works for the browser too.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src import user_feedback
from src.demo_sessions import DemoSessions
from src.ui_adapter import ask, demo_extraction, reset_session, score

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
ASSETS = {  # the only files served: nothing outside frontend/
    "/": ("index.html", "text/html; charset=utf-8"),
    "/frontend/index.html": ("index.html", "text/html; charset=utf-8"),
    "/frontend/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/frontend/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/frontend/sber-demo-mark.png": ("sber-demo-mark.png", "image/png"),
}
LOCAL_HOSTS = ("127.0.0.1", "localhost")
LOCAL_CLIENTS = {"127.0.0.1", "::1"}
API = {"/api/score", "/api/ask", "/api/feedback", "/api/test-mode", "/api/demo/extraction", "/api/demo/reset"}
MAX_BODY_BYTES = 16_384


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

    def _origins(self) -> set[str]:
        return {f"http://{host}:{self.server.server_port}" for host in LOCAL_HOSTS}

    def _host_matches(self) -> bool:
        """Only this computer: loopback socket, loopback client and a 127.0.0.1/localhost Host header."""
        port = self.server.server_port
        return (self.server.server_address[0] == "127.0.0.1"
                and self.headers.get("Host") in {f"{host}:{port}" for host in LOCAL_HOSTS}
                and self.client_address[0] in LOCAL_CLIENTS)

    def _client_id(self) -> str:
        """Probing is counted per client address (in this local demo: the browser on this computer)."""
        return self.client_address[0]

    def _session(self, action="read", requested_mode=False):
        if not hasattr(self.server, "demo_sessions"):
            # Support isolated local test servers constructed without the command-line wrapper.
            self.server.demo_sessions = DemoSessions()
        return self.server.demo_sessions.update(
            self.headers.get("Cookie", ""), self._host_matches() and getattr(self.server, "enable_test_mode", False),
            action=action, requested_mode=requested_mode,
        )

    def _application(self, body: dict) -> dict | None:
        application = body.get("application")
        if not isinstance(application, dict):
            self._send_json({"error": "application is required"}, 400)
            return None
        return application

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._body()  # read first: answering before the body is read resets the connection on Windows
            if self.path not in API:
                self._send_json({"error": "not found"}, 404)
                return
            if not self._host_matches() or self.headers.get("Origin") not in {None, *self._origins()}:
                self._send_json({"error": "forbidden"}, 403)
                return
            if self.path == "/api/score":
                self._send_json(score(body, client_id=self._client_id()))
            elif self.path == "/api/ask":
                self._ask(body)
            elif self.path == "/api/feedback":  # user testing form; the client address is not stored
                try:
                    self._send_json(user_feedback.save_feedback(body))
                except ValueError:
                    self._send_json({"error": "invalid feedback"}, 400)
            elif self.path == "/api/test-mode":
                self._test_mode(body)
            elif self.path in {"/api/demo/extraction", "/api/demo/reset"} and not self._presenter():
                # Reset clears the probing defence and the question limit, so the jury demo
                # buttons work only in the presenter's test mode (server started with --enable-test-mode).
                self._send_json({"error": "forbidden"}, 403)
            elif self.path == "/api/demo/extraction":
                application = self._application(body)
                if application is not None:
                    self._send_json(demo_extraction(application, self._client_id()))
            elif self.path == "/api/demo/reset":
                reset_session(self._client_id())
                state, cookie, _ = self._session("reset")
                self._send_json({"reset": True, "session": state}, cookie=cookie)
        except (ValueError, TypeError):
            self._send_json({"error": "bad request"}, 400)
        except Exception as error:
            # Log the category, not values supplied by the browser or external API.
            logging.error("Unable to process local demo request: %s", type(error).__name__)
            self._send_json({"error": "service unavailable"}, 503)

    def _ask(self, body: dict) -> None:
        application = self._application(body)
        if application is None:
            return
        question = body.get("question")
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 400:
            self._send_json({"error": "invalid question"}, 400)
            return
        state, cookie, allowed = self._session("consume")
        if not allowed:
            self._send_json({"error": "question limit reached", "session": state}, 429, cookie)
            return
        answer = ask(application, question.strip(), client_id=self._client_id())
        self._send_json({**answer, "session": state}, cookie=cookie)

    def _presenter(self) -> bool:
        """Test mode was enabled at launch and the request comes from this page itself."""
        return (getattr(self.server, "enable_test_mode", False)
                and self.headers.get("Origin") in self._origins()
                and self.headers.get("Sec-Fetch-Site") in {None, "same-origin"})

    def _test_mode(self, body: dict) -> None:
        if not self._presenter():
            self._send_json({"error": "forbidden"}, 403)
            return
        if type(body.get("enabled")) is not bool:
            self._send_json({"error": "invalid mode"}, 400)
            return
        state, cookie, _ = self._session("toggle", body["enabled"])
        self._send_json(state, cookie=cookie)

    def do_GET(self) -> None:  # noqa: N802
        requested = self.path.split("?", 1)[0]
        if not self._host_matches():
            self.send_error(403)
            return
        if requested == "/api/session":
            if self.headers.get("Origin") not in {None, *self._origins()}:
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
    parser.add_argument("--enable-test-mode", action="store_true",
                        help="Allow the browser switch that lifts the question limit (local demo only).")
    parser.add_argument("--gigachat-ca", type=Path,
                        help="CA bundle (PEM) for verified TLS to GigaChat; same as GIGACHAT_CA_BUNDLE_FILE in .env.")
    args = parser.parse_args()
    if args.gigachat_ca:
        if not args.gigachat_ca.is_file():
            parser.error("--gigachat-ca must point to an existing PEM file")
        os.environ["GIGACHAT_CA_BUNDLE_FILE"] = str(args.gigachat_ca.resolve())
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.demo_sessions = DemoSessions()
        server.enable_test_mode = args.enable_test_mode
        port = server.server_port
        print(f"Demo: http://127.0.0.1:{port}/ (или http://localhost:{port}/)", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
