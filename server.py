from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src import user_feedback
from src.ui_adapter import ask, demo_extraction, reset_session, score


ROOT = Path(__file__).resolve().parent
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


def is_local(host: str) -> bool:
    """Jury demo endpoints change server state: only the machine running the demo may call them."""
    return host in LOCAL_HOSTS


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._body()
            # Demo has no login: the client is identified by its address for probing detection.
            client_id = self.client_address[0]
            if self.path == "/api/score":
                self._send_json(score(body, client_id=client_id))
                return
            if self.path.startswith("/api/demo/"):
                if not is_local(client_id):
                    self._send_json({"error": "forbidden"}, 403)
                    return
                if self.path == "/api/demo/reset":
                    self._send_json(reset_session(client_id))
                    return
                if self.path == "/api/demo/extraction" and isinstance(body.get("application"), dict):
                    self._send_json(demo_extraction(body["application"], client_id))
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
                self._send_json(ask(application, str(body.get("question", "")), client_id=client_id))
                return
            self._send_json({"error": "not found"}, 404)
        except Exception:  # no traceback or internal names to the browser (FRONTEND_SPEC.md, section 7)
            self._send_json({"error": "bad request"}, 400)

    def do_GET(self) -> None:  # noqa: N802
        requested = "/frontend/index.html" if self.path == "/" else self.path.split("?", 1)[0]
        if requested.startswith("/api/"):
            self._send_json({"error": "method not allowed"}, 405)
            return
        relative = requested.lstrip("/")
        file_path = (ROOT / relative).resolve()
        if not str(file_path).startswith(str(ROOT)) or not file_path.is_file():
            self.send_error(404)
            return
        data = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(str(file_path))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    print("Demo: http://127.0.0.1:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
