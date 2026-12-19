"""Public Render entry point. The presenter server keeps its loopback-only defaults."""
from collections import deque
from http.server import ThreadingHTTPServer
from ipaddress import ip_address
import os
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic

from server import Handler
from src.agents.pipeline import default_scorer
from src.demo_sessions import DemoSessions


POST_LIMITS = {"/api/score": (30, 6), "/api/ask": (60, 12), "/api/feedback": (60, 6)}
PRIVATE_FIELDS = {"trace", "tokens", "stats"}


class RenderHandler(Handler):
    def setup(self):
        self.request.settimeout(15)
        super().setup()

    def _origins(self):
        return {f"https://{self.server.public_host}"}

    def _host_matches(self):
        return self.headers.get("Host") == self.server.public_host

    def _client_id(self):
        # Render's public ingress passes this Cloudflare header. Requests without it
        # share the socket address bucket. The global caps apply in either case.
        try:
            return str(ip_address(self.headers.get("CF-Connecting-IP", "")))
        except ValueError:
            return self.client_address[0]

    def _send_json(self, payload, status=200, cookie=None):
        public_payload = {key: value for key, value in payload.items() if key not in PRIVATE_FIELDS}
        super()._send_json(public_payload, status, f"{cookie}; Secure" if cookie else None)

    def log_request(self, code="-", size="-"):
        # Avoid recording visitor-supplied query strings and client addresses.
        pass

    def _allow_request(self, limits):
        if self.server.admit(self._client_id(), self.path, *limits):
            return True
        self._send_json({"error": "Слишком много запросов. Попробуйте через минуту."}, 429)
        return False

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/healthz" and self._host_matches():
            self._send_json({"status": "ok"})
            return
        if path == "/api/session" and self._host_matches():
            # Ignore query strings when counting requests that create browser sessions.
            self.path = path
            if not self._allow_request((180, 12)):
                return
        super().do_GET()

    def do_POST(self):
        if not self._host_matches() or self.headers.get("Origin") not in self._origins():
            self._send_json({"error": "forbidden"}, 403)
            return
        limits = POST_LIMITS.get(self.path)
        if limits is None:
            self._send_json({"error": "not found"}, 404)
            return
        if not self._allow_request(limits):
            return
        if not self.server.api_slots.acquire(blocking=False):
            self._send_json({"error": "Демо занято. Попробуйте ещё раз."}, 503)
            return
        try:
            super().do_POST()
        finally:
            self.server.api_slots.release()


class RenderServer(ThreadingHTTPServer):
    enable_test_mode = False

    def __init__(self, port, public_host):
        self.public_host = public_host
        self.demo_sessions = DemoSessions()
        self.api_slots = BoundedSemaphore(4)
        self.limit_lock = Lock()
        self.recent = {}
        super().__init__(("0.0.0.0", port), RenderHandler)

    def admit(self, client, route, total_limit, client_limit):
        now = monotonic()
        with self.limit_lock:
            requests = self.recent.setdefault(route, deque())
            while requests and requests[0][0] <= now - 60:
                requests.popleft()
            if len(requests) >= total_limit:
                return False
            if sum(address == client for _, address in requests) >= client_limit:
                return False
            requests.append((now, client))
            return True


def main():
    public_host = os.environ["RENDER_EXTERNAL_HOSTNAME"]
    if not public_host.endswith(".onrender.com"):
        raise SystemExit("Expected the Render service hostname")
    if not os.getenv("GIGACHAT_CREDENTIALS"):
        raise SystemExit("Set the GIGACHAT_CREDENTIALS secret in Render")
    if not Path(os.environ["GIGACHAT_CA_BUNDLE_FILE"]).is_file():
        raise SystemExit("The GigaChat CA was not installed during the build")
    if default_scorer()[1] != "model":
        raise SystemExit("Unable to load the trained scoring model")
    with RenderServer(int(os.environ["PORT"]), public_host) as server:
        print(f"incell ready at https://{public_host}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
