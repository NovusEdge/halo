"""An OpenAI-compatible endpoint for tests: scripted answers, recorded requests."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeServer:
    """An OpenAI-compatible endpoint that plays back scripted (status, body) answers to POSTs and records each one.

    A str body is sent as is, so a script can serve text that is not valid JSON. GETs are answered from `get`, a map
    from path (such as "/v1/models") to (status, body).
    """

    def __init__(self, script, get=None):
        self.script, self.requests, self.get = list(script), [], dict(get or {})
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, status, payload):
                data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                self._send(*(server.script.pop(0) if server.script else (200, reply("ok"))))

            def do_GET(self):
                self._send(*server.get.get(self.path, (404, {"error": "not found"})))

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def close(self):
        self.httpd.shutdown()


def reply(text, prompt=10, completion=20):
    return {
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }
