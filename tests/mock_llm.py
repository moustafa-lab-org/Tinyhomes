"""A scripted stand-in for a model server, speaking both the Ollama and the OpenAI-compatible API.

Give it a `responder(body) -> dict` that returns what the "model" says next:
  {"content": "..."}                                   plain answer
  {"tool_calls": [{"name": ..., "arguments": {...}}]}  structured tool calls
  {"top": [[("A", -0.1), ("B", -2.3)], ...]}           token probabilities per generated token
  {"status": 400, "error": "..."}                      an HTTP error
Every request body is kept in `.requests` so tests can check what was sent.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class MockLLM:
    def __init__(self, responder, models: list[str] | None = None):
        self.responder = responder
        self.models = models or ["mock-model"]
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def _send(self, status: int, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/api/tags":
                    self._send(200, {"models": [{"name": name} for name in outer.models]})
                elif self.path.endswith("/models"):
                    self._send(200, {"data": [{"id": name} for name in outer.models]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                body["_path"] = self.path
                body["_auth"] = self.headers.get("Authorization", "")
                outer.requests.append(body)
                if self.path == "/api/generate":
                    self._send(200, {"done": True})
                    return
                reply = outer.responder(body)
                if reply.get("status", 200) != 200:
                    self._send(reply["status"], {"error": reply.get("error", "error")})
                    return
                calls = reply.get("tool_calls") or []
                top = reply.get("top") or []
                if self.path == "/api/chat":
                    message = {"role": "assistant", "content": reply.get("content", "")}
                    if calls:
                        message["tool_calls"] = [{"id": f"call_{i}", "function": {"index": i, "name": c["name"],
                                                                                  "arguments": c["arguments"]}}
                                                 for i, c in enumerate(calls)]
                    payload = {"model": body.get("model"), "message": message, "done": True, "done_reason": "stop",
                               "prompt_eval_count": 100, "eval_count": 10}
                    if body.get("logprobs"):
                        payload["logprobs"] = [{"token": pos[0][0], "logprob": pos[0][1],
                                                "top_logprobs": [{"token": t, "logprob": lp} for t, lp in pos]}
                                               for pos in top]
                    self._send(200, payload)
                else:
                    message = {"role": "assistant", "content": reply.get("content") or None}
                    if calls:
                        message["tool_calls"] = [{"id": f"call_{i}", "type": "function",
                                                  "function": {"name": c["name"],
                                                               "arguments": c.get("raw") or json.dumps(c["arguments"])}}
                                                 for i, c in enumerate(calls)]
                    choice = {"index": 0, "message": message, "finish_reason": "stop"}
                    if body.get("logprobs"):
                        choice["logprobs"] = {"content": [{"token": pos[0][0], "logprob": pos[0][1],
                                                           "top_logprobs": [{"token": t, "logprob": lp} for t, lp in pos]}
                                                          for pos in top]}
                    self._send(200, {"choices": [choice], "usage": {"prompt_tokens": 100, "completion_tokens": 10}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "MockLLM":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
