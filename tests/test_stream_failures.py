"""A server that answers 200 and then fails, or that is still loading, must not read as a speed PASS."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from localready.check import run as run_check
from localready.harness import resolve
from localready.load import stream_finished
from localready.check import Report

START = {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "content": [],
                                              "model": "m1", "usage": {"input_tokens": 300, "output_tokens": 0}}}
STOP = {"type": "message_stop"}


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def serve(mode: str) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a: Any) -> None:
            pass

        def _json(self, code: int, obj: Any) -> None:
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self) -> None:
            if self.path.startswith("/v1/models"):
                self._json(200, {"object": "list", "data": [{"id": "m1"}]})
            else:
                self._json(404, {"error": {"message": "nope"}})

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("content-length") or 0))
            if mode == "loading":
                return self._json(503, {"error": {"message": "Loading model", "code": 503}})
            if mode == "busy":
                return self._json(503, {"error": {"message": "no slot available", "code": 503}})
            body = {"cut": sse(START),
                    "empty": sse(START, {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                                         "usage": {"output_tokens": 0}}, STOP),
                    "error": sse(START, {"type": "error", "error": {"type": "overloaded_error",
                                                                      "message": "out of KV cache"}})}[mode]
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture()
def server() -> Iterator[Any]:
    made: list[ThreadingHTTPServer] = []

    def make(mode: str) -> str:
        s = serve(mode)
        made.append(s)
        return f"http://127.0.0.1:{s.server_address[1]}"
    yield make
    for s in made:
        s.shutdown()
        s.server_close()


def check(url: str, quick: bool = False) -> Report:
    return run_check(url, None, resolve(["claude-code"]), quick=quick, need=300, overflow_max=2000)


def finding(rep: Report, key: str) -> Any:
    return next(f for f in [*rep.load, *[f for fs in rep.wire.values() for f in fs]] if f.id == key)


def test_loading_server_is_named(server: Any) -> None:
    rep = check(server("loading"), quick=True)
    f = finding(rep, "anthropic.endpoint")
    assert f.status.name == "FAIL"
    assert f.fix and "still loading the model" in f.fix and "/health" in f.fix


def test_other_503_is_not_called_loading(server: Any) -> None:
    f = finding(check(server("busy"), quick=True), "anthropic.endpoint")
    assert f.fix is None and "no slot available" in f.detail


def test_stream_cut_mid_request_is_a_failure_not_a_speed_pass(server: Any) -> None:
    rep = check(server("cut"))
    f = finding(rep, "context.fit")
    assert f.status.name == "FAIL"
    assert "no end-of-stream marker" in f.detail and "crashed" in f.detail
    assert f.fix and "server's own log" in f.fix
    assert rep.speed is None
    assert not [x for x in rep.load if x.id.startswith("speed.")]


def test_finished_but_empty_completion_is_a_warning_without_speed(server: Any) -> None:
    rep = check(server("empty"))
    f = finding(rep, "context.fit")
    assert f.status.name == "WARN" and "generated no text" in f.detail
    assert rep.speed is None
    assert not [x for x in rep.load if x.id.startswith("speed.")]


def test_error_event_inside_a_200_stream_is_reported(server: Any) -> None:
    rep = check(server("error"))
    texts = " ".join(f.detail for f in [*rep.load, *rep.wire["anthropic"]])
    assert "error inside the stream: out of KV cache" in texts


def test_stream_finished_markers() -> None:
    from localready.client import StreamReply
    assert stream_finished(StreamReply(200, events=[(None, {"type": "message_stop"})]))
    assert stream_finished(StreamReply(200, events=[(None, {"choices": [{"finish_reason": "stop"}]})]))
    assert stream_finished(StreamReply(200, events=[(None, None)]))  # data: [DONE]
    assert not stream_finished(StreamReply(200, events=[(None, {"type": "message_start"})]))
