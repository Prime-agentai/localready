"""A reachable thing that is not a working model list must say what it is, not "lists no models"."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from localready import cli
from localready.check import run as run_check
from localready.harness import resolve


def serve(status: int, body: str, ctype: str = "application/json", need_key: str | None = None) -> Any:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            ok = need_key is None or self.headers.get("authorization") == f"Bearer {need_key}"
            if ok and self.path == "/v1/models":
                code, text, ct = status, body, ctype
            else:
                code, text, ct = (401, json.dumps({"error": {"message": "Unauthorized"}}), "application/json") \
                    if not ok else (404, "nope", "text/plain")
            data = text.encode()
            self.send_response(code)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture()
def odd() -> Iterator[Any]:
    made: list[HTTPServer] = []

    def make(*a: Any, **k: Any) -> str:
        s = serve(*a, **k)
        made.append(s)
        return f"http://127.0.0.1:{s.server_address[1]}"
    yield make
    for s in made:
        s.shutdown()
        s.server_close()


def message(url: str, **kw: Any) -> str:
    with pytest.raises(RuntimeError) as exc:
        run_check(url, None, resolve(["claude-code"]), quick=True, **kw)
    return str(exc.value)


def test_key_protected_server_says_it_wants_a_key(odd: Any) -> None:
    msg = message(odd(200, '{"data": []}', need_key="s3cret"))
    assert "HTTP 401" in msg and "--api-key" in msg and "lists no models" not in msg


def test_wrong_key_says_the_key_was_refused(odd: Any) -> None:
    msg = message(odd(200, '{"data": []}', need_key="s3cret"), api_key="wrong")
    assert "refused" in msg and "--api-key" in msg


def test_key_protected_server_with_the_key_runs_past_discovery(odd: Any) -> None:
    url = odd(200, json.dumps({"data": [{"id": "m1"}]}), need_key="s3cret")
    rep = run_check(url, None, resolve(["claude-code"]), quick=True, api_key="s3cret")
    assert rep.model == "m1"


def test_html_page_is_not_a_model_list(odd: Any) -> None:
    msg = message(odd(200, "<html>Welcome to my dev server</html>", "text/html"))
    assert "not a model list" in msg and "Welcome to my dev server" in msg and "lists no models" not in msg


def test_404_is_not_an_openai_compatible_server(odd: Any) -> None:
    msg = message(odd(404, "not found", "text/plain"))
    assert "HTTP 404" in msg and "OpenAI-compatible" in msg and "--model" in msg


def test_empty_list_still_says_no_models(odd: Any) -> None:
    msg = message(odd(200, '{"object": "list", "data": []}'))
    assert "lists no models" in msg


def test_scan_reports_a_key_protected_server(monkeypatch: pytest.MonkeyPatch, odd: Any) -> None:
    url = odd(200, json.dumps({"data": [{"id": "m1"}]}), need_key="s3cret")
    port = int(url.rsplit(":", 1)[1])
    monkeypatch.setattr(cli, "DEFAULT_PORTS", (("vLLM", port),))
    assert cli.scan()[0][0].startswith("vLLM; HTTP 401") and cli.scan()[0][2] == []
    assert cli.scan("s3cret") == [("vLLM", url, ["m1"])]


def test_auto_target_prefers_a_server_that_lists_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "scan", lambda key="x": [("vLLM; HTTP 401, needs --api-key", "http://a", []),
                                                      ("llama.cpp", "http://b", ["m"])])
    assert cli._target(None) == "http://b"
