"""Awkward command-line values: one-line errors with exit 1 (2 is reserved for "not ready")."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest
from fakeserver import Behaviour, FakeServer

from localready import cli


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    try:
        code = cli.main(list(argv))
    except SystemExit as exc:  # argparse errors
        code = exc.code if isinstance(exc.code, int) else 1
    return code, capsys.readouterr().err


@pytest.fixture()
def url() -> str:
    with FakeServer(Behaviour(n_ctx=131072)) as srv:
        yield srv.url  # type: ignore[misc]


@pytest.mark.parametrize("flag,value,fragment", [
    ("--need", "0", "--need must be between"),
    ("--need", "-5", "--need must be between"),
    ("--need", "99999999999", "--need must be between"),
    ("--need", "abc", "whole number"),
    ("--overflow-max", "-1", "--overflow-max must be at least"),
    ("--overflow-max", "1.5", "whole number"),
    ("--model", "", "model id is empty"),
    ("--model", "  ", "model id is empty"),
])
def test_check_rejects_bad_numbers_and_ids(capsys: pytest.CaptureFixture[str], url: str,
                                           flag: str, value: str, fragment: str) -> None:
    code, err = run(capsys, "check", url, "--quick", flag, value)
    assert code == 1 and fragment in err
    assert "Traceback" not in err


@pytest.mark.parametrize("target,fragment", [
    ("", "server URL is empty"),
    ("http://", "has no host"),
    ("ftp://example.com", "must be http:// or https://"),
    ("http://127.0.0.1:99999", "invalid server URL"),
    ("http://127.0.0.1:0", "port 0"),
])
def test_bad_server_urls(capsys: pytest.CaptureFixture[str], target: str, fragment: str) -> None:
    code, err = run(capsys, "check", target, "--quick")
    assert code == 1 and fragment in err and "Traceback" not in err


def test_unreachable_server_is_not_called_empty(capsys: pytest.CaptureFixture[str]) -> None:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens here now
    code, err = run(capsys, "check", f"http://127.0.0.1:{port}", "--quick")
    assert code == 1
    assert f"cannot reach http://127.0.0.1:{port}" in err
    assert "lists no models" not in err


def test_usage_errors_exit_1_not_2(capsys: pytest.CaptureFixture[str]) -> None:
    code, err = run(capsys, "check", "--no-such-flag")
    assert code == 1 and "unrecognized arguments" in err


@pytest.mark.parametrize("listen", ["127.0.0.1:99999", "127.0.0.1:-1", "127.0.0.1:", "nonsense", "host:port"])
def test_proxy_rejects_bad_listen(capsys: pytest.CaptureFixture[str], url: str, listen: str) -> None:
    code, err = run(capsys, "proxy", url, "--listen", listen)
    assert code == 1 and "--listen must be host:port" in err and "Traceback" not in err


def test_proxy_port_in_use_is_one_line(capsys: pytest.CaptureFixture[str], url: str) -> None:
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen()
    try:
        code, err = run(capsys, "proxy", url, "--listen", f"127.0.0.1:{taken.getsockname()[1]}")
    finally:
        taken.close()
    assert code == 1 and "cannot listen on" in err and "Traceback" not in err


def test_proxy_unwritable_log_fails_before_serving(capsys: pytest.CaptureFixture[str], url: str,
                                                   tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    code, err = run(capsys, "proxy", url, "--listen", "127.0.0.1:0", "--log", str(blocker / "calls.jsonl"))
    assert code == 1 and "cannot write --log" in err and "Traceback" not in err
    code, err = run(capsys, "proxy", url, "--listen", "127.0.0.1:0", "--save-bodies", str(blocker / "bodies"))
    assert code == 1 and "cannot create --save-bodies" in err
