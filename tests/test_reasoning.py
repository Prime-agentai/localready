"""A reasoning model spends max_tokens thinking. A probe that is cut at its own token limit says
nothing about the wire or the chat template, so it must retry with room, and name reasoning when
even that is not enough, instead of reporting "no tool call" or "the model loses track"."""

from __future__ import annotations

from typing import Any

from fakeserver import Behaviour, FakeServer

from localready.check import Report, run
from localready.client import StreamReply, cut_by_length, reasoned, reply_cut_by_length
from localready.harness import CLAUDE_CODE, CODEX, OPENAI_CHAT
from localready.model import Finding, Status
from localready.wire import ROOM

ALL = [CLAUDE_CODE, CODEX, OPENAI_CHAT]


def by_id(rep: Report) -> dict[str, Finding]:
    out = {f.id: f for fs in rep.wire.values() for f in fs}
    out.update({f.id: f for f in rep.load})
    return out


def check(**kw: Any) -> dict[str, Finding]:
    with FakeServer(Behaviour(**kw)) as srv:
        return by_id(run(srv.url, None, ALL, quick=False))


def test_thinking_that_fits_max_tokens_is_unremarkable() -> None:
    f = check(n_ctx=131072, think_tokens=300)
    for key in ("anthropic.stream_tool", "anthropic.roundtrip", "chat.stream_tool", "chat.roundtrip"):
        assert f[key].status == Status.PASS and "reasoned past" not in f[key].detail, key


def test_thinking_past_the_probe_budget_retries_with_room() -> None:
    # 5000 thinking tokens exceed the probes' max_tokens 1024: used to read as "tool_choice forced the tool
    # but the server streamed no tool_use block" with a fix pointing at --jinja.
    f = check(n_ctx=131072, think_tokens=5000)
    for key in ("anthropic.stream_tool", "anthropic.roundtrip", "chat.stream_tool", "chat.roundtrip"):
        assert f[key].status == Status.PASS, (key, f[key].detail)
        assert f[key].fix is None
        assert f"reasoned past max_tokens 1,024 first; it finished with {ROOM:,}" in f[key].detail, key


def test_thinking_that_never_finishes_is_named_not_blamed_on_the_server() -> None:
    f = check(n_ctx=131072, think_tokens=ROOM + 1000)
    for key in ("anthropic.stream_tool", "anthropic.roundtrip", "chat.stream_tool", "chat.roundtrip"):
        assert f[key].status == Status.WARN, (key, f[key].detail)
        assert f"stopped at max_tokens {ROOM:,}" in f[key].detail and "kept reasoning" in f[key].detail
        assert f[key].fix and "--reasoning off" in f[key].fix
        assert "jinja" not in (f[key].fix or "")


def test_fit_probe_cut_mid_thought_is_inconclusive_not_a_model_fault() -> None:
    f = check(n_ctx=131072, think_tokens=300)  # more than the fit probe's 128 tokens
    fit = f["context.fit"]
    assert fit.status == Status.WARN
    assert "recall is not judged" in fit.detail and "reasoning model" in fit.detail
    assert "loses track" not in fit.detail
    assert fit.data["cut_by_length"] is True


def test_silent_truncation_is_still_a_failure_for_a_reasoning_model() -> None:
    f = check(n_ctx=4096, overflow="truncate", engine="unknown", think_tokens=300)
    assert f["context.fit"].status == Status.FAIL and "SILENT TRUNCATION" in f["context.fit"].detail


def test_a_plain_missing_tool_call_is_still_a_failure() -> None:
    f = check(n_ctx=131072, tool_calls=False)
    assert f["anthropic.stream_tool"].status == Status.FAIL


def ev(**d: Any) -> StreamReply:
    return StreamReply(200, events=[(None, d)])


def test_length_cut_detection_across_dialects() -> None:
    assert cut_by_length(ev(type="message_delta", delta={"stop_reason": "max_tokens"}))
    assert not cut_by_length(ev(type="message_delta", delta={"stop_reason": "end_turn"}))
    assert cut_by_length(ev(choices=[{"delta": {}, "finish_reason": "length"}]))
    assert not cut_by_length(ev(choices=[{"delta": {}, "finish_reason": "stop"}]))
    assert cut_by_length(ev(type="response.incomplete", response={"incomplete_details": {"reason": "max_output_tokens"}}))
    assert not cut_by_length(ev(type="response.incomplete", response={"incomplete_details": {"reason": "content_filter"}}))
    assert not cut_by_length(ev(type="response.completed", response={}))
    assert reply_cut_by_length({"stop_reason": "max_tokens"})
    assert reply_cut_by_length({"choices": [{"finish_reason": "length"}]})
    assert reply_cut_by_length({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}})
    assert not reply_cut_by_length({"status": "completed"})
    assert not reply_cut_by_length("text")


def test_reasoning_detection_across_dialects() -> None:
    assert reasoned(ev(type="content_block_delta", delta={"type": "thinking_delta", "thinking": "hm"}))
    assert reasoned(ev(type="content_block_start", content_block={"type": "thinking", "thinking": ""}))
    assert reasoned(ev(choices=[{"delta": {"reasoning_content": "hm"}}]))
    assert reasoned(ev(type="response.reasoning_summary_text.delta", delta="hm"))
    assert not reasoned(ev(type="content_block_delta", delta={"type": "text_delta", "text": "hi"}))
    assert not reasoned(ev(choices=[{"delta": {"content": "hi"}}]))
