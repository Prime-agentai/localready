# Changelog

## 0.1.3 (2026-12-20)

A server that answers 200 and then fails, or that is still loading, no longer reads as a healthy one.
Found by pointing `check` at stand-ins that cut the stream, finish it empty, or send an error event.

- A stream that ends with no generated text and no end-of-stream marker (a crash or out-of-memory kill
  mid-prefill, a dropped connection) is now `FAIL` in the first-request probe, with "read the server's own log".
  Before it was a `WARN` about recall, plus a `Prefill speed: PASS` computed from the time to a reply that
  never came (3,046,589 tokens/s on the stand-in).
- A stream that finishes cleanly with no text is a `WARN` ("generated no text at all"). Neither case reports
  speed or runs the prefix-cache probe, since there is no first token to time.
- An `error` event inside a 200 stream (llama.cpp, Ollama and Anthropic all send these, e.g. out of KV cache)
  is reported with the server's message instead of an "ok" stream with missing pieces.
- HTTP 503 "Loading model" gets a fix (wait for it; `curl <url>/health` on llama.cpp) instead of a bare
  `FAIL: Anthropic Messages endpoint`. A 503 with another message (no free slot) is not called loading.
- `tests/test_stream_failures.py` (6 tests, 4 behavioural ones fail on 0.1.2); total 55 -> 61.

## 0.1.2 (2026-12-16)

A server that answers, but not with a model list, is now named for what it is. Found by pointing
`check` at a stand-in for each real-world case; every one used to print "lists no models; pass --model".

- HTTP 401/403 (vLLM `--api-key`, `llama-server --api-key`, a gateway): "answered HTTP 401 ... it wants an
  API key; pass --api-key KEY" (and "the key you gave was refused" when one was given). Before, every probe
  failed separately and read as a broken server.
- A page that is not JSON (another dev server on port 8000 or 8080): "returned something that is not a
  model list ('<html>...') : wrong port or URL?". HTTP 404 and other errors: "does not look like an
  OpenAI-compatible model server", with the base-URL hint.
- An Ollama with nothing pulled says `ollama pull <model>`.
- `scan` and the no-URL form of `check`/`env`/`proxy` list a key-protected server on a default port
  (labelled `HTTP 401, needs --api-key`) instead of "no model server found", prefer one that lists models,
  and `--api-key` now reaches the scan (also new on `localready scan`).
- `tests/test_odd_servers.py` (8 tests, 6 fail on 0.1.1); total 47 -> 55.

## 0.1.1 (2026-12-02)

Awkward command-line values now end in one clear line instead of a traceback, a hang or a wrong verdict.

- Usage errors exit `1`, as the README always said. argparse's default was `2`, the same code as
  "NOT READY", so a script could not tell a typo from a server that is not ready.
- `--need` must be 1 to 2,000,000 (0 silently meant "default"; a huge value built a giant prompt and hung).
  `--overflow-max` must be 0 or more. An empty `--model` is an error.
- A server URL must be `http(s)://host[:port]` with a valid port (`ftp://`, `http://`, port 99999 were
  all probed and reported as "lists no models").
- A server that does not answer at all now reports `cannot reach <url>: <reason>`, not "lists no
  models; pass --model".
- `proxy --listen` rejects a bad port, and a port already in use is a one-line error. An unwritable
  `--log` or `--save-bodies` fails at start-up; before, the proxy ran and every call printed a traceback
  and the log line was lost.
- `tests/test_arguments.py` (22 tests); total 25 -> 47.

## 0.1.0 (2026-11-24)

First release.

- `localready check`: wire conformance for the Anthropic Messages API (Claude Code 2.1.330's real
  request shape, the output budget, SSE grammar, tool-argument assembly, the tool-result round trip,
  token counting), OpenAI Chat Completions and OpenAI Responses. Also measures silent truncation
  and the effective window from the server's own token counts, plus fit and recall at the harness's
  measured first-request size (11,876 tokens for Claude Code), prefill and decode speed, and prefix
  caching. Prints a verdict per harness and the exact client setup.
- `localready env`: the export lines and config for Claude Code, Codex and OpenAI-compatible agents.
- `localready proxy`: a transparent recording proxy that logs per-call tokens and server cache hits,
  prefix reuse, the segment where a prefix broke, and errors. It never logs credentials.
- `localready scan`: finds servers on the usual local ports.
- Engines: llama.cpp (live-tested, b12680), Ollama, LM Studio and vLLM (discovery and fixes from their docs,
  tested against fake engines).
