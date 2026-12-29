"""The Haiku switch: routing, spend cap, adapter. A loopback stub, no spend."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from castor import claude  # noqa: E402
from castor import switch  # noqa: E402
from castor._namespace import view  # noqa: E402

server = view()

KEY = "sk-ant-test-secret"
NVIDIA_KEY = "nvapi-test-secret"


def _fn(tool):
    return getattr(tool, "fn", tool)


def _reply(text="ok", stop="end_turn", usage=None, content=None, **extra):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": claude.CLAUDE_MODEL,
        "content": content or [{"type": "text", "text": text}],
        "stop_reason": stop,
        "usage": usage or {"input_tokens": 100, "output_tokens": 10},
        **extra,
    }


class Stub:
    """Loopback Messages API: replays scripted (status, body) replies."""

    def __init__(self):
        self.requests = []
        self.replies = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length))
                headers = {k.lower(): v for k, v in self.headers.items()}
                stub.requests.append((self.path, headers, body))
                status, payload = stub.replies.pop(0)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def body(self, index):
        return self.requests[index][2]


@pytest.fixture
def stub(monkeypatch):
    """The switch on Haiku, a key set, and the stub as Anthropic."""
    s = Stub()
    monkeypatch.setenv("CASTOR_CLAUDE_BASE_URL", s.url)
    monkeypatch.setenv("CASTOR_CLAUDE_API_KEY", KEY)
    monkeypatch.setenv("NVIDIA_API_KEY", NVIDIA_KEY)
    monkeypatch.setenv("CASTOR_NIM_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("CASTOR_NIM_DEKKO", "0")
    monkeypatch.setattr(claude, "_held_usd", 0.0)
    switch.main(["haiku"])
    yield s
    s.httpd.shutdown()
    s.httpd.server_close()


# --- the switch ---------------------------------------------------------


def test_switch_defaults_to_nim_and_flips_both_ways():
    assert not switch.haiku_on()
    assert "backend: haiku" in switch.main(["haiku"])
    assert switch.haiku_on()
    assert "backend: haiku" in switch.main([])
    assert "backend: nim" in switch.main(["nim"])
    assert not switch.haiku_on()


def test_switch_ignores_a_bad_word_and_a_garbled_file():
    switch.main(["haiku"])
    assert "Unknown backend" in switch.main(["gpt"])
    assert switch.haiku_on()
    switch.switch_path().write_bytes(b"\xff\xfe")
    assert not switch.haiku_on()


def test_switch_file_is_in_the_cache_folder_and_survives_a_clear():
    assert switch.switch_path().parent == server._cache_dir()
    switch.main(["haiku"])
    _fn(server.castor_cache_clear)()
    assert switch.haiku_on()


def test_switch_runs_as_a_plain_script():
    done = subprocess.run(
        [sys.executable, "-S", str(ROOT / "castor" / "switch.py"), "haiku"],
        capture_output=True,
        text=True,
    )
    assert "backend: haiku" in done.stdout, done.stderr
    assert switch.haiku_on()


# --- routing ------------------------------------------------------------


def test_prompt_goes_to_haiku_with_only_its_own_key(stub):
    stub.replies.append((200, _reply("hello")))
    assert _fn(server.nim_prompt)("hi", temperature=0.7) == "hello"
    path, headers, body = stub.requests[0]
    assert path == "/v1/messages"
    assert headers["authorization"] == f"Bearer {KEY}"
    assert NVIDIA_KEY not in json.dumps([headers, body])
    assert body["model"] == claude.CLAUDE_MODEL
    assert body["output_config"] == {"effort": "medium"}
    assert body["max_tokens"] == 4096 + claude.THINKING_TOKENS
    assert not {"temperature", "tool_choice", "stream", "cache_control"} & set(
        body
    )


def test_environment_models_do_not_beat_the_switch(stub, monkeypatch):
    for name in ("MODEL", "AGENT_MODEL", "AGENT_STEP_MODEL"):
        monkeypatch.setenv(f"CASTOR_NIM_{name}", "nvidia/other")
    assert server._nim_default_model() == claude.CLAUDE_MODEL
    assert server._nim_agent_model() == claude.CLAUDE_MODEL
    assert server._nim_agent_step_model() is None


def test_a_named_nvidia_model_is_refused_while_haiku_is_on(stub, tmp_path):
    model = "nvidia/nemotron-x"
    replies = [
        _fn(server.nim_prompt)("hi", model=model),
        _fn(server.nim_agent)("t", str(tmp_path), model=model),
        server._edit_input_error("t", str(tmp_path), None, None, model),
    ]
    for reply in replies:
        assert "switched to Claude Haiku" in reply
    assert not stub.requests


def test_the_claude_model_is_refused_while_the_switch_is_off(stub):
    switch.main(["nim"])
    reply = _fn(server.nim_prompt)("hi", model=claude.CLAUDE_MODEL)
    assert reply == claude.OFF_MESSAGE
    assert claude.send({"model": claude.CLAUDE_MODEL})[1] == claude.OFF_MESSAGE
    assert not stub.requests


def test_gemini_calls_are_refused_while_haiku_is_on(stub, monkeypatch):
    monkeypatch.setattr(server, "_run_agy", lambda *a, **k: pytest.fail("ran"))
    assert "gemini_* calls are off" in _fn(server.gemini_prompt)("hi")


def test_missing_key_says_how_to_fix_it(stub, monkeypatch):
    monkeypatch.delenv("CASTOR_CLAUDE_API_KEY")
    monkeypatch.setattr(claude, "_held_key", None)
    assert "CASTOR_CLAUDE_API_KEY" in _fn(server.nim_prompt)("hi")
    assert _fn(server.nim_status)().startswith("NOT CONFIGURED")


# --- the agent loop -----------------------------------------------------


def test_agent_loop_sends_thinking_and_results_back(stub, tmp_path):
    (tmp_path / "a.txt").write_text("alpha\nbeta\ngamma\n")
    thinking = {"type": "thinking", "thinking": "", "signature": "sig-1"}
    call = {
        "type": "tool_use",
        "id": "tu_1",
        "name": "read_range",
        "input": {"path": "a.txt", "start": 1, "end": 3},
    }
    stub.replies += [
        (200, _reply(stop="tool_use", content=[thinking, call])),
        (200, _reply("Beta is at a.txt:2 (`beta`).")),
    ]
    text = _fn(server.nim_agent)("where is beta?", str(tmp_path))
    assert "citations verified 1/1" in text and claude.CLAUDE_MODEL in text
    first, second = stub.body(0), stub.body(1)
    assert first["output_config"] == {"effort": "low"}
    assert first["cache_control"] == {"type": "ephemeral"}
    assert first["tools"][0]["input_schema"]["type"] == "object"
    assert second["messages"][1]["content"] == [thinking, call]
    result = second["messages"][2]["content"][0]
    assert result["type"] == "tool_result"
    assert result["tool_use_id"] == "tu_1"
    assert "beta" in result["content"]


# --- spend --------------------------------------------------------------


def test_cost_tiers_and_cache_rates():
    million_out = {"input_tokens": 100_000, "output_tokens": 1_000_000}
    assert claude.cost_usd(million_out) == pytest.approx(0.01 + 0.50)
    million_out["input_tokens"] = 200_000  # the long-prompt tier, 5x
    assert claude.cost_usd(million_out) == pytest.approx(0.10 + 2.50)
    cached = {
        "cache_read_input_tokens": 50_000,
        "cache_creation_input_tokens": 50_000,
    }
    assert claude.cost_usd(cached) == pytest.approx(0.0005 + 0.00625)


def test_spend_is_recorded_and_shown_in_status(stub):
    usage = {"input_tokens": 10_000, "output_tokens": 100_000}
    stub.replies.append((200, _reply(usage=usage)))
    _fn(server.nim_prompt)("hi")
    assert claude.month_spend() == pytest.approx(0.051)
    assert claude._held_usd == pytest.approx(0)
    status = _fn(server.nim_status)(verify=False)
    assert "$0.0510 of $5.00" in status and KEY not in status
    assert claude.CLAUDE_MODEL in _fn(server.nim_usage)()


def test_cap_refuses_before_sending(stub, monkeypatch):
    monkeypatch.setenv("CASTOR_CLAUDE_MONTHLY_CAP", "0.001")
    assert "monthly cap reached" in _fn(server.nim_prompt)("hi")
    assert not stub.requests


@pytest.mark.parametrize("cap", ["five", "nan", "inf", "-1"])
def test_an_invalid_cap_refuses(stub, monkeypatch, cap):
    monkeypatch.setenv("CASTOR_CLAUDE_MONTHLY_CAP", cap)
    assert "refusing to spend" in _fn(server.nim_prompt)("hi")
    assert not stub.requests


def test_an_unreadable_ledger_refuses(stub):
    claude._ledger_path().mkdir(parents=True)
    assert "refusing to spend" in _fn(server.nim_prompt)("hi")
    assert not stub.requests


def test_bad_ledger_lines_are_skipped():
    path = claude._ledger_path()
    path.parent.mkdir(parents=True)
    lines = ['{"cost_usd": 1.5}', "{", "[]", '{"cost_usd": NaN}', "{}"]
    path.write_text("\n".join([*lines, '{"cost_usd": -3}', ""]))
    assert claude.month_spend() == 1.5


def test_parallel_holds_cannot_pass_the_cap(stub, monkeypatch):
    monkeypatch.setenv("CASTOR_CLAUDE_MONTHLY_CAP", "1")
    refusals = [claude._hold(0.3) for _ in range(5)]
    assert [r is None for r in refusals] == [True] * 3 + [False] * 2


def test_a_cost_the_ledger_loses_still_counts(stub, monkeypatch):
    claude._hold(0.5)
    claude._ledger_path().mkdir(parents=True)
    claude._settle(0.5, 0.2, {})
    assert claude._held_usd == pytest.approx(0.2)


# --- failures -----------------------------------------------------------


def test_an_api_error_costs_nothing_and_hides_the_key(stub):
    error = {"type": "error", "error": {"type": "x", "message": f"bad {KEY}"}}
    stub.replies.append((400, error))
    reply = _fn(server.nim_prompt)("hi")
    assert reply.startswith("[Claude API error 400") and KEY not in reply
    assert claude.month_spend() == 0 and claude._held_usd == 0


def test_a_timeout_is_charged_at_the_worst_case(stub, monkeypatch):
    import anthropic
    import httpx

    class Slow:
        def __getattr__(self, name):
            return self

        def create(self, **kwargs):
            raise anthropic.APITimeoutError(httpx.Request("POST", stub.url))

    monkeypatch.setattr(claude, "_client", lambda key, url: Slow())
    assert "timed out" in _fn(server.nim_prompt)("hi")
    # three tries of 12,096 output tokens each, plus the small prompt
    assert claude.month_spend() == pytest.approx(3 * 0.00605, rel=0.05)
    assert claude._held_usd == pytest.approx(0)


def test_a_refusal_is_an_error_but_still_billed(stub):
    stub.replies.append((200, _reply(stop="refusal")))
    assert "declined" in _fn(server.nim_prompt)("hi")
    assert claude.month_spend() > 0


def test_a_cut_reply_is_marked(stub):
    stub.replies.append((200, _reply("half", stop="max_tokens")))
    assert "truncated at max_tokens" in _fn(server.nim_prompt)("hi")


def test_plain_http_to_another_host_is_refused(stub, monkeypatch):
    monkeypatch.setenv("CASTOR_CLAUDE_BASE_URL", "http://example.com")
    assert "https" in _fn(server.nim_prompt)("hi")


def test_other_anthropic_settings_cannot_redirect_or_replace_the_key(
    stub, monkeypatch
):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-other")
    monkeypatch.setenv(
        "ANTHROPIC_CUSTOM_HEADERS", "Authorization: Bearer sk-ant-other"
    )
    claude._client.cache_clear()
    stub.replies.append((200, _reply()))
    assert _fn(server.nim_prompt)("hi") == "ok"
    assert "sk-ant-other" not in json.dumps(stub.requests[0][1])


def test_hold_key_moves_the_key_out_of_the_environment(monkeypatch):
    monkeypatch.setattr(claude, "_held_key", None)
    monkeypatch.setenv("CASTOR_CLAUDE_API_KEY", KEY)
    claude.hold_key()
    assert "CASTOR_CLAUDE_API_KEY" not in claude.os.environ
    assert claude.api_key() == KEY


# --- the slash command --------------------------------------------------


def test_only_the_user_can_run_the_slash_command():
    text = (ROOT / "commands" / "castor" / "backend.md").read_text()
    assert "disable-model-invocation: true" in text
    assert text.count("{CASTOR_DIR}/castor/switch.py") == 2
