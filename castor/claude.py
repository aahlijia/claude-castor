"""Claude Haiku 5.5 behind the nim_* tools: pricing, spend cap, adapter.

castor/nim/transport.py hands `send` the same chat payload it would post to
NIM and gets the same response shape back. Nothing is sent unless the
backend switch is on, and every request is held to a monthly dollar cap.
"""

import json
import math
import os
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from urllib.parse import urlparse

from castor.app import (
    logger,
)
from castor.common import (
    _cache_dir,
)
from castor.switch import (
    haiku_on,
)


# The SDK takes about a second to import, so only a Haiku call loads it.
if TYPE_CHECKING:
    import anthropic

CLAUDE_MODEL = "claude-haiku-5-5"

# USD per million tokens, from the public price list (2026-11-06). Prompts
# over LONG_PROMPT_TOKENS are billed at the long-prompt rates for the whole
# request. Cache reads cost 0.1x input; 5-minute cache writes 1.25x input.
LONG_PROMPT_TOKENS = 100_000
_INPUT_PER_MTOK = 0.10
_OUTPUT_PER_MTOK = 0.50
_LONG_MULTIPLIER = 5.0
_CACHE_READ_RATIO = 0.1
_CACHE_WRITE_RATIO = 1.25
_CHARS_PER_TOKEN = 3


def _rates(prompt_tokens: int) -> tuple[float, float]:
    """(input, output) USD per token for a prompt of this size."""
    scale = _LONG_MULTIPLIER if prompt_tokens > LONG_PROMPT_TOKENS else 1.0

    return (
        _INPUT_PER_MTOK * scale / 1e6,
        _OUTPUT_PER_MTOK * scale / 1e6,
    )


def cost_usd(usage: dict) -> float:
    """Dollar cost of one request from its Messages-API `usage` block.

    Args:
        usage: Token counts; missing keys count as zero.

    Returns:
        The cost in USD. The price tier is chosen by the total prompt size
        (input plus cache reads and writes) and applies to every token.
    """
    fresh = int(usage.get("input_tokens") or 0)
    read = int(usage.get("cache_read_input_tokens") or 0)
    wrote = int(usage.get("cache_creation_input_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)
    rate_in, rate_out = _rates(fresh + read + wrote)

    return (
        fresh * rate_in
        + read * rate_in * _CACHE_READ_RATIO
        + wrote * rate_in * _CACHE_WRITE_RATIO
        + out * rate_out
    )


def worst_case_usd(input_chars: int, max_tokens: int) -> float:
    """Upper-bound cost of a request, for reserving budget before sending.

    Input tokens are estimated at one per three characters (conservative);
    cache discounts are ignored; output is priced at `max_tokens`.
    """
    tokens = math.ceil(input_chars / _CHARS_PER_TOKEN)
    rate_in, rate_out = _rates(tokens)

    return tokens * rate_in * _CACHE_WRITE_RATIO + max_tokens * rate_out


# --- Spend cap ---------------------------------------------------------

CAP_ENV = "CASTOR_CLAUDE_MONTHLY_CAP"
DEFAULT_MONTHLY_CAP = 5.0

_spend_lock = threading.Lock()
# USD held for requests in flight, plus any cost the ledger failed to record.
# shortcut: other castor processes don't see these holds, so several sessions
# at once can pass the cap by their in-flight requests (cents); share the
# holds through the ledger if the cap ever has to be exact.
_held_usd = 0.0


def monthly_cap() -> float:
    """The cap in USD (CASTOR_CLAUDE_MONTHLY_CAP); ValueError if invalid."""
    raw = os.environ.get(CAP_ENV, "").strip()
    if not raw:
        return DEFAULT_MONTHLY_CAP

    try:
        cap = float(raw)
    except ValueError:
        cap = -1.0
    if not math.isfinite(cap) or cap < 0:
        raise ValueError(f"{CAP_ENV} must be a dollar amount")
    return cap


def _ledger_path() -> Path:
    """This month's ledger: one JSON line per billed request."""
    return _cache_dir() / "claude-usage" / f"{time.strftime('%Y-%m')}.jsonl"


def month_spend() -> float:
    """USD spent this calendar month, by every castor process."""
    try:
        text = _ledger_path().read_text(errors="replace")
    except FileNotFoundError:
        return 0.0

    total = 0.0
    for line in text.splitlines():
        try:
            value = float(json.loads(line)["cost_usd"])
        except (ValueError, KeyError, TypeError):
            continue
        if math.isfinite(value) and value >= 0:
            total += value
    return total


def _hold(amount: float) -> str | None:
    """Hold `amount` USD for one request, or return a bracketed refusal."""
    global _held_usd
    with _spend_lock:
        try:
            cap, spent = monthly_cap(), month_spend()
        except (OSError, ValueError) as exc:
            return f"[Claude is refusing to spend: {exc}.]"

        if spent + _held_usd + amount > cap:
            return (
                f"[Claude monthly cap reached: ${spent:.4f} of ${cap:.2f} "
                f"spent. Raise {CAP_ENV}, or run /castor:backend nim.]"
            )
        _held_usd += amount
    return None


def _settle(amount: float, cost: float, usage: dict) -> None:
    """Swap a hold for the real cost, recorded before the hold is dropped."""
    global _held_usd
    with _spend_lock:
        if cost:
            entry = {"t": round(time.time(), 1), "cost_usd": cost, **usage}
            path = _ledger_path()
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a") as out:
                    out.write(json.dumps(entry) + "\n")
            except OSError as exc:
                logger.warning("claude: ledger write failed: %s", exc)
                _held_usd += cost  # still counts, for this process
        _held_usd = max(0.0, _held_usd - amount)


# --- Messages API adapter ----------------------------------------------

KEY_ENV = "CASTOR_CLAUDE_API_KEY"
BASE_URL_ENV = "CASTOR_CLAUDE_BASE_URL"
DEFAULT_BASE_URL = "https://api.anthropic.com"
CLIENT_TIMEOUT_S = 300.0
MAX_RETRIES = 2

# Thinking counts against max_tokens, so it gets room on top of what the
# caller asked for as an answer.
THINKING_TOKENS = 8_000

OFF_MESSAGE = (
    "[Claude Haiku is switched off: the user turns it on with "
    "/castor:backend haiku.]"
)
_LOOPBACK = ("localhost", "127.0.0.1", "::1")

_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "refusal": "refusal",
}


_held_key: str | None = None


def hold_key() -> None:
    """Move the key from the environment into this module.

    Child processes (agy, dekko, suites) inherit the environment, and an
    agent running in one could print it; held in memory it never reaches
    them. Called once at server start; api_key() reads either place.
    """
    global _held_key
    value = os.environ.pop(KEY_ENV, "").strip()
    if value:
        _held_key = value


def api_key() -> str | None:
    """The configured key (CASTOR_CLAUDE_API_KEY), or None."""
    return os.environ.get(KEY_ENV, "").strip() or _held_key


def _scrub(text: str) -> str:
    """Remove the key from text headed for a user."""
    key = api_key()

    return text.replace(key, "[key]") if key else text


def base_url() -> str:
    """CASTOR_CLAUDE_BASE_URL, else Anthropic's API.

    ANTHROPIC_BASE_URL is deliberately not read: a gateway set up for
    Claude Code must not receive this key or the code Castor inlines.
    """
    override = os.environ.get(BASE_URL_ENV, "").strip()

    return (override or DEFAULT_BASE_URL).rstrip("/")


def base_url_error(url: str) -> str | None:
    """A bracketed error unless `url` is https (http only for loopback)."""
    parts = urlparse(url)
    if parts.scheme == "https" and parts.hostname:
        return None
    if parts.scheme == "http" and parts.hostname in _LOOPBACK:
        return None

    return f"[{BASE_URL_ENV} must be an https URL (http only for localhost).]"


def setup_error() -> str | None:
    """Why Haiku cannot be called (key, URL), or None. No network call."""
    if not api_key():
        return (
            f"[Claude Haiku is not configured: set {KEY_ENV} (a Console API "
            "key) in the MCP server's environment and restart Claude Code, "
            "or run /castor:backend nim.]"
        )
    return base_url_error(base_url())


@lru_cache(maxsize=1)
def _client(key: str, url: str) -> "anthropic.Anthropic":
    """The shared SDK client, so requests reuse connections.

    The key is set explicitly as the Authorization header, so an
    ANTHROPIC_CUSTOM_HEADERS value cannot swap in another credential, and
    SDK telemetry (which can carry prompt text) is off.
    """
    import anthropic

    return anthropic.Anthropic(
        api_key=key,
        base_url=url,
        default_headers={"Authorization": f"Bearer {key}"},
        open_telemetry=False,
        max_retries=MAX_RETRIES,
        timeout=CLIENT_TIMEOUT_S,
    )


def _tool_blocks(calls: list[dict]) -> list[dict]:
    blocks = []
    for call in calls:
        fn = call.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            args = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": call.get("id"),
                "name": fn.get("name"),
                "input": args if isinstance(args, dict) else {},
            }
        )

    return blocks


def _assistant_blocks(message: dict) -> list[dict]:
    """Content blocks for an assistant turn; raw blocks win when kept."""
    raw = message.get("_claude_content")
    if raw:
        return raw
    blocks: list[dict] = []
    if message.get("content"):
        blocks.append({"type": "text", "text": message["content"]})

    return blocks + _tool_blocks(message.get("tool_calls") or [])


def _convert_messages(messages: list[dict]) -> list[dict]:
    """Loop messages to Messages-API turns, results merged per turn."""
    out: list[dict] = []
    results: list[dict] = []
    for message in messages:
        role = message.get("role")
        if role == "tool":
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": message.get("tool_call_id"),
                    "content": message.get("content") or "",
                }
            )
            continue
        if role == "user" and results:
            text = {"type": "text", "text": message.get("content") or ""}
            out.append({"role": "user", "content": [*results, text]})
            results = []
            continue
        if results:
            out.append({"role": "user", "content": results})
            results = []
        if role == "assistant":
            out.append(
                {"role": "assistant", "content": _assistant_blocks(message)}
            )
        elif role == "user":
            out.append(
                {"role": "user", "content": message.get("content") or ""}
            )
    if results:
        out.append({"role": "user", "content": results})

    return out


def _convert_tools(tools: list[dict]) -> list[dict]:
    converted = []
    for tool in tools:
        fn = tool.get("function") or {}
        converted.append(
            {
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters")
                or {"type": "object", "properties": {}},
            }
        )

    return converted


def to_messages_request(payload: dict) -> dict:
    """Messages API arguments for a chat-completions payload.

    Tool steps run at low effort and get prompt caching, since the next
    step resends the transcript. Sampling fields are dropped: Haiku 5.5
    rejects them.
    """
    messages = payload["messages"]
    tools = payload.get("tools")
    request: dict = {
        "model": CLAUDE_MODEL,
        "max_tokens": payload["max_tokens"] + THINKING_TOKENS,
        "output_config": {"effort": "low" if tools else "medium"},
    }
    if messages[0].get("role") == "system":
        request["system"] = messages[0].get("content") or ""
        messages = messages[1:]
    request["messages"] = _convert_messages(messages)
    if tools:
        request["tools"] = _convert_tools(tools)
        request["cache_control"] = {"type": "ephemeral"}

    return request


_BLOCK_FIELDS = {
    "text": ("type", "text"),
    "tool_use": ("type", "id", "name", "input"),
    "thinking": ("type", "thinking", "signature"),
    "redacted_thinking": ("type", "data"),
}


def _param_block(block: dict) -> dict:
    """A response block trimmed to the fields a request accepts back."""
    fields = _BLOCK_FIELDS.get(block.get("type") or "")
    if not fields:
        return block

    return {k: block[k] for k in fields if k in block}


def from_messages_response(resp: dict) -> dict:
    """An OpenAI-shaped reply from a Messages-API response dict.

    The message keeps the raw content blocks under `_claude_content` so the
    loop can send thinking blocks back unchanged.
    """
    blocks = [_param_block(b) for b in resp.get("content") or []]
    text = "".join(b.get("text", "") for b in blocks if b["type"] == "text")
    calls = [
        {
            "id": b["id"],
            "type": "function",
            "function": {
                "name": b["name"],
                "arguments": json.dumps(b.get("input") or {}),
            },
        }
        for b in blocks
        if b["type"] == "tool_use"
    ]
    usage = resp.get("usage") or {}
    prompt = (
        int(usage.get("input_tokens") or 0)
        + int(usage.get("cache_read_input_tokens") or 0)
        + int(usage.get("cache_creation_input_tokens") or 0)
    )
    message: dict = {"content": text, "_claude_content": blocks}
    if calls:
        message["tool_calls"] = calls

    return {
        "choices": [
            {
                "message": message,
                "finish_reason": _FINISH.get(
                    resp.get("stop_reason") or "", "stop"
                ),
            }
        ],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": int(usage.get("output_tokens") or 0),
        },
    }


def _error_text(exc: Exception) -> str:
    """A bracketed, key-free message for an SDK failure."""
    import anthropic

    if isinstance(exc, anthropic.AuthenticationError):
        return "[Claude API key rejected (401).]"
    if isinstance(exc, anthropic.RateLimitError):
        return "[Claude API rate limited (429): try again shortly.]"
    if isinstance(exc, anthropic.APIStatusError):
        detail = _scrub(str(getattr(exc, "message", "") or ""))[:300]

        return f"[Claude API error {exc.status_code}: {detail}]"
    if isinstance(exc, anthropic.APITimeoutError):
        return "[Claude API request timed out.]"

    return "[Claude API unreachable.]"


def _refusal_text(resp: dict) -> str:
    details = resp.get("stop_details") or {}
    category = details.get("category") or "unspecified"

    return f"[Claude declined this request ({category}).]"


def send(payload: dict) -> tuple[Any, str | None]:
    """Run one chat-completions payload on Haiku, within the monthly cap.

    Returns:
        (chat-completions-shaped data, None) or (None, bracketed error).
    """
    import anthropic

    if not haiku_on():
        return None, OFF_MESSAGE

    error = setup_error()
    if error:
        return None, error

    request = to_messages_request(payload)
    amount = worst_case_usd(len(json.dumps(request)), request["max_tokens"])
    refusal = _hold(amount)
    if refusal:
        return None, refusal

    cost, usage = 0.0, {}
    try:
        client = _client(api_key() or "", base_url())
        resp = client.messages.create(**request).to_dict()
        usage = resp.get("usage") or {}
        cost = cost_usd(usage)
    except anthropic.APITimeoutError as exc:
        cost = amount * (1 + MAX_RETRIES)  # every try may have been billed
        return None, _error_text(exc)
    except anthropic.APIError as exc:
        return None, _error_text(exc)
    finally:
        _settle(amount, cost, usage)

    if resp.get("stop_reason") == "refusal":
        return None, _refusal_text(resp)
    return from_messages_response(resp), None
