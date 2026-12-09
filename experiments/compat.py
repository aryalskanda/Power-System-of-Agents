"""Provider-tolerant chat call: retries rate limits, drops unsupported options.

Works with OpenAI, Google Gemini (free tier, OpenAI-compatible endpoint) and
local Ollama. Free tiers return HTTP 429 when the per-minute or per-day quota is
used up; we wait and retry, so a run can simply be left going (and resumed).
"""
from __future__ import annotations

import random
import threading
import time

PROVIDERS = {
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY",
               "model": "gpt-4o", "judge": "gpt-4.1"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "model": "gemini-2.5-flash", "judge": "gemini-2.5-flash"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None,
               "model": "qwen2.5:7b", "judge": "qwen2.5:7b"},
}

_rate_lock = threading.Lock()
_last_call = [0.0]
MIN_INTERVAL = [0.0]  # seconds between calls, set from --rpm


def _throttle():
    with _rate_lock:
        wait = _last_call[0] + MIN_INTERVAL[0] - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.monotonic()


class ProviderError(RuntimeError):
    """The API could not be used (quota exhausted, network down, bad key/model).

    Unlike a model producing bad output, this says nothing about the regime being
    measured, so the affected run must NOT be recorded: it is redone on resume.
    `kind` is one of "daily_quota", "auth" (key/model problem: needs the user)
    or "unavailable" (network, overload, per-minute limits: just wait).
    """

    def __init__(self, msg: str, kind: str = "unavailable"):
        super().__init__(msg)
        self.kind = kind


def _is_api_error(e: Exception) -> bool:
    try:
        import openai
        return isinstance(e, openai.APIError)
    except ImportError:  # mock runs
        return False


def create(client, max_tries: int = 12, **kwargs):
    """client.chat.completions.create with retries and graceful option dropping."""
    optional = ["seed", "response_format", "temperature"]
    delay = 5.0
    for attempt in range(max_tries):
        _throttle()
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
            status = getattr(e, "status_code", None)
            # network down (e.g. just woke from sleep): retry like a rate limit
            connection = status is None and _is_api_error(e)
            detail = (msg + " " + str(getattr(e, "body", "") or "")).lower()
            if status == 429 and "perday" in detail.replace("_", "").replace(" ", ""):
                # free daily quota used up: retrying before it resets is pointless
                raise ProviderError(msg[:500], kind="daily_quota") from e
            if status == 400 and any(o in kwargs for o in optional):
                # provider rejects an optional parameter: drop one and retry
                for o in optional:
                    if o in kwargs and o in msg.lower():
                        kwargs.pop(o)
                        break
                else:
                    kwargs.pop(next(o for o in optional if o in kwargs))
                continue
            if (connection or status in (429, 500, 502, 503, 504)
                    or "rate" in msg.lower() or "timeout" in msg.lower()):
                sleep = min(delay, 120) + random.random() * 2
                print(f"  provider busy/limited/unreachable ({status}); retrying in {sleep:.0f}s", flush=True)
                time.sleep(sleep)
                delay *= 2
                continue
            if status in (401, 403, 404):  # bad key or model: no point continuing
                raise ProviderError(msg[:500], kind="auth") from e
            raise
    raise ProviderError(f"gave up after repeated rate-limit/connection errors; last: {msg[:300]}. "
                        "Re-run later: the script resumes.")


def pick_gemini_model(client, prefer_lite: bool = False) -> str:
    """Find a working Flash model for this key (model names change often)."""
    import re
    try:
        ids = [m.id.split("/")[-1] for m in client.models.list()]
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Could not list Gemini models with this key: {e}")
    bad = ("image", "tts", "live", "audio", "embed", "transcribe", "translate", "robotics", "omni", "computer")

    def ver(i):
        m = re.match(r"gemini-(\d+(?:\.\d+)?)", i)
        return float(m.group(1)) if m else 0.0

    flash = [i for i in ids if i.startswith("gemini-") and "flash" in i and not any(b in i for b in bad)]
    def rank(i):
        lite = "lite" in i
        return (lite != prefer_lite, "preview" in i or "exp" in i, -ver(i), len(i))
    cands = sorted(flash, key=rank)
    if not cands:
        raise SystemExit(f"No Gemini Flash model available for this key. Models seen: {ids[:30]}")
    for m in cands[:8]:
        try:
            client.chat.completions.create(model=m, messages=[{"role": "user", "content": "Say OK"}])
            print(f"Using Gemini model: {m}")
            return m
        except Exception as e:  # noqa: BLE001
            print(f"  {m} not usable ({str(e)[:120]}); trying next")
    raise SystemExit("None of the Flash models answered. Check the key / quota at https://aistudio.google.com")
