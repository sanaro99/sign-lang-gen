"""Client-side request throttling and retry classification.

Two things the client needs when talking to a metered provider:

1. **RateLimiter** — hold requests to a stated requests-per-minute ceiling. Our run loop is
   strictly sequential, so a simple minimum-interval sleep is sufficient; there is no
   concurrency to coordinate.

2. **is_transient** — decide whether an API error is worth retrying. The original client
   retried *everything* four times, so a permanent failure (exhausted quota, bad key) burned
   four calls and ~30s of backoff before surfacing. Worse, on a metered account those wasted
   retries are themselves billable and can deepen throttling.
"""
from __future__ import annotations

import time
from collections.abc import Callable

# 429s that will never succeed on retry: the account is out of money or the key is invalid.
# Distinct from a throttling 429, which is exactly what backoff is for.
PERMANENT_ERROR_CODES = frozenset({
    "insufficient_quota",
    "invalid_api_key",
    "account_deactivated",
    "billing_hard_limit_reached",
})

# Retry these regardless of code: transport hiccups and provider-side faults.
_TRANSIENT_TYPES = frozenset({
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
    "APIConnectionTimeoutError",
})


def _error_code(exc: BaseException) -> str | None:
    """Pull the provider's error code out of an OpenAI-SDK exception, if present."""
    code = getattr(exc, "code", None)
    if isinstance(code, str):
        return code
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and isinstance(err.get("code"), str):
            return err["code"]
    return None


def is_transient(exc: BaseException) -> bool:
    """True if retrying `exc` could plausibly succeed.

    Classified by exception type name and error code rather than by importing the openai
    exception classes, so this module stays importable without the API dependency (the same
    reason `openai` is imported lazily in client.py).
    """
    name = type(exc).__name__
    if name in _TRANSIENT_TYPES:
        return True
    if name == "RateLimitError":
        # Throttling -> back off and retry. Quota/billing -> permanent, fail fast.
        return _error_code(exc) not in PERMANENT_ERROR_CODES
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status >= 500:
        return True
    return False


class RateLimiter:
    """Enforce a maximum requests-per-minute rate by sleeping between calls.

    `max_rpm=None` or <= 0 disables throttling. `sleep` and `clock` are injectable so tests
    do not spend real time.
    """

    def __init__(
        self,
        max_rpm: float | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_rpm = max_rpm
        self.min_interval = 60.0 / max_rpm if max_rpm and max_rpm > 0 else 0.0
        self._sleep, self._clock = sleep, clock
        self._last_call: float | None = None

    @property
    def enabled(self) -> bool:
        return self.min_interval > 0

    def wait(self) -> float:
        """Block until the next request is allowed. Returns the seconds actually slept."""
        if not self.enabled:
            return 0.0
        now = self._clock()
        if self._last_call is None:
            self._last_call = now
            return 0.0
        elapsed = now - self._last_call
        delay = self.min_interval - elapsed
        if delay > 0:
            self._sleep(delay)
            self._last_call = self._clock()
            return delay
        self._last_call = now
        return 0.0
