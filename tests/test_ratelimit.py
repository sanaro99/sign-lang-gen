"""Request throttling and retry classification."""
import pytest

from aslgloss.llm import RateLimiter, is_transient


class FakeClock:
    """Controllable monotonic clock; sleeping advances it, as real sleeping would."""

    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture()
def clock():
    return FakeClock()


def test_disabled_when_no_limit(clock):
    r = RateLimiter(None, sleep=clock.sleep, clock=clock)
    assert not r.enabled
    assert all(r.wait() == 0.0 for _ in range(5))
    assert clock.slept == []


def test_first_call_does_not_wait(clock):
    r = RateLimiter(3, sleep=clock.sleep, clock=clock)
    assert r.wait() == 0.0
    assert clock.slept == []


def test_three_rpm_spaces_calls_twenty_seconds(clock):
    r = RateLimiter(3, sleep=clock.sleep, clock=clock)
    assert r.min_interval == pytest.approx(20.0)
    r.wait()                       # first call, no wait
    assert r.wait() == pytest.approx(20.0)
    assert r.wait() == pytest.approx(20.0)
    assert clock.slept == [20.0, 20.0]


def test_no_wait_when_enough_time_already_passed(clock):
    r = RateLimiter(3, sleep=clock.sleep, clock=clock)
    r.wait()
    clock.now += 45.0              # slow API call, longer than the interval
    assert r.wait() == 0.0
    assert clock.slept == []


# --- retry classification -------------------------------------------------------------

class _Err(Exception):
    """Stand-in for an openai-SDK exception; classification is by type name + code."""

    def __init__(self, name, code=None, status_code=None, body=None):
        self.__class__.__name__ = name
        self.code, self.status_code, self.body = code, status_code, body


@pytest.mark.parametrize("name", ["APIConnectionError", "APITimeoutError", "InternalServerError"])
def test_transport_and_server_faults_retry(name):
    assert is_transient(_Err(name))


def test_throttling_429_retries():
    assert is_transient(_Err("RateLimitError", code="rate_limit_exceeded"))


@pytest.mark.parametrize("code", ["insufficient_quota", "invalid_api_key", "account_deactivated"])
def test_permanent_429s_do_not_retry(code):
    """The exact case that burned four calls on the OpenAI attempt."""
    assert not is_transient(_Err("RateLimitError", code=code))


def test_error_code_read_from_body_when_not_an_attribute():
    exc = _Err("RateLimitError", body={"error": {"code": "insufficient_quota"}})
    assert not is_transient(exc)


def test_5xx_status_retries_even_if_type_unknown():
    assert is_transient(_Err("SomeUnknownError", status_code=503))


@pytest.mark.parametrize("name", ["AuthenticationError", "BadRequestError", "NotFoundError"])
def test_client_errors_do_not_retry(name):
    assert not is_transient(_Err(name, status_code=400))
