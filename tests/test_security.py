import pytest

from rag.config import get_settings
from rag.security import APIKeyAuth, RateLimiter, caller_id, retry_after_header


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_api_key_auth():
    auth = APIKeyAuth(["k1", "k2", ""])
    assert auth.enabled
    assert auth.check("k1") and auth.check("k2")
    assert not auth.check("k3")
    assert not auth.check("")
    assert not auth.check(None)
    assert not APIKeyAuth([]).enabled


def test_rate_limiter_bursts_then_refills():
    clock = _Clock()
    rl = RateLimiter(60, clock=clock)  # 1 token / second, burst 60
    for _ in range(60):
        assert rl.acquire("a") == 0.0
    wait = rl.acquire("a")
    assert wait == pytest.approx(1.0)
    clock.t += 1.0
    assert rl.acquire("a") == 0.0


def test_rate_limiter_disabled_at_zero():
    rl = RateLimiter(0)
    assert not rl.enabled
    assert all(rl.acquire("a") == 0.0 for _ in range(1000))


def test_rate_limiter_bounds_memory():
    clock = _Clock()
    rl = RateLimiter(5, clock=clock, max_tracked=10)
    for i in range(100):
        rl.acquire(f"caller-{i}")
        clock.t += 0.001
    assert len(rl._buckets) <= 10


def test_caller_id_hides_key():
    ident = caller_id("secret-key", "1.2.3.4")
    assert ident.startswith("key:") and "secret" not in ident
    assert caller_id(None, "1.2.3.4") == "ip:1.2.3.4"


def test_retry_after_header_rounds_up():
    assert retry_after_header(0.2) == "1"
    assert retry_after_header(2.1) == "3"


def test_hardening_settings(monkeypatch):
    monkeypatch.setenv("API_KEYS", " a, b ,,")
    monkeypatch.setenv("ALLOW_ANONYMOUS", "yes")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    s = get_settings()
    assert s.api_keys == ("a", "b")
    assert s.allow_anonymous is True
    assert s.rate_limit_per_minute == 0


@pytest.mark.parametrize(
    "name,value",
    [("ALLOW_ANONYMOUS", "maybe"), ("REQUEST_TIMEOUT_S", "0"), ("MAX_REQUEST_BYTES", "-1")],
)
def test_invalid_hardening_settings_raise(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        get_settings()
