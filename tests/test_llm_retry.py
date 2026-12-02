import pytest

from rag import llm


class Fake429(Exception):
    status_code = 429


def test_parses_compound_retry_after():
    e = Fake429("Please retry in 15h12m40.3s.")
    assert llm._retry_after_seconds(e) == pytest.approx(15 * 3600 + 12 * 60 + 40.3)


def test_parses_retry_after_header():
    class WithHeader(Fake429):
        response = type("Response", (), {"headers": {"retry-after": "23"}})()

    assert llm._retry_after_seconds(WithHeader("rate limit")) == 23.0


def test_long_wait_fails_immediately_without_retrying():
    sleeps = []
    calls = []

    def fn():
        calls.append(1)
        raise Fake429(
            "Quota exceeded for metric: embed_content_free_tier_requests. Please retry in 15h2m0s."
        )

    with pytest.raises(llm.RateLimited) as exc:
        llm._with_retry(fn, tries=6, sleep=lambda s: sleeps.append(s))

    assert len(calls) == 1
    assert sleeps == []
    assert "hours" in str(exc.value)
    assert "EMBED_MODEL" in str(exc.value)


def test_short_wait_retries_then_succeeds():
    sleeps = []
    attempts = []

    def fn():
        attempts.append(1)
        if len(attempts) == 1:
            raise Fake429("Please retry in 1s.")
        return "ok"

    assert llm._with_retry(fn, tries=3, sleep=lambda s: sleeps.append(s)) == "ok"
    assert sleeps == [1.0]


def test_final_rate_limit_keeps_provider_detail():
    def fn():
        raise Fake429("Quota exceeded for metric:embed_requests. Please retry in 1s.")

    with pytest.raises(llm.RateLimited) as exc:
        llm._with_retry(fn, tries=1, sleep=lambda s: None)

    assert "Quota exceeded for metric:embed_requests" in str(exc.value)


def test_per_day_quota_name_stops_immediately():
    class Quota(Exception):
        status_code = 429

    waits = []

    def fn():
        raise Quota("Quota exceeded for metric: EmbedContentRequestsPerDay, limit: 1000")

    import pytest as _pytest
    with _pytest.raises(llm.RateLimited, match="Wait for the reset"):
        llm._with_retry(fn, tries=6, sleep=waits.append)
    assert waits == []
