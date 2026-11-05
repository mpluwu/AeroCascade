"""HTTP client: etiquette from chapter 02 section 2, tested offline with no real sleeping."""

import hashlib
from collections.abc import Callable, Iterator
from datetime import timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest

from cascade.common.config import HttpSettings
from cascade.common.http_client import (
    ChecksumMismatchError,
    HttpClient,
    HttpClientError,
    HttpStatusError,
    RetriesExhaustedError,
)
from cascade.common.timeutils import utc_now

URL = "https://data.example.test/file"
USER_AGENT = "cascade-test/1.0"
BODY = b"station,valid,tmpf\nSFO,2026-07-15,60\n"


def sha256(data: bytes) -> str:
    """Return the hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


class Harness:
    """A client wired to a scripted server, a recording sleep and a clock the sleep advances."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.requests: list[httpx.Request] = []
        self.sleeps: list[float] = []
        self.now = 1000.0

    def sleep(self, seconds: float) -> None:
        """Record the wait and advance the clock, without waiting."""
        self.sleeps.append(seconds)
        self.now += seconds

    def client(
        self,
        responses: list[httpx.Response | Exception | Callable[[], httpx.Response]],
        *,
        max_retries: int = 3,
        min_interval_s: float = 0.0,
    ) -> HttpClient:
        """Build a client whose server answers from the script, repeating its last entry.

        A streaming response can only be read once, so a repeated one is scripted as a factory.
        """
        script = list(responses)

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            answer = script.pop(0) if len(script) > 1 else script[0]
            if isinstance(answer, Exception):
                raise answer
            return answer if isinstance(answer, httpx.Response) else answer()

        settings = HttpSettings(
            user_agent=USER_AGENT,
            timeout_s=7,
            max_retries=max_retries,
            backoff_base_s=5,
            cache_dir=Path("unused-relative-path"),
            iem_sleep_s=1.5,
            awc_min_interval_s=60,
            nas_poll_s=120,
        )
        return HttpClient(
            settings,
            cache_dir=self.cache_dir,
            min_interval_s=min_interval_s,
            sleep=self.sleep,
            clock=lambda: self.now,
            transport=httpx.MockTransport(handler),
        )


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    """Return a harness whose cache lives in this test's temp directory."""
    return Harness(tmp_path / "cache")


class FailingStream(httpx.SyncByteStream):
    """A body that sends some bytes and then loses the connection."""

    def __iter__(self) -> Iterator[bytes]:
        yield b"partial body"
        raise httpx.ReadError("connection lost mid-stream")


# --- Request identity -----------------------------------------------------------------------------


def test_user_agent_comes_from_config(harness: Harness) -> None:
    harness.client([httpx.Response(200)]).get(URL)
    assert harness.requests[0].headers["User-Agent"] == USER_AGENT


def test_user_agent_on_downloads_too(harness: Harness, tmp_path: Path) -> None:
    harness.client([httpx.Response(200, content=BODY)]).download(URL, tmp_path / "f")
    assert harness.requests[0].headers["User-Agent"] == USER_AGENT


def test_no_identity_or_credentials_are_sent(harness: Harness) -> None:
    harness.client([httpx.Response(200)]).get(URL)
    headers = harness.requests[0].headers
    assert not {"from", "authorization", "cookie", "x-api-key"} & {k.lower() for k in headers}


def test_params_are_sent_including_repeated_keys(harness: Harness) -> None:
    harness.client([httpx.Response(200)]).get(
        URL, {"station": "SFO", "report_type": [3, 4], "format": "onlycomma"}
    )
    assert harness.requests[0].url.params.get_list("report_type") == ["3", "4"]
    assert harness.requests[0].url.params["station"] == "SFO"


def test_timeout_comes_from_config(harness: Harness) -> None:
    harness.client([httpx.Response(200)]).get(URL)
    assert harness.requests[0].extensions["timeout"]["read"] == 7


def test_redirects_are_followed(harness: Harness) -> None:
    redirect = httpx.Response(302, headers={"Location": "https://data.example.test/moved"})
    response = harness.client([redirect, httpx.Response(200, content=BODY)]).get(URL)
    assert response.content == BODY
    assert harness.sleeps == []


def test_redirect_loop_is_a_client_error_without_retries(harness: Harness) -> None:
    redirect = httpx.Response(302, headers={"Location": URL})
    with pytest.raises(HttpClientError):
        harness.client([redirect]).get(URL)
    assert harness.sleeps == []


# --- Retries --------------------------------------------------------------------------------------


def test_backoff_sequence_is_5_10_20(harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(500), httpx.Response(500), httpx.Response(500), httpx.Response(200)]
    )
    assert client.get(URL).status_code == 200
    assert harness.sleeps == [5, 10, 20]
    assert len(harness.requests) == 4


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retried_statuses(status: int, harness: Harness) -> None:
    client = harness.client([httpx.Response(status), httpx.Response(200)])
    assert client.get(URL).status_code == 200
    assert harness.sleeps == [5]


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        httpx.RemoteProtocolError("broken"),
    ],
)
def test_transport_errors_are_retried(error: Exception, harness: Harness) -> None:
    client = harness.client([error, httpx.Response(200)])
    assert client.get(URL).status_code == 200
    assert harness.sleeps == [5]


def test_exhaustion_makes_one_plus_max_retries_attempts(harness: Harness) -> None:
    client = harness.client([httpx.Response(503)], max_retries=3)
    with pytest.raises(RetriesExhaustedError) as caught:
        client.get(URL)
    assert len(harness.requests) == 4
    assert caught.value.attempts == 4
    assert caught.value.url == URL
    assert "HTTP 503" in str(caught.value)
    # Three waits between four attempts: no pointless sleep after the last failure.
    assert harness.sleeps == [5, 10, 20]


def test_zero_retries_means_one_attempt(harness: Harness) -> None:
    client = harness.client([httpx.Response(500)], max_retries=0)
    with pytest.raises(RetriesExhaustedError):
        client.get(URL)
    assert len(harness.requests) == 1
    assert harness.sleeps == []


def test_exhaustion_keeps_the_transport_error_as_cause(harness: Harness) -> None:
    error = httpx.ConnectError("refused")
    with pytest.raises(RetriesExhaustedError) as caught:
        harness.client([error], max_retries=1).get(URL)
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("status", [400, 401, 403, 404, 410])
def test_other_4xx_are_not_retried(status: int, harness: Harness) -> None:
    with pytest.raises(HttpStatusError) as caught:
        harness.client([httpx.Response(status)]).get(URL)
    assert caught.value.status_code == status
    assert caught.value.url == URL
    assert len(harness.requests) == 1
    assert harness.sleeps == []


def test_404_on_download_is_catchable_as_not_published(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "2026_9.zip"
    with pytest.raises(HttpStatusError) as caught:
        harness.client([httpx.Response(404)]).download(URL, dest)
    assert caught.value.status_code == 404
    assert len(harness.requests) == 1
    assert not dest.exists()


# --- Retry-After ----------------------------------------------------------------------------------


def test_retry_after_larger_than_backoff_wins(harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(429, headers={"Retry-After": "120"}), httpx.Response(200)]
    )
    client.get(URL)
    assert harness.sleeps == [120]


def test_retry_after_smaller_than_backoff_is_ignored(harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(503, headers={"Retry-After": "1"}), httpx.Response(200)]
    )
    client.get(URL)
    assert harness.sleeps == [5]


def test_retry_after_as_http_date(harness: Harness) -> None:
    when = utc_now() + timedelta(seconds=100)
    client = harness.client(
        [
            httpx.Response(429, headers={"Retry-After": format_datetime(when, usegmt=True)}),
            httpx.Response(200),
        ]
    )
    client.get(URL)
    assert 90 < harness.sleeps[0] <= 100


@pytest.mark.parametrize("value", ["soon", "", "-5", "inf", "nan", "Wed, 21 Oct 2015 07:28:00 GMT"])
def test_unusable_retry_after_falls_back_to_backoff(value: str, harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(429, headers={"Retry-After": value}), httpx.Response(200)]
    )
    client.get(URL)
    assert harness.sleeps == [5]


# --- Validator ------------------------------------------------------------------------------------


def iem_body_ok(response: httpx.Response) -> bool:
    """Apply IEM's rule from chapter 02: a body that is empty or starts with ERROR is a failure."""
    return bool(response.content) and not response.content.startswith(b"ERROR")


def test_validator_rejection_is_retried(harness: Harness) -> None:
    client = harness.client(
        [
            httpx.Response(200, content=b"ERROR: too many requests"),
            httpx.Response(200, content=b""),
            httpx.Response(200, content=BODY),
        ]
    )
    assert client.get(URL, validate=iem_body_ok).content == BODY
    assert harness.sleeps == [5, 10]


def test_validator_rejection_can_exhaust(harness: Harness) -> None:
    client = harness.client([httpx.Response(200, content=b"ERROR")], max_retries=1)
    with pytest.raises(RetriesExhaustedError, match="validator"):
        client.get(URL, validate=iem_body_ok)


def test_rejected_body_is_never_cached(harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(200, content=b"ERROR"), httpx.Response(200, content=BODY)]
    )
    assert client.get(URL, use_cache=True, validate=iem_body_ok).content == BODY
    assert client.get(URL, use_cache=True, validate=iem_body_ok).content == BODY
    assert len(harness.requests) == 2  # the error body was not served from the cache


# --- 204 ------------------------------------------------------------------------------------------


def test_204_is_returned_without_validation(harness: Harness) -> None:
    def must_not_run(_response: httpx.Response) -> bool:
        raise AssertionError("a 204 must skip the validator")

    response = harness.client([httpx.Response(204)]).get(URL, validate=must_not_run)
    assert response.status_code == 204
    assert harness.sleeps == []


def test_204_is_not_cached(harness: Harness) -> None:
    client = harness.client([httpx.Response(204), httpx.Response(200, content=BODY)])
    assert client.get(URL, use_cache=True).status_code == 204
    assert client.get(URL, use_cache=True).content == BODY
    assert len(harness.requests) == 2


def test_204_on_download_leaves_no_file(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "f"
    with pytest.raises(HttpStatusError):
        harness.client([httpx.Response(204)]).download(URL, dest)
    assert not dest.exists()
    assert list(tmp_path.iterdir()) == []


# --- Cache ----------------------------------------------------------------------------------------


def test_cache_hit_makes_no_request_and_does_not_sleep(harness: Harness) -> None:
    client = harness.client([httpx.Response(200, content=BODY)], min_interval_s=60)
    first = client.get(URL, {"a": 1}, use_cache=True)
    second = client.get(URL, {"a": 1}, use_cache=True)
    assert first.content == second.content == BODY
    assert second.status_code == 200
    assert len(harness.requests) == 1
    assert harness.sleeps == []


def test_cache_is_off_by_default(harness: Harness) -> None:
    client = harness.client([httpx.Response(200, content=BODY)])
    client.get(URL)
    client.get(URL)
    assert len(harness.requests) == 2
    assert not harness.cache_dir.exists()


def test_cache_key_ignores_param_order_and_form(harness: Harness) -> None:
    client = harness.client([httpx.Response(200, content=BODY)])
    client.get(URL, {"a": 1, "b": [2, 3]}, use_cache=True)
    client.get(URL, {"b": [2, 3], "a": 1}, use_cache=True)
    client.get(URL, [("b", 3), ("a", 1), ("b", 2)], use_cache=True)
    assert len(harness.requests) == 1


def test_cache_key_separates_urls_and_param_values(harness: Harness) -> None:
    client = harness.client([httpx.Response(200, content=BODY)])
    client.get(URL, {"a": 1}, use_cache=True)
    client.get(URL, {"a": 2}, use_cache=True)
    client.get(URL + "2", {"a": 1}, use_cache=True)
    client.get(URL, use_cache=True)
    assert len(harness.requests) == 4


def test_cache_survives_a_new_client(harness: Harness) -> None:
    harness.client([httpx.Response(200, content=BODY)]).get(URL, use_cache=True)
    fresh = harness.client([httpx.Response(500)]).get(URL, use_cache=True)
    assert fresh.content == BODY
    assert len(harness.requests) == 1


def test_cache_entries_are_named_by_sha256(harness: Harness) -> None:
    harness.client([httpx.Response(200, content=BODY)]).get(URL, {"a": 1}, use_cache=True)
    [entry] = list(harness.cache_dir.iterdir())
    assert len(entry.name) == 64
    assert entry.read_bytes() == BODY


# --- Pacing ---------------------------------------------------------------------------------------


def test_min_interval_applies_between_network_requests(harness: Harness) -> None:
    client = harness.client([httpx.Response(200)], min_interval_s=1.5)
    client.get(URL)
    assert harness.sleeps == []  # the first request has nothing to wait for
    client.get(URL)
    client.get(URL)
    assert harness.sleeps == [1.5, 1.5]


def test_min_interval_counts_time_already_passed(harness: Harness) -> None:
    client = harness.client([httpx.Response(200)], min_interval_s=60)
    client.get(URL)
    harness.now += 45
    client.get(URL)
    assert harness.sleeps == [15]
    harness.now += 500
    client.get(URL)
    assert harness.sleeps == [15]


def test_backoff_counts_towards_min_interval(harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(500), httpx.Response(500), httpx.Response(200)], min_interval_s=7
    )
    client.get(URL)
    # Backoff 5 is short of 7, so 2 more; backoff 10 already covers it.
    assert harness.sleeps == [5, 2, 10]


def test_min_interval_applies_to_downloads(harness: Harness, tmp_path: Path) -> None:
    client = harness.client([httpx.Response(200, content=BODY)], min_interval_s=1.5)
    client.download(URL, tmp_path / "a")
    client.download(URL, tmp_path / "b")
    assert harness.sleeps == [1.5]


def test_skipped_download_does_not_wait(harness: Harness, tmp_path: Path) -> None:
    client = harness.client([httpx.Response(200, content=BODY)], min_interval_s=60)
    client.download(URL, tmp_path / "a")
    client.download(URL, tmp_path / "a")
    assert harness.sleeps == []


# --- Download -------------------------------------------------------------------------------------


def test_download_writes_the_file_and_reports_it(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "sub" / "dir" / "f.zip"
    result = harness.client([httpx.Response(200, content=BODY)]).download(URL, dest)
    assert dest.read_bytes() == BODY
    assert result.path == dest
    assert result.sha256 == sha256(BODY)
    assert result.size_bytes == len(BODY)
    assert result.from_cache is False


def test_download_sends_params(harness: Harness, tmp_path: Path) -> None:
    client = harness.client([httpx.Response(200, content=BODY)])
    client.download(URL, tmp_path / "f", params={"year": 2026})
    assert harness.requests[0].url.params["year"] == "2026"


def test_mid_stream_failure_leaves_no_partial_file(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "data" / "f.zip"
    client = harness.client([lambda: httpx.Response(200, stream=FailingStream())], max_retries=1)
    with pytest.raises(RetriesExhaustedError, match="ReadError"):
        client.download(URL, dest)
    assert not dest.exists()
    assert list(dest.parent.iterdir()) == []  # no temp file left either


def test_mid_stream_failure_is_retried_and_then_succeeds(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "f.zip"
    client = harness.client(
        [httpx.Response(200, stream=FailingStream()), httpx.Response(200, content=BODY)]
    )
    result = client.download(URL, dest)
    assert dest.read_bytes() == BODY
    assert result.sha256 == sha256(BODY)
    assert result.size_bytes == len(BODY)  # counters restart with the attempt
    assert harness.sleeps == [5]
    assert list(tmp_path.iterdir()) == [dest]


def test_existing_file_without_checksum_is_skipped(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(BODY)
    result = harness.client([httpx.Response(500)]).download(URL, dest)
    assert harness.requests == []
    assert result.from_cache is True
    assert result.sha256 == sha256(BODY)
    assert result.size_bytes == len(BODY)


def test_existing_file_with_matching_checksum_is_skipped(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(BODY)
    client = harness.client([httpx.Response(500)])
    result = client.download(URL, dest, expected_sha256=sha256(BODY).upper())
    assert harness.requests == []
    assert result.from_cache is True


def test_existing_file_with_wrong_checksum_is_downloaded_again(
    harness: Harness, tmp_path: Path
) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(b"corrupted")
    client = harness.client([httpx.Response(200, content=BODY)])
    result = client.download(URL, dest, expected_sha256=sha256(BODY))
    assert len(harness.requests) == 1
    assert dest.read_bytes() == BODY
    assert result.from_cache is False


def test_new_body_with_wrong_checksum_fails_without_retry(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(b"old content")
    expected = sha256(b"something else")
    client = harness.client([httpx.Response(200, content=BODY)])
    with pytest.raises(ChecksumMismatchError) as caught:
        client.download(URL, dest, expected_sha256=expected)
    assert len(harness.requests) == 1
    assert harness.sleeps == []
    assert caught.value.expected == expected
    assert caught.value.actual == sha256(BODY)
    assert dest.read_bytes() == b"old content"
    assert list(tmp_path.iterdir()) == [dest]


def test_file_validator_rejection_is_retried_and_sees_the_whole_file(
    harness: Harness, tmp_path: Path
) -> None:
    seen: list[bytes] = []

    def complete(path: Path) -> bool:
        seen.append(path.read_bytes())
        return path.read_bytes() == BODY

    dest = tmp_path / "f"
    client = harness.client(
        [httpx.Response(200, content=b"ERROR"), httpx.Response(200, content=BODY)]
    )
    assert client.download(URL, dest, validate_file=complete).sha256 == sha256(BODY)
    assert seen == [b"ERROR", BODY]
    assert harness.sleeps == [5]
    assert list(tmp_path.iterdir()) == [dest]


def test_file_validator_exhaustion_leaves_nothing(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "f"

    def reject(_path: Path) -> bool:
        return False

    client = harness.client([httpx.Response(200, content=b"ERROR")], max_retries=1)
    with pytest.raises(RetriesExhaustedError, match="validator"):
        client.download(URL, dest, validate_file=reject)
    assert list(tmp_path.iterdir()) == []


def test_failed_redownload_keeps_the_existing_file(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(b"old content")
    client = harness.client([httpx.Response(500)], max_retries=1)
    with pytest.raises(RetriesExhaustedError):
        client.download(URL, dest, expected_sha256=sha256(BODY))
    assert dest.read_bytes() == b"old content"


def test_retried_download_status_uses_backoff(harness: Harness, tmp_path: Path) -> None:
    client = harness.client(
        [httpx.Response(429, headers={"Retry-After": "30"}), httpx.Response(200, content=BODY)]
    )
    client.download(URL, tmp_path / "f")
    assert harness.sleeps == [30]


# --- Lifecycle ------------------------------------------------------------------------------------


def test_context_manager_closes_the_client(harness: Harness) -> None:
    with harness.client([httpx.Response(200)]) as client:
        client.get(URL)
    with pytest.raises(RuntimeError):
        client.get(URL)
