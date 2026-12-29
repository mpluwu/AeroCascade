"""HTTP client: etiquette from chapter 02 section 2, tested offline with no real sleeping."""

import hashlib
import json
import math
from collections.abc import Callable, Iterator
from datetime import timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st
from structlog.testing import capture_logs

from cascade.common.config import HttpSettings
from cascade.common.http_client import (
    ChecksumMismatchError,
    HttpClient,
    HttpClientError,
    HttpStatusError,
    RetriesExhaustedError,
    UrlQueryConflictError,
    _retry_after_seconds,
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
        retry_after_max_s: float = 300,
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
            retry_after_max_s=retry_after_max_s,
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


class CorruptGzipStream(httpx.SyncByteStream):
    """A body that claims gzip and is not, so decoding fails while the client reads it."""

    def __iter__(self) -> Iterator[bytes]:
        yield b"this is not gzip"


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


def test_corrupt_compressed_body_is_retried(harness: Harness) -> None:
    client = harness.client(
        [
            lambda: httpx.Response(
                200, headers={"Content-Encoding": "gzip"}, stream=CorruptGzipStream()
            ),
            httpx.Response(200, content=BODY),
        ]
    )
    assert client.get(URL).content == BODY
    assert harness.sleeps == [5]


@pytest.mark.parametrize(
    "error",
    [
        httpx.UnsupportedProtocol("redirected to ftp://"),
        httpx.LocalProtocolError("illegal header"),
    ],
)
def test_requests_that_can_never_work_fail_at_once(error: Exception, harness: Harness) -> None:
    client = harness.client([error, httpx.Response(200)])
    with pytest.raises(HttpClientError) as caught:
        client.get(URL)
    assert not isinstance(caught.value, RetriesExhaustedError)
    assert caught.value.__cause__ is error
    assert len(harness.requests) == 1
    assert harness.sleeps == []


def real_transport_client(harness: Harness) -> HttpClient:
    """Build a client on httpx's own transport, which is what refuses a URL with no scheme."""
    settings = HttpSettings(
        user_agent=USER_AGENT,
        timeout_s=7,
        max_retries=3,
        backoff_base_s=5,
        retry_after_max_s=300,
        cache_dir=Path("unused-relative-path"),
        iem_sleep_s=1.5,
        awc_min_interval_s=60,
        nas_poll_s=120,
    )
    return HttpClient(settings, cache_dir=harness.cache_dir, sleep=harness.sleep)


@pytest.mark.parametrize("url", ["nonsense", "ftp://data.example.test/file"])
def test_a_url_no_transport_can_send_is_not_retried(url: str, harness: Harness) -> None:
    with real_transport_client(harness) as client, pytest.raises(HttpClientError) as caught:
        client.get(url)
    assert not isinstance(caught.value, RetriesExhaustedError)
    assert harness.sleeps == []


def test_a_url_httpx_cannot_parse_is_a_client_error(harness: Harness) -> None:
    with pytest.raises(HttpClientError):
        harness.client([httpx.Response(200)]).get("http://data.example.test/\x00")
    assert harness.requests == []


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


@pytest.mark.parametrize(
    "value",
    [
        "soon",
        "",
        "-5",
        "+120",
        "inf",
        "nan",
        "1e3",
        "12.5",
        "0x80",
        "Wed, 21 Oct 2015 07:28:00 GMT",  # already in the past
        "Wed, 21 Oct 2099 07:28:00 +0300",  # an HTTP date is always GMT
        "Wed, 21 Oct 2099 07:28:00",  # no zone, so no instant
        "Wed, 21 Oct 2099 07:28:00 XGMT",  # ends right, and the parser gives a naive result
        "32 Oct 2099 07:28:00 GMT",
        "٣٠٠",  # digits to str.isdigit, and 300 to float()
        "²",  # a digit to str.isdigit, while float() raises
    ],
)
def test_unusable_retry_after_falls_back_to_backoff(value: str, harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(429, headers=[("Retry-After", value.encode())]), httpx.Response(200)]
    )
    client.get(URL)
    assert harness.sleeps == [5]


# Plain text rarely reaches the parsers, so half the examples are built from what they look for.
retry_after_text = st.one_of(
    st.text(max_size=40),
    st.lists(
        st.sampled_from(
            [*"0123456789²٣ :,-+", "GMT", "XGMT", "Oct", "Wed", "21", "07:28:00", "2099"]
        ),
        max_size=12,
    ).map("".join),
)


@given(retry_after_text)
def test_no_retry_after_text_can_raise_or_give_a_negative_wait(value: str) -> None:
    response = httpx.Response(429, headers=[("Retry-After", value.encode())])
    wait = _retry_after_seconds(response)
    assert wait >= 0
    assert not math.isnan(wait)


@pytest.mark.parametrize(
    "value",
    ["301", "99999999", "9" * 400],  # the last one is infinity to float()
)
def test_a_longer_retry_after_is_capped_and_logged(value: str, harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(429, headers={"Retry-After": value}), httpx.Response(200)]
    )
    with capture_logs() as logs:
        client.get(URL)
    assert harness.sleeps == [300]
    capped = [line for line in logs if line["event"] == "http.retry_after_capped"]
    assert len(capped) == 1
    assert capped[0]["cap_s"] == 300
    assert capped[0]["requested_s"] > 300
    assert capped[0]["url"] == URL


def test_retry_after_cap_comes_from_the_config(harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(429, headers={"Retry-After": "90"}), httpx.Response(200)],
        retry_after_max_s=60,
    )
    client.get(URL)
    assert harness.sleeps == [60]


def test_retry_after_at_the_cap_is_honored_without_a_log_line(harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(429, headers={"Retry-After": "300"}), httpx.Response(200)]
    )
    with capture_logs() as logs:
        client.get(URL)
    assert harness.sleeps == [300]
    assert [line for line in logs if line["event"] == "http.retry_after_capped"] == []


def test_the_cap_limits_the_server_not_our_own_backoff(harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(429, headers={"Retry-After": "90"}), httpx.Response(200)],
        retry_after_max_s=1,
    )
    client.get(URL)
    assert harness.sleeps == [5]


def test_an_http_date_is_capped_too(harness: Harness) -> None:
    when = utc_now() + timedelta(days=30)
    client = harness.client(
        [
            httpx.Response(429, headers={"Retry-After": format_datetime(when, usegmt=True)}),
            httpx.Response(200),
        ]
    )
    client.get(URL)
    assert harness.sleeps == [300]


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


def test_validator_also_judges_a_cache_hit(harness: Harness) -> None:
    # An entry can come from a debug call with no validator. It must not be served for ever after.
    client = harness.client(
        [
            httpx.Response(200, content=b"ERROR: too many requests"),
            httpx.Response(200, content=BODY),
        ]
    )
    assert client.get(URL, use_cache=True).content == b"ERROR: too many requests"
    with capture_logs() as logs:
        assert client.get(URL, use_cache=True, validate=iem_body_ok).content == BODY
    assert len(harness.requests) == 2
    assert [line["event"] for line in logs] == ["http.cached_body_rejected"]
    # The good body replaced the bad one, so the next call makes no request.
    assert client.get(URL, use_cache=True, validate=iem_body_ok).content == BODY
    assert len(harness.requests) == 2


def test_a_cache_hit_that_passes_the_validator_makes_no_request(harness: Harness) -> None:
    client = harness.client([httpx.Response(200, content=BODY)])
    client.get(URL, use_cache=True, validate=iem_body_ok)
    assert client.get(URL, use_cache=True, validate=iem_body_ok).content == BODY
    assert len(harness.requests) == 1


def test_a_rejected_cache_entry_stays_gone_if_the_refetch_fails(harness: Harness) -> None:
    client = harness.client(
        [httpx.Response(200, content=b"ERROR"), httpx.Response(500)], max_retries=0
    )
    client.get(URL, use_cache=True)
    with pytest.raises(RetriesExhaustedError):
        client.get(URL, use_cache=True, validate=iem_body_ok)
    assert list(harness.cache_dir.iterdir()) == []


def test_download_validator_also_judges_an_existing_file(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(b"ERROR")

    def is_body(path: Path) -> bool:
        return path.read_bytes() == BODY

    client = harness.client([httpx.Response(200, content=BODY)])
    result = client.download(URL, dest, validate_file=is_body)
    assert len(harness.requests) == 1
    assert result.from_cache is False
    assert dest.read_bytes() == BODY


def test_download_keeps_an_existing_file_the_validator_accepts(
    harness: Harness, tmp_path: Path
) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(BODY)
    seen: list[Path] = []

    def accept(path: Path) -> bool:
        seen.append(path)
        return True

    result = harness.client([httpx.Response(500)]).download(URL, dest, validate_file=accept)
    assert harness.requests == []
    assert seen == [dest]
    assert result.from_cache is True


def test_failed_redownload_of_a_rejected_file_keeps_it(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(b"ERROR")

    def reject(_path: Path) -> bool:
        return False

    client = harness.client([httpx.Response(500)], max_retries=0)
    with pytest.raises(RetriesExhaustedError):
        client.download(URL, dest, validate_file=reject)
    assert dest.read_bytes() == b"ERROR"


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


def test_cache_entries_are_named_by_sha256_and_hold_the_exact_body(harness: Harness) -> None:
    response = httpx.Response(200, headers={"Content-Type": "text/csv"}, content=BODY)
    harness.client([response]).get(URL, {"a": 1}, use_cache=True)
    [entry] = list(harness.cache_dir.iterdir())
    assert len(entry.name) == 64
    marker_and_metadata, _, body = entry.read_bytes().partition(b"\n")
    assert body == BODY
    marker, _, metadata = marker_and_metadata.partition(b" ")
    assert marker == b"cascade-http-cache-v1"
    assert json.loads(metadata) == {
        "status": 200,
        "url": f"{URL}?a=1",
        "content_type": "text/csv",
    }


def test_a_body_that_looks_like_a_cache_entry_stays_a_body(harness: Harness) -> None:
    # Only the first line is metadata, so a newline or a marker in the body cannot confuse a read.
    tricky = b"cascade-http-cache-v1 {}\nsecond line\n"
    client = harness.client([httpx.Response(200, content=tricky)])
    client.get(URL, use_cache=True)
    assert client.get(URL, use_cache=True).content == tricky
    assert len(harness.requests) == 1


@pytest.mark.parametrize(
    "old_entry",
    [
        BODY,  # the format before metadata was stored
        b"",
        b"cascade-http-cache-v1 not json\n" + BODY,
        b'cascade-http-cache-v1 {"url": "https://x.test/"}\n' + BODY,
        b'cascade-http-cache-v1 {"status": 200, "url": "https://x.test/", "content_type": 1}\n',
        b'cascade-http-cache-v1 {"status": 200, "url": 7, "content_type": null}\n',
        b"cascade-http-cache-v1 [1, 2]\n" + BODY,
        b"cascade-http-cache-v1 no newline at all",
    ],
)
def test_an_entry_in_another_format_is_a_miss(old_entry: bytes, harness: Harness) -> None:
    client = harness.client([httpx.Response(200, content=BODY)])
    client.get(URL, use_cache=True)
    [entry] = list(harness.cache_dir.iterdir())
    entry.write_bytes(old_entry)
    assert client.get(URL, use_cache=True).content == BODY
    assert len(harness.requests) == 2
    # The fetch replaced the entry with one that can be used.
    assert client.get(URL, use_cache=True).content == BODY
    assert len(harness.requests) == 2


def test_cached_response_decodes_like_the_live_one(harness: Harness) -> None:
    text = "station,name\nLSZH,Zürich\n"
    response = httpx.Response(
        200,
        headers={"Content-Type": "text/csv; charset=iso-8859-1"},
        content=text.encode("iso-8859-1"),
    )
    client = harness.client([response])
    live = client.get(URL, use_cache=True)
    cached = client.get(URL, use_cache=True)
    assert len(harness.requests) == 1
    assert live.text == cached.text == text
    assert live.content == cached.content
    assert cached.encoding == live.encoding
    assert cached.headers["Content-Type"] == live.headers["Content-Type"]


def test_cached_response_reports_the_url_and_status_of_the_live_one(harness: Harness) -> None:
    redirect = httpx.Response(302, headers={"Location": "https://data.example.test/moved?v=2"})
    client = harness.client([redirect, httpx.Response(203, content=BODY)])
    live = client.get(URL, {"a": 1}, use_cache=True)
    cached = client.get(URL, {"a": 1}, use_cache=True)
    assert str(live.url) == "https://data.example.test/moved?v=2"
    assert str(cached.url) == str(live.url)
    assert cached.request.url == live.url
    assert cached.status_code == live.status_code == 203


def test_cached_response_without_a_content_type_decodes_as_utf8(harness: Harness) -> None:
    client = harness.client([httpx.Response(200, content="Zürich".encode())])
    live = client.get(URL, use_cache=True)
    cached = client.get(URL, use_cache=True)
    assert live.text == cached.text == "Zürich"
    assert "Content-Type" not in cached.headers


def test_cached_response_survives_a_content_type_that_is_not_ascii(harness: Harness) -> None:
    # httpx refuses to encode a str header as anything but ASCII, so this must not break a re-read.
    response = httpx.Response(200, headers=[(b"Content-Type", "text/ü".encode())], content=BODY)
    client = harness.client([response])
    live = client.get(URL, use_cache=True)
    cached = client.get(URL, use_cache=True)
    assert cached.headers["Content-Type"] == live.headers["Content-Type"]
    assert len(harness.requests) == 1


# --- URL and params -------------------------------------------------------------------------------


def test_query_in_the_url_and_params_together_raises_on_get(harness: Harness) -> None:
    client = harness.client([httpx.Response(200)])
    with pytest.raises(UrlQueryConflictError) as caught:
        client.get(f"{URL}?format=json", {"ids": "KSFO"})
    assert caught.value.url == f"{URL}?format=json"
    assert harness.requests == []


def test_query_in_the_url_and_params_together_raises_on_download(
    harness: Harness, tmp_path: Path
) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(BODY)  # a conflict is a bug in the call, even when no request was needed
    client = harness.client([httpx.Response(200)])
    with pytest.raises(UrlQueryConflictError):
        client.download(f"{URL}?format=json", dest, params={"ids": "KSFO"})
    assert harness.requests == []


def test_conflict_is_a_client_error(harness: Harness) -> None:
    with pytest.raises(HttpClientError):
        harness.client([httpx.Response(200)]).get(f"{URL}?a=1", {"b": 2})


@pytest.mark.parametrize("empty", [None, {}, []])
def test_empty_params_keep_the_query_of_the_url(empty: object, harness: Harness) -> None:
    harness.client([httpx.Response(200)]).get(f"{URL}?a=1", empty)
    assert harness.requests[0].url == f"{URL}?a=1"


def test_empty_params_on_download_keep_the_query_of_the_url(
    harness: Harness, tmp_path: Path
) -> None:
    client = harness.client([httpx.Response(200, content=BODY)])
    client.download(f"{URL}?a=1", tmp_path / "f", params={})
    assert harness.requests[0].url == f"{URL}?a=1"


def test_none_and_empty_params_are_one_cache_entry(harness: Harness) -> None:
    client = harness.client([httpx.Response(200, content=BODY)])
    client.get(f"{URL}?a=1", use_cache=True)
    client.get(f"{URL}?a=1", {}, use_cache=True)
    client.get(f"{URL}?a=1", [], use_cache=True)
    assert len(harness.requests) == 1
    assert len(list(harness.cache_dir.iterdir())) == 1


def test_cache_key_is_the_final_url_however_it_was_written(harness: Harness) -> None:
    client = harness.client([httpx.Response(200, content=BODY)])
    client.get(f"{URL}?b=2&a=1", use_cache=True)
    client.get(f"{URL}?a=1&b=2", use_cache=True)
    client.get(URL, {"a": 1, "b": 2}, use_cache=True)
    client.get(f"{URL}?a=1&b=2#fragment", use_cache=True)
    assert len(harness.requests) == 1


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


def test_force_fetches_over_a_good_file_and_replaces_it(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(b"older but valid")
    result = harness.client([httpx.Response(200, content=BODY)]).download(URL, dest, force=True)
    assert len(harness.requests) == 1
    assert result.from_cache is False
    assert dest.read_bytes() == BODY


def test_force_keeps_the_old_file_when_the_new_body_fails(harness: Harness, tmp_path: Path) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(b"older but valid")
    client = harness.client([httpx.Response(404)])
    with pytest.raises(HttpStatusError):
        client.download(URL, dest, force=True)
    assert dest.read_bytes() == b"older but valid"


def test_head_returns_the_headers_and_identifies_itself(harness: Harness) -> None:
    response = harness.client([httpx.Response(200, headers={"ETag": '"abc"'})]).head(URL)
    assert response.headers["ETag"] == '"abc"'
    assert harness.requests[0].method == "HEAD"
    assert harness.requests[0].headers["User-Agent"] == USER_AGENT


def test_head_retries_a_server_error_and_reports_not_found(harness: Harness) -> None:
    client = harness.client([httpx.Response(503), httpx.Response(200)])
    assert client.head(URL).status_code == 200
    assert harness.sleeps == [5]
    with pytest.raises(HttpStatusError) as error:
        harness.client([httpx.Response(404)]).head(URL)
    assert error.value.status_code == 404
