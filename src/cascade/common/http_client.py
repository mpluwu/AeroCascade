"""HTTP client for public data sources, implementing the etiquette in chapter 02 section 2.

BTS, IEM and AviationWeather.gov are free services run for everyone, so golden rule 8 asks that we
identify ourselves, cache, send requests one at a time and back off on errors. Putting that in one
client means no ingest module can forget a part of it. Source-specific rules (what a bad IEM body
looks like, how to check a BTS zip) stay with their source and arrive here as validator callbacks.

The sleep function, clock and transport are injectable, so tests run instantly and offline.

One client serves one thread: the pacing state is not locked, and the spec's limits are per thread.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import TracebackType
from typing import Self, TypeVar

import httpx

from cascade.common.config import HttpSettings
from cascade.common.fileio import atomic_write, sha256_file
from cascade.common.logs import get_logger
from cascade.common.timeutils import utc_now

_T = TypeVar("_T")
_ParamValue = str | int | float | bool | None
Params = Mapping[str, _ParamValue | Sequence[_ParamValue]] | list[tuple[str, _ParamValue]]

_CHUNK_BYTES = 1024 * 1024
_NO_CONTENT = 204
_TOO_MANY_REQUESTS = 429
_FIRST_SERVER_ERROR = 500
# First line of a cache entry: this marker, then one line of JSON. An entry without it, from before
# the format existed or damaged, is read as a miss, so it can never be served as a response.
_CACHE_ENTRY_MARKER = b"cascade-http-cache-v1 "

log = get_logger(__name__)


class HttpClientError(Exception):
    """Base of every failure this client reports."""


class HttpStatusError(HttpClientError):
    """The server gave an answer that retrying cannot change.

    The BTS new-month probe catches this and treats ``status_code == 404`` as "not published yet",
    which is a normal outcome rather than a failure.
    """

    def __init__(self, url: str, status_code: int) -> None:
        super().__init__(f"HTTP {status_code} for {url}")
        self.url = url
        self.status_code = status_code


class RetriesExhaustedError(HttpClientError):
    """Every attempt failed in a way that could have been temporary."""

    def __init__(self, url: str, attempts: int, reason: str) -> None:
        super().__init__(f"{url}: gave up after {attempts} attempts; last failure: {reason}")
        self.url = url
        self.attempts = attempts
        self.reason = reason


class UrlQueryConflictError(HttpClientError):
    """A URL that already has a query came with ``params`` too, which would lose the URL's query.

    httpx replaces the query rather than merging, and says nothing, so ``...?format=json`` plus
    ``params={"ids": x}`` would quietly send a different request. Merging here would guess which of
    two values for one name the caller meant, so the caller has to put everything in one place.
    """

    def __init__(self, url: str) -> None:
        super().__init__(f"{url}: pass the query in the URL or in params, not both")
        self.url = url


class ChecksumMismatchError(HttpClientError):
    """A complete download has a different SHA-256 than expected.

    It is not retried. A broken transfer already fails as a transport error, so a complete body with
    the wrong hash means the source content changed (BTS revises files), and downloading it again
    would only fetch the same revision.
    """

    def __init__(self, url: str, expected: str, actual: str) -> None:
        super().__init__(f"{url}: expected sha256 {expected}, got {actual}")
        self.url = url
        self.expected = expected
        self.actual = actual


class _RetryableFailure(Exception):
    """An attempt failed in a way that may pass; ``retry_after_s`` is the server's wish, if any."""

    def __init__(self, reason: str, retry_after_s: float = 0.0) -> None:
        super().__init__(reason)
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class DownloadResult:
    """What a download produced; ``from_cache`` means the existing file was kept with no request."""

    path: Path
    sha256: str
    size_bytes: int
    from_cache: bool


def _retry_after_seconds(response: httpx.Response) -> float:
    """Read ``Retry-After`` as ASCII digits or a GMT HTTP date; anything else counts as absent.

    ``str.isdigit`` alone is too generous: ``float("²")`` raises and ``"٣٠٠"`` reads as 300, so a
    header no server should send would crash a pipeline or set its wait. HTTP dates are always GMT,
    and the check keeps out text the lenient date parser would otherwise accept.
    """
    value = response.headers.get("Retry-After", "").strip()
    if value.isascii() and value.isdigit():
        return float(value)
    if not value.endswith("GMT"):
        return 0.0
    try:
        when: datetime = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return 0.0
    if when.tzinfo is None:  # the parser gives a naive result for a zone it does not recognize
        return 0.0
    remaining: timedelta = when - utc_now()
    return max(remaining.total_seconds(), 0.0)


def _raise_unless_success(response: httpx.Response) -> None:
    """Sort a response into success, worth retrying (429 and 5xx) or final (anything else)."""
    status = response.status_code
    if response.is_success:
        return
    if status == _TOO_MANY_REQUESTS or status >= _FIRST_SERVER_ERROR:
        raise _RetryableFailure(f"HTTP {status}", _retry_after_seconds(response))
    raise HttpStatusError(str(response.url), status)


def _final_url(url: str, params: Params | None) -> httpx.URL:
    """Build the one URL a request goes to; the request and the cache key both use it.

    Handing httpx the URL and ``params`` separately would drop the URL's query as soon as ``params``
    is not ``None``, even when it is empty, and the cache key would still hash what was dropped.
    Empty ``params`` therefore count as none, so ``None`` and ``{}`` are one request.
    """
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as error:
        raise HttpClientError(f"{url!r}: {error}") from error
    if not params:
        return parsed
    if parsed.query:
        raise UrlQueryConflictError(url)
    return httpx.URL(url, params=params)


def _cache_key(url: httpx.URL) -> str:
    """Hash the final URL with sorted query items, so param order and form do not matter.

    ``params`` are already flattened into the URL here, so IEM's repeated ``report_type=3`` and
    ``report_type=4`` are the same request as a mapping, as a list of pairs or written in the URL.
    A fragment is left out because it never reaches the server.
    """
    base = url.copy_with(query=None, fragment=None)
    return hashlib.sha256(
        json.dumps([str(base), sorted(url.params.multi_items())]).encode()
    ).hexdigest()


def _cache_entry(response: httpx.Response) -> bytes:
    """Serialize a response: one marker line with what the body cannot say, then the body.

    The final URL and ``Content-Type`` sit next to the body because ``.url`` and ``.text`` depend on
    them: without its charset, a non-UTF-8 body decodes differently on every run after the first,
    which breaks golden rule 5. One file rather than a sidecar, so ``atomic_write`` covers both and
    a crash cannot pair a body with another response's metadata. ``.content`` is already decoded, so
    ``Content-Encoding`` is deliberately not kept.
    """
    metadata = {
        "status": response.status_code,
        "url": str(response.url),
        "content_type": response.headers.get("Content-Type"),
    }
    return _CACHE_ENTRY_MARKER + json.dumps(metadata).encode() + b"\n" + response.content


def _cached_response(entry: bytes) -> httpx.Response | None:
    """Rebuild the response from a cache entry; ``None`` means the entry cannot be used."""
    if not entry.startswith(_CACHE_ENTRY_MARKER):
        return None
    line, _, body = entry[len(_CACHE_ENTRY_MARKER) :].partition(b"\n")
    try:
        metadata = json.loads(line)
        content_type = metadata["content_type"]
        # Bytes, because httpx encodes a str header as ASCII and a server may send any byte in one.
        headers = {} if content_type is None else {"Content-Type": content_type.encode()}
        request = httpx.Request("GET", metadata["url"])
        return httpx.Response(metadata["status"], headers=headers, content=body, request=request)
    except (ValueError, KeyError, TypeError, AttributeError, httpx.InvalidURL):
        return None


class HttpClient:
    """Polite GET and download with retries, pacing and an on-disk response cache.

    Everything comes from the ``http`` config section except two values that vary by caller:
    ``cache_dir`` must be passed (use ``settings.http_cache_path``), because the section's relative
    path would otherwise resolve against whatever the current directory is. ``min_interval_s`` is
    the source's pace (``http.iem_sleep_s``, ``http.awc_min_interval_s``).
    """

    def __init__(
        self,
        http: HttpSettings,
        *,
        cache_dir: Path,
        min_interval_s: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._max_retries = http.max_retries
        self._backoff_base_s = http.backoff_base_s
        self._retry_after_max_s = http.retry_after_max_s
        self._cache_dir = cache_dir
        self._min_interval_s = min_interval_s
        self._sleep = sleep
        self._clock = clock
        self._last_finished: float | None = None
        # Only the User-Agent is added: never an email address, a token or any other credential.
        self._client = httpx.Client(
            headers={"User-Agent": http.user_agent},
            timeout=http.timeout_s,
            follow_redirects=True,
            transport=transport,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Release the connection pool."""
        self._client.close()

    def get(
        self,
        url: str,
        params: Params | None = None,
        *,
        use_cache: bool = False,
        validate: Callable[[httpx.Response], bool] | None = None,
    ) -> httpx.Response:
        """GET ``url`` with retries; return the response, or the cached one with no request.

        ``validate`` returns False to reject a body, which counts as a failure and is retried: IEM
        reports errors as a 200 whose body starts with ``ERROR``. It also judges a cache hit,
        because an entry may come from a call with no validator or from an older rule: a rejected
        entry is deleted and fetched again. A 204 means "valid request, no data"
        (AviationWeather.gov), so it skips the validator, is returned and is never cached.

        A cached response has the live one's status, final URL and ``Content-Type``, so ``.text``
        and ``.url`` are the same on every run. Other headers are not kept.

        Raises ``UrlQueryConflictError`` if ``url`` has a query and ``params`` are given as well.
        """
        final_url = _final_url(url, params)
        cache_path = self._cache_dir / _cache_key(final_url) if use_cache else None
        if cache_path is not None and cache_path.is_file():
            cached = _cached_response(cache_path.read_bytes())
            if cached is not None:
                if validate is None or validate(cached):
                    return cached
                log.warning("http.cached_body_rejected", url=url)
                cache_path.unlink(missing_ok=True)

        def attempt() -> httpx.Response:
            response = self._client.get(final_url)
            _raise_unless_success(response)
            is_empty = response.status_code == _NO_CONTENT
            if validate is not None and not is_empty and not validate(response):
                raise _RetryableFailure("validator rejected the response body")
            return response

        response = self._with_retries(url, attempt)
        if cache_path is not None and response.status_code != _NO_CONTENT:
            with atomic_write(cache_path) as temp:
                temp.write_bytes(_cache_entry(response))
        return response

    def head(self, url: str, params: Params | None = None) -> httpx.Response:
        """Send a HEAD request with the same retries and pacing as ``get``; never cached.

        BTS answers HEAD with ``ETag``, ``Last-Modified`` and ``Content-Length``, which is enough to
        notice a republished month without downloading 30 MB again. A 404 raises
        ``HttpStatusError``, which the new-month probe reads as "not published yet".
        """
        final_url = _final_url(url, params)

        def attempt() -> httpx.Response:
            response = self._client.head(final_url)
            _raise_unless_success(response)
            return response

        return self._with_retries(url, attempt)

    def download(
        self,
        url: str,
        dest: Path,
        params: Params | None = None,
        expected_sha256: str | None = None,
        validate_file: Callable[[Path], bool] | None = None,
        force: bool = False,
    ) -> DownloadResult:
        """Stream ``url`` to ``dest``, or keep ``dest`` if it already exists and may be reused.

        An existing file is kept only if its checksum matches any ``expected_sha256`` and it passes
        any ``validate_file``; otherwise it is downloaded again ("never re-download existing files"
        only covers good ones). The body goes to a temp file that replaces ``dest`` only after every
        check passed, so a failure leaves no partial file and an older ``dest`` stays untouched.

        ``validate_file`` gets a complete file and returns False to reject it, which is retried for
        a new body. A 204 has no file to keep, so it raises ``HttpStatusError``. Raises
        ``UrlQueryConflictError`` if ``url`` has a query and ``params`` are given as well.

        ``force`` fetches even when the existing file would be reused, for a caller who knows the
        file is complete but out of date (an IEM file of the current year). The old file stays in
        place until the new one has passed every check.
        """
        final_url = _final_url(url, params)
        expected = expected_sha256.lower() if expected_sha256 is not None else None
        if dest.is_file() and not force:
            existing = sha256_file(dest)
            if expected is not None and existing != expected:
                log.warning("http.existing_file_checksum_mismatch", url=url, path=str(dest))
            elif validate_file is not None and not validate_file(dest):
                log.warning("http.existing_file_rejected", url=url, path=str(dest))
            else:
                return DownloadResult(dest, existing, dest.stat().st_size, from_cache=True)

        def attempt() -> DownloadResult:
            with self._client.stream("GET", final_url) as response:
                _raise_unless_success(response)
                if response.status_code == _NO_CONTENT:
                    raise HttpStatusError(url, _NO_CONTENT)
                digest = hashlib.sha256()
                size = 0
                with atomic_write(dest) as temp:
                    with temp.open("wb") as output:
                        for chunk in response.iter_bytes(_CHUNK_BYTES):
                            output.write(chunk)
                            digest.update(chunk)
                            size += len(chunk)
                    if validate_file is not None and not validate_file(temp):
                        raise _RetryableFailure("validator rejected the downloaded file")
                    actual = digest.hexdigest()
                    if expected is not None and actual != expected:
                        raise ChecksumMismatchError(url, expected, actual)
            return DownloadResult(dest, actual, size, from_cache=False)

        return self._with_retries(url, attempt)

    def _pace(self) -> None:
        """Wait until ``min_interval_s`` has passed since the last request finished.

        Measuring from the end of a request satisfies both IEM's "sleep between requests" and
        AviationWeather's "at most once per minute". Cache hits never reach this method, so they
        never wait.
        """
        if self._last_finished is None:
            return
        remaining = self._min_interval_s - (self._clock() - self._last_finished)
        if remaining > 0:
            self._sleep(remaining)

    def _capped(self, url: str, retry_after_s: float) -> float:
        """Limit the wait a server asked for, and say so in the log when it is limited.

        We honor a ``Retry-After`` to be polite, but one bad header must not hang a pipeline for
        days with nothing to show why.
        """
        if retry_after_s <= self._retry_after_max_s:
            return retry_after_s
        log.warning(
            "http.retry_after_capped",
            url=url,
            requested_s=retry_after_s,
            cap_s=self._retry_after_max_s,
        )
        return self._retry_after_max_s

    def _with_retries(self, url: str, attempt: Callable[[], _T]) -> _T:
        """Run ``attempt`` up to ``1 + max_retries`` times, sleeping ``base * 2^n`` in between.

        A ``Retry-After`` larger than the backoff wins, up to ``http.retry_after_max_s``. There is
        no sleep after the last attempt because nothing follows it. Pacing also applies to retries,
        but a backoff that already waited long enough adds nothing on top.

        A bad URL or a redirect to another scheme fails on the first attempt: ``TooManyRedirects``
        and these two are facts about the request, so retrying would only repeat it at a public
        service. They count as transport errors in httpx, so they are caught ahead of that group.
        """
        attempts = 1 + self._max_retries
        reason = ""
        cause: Exception | None = None
        for index in range(attempts):
            self._pace()
            retry_after_s = 0.0
            try:
                return attempt()
            except _RetryableFailure as failure:
                reason, retry_after_s, cause = str(failure), failure.retry_after_s, failure
            except (
                httpx.TooManyRedirects,
                httpx.UnsupportedProtocol,
                httpx.LocalProtocolError,
            ) as error:
                raise HttpClientError(f"{url}: {error}") from error
            except (httpx.TransportError, httpx.DecodingError) as error:
                reason, cause = f"{type(error).__name__}: {error}", error
            finally:
                self._last_finished = self._clock()
            if index + 1 < attempts:
                delay_s = max(self._backoff_base_s * 2**index, self._capped(url, retry_after_s))
                log.warning(
                    "http.retry", url=url, attempt=index + 1, delay_s=delay_s, reason=reason
                )
                self._sleep(delay_s)
        raise RetriesExhaustedError(url, attempts, reason) from cause
