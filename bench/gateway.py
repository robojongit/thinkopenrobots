"""A small client for the competition's gateway API (login, submissions, picks, remote runs).

Requests go only to the configured gateway URL; redirects are never followed, so the key cannot
be carried to another host. Errors arrive as ``{"error": {"code", "message"}}`` and become
`GatewayError`; `cli_error` turns them into the exit codes of `bench.exitcodes`.

`choose_gateway` picks between the gateway's two addresses before any request that sends the key:
the second one only when the first is blocked on this network and the second answers.
"""

from __future__ import annotations

import dataclasses
import json
import socket
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urlparse

from .config import Config
from .exitcodes import CliError, ExitCode
from .infra import retry_after_header, say

TIMEOUT_S = 60.0
PROBE_TIMEOUT_S = 5.0
MAX_JSON_BYTES = 4 * 1024 * 1024
LIMIT_CODES = {
    "quota_exceeded", "already_queued", "window_closed", "not_pickable",
    "model_allowance_used", "chat_allowance_used",
}  # fmt: skip
SETUP_CODES = {"invalid_archive", "unauthorized", "account_disabled"}
INTERCEPTED = "intercepted"
"""The code of a `GatewayError` for a certificate that does not verify: on a public HTTPS host
that means something on the network (a web filter, proxy or antivirus) answers in its place."""
UNREACHABLE, TIMEOUT = "unreachable", "timeout"
"""Codes of a `GatewayError` without an answer: no such host, connection refused or reset (other
network errors are "network_error"), or no answer in time."""
HEALTHY, NOT_GATEWAY, SERVER_ERROR, OTHER = "ok", "not_gateway", "server_error", "other"
SWITCH_ON = (INTERCEPTED, NOT_GATEWAY, UNREACHABLE)
_NO_CONNECTION = (socket.gaierror, ConnectionRefusedError, ConnectionResetError)
"""What `probe` saw at the first address that lets `choose_gateway` try the second."""


class GatewayError(Exception):
    def __init__(
        self, status: int | None, code: str, message: str, retry_after: float | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None  # a 3xx then surfaces as an HTTPError


_OPENER = urllib.request.build_opener(_NoRedirect)


class Gateway:
    def __init__(self, base_url: str, key: str | None = None, timeout: float = TIMEOUT_S) -> None:
        self.base = base_url.rstrip("/")
        self.key = key
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: Any = None,
        data: bytes | None = None,
        params: dict[str, str] | None = None,
        auth: bool = True,
    ):
        url = self.base + path + (f"?{urlencode(params)}" if params else "")
        headers = {"Accept": "application/json", "User-Agent": "bench"}
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        elif data is not None:
            headers["Content-Type"] = "application/gzip"
        if auth:
            if not self.key:
                raise GatewayError(401, "unauthorized", "not logged in: run bench login")
            headers["Authorization"] = f"Bearer {self.key}"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            return _OPENER.open(request, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            raise _error_from(e) from None
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", e)
            if isinstance(reason, ssl.SSLCertVerificationError):
                host = urlparse(self.base).hostname
                raise GatewayError(
                    None,
                    INTERCEPTED,
                    f"the network is blocking or intercepting {host}: the certificate presented "
                    f"for it is not trusted ({reason.verify_message or reason})",
                ) from None
            code = (
                TIMEOUT
                if isinstance(reason, TimeoutError)
                else UNREACHABLE
                if isinstance(reason, _NO_CONNECTION)
                else "network_error"
            )
            raise GatewayError(None, code, f"gateway unreachable: {reason}") from None

    def call(self, method: str, path: str, **kw: Any) -> dict[str, Any]:
        with self._request(method, path, **kw) as response:
            raw = response.read(MAX_JSON_BYTES + 1)
        try:
            data = json.loads(raw)
        except ValueError:
            raise GatewayError(response.status, "bad_answer", "gateway answered non-JSON") from None
        if len(raw) > MAX_JSON_BYTES or not isinstance(data, dict):
            raise GatewayError(response.status, "bad_answer", "gateway answer unusable")
        return data

    def download(self, path: str, dest: Path, max_bytes: int) -> int:
        """Stream a file to ``dest``; refuses more than ``max_bytes``."""
        written = 0
        with self._request("GET", path) as response, dest.open("wb") as out:
            while chunk := response.read(1 << 16):
                written += len(chunk)
                if written > max_bytes:
                    raise GatewayError(None, "too_large", f"download larger than {max_bytes} bytes")
                out.write(chunk)
        return written

    # --- the API -----------------------------------------------------------------------------
    def login_start(self) -> dict[str, Any]:
        return self.call("POST", "/v1/login/start", auth=False)

    def login_poll(self, login_id: str) -> dict[str, Any]:
        return self.call("POST", "/v1/login/poll", body={"login_id": login_id}, auth=False)

    def me(self) -> dict[str, Any]:
        """The account the key belongs to: a cheap authenticated call, it does not wake the
        shared model."""
        return self.call("GET", "/v1/me")

    def submit(self, archive: bytes) -> dict[str, Any]:
        return self.call("POST", "/v1/submissions", data=archive)

    def submissions(self) -> dict[str, Any]:
        return self.call("GET", "/v1/submissions")

    def submission(self, sid: str) -> dict[str, Any]:
        return self.call("GET", f"/v1/submissions/{quote(sid, safe='')}")

    def picks(self) -> dict[str, Any]:
        return self.call("GET", "/v1/picks")

    def pick(self, ids: list[str]) -> dict[str, Any]:
        return self.call("POST", "/v1/picks", body={"ids": ids})

    def train(self, archive: bytes, plan: dict[str, Any]) -> dict[str, Any]:
        """``plan``: ``{task: [seeds]}``, or ``{"version": 2, "seeds": {...}, "video": {task:
        [seeds]}}`` to record some of the episodes."""
        params = {"plan": json.dumps(plan, separators=(",", ":"))}
        return self.call("POST", "/v1/train", data=archive, params=params)

    def train_run(self, tid: str) -> dict[str, Any]:
        return self.call("GET", f"/v1/train/{quote(tid, safe='')}")

    def train_results(self, tid: str, dest: Path, max_bytes: int) -> int:
        return self.download(f"/v1/train/{quote(tid, safe='')}/results", dest, max_bytes)


@dataclass(frozen=True)
class Health:
    """What `probe` saw at one address: ``kind`` is HEALTHY, INTERCEPTED (a certificate that does
    not verify), NOT_GATEWAY (something else answered: a block page, a redirect, other JSON),
    UNREACHABLE (no such host, connection refused or reset), TIMEOUT, SERVER_ERROR (5xx), OTHER."""

    kind: str
    reason: str = ""
    """Short, for one line: why this is not the gateway."""
    message: str = ""
    """The whole error, as other commands say it."""
    status: int | None = None

    @property
    def ok(self) -> bool:
        return self.kind == HEALTHY


def probe(base: str, timeout: float | None = None) -> Health:
    """``GET {base}/healthz`` without the key and without following redirects: only the gateway
    answers it with a JSON object whose ``ok`` is true. It does not wake the shared model."""
    try:
        answer = Gateway(base, timeout=timeout or PROBE_TIMEOUT_S).call(
            "GET", "/healthz", auth=False
        )
    except GatewayError as e:
        if e.code == INTERCEPTED:
            return Health(e.code, "its certificate is not trusted", e.message)
        if e.code in (UNREACHABLE, TIMEOUT, "network_error"):
            kind = OTHER if e.code == "network_error" else e.code
            return Health(kind, e.message.removeprefix("gateway "), e.message)
        if e.status is not None and e.status >= 500:
            return Health(SERVER_ERROR, f"HTTP {e.status}", e.message, e.status)
        # Not the gateway's JSON error shape: a redirect, a block page, an HTML error page.
        if e.status is not None and e.code in ("http_error", "bad_answer"):
            return Health(NOT_GATEWAY, _other_answer(e.status), e.message, e.status)
        return Health(OTHER, e.message, e.message, e.status)
    except OSError as e:  # the answer stopped coming
        if isinstance(e, ConnectionResetError):
            return Health(UNREACHABLE, f"unreachable: {e}", f"gateway unreachable: {e}")
        return Health(TIMEOUT if isinstance(e, TimeoutError) else OTHER, str(e), str(e))
    if answer.get("ok") is not True:
        return Health(NOT_GATEWAY, _other_answer(200), "gateway answer unusable", 200)
    return Health(HEALTHY)


def _other_answer(status: int) -> str:
    return f"HTTP {status} from something that is not the gateway"


def choose(config: Config) -> tuple[Config, Health | None]:
    """The config to use, and what the first address's probe saw (None: not probed). It switches
    to the second address when the first is intercepted, answered by something else, or cannot
    be reached (no such host, connection refused or reset), and only if the second answers as the
    gateway. A timeout or a 5xx is the gateway's own trouble: no switch. Nothing is remembered:
    every command chooses again."""
    if not (config.gateway_url and config.fallback_url) or config.blocked_url:
        return config, None
    first = probe(config.gateway_url)
    if first.kind not in SWITCH_ON or not probe(config.fallback_url).ok:
        return config, first
    switched = dataclasses.replace(
        config,
        gateway_url=config.fallback_url,
        blocked_url=config.gateway_url,
        blocked_reason=first.reason,
    )
    return switched, first


def choose_gateway(config: Config) -> Config:
    """`choose`, saying so in one line on stderr when it switched."""
    config, _ = choose(config)
    if config.blocked_url:
        say(switch_line(config))
    return config


def switch_line(config: Config) -> str:
    first, second = urlparse(config.blocked_url).netloc, urlparse(config.gateway_url).netloc
    return (
        f"bench: {first} is blocked on this network ({config.blocked_reason}); using the second "
        f"address {second} (same server)"
    )


def _error_from(e: urllib.error.HTTPError) -> GatewayError:
    retry = retry_after_header(e.headers.get("Retry-After") if e.headers else None)
    code, message = "http_error", f"gateway answered HTTP {e.code}"
    try:
        err = json.loads(e.read(65536))["error"]
        code, message = str(err["code"]), str(err["message"])
    except (ValueError, KeyError, TypeError, OSError):
        pass
    return GatewayError(e.code, code, message, retry)


def cli_error(e: GatewayError) -> CliError:
    """Exit code for a gateway error: limits and rules -> LIMITED, setup -> NOT_READY,
    unknown ids -> NOT_FOUND, server trouble -> INFRA, a bad request -> USAGE."""
    when = f" (retry after {e.retry_after:.0f}s)" if e.retry_after else ""
    if e.code in LIMIT_CODES:
        return CliError(ExitCode.LIMITED, e.message)
    if e.code in SETUP_CODES or e.status == 401:
        fix = " Run: bench login" if e.status == 401 else ""
        return CliError(ExitCode.NOT_READY, e.message + fix)
    if e.status == 404:
        return CliError(ExitCode.NOT_FOUND, e.message)
    if e.code == "not_configured":
        return CliError(ExitCode.NOT_AVAILABLE, e.message)
    if e.status is None or e.status >= 500 or e.status == 429:
        return CliError(ExitCode.INFRA, e.message + when)
    return CliError(ExitCode.USAGE, e.message)
