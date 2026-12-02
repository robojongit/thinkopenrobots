"""The gateway's second address: `bench` switches to it when a network blocks the first.

The first address is a loopback server that plays a web filter (a block page, a redirect, an
untrusted certificate) or a broken gateway; the second is `fake_gateway.FakeGateway`. Nothing
here reaches the network.
"""

from __future__ import annotations

import json
import socket
import ssl
import struct
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import pytest

import bench.config
from bench import doctor, gateway
from bench.config import load_config
from bench.exitcodes import ExitCode
from bench.tests import test_remote
from bench.tests.scripted_server import ScriptedServer

BLOCK_PAGE = (200, {"Content-Type": "text/html"}, b"<html><h1>Website Filtered</h1></html>")
SWITCHED = "is blocked on this network"
home, fake, run_cli = test_remote.home, test_remote.fake, test_remote.run_cli  # reused


class Filter:
    """The first address behind a web filter: while ``blocked``, every request gets a block page
    (and is recorded); otherwise requests pass on to the gateway behind it."""

    def __init__(self, behind: str) -> None:
        self.blocked = False
        self.seen: list[tuple[str, str, str | None]] = []  # (method, path, Authorization)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                ctype = "application/json"
                if outer.blocked:
                    outer.seen.append((self.command, self.path, self.headers.get("Authorization")))
                    status, ctype, data = 200, "text/html", BLOCK_PAGE[2]
                else:
                    keep = ("Authorization", "Content-Type", "Accept")
                    headers = {k: self.headers[k] for k in keep if self.headers.get(k)}
                    request = urllib.request.Request(
                        behind + self.path, body or None, headers, method=self.command
                    )
                    try:
                        with urllib.request.urlopen(request, timeout=30) as r:
                            status, data = r.status, r.read()
                            ctype = r.headers.get("Content-Type", ctype)
                    except urllib.error.HTTPError as e:
                        status, data = e.code, e.read()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _answer  # noqa: N815

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def netloc(url: str) -> str:
    return urlparse(url).netloc


def built_in(monkeypatch, first: str, second: str) -> None:
    """The built-in gateway at ``first`` with its built-in second address ``second``."""
    monkeypatch.setattr(bench.config, "DEFAULT_GATEWAY_URL", first)
    monkeypatch.setattr(bench.config, "FALLBACK_GATEWAY_URL", second)
    monkeypatch.delenv("INKLING_GATEWAY_FALLBACK_URL", raising=False)


def save_key(home, key: str = "ink_saved") -> None:
    path = home / "config" / "inkling-robo" / "key"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key + "\n")


@pytest.fixture
def blocked(fake, monkeypatch, home):
    """The built-in gateway behind a filter (blocking), its second address the fake gateway."""
    front = Filter(fake.url)
    front.blocked = True
    built_in(monkeypatch, front.url, fake.url)
    yield front
    front.close()


def test_block_page_switches_and_the_key_goes_only_to_the_second_address(
    capsys, home, fake, blocked
):
    line = (
        f"bench: {netloc(blocked.url)} is blocked on this network (HTTP 200 from something that "
        f"is not the gateway); using the second address {netloc(fake.url)} (same server)"
    )
    code, out, err = run_cli(capsys, "login", "--no-wait", "--json")
    assert code == 0, err
    assert err.splitlines()[0] == line and err.count(SWITCHED) == 1
    fake.approve(json.loads(out)["user_code"], "alice")  # stdout is the JSON alone
    code, out, err = run_cli(capsys, "login", "--json")
    assert code == 0 and json.loads(out)["account"] == "alice" and line in err
    key = load_config().read_key()
    for argv in (["submit", "--json"], ["status", "--json"], ["pick", "--json"]):
        code, out, err = run_cli(capsys, *argv)
        assert code == 0, (argv, err)
        json.loads(out)
        assert err.count(SWITCHED) == 1 and line in err
    assert fake.fake.state.auth_seen.count(f"Bearer {key}") >= 3
    # The blocked address got only the unauthenticated health check, once per command.
    assert blocked.seen == [("GET", "/healthz", None)] * 5


def test_untrusted_certificate_switches_without_sending_the_key(capsys, home, fake, monkeypatch):
    error = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify")
    error.verify_message = "unable to get local issuer certificate"
    real_open, seen = gateway._OPENER.open, []

    def intercepted(request, *args, **kw):
        if urlparse(request.full_url).hostname == "api.example.test":
            seen.append(
                (request.get_method(), request.selector, request.get_header("Authorization"))
            )
            raise urllib.error.URLError(error)
        return real_open(request, *args, **kw)

    monkeypatch.setattr(gateway._OPENER, "open", intercepted)
    monkeypatch.setenv("INKLING_GATEWAY_URL", "https://api.example.test")
    monkeypatch.setenv("INKLING_GATEWAY_FALLBACK_URL", fake.url)  # set explicitly: it applies
    save_key(home, "ink_secret")
    code, out, err = run_cli(capsys, "status")
    assert code == ExitCode.NOT_READY and "rejected" not in out  # the fake does not know the key
    assert (
        "bench: api.example.test is blocked on this network (its certificate is not trusted); "
        f"using the second address {netloc(fake.url)} (same server)" in err
    )
    assert seen == [("GET", "/healthz", None)]
    assert fake.fake.state.auth_seen[-1] == "Bearer ink_secret"


def silent_server() -> socket.socket:
    """Accepts connections (through the backlog) and never answers."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(8)
    return sock


@pytest.mark.parametrize("trouble", ["timeout", "5xx"])
def test_a_slow_or_failing_gateway_is_not_a_reason_to_switch(
    capsys, home, fake, monkeypatch, trouble
):
    monkeypatch.setattr(gateway, "PROBE_TIMEOUT_S", 0.3)
    if trouble == "timeout":
        sock = silent_server()
        first = f"http://127.0.0.1:{sock.getsockname()[1]}"
        built_in(monkeypatch, first, fake.url)
        config, health = gateway.choose(load_config())
        sock.close()
        assert health.kind == gateway.TIMEOUT
        assert config.gateway_url == first and not config.blocked_url
        return
    with ScriptedServer([(502, {})]) as broken:
        built_in(monkeypatch, broken.url.removesuffix("/v1"), fake.url)
        save_key(home)
        code, _, err = run_cli(capsys, "status")
        assert code == ExitCode.INFRA and "HTTP 502" in err and SWITCHED not in err
        assert broken.requests == [("GET", "/healthz"), ("GET", "/v1/submissions")]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_connection_refused_switches_only_when_the_second_address_answers(
    capsys, home, fake, monkeypatch
):
    first = f"http://127.0.0.1:{free_port()}"
    built_in(monkeypatch, first, fake.url)
    save_key(home)
    code, _, err = run_cli(capsys, "status")
    assert f"{netloc(first)} is blocked on this network (unreachable: " in err
    assert "Connection refused" in err and code == ExitCode.NOT_READY  # the fake: unknown key
    built_in(monkeypatch, first, f"http://127.0.0.1:{free_port()}")
    code, _, err = run_cli(capsys, "status")
    assert code == ExitCode.INFRA and "gateway unreachable" in err and SWITCHED not in err


def test_connection_reset_switches_to_the_second_address(capsys, home, fake, monkeypatch):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()

        def reset_each():
            while True:
                try:
                    conn, _ = listener.accept()
                except OSError:
                    return
                conn.recv(65536)
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                conn.close()

        threading.Thread(target=reset_each, daemon=True).start()
        first = f"http://127.0.0.1:{listener.getsockname()[1]}"
        built_in(monkeypatch, first, fake.url)
        save_key(home)
        code, _, err = run_cli(capsys, "status")
    assert f"{netloc(first)} is blocked on this network (unreachable: " in err
    assert "reset" in err and code == ExitCode.NOT_READY  # the fake: unknown key


def test_no_switch_when_both_addresses_fail(capsys, home, monkeypatch):
    monkeypatch.setattr(doctor, "check_simulator", lambda: doctor.Check("simulator", "ok", "x"))
    with ScriptedServer([BLOCK_PAGE]) as first, ScriptedServer([BLOCK_PAGE]) as second:
        built_in(monkeypatch, first.url.removesuffix("/v1"), second.url.removesuffix("/v1"))
        code, out, err = run_cli(capsys, "doctor", "--json")
        assert code == ExitCode.NOT_READY and SWITCHED not in err
        check = {c["name"]: c for c in json.loads(out)["checks"]}["model_url"]
        assert check["status"] == "fail"
        assert "the network is blocking or intercepting 127.0.0.1" in check["detail"]
        assert "allow 127.0.0.1 (bench's server), 127.0.0.1 (its second address)" in check["fix"]
        assert "github.com" in check["fix"] and "Do not turn off certificate checks" in check["fix"]
        save_key(home)
        code, _, err = run_cli(capsys, "status")
        assert code != 0 and SWITCHED not in err
        assert ("GET", "/v1/submissions") in first.requests  # today's behaviour: the first one


def test_an_explicit_gateway_url_is_kept_unless_a_second_address_is_set_too(
    capsys, home, fake, blocked, monkeypatch
):
    monkeypatch.setattr(bench.config, "DEFAULT_GATEWAY_URL", "https://api.example.test")
    monkeypatch.setenv("INKLING_GATEWAY_URL", blocked.url)
    assert load_config().fallback_url is None
    code, _, err = run_cli(capsys, "login", "--no-wait")
    assert code != 0 and SWITCHED not in err and blocked.seen == [("POST", "/v1/login/start", None)]
    monkeypatch.setenv("INKLING_GATEWAY_FALLBACK_URL", fake.url)
    code, _, err = run_cli(capsys, "login", "--no-wait")
    assert code == 0 and SWITCHED in err


def test_off_turns_the_second_address_off(capsys, home, fake, blocked, monkeypatch):
    assert load_config().fallback_url == fake.url
    monkeypatch.setenv("INKLING_GATEWAY_FALLBACK_URL", "off")
    assert load_config().fallback_url is None
    code, _, err = run_cli(capsys, "login", "--no-wait")
    assert code != 0 and SWITCHED not in err
    monkeypatch.delenv("INKLING_GATEWAY_FALLBACK_URL", raising=False)
    config_file = home / "settings.json"
    monkeypatch.setenv("INKLING_CONFIG", str(config_file))
    config_file.write_text(json.dumps({"gateway_fallback_url": "off"}))
    assert load_config().fallback_url is None
    other = "https://second.example.test"
    config_file.write_text(json.dumps({"gateway_fallback_url": other + "/"}))
    assert load_config().fallback_url == other
    config_file.write_text(json.dumps({"gateway_fallback_url": "http://second.example.test"}))
    code, _, err = run_cli(capsys, "status")
    assert code == ExitCode.NOT_READY and "INKLING_GATEWAY_FALLBACK_URL" in err


def test_a_pending_login_and_the_saved_key_work_on_either_address(capsys, home, fake, blocked):
    blocked.blocked = False  # start on the first address
    code, out, err = run_cli(capsys, "login", "--no-wait", "--json")
    assert code == 0 and SWITCHED not in err
    user_code = json.loads(out)["user_code"]
    pending = json.loads((home / "config" / "inkling-robo" / "login.json").read_text())
    assert pending["gateway"] == blocked.url
    blocked.blocked = True  # finish on the second: the same login
    fake.approve(user_code, "dana")
    code, out, err = run_cli(capsys, "login")
    assert code == 0 and "logged in as dana" in out and SWITCHED in err
    assert len(fake.fake.state.logins) == 1
    blocked.blocked = False  # the key saved there works on the first address
    code, out, err = run_cli(capsys, "status")
    assert code == 0 and "no submissions yet" in out and SWITCHED not in err
    blocked.blocked = True
    code, out, err = run_cli(capsys, "submit")
    assert code == 0 and SWITCHED in err
    assert all(auth is None for _, _, auth in blocked.seen)


def test_model_urls_follow_the_switch(home, fake, blocked):
    save_key(home, "ink_k")
    config = gateway.choose_gateway(load_config())
    first, second = blocked.url, fake.url
    assert config.gateway_url == second and config.blocked_url == first
    assert config.resolve_model_url() == second + "/v1"
    assert config.resolve_model_url(first + "/v1") == second + "/v1"  # explicit: moved too
    assert config.is_gateway_url(first + "/v1") and config.is_gateway_url(second + "/v1")
    assert config.api_key_for(second + "/v1") == "ink_k"
    assert config.api_key_for(first + "/v1") is None  # never to the blocked address
    assert config.on_second_address(second + "/v1")
    assert config.resolve_model_url("http://localhost:11434/v1") == "http://localhost:11434/v1"


def test_local_training_with_the_shared_model_runs_remotely_on_the_second_address(
    capsys, home, fake, blocked, monkeypatch
):
    monkeypatch.setattr(doctor, "is_native_windows", lambda: False)
    code, out, _ = run_cli(capsys, "login", "--no-wait", "--json")
    fake.approve(json.loads(out)["user_code"], "erin")
    assert run_cli(capsys, "login")[0] == 0
    argv = ["train", "--tasks", "cube_lifting", "--seeds", "1", "--out", "runs/f"]
    code, out, err = run_cli(capsys, *argv, "--model-url", blocked.url + "/v1")
    assert code == 0, err
    assert SWITCHED in err
    assert (
        "bench: the second address cuts model replies longer than 120 s: simulating on the "
        "shared box (--remote)" in err
    )
    assert "1/1 episodes scored" in out
    (job,) = fake.fake.state.jobs
    assert job["kind"] == "train" and list(job["plan"]) == ["cube_lifting"]
    code, _, err = run_cli(capsys, *argv, "--budget-calls", "3")  # as on native Windows
    assert code == ExitCode.USAGE and "cannot be used with --remote" in err


def test_doctor_warns_and_passes_on_the_second_address(capsys, home, fake, blocked, monkeypatch):
    monkeypatch.setattr(doctor, "check_simulator", lambda: doctor.Check("simulator", "ok", "x"))
    monkeypatch.setattr(doctor, "check_uv", lambda: doctor.Check("uv", "ok", "x"))
    code, out, _ = run_cli(capsys, "login", "--no-wait", "--json")
    fake.approve(json.loads(out)["user_code"], "fay")
    assert run_cli(capsys, "login")[0] == 0
    code, out, err = run_cli(capsys, "doctor", "--json")
    assert code == 0 and SWITCHED not in err  # doctor says it in its check, not in a line
    checks = {c["name"]: c for c in json.loads(out)["checks"]}
    model = checks["model_url"]
    assert model["status"] == "warn"
    assert model["detail"] == (
        "127.0.0.1 is blocked on this network (HTTP 200 from something that is not the "
        "gateway); bench uses the second address 127.0.0.1 (same server) by itself; local "
        "training with the shared model runs as --remote there"
    )
    assert "ask your IT team to allow 127.0.0.1 (bench's server)" in model["fix"]
    assert "Do not turn off certificate checks" in model["fix"]
    assert checks["login"]["status"] == "ok" and checks["login"]["detail"] == "logged in as fay"
    blocked.blocked = False  # all well: as before
    code, out, _ = run_cli(capsys, "doctor", "--json")
    model = {c["name"]: c for c in json.loads(out)["checks"]}["model_url"]
    assert code == 0 and model["status"] == "ok" and "reachable" in model["detail"]
    code, text, _ = run_cli(capsys, "doctor")
    assert "[  ok] login: logged in as fay" in text and "[warn]" not in text
