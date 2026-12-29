import socket
import urllib.request

import pytest

from implied.app.offline import (OfflineError, guard_installed, install_offline_guard, maybe_install_from_env,
                                 uninstall_offline_guard)


@pytest.fixture
def guard():
    install_offline_guard()
    yield
    uninstall_offline_guard()


def test_guard_blocks_remote_connections(guard):
    with pytest.raises(OfflineError):
        socket.create_connection(("8.8.8.8", 53), timeout=0.5)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(OfflineError):
            s.connect(("1.1.1.1", 443))
    finally:
        s.close()
    with pytest.raises(OfflineError):
        socket.getaddrinfo("gamma-api.polymarket.com", 443)
    with pytest.raises(OSError):  # urllib wraps it, but it never reaches the network
        urllib.request.urlopen("https://gamma-api.polymarket.com/events", timeout=1)


def test_guard_allows_loopback(guard):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    c = socket.create_connection(("127.0.0.1", port), timeout=1)
    c.close()
    srv.close()
    socket.getaddrinfo("localhost", 80)


def test_adapter_http_client_fails_fast_offline(guard):
    from implied.data.sources.base import HttpClient, HttpError

    with pytest.raises((OfflineError, HttpError)):
        HttpClient("https://gamma-api.polymarket.com", retries=0).get("events")


def test_env_switch_and_uninstall(monkeypatch):
    monkeypatch.setenv("IMPLIED_OFFLINE", "0")
    assert not maybe_install_from_env() and not guard_installed()
    monkeypatch.setenv("IMPLIED_OFFLINE", "1")
    assert maybe_install_from_env() and guard_installed()
    uninstall_offline_guard()
    assert not guard_installed()
    assert socket.create_connection.__module__ == "socket"
