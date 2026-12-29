"""``IMPLIED_OFFLINE=1``: make every non-loopback network connection raise.

The demo must run at an event with no reliable Wi-Fi. Rather than trusting every
code path to check a flag, the guard patches :mod:`socket` so that any attempt
to reach a non-local address raises :class:`OfflineError` immediately. Loopback
(``127.0.0.1``, ``::1``, ``localhost``) stays allowed so a local Ollama and the
app's own server keep working.

``install_offline_guard()`` is idempotent; ``uninstall_offline_guard()`` restores
the originals (tests use it). ``maybe_install_from_env()`` is called by the CLI
and the API app factory.
"""

from __future__ import annotations

import ipaddress
import os
import socket

__all__ = ["OfflineError", "install_offline_guard", "uninstall_offline_guard", "offline_enabled",
           "maybe_install_from_env", "guard_installed"]


class OfflineError(ConnectionError):
    """A network call was attempted while IMPLIED_OFFLINE=1."""


_ORIG: dict = {}


def offline_enabled() -> bool:
    return os.environ.get("IMPLIED_OFFLINE", "") not in ("", "0", "false", "False")


def _is_loopback(host) -> bool:
    if host is None:
        return False
    h = str(host).strip("[]").lower()
    if h in ("localhost", "localhost.localdomain", ""):
        return h != ""
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _host_of(address):
    if isinstance(address, tuple) and address:
        return address[0]
    if isinstance(address, (str, bytes)):  # AF_UNIX path: local by definition
        return "localhost"
    return None


def _check(address) -> None:
    host = _host_of(address)
    if not _is_loopback(host):
        raise OfflineError(f"IMPLIED_OFFLINE=1: blocked network connection to {address!r}")


def guard_installed() -> bool:
    return bool(_ORIG)


def install_offline_guard() -> None:
    if _ORIG:
        return
    _ORIG["connect"] = socket.socket.connect
    _ORIG["connect_ex"] = socket.socket.connect_ex
    _ORIG["create_connection"] = socket.create_connection
    _ORIG["getaddrinfo"] = socket.getaddrinfo

    def connect(self, address):
        _check(address)
        return _ORIG["connect"](self, address)

    def connect_ex(self, address):
        _check(address)
        return _ORIG["connect_ex"](self, address)

    def create_connection(address, *a, **kw):
        _check(address)
        return _ORIG["create_connection"](address, *a, **kw)

    def getaddrinfo(host, *a, **kw):
        if not _is_loopback(host) and host is not None:
            raise OfflineError(f"IMPLIED_OFFLINE=1: blocked DNS lookup of {host!r}")
        return _ORIG["getaddrinfo"](host, *a, **kw)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.create_connection = create_connection
    socket.getaddrinfo = getaddrinfo


def uninstall_offline_guard() -> None:
    if not _ORIG:
        return
    socket.socket.connect = _ORIG.pop("connect")
    socket.socket.connect_ex = _ORIG.pop("connect_ex")
    socket.create_connection = _ORIG.pop("create_connection")
    socket.getaddrinfo = _ORIG.pop("getaddrinfo")


def maybe_install_from_env() -> bool:
    if offline_enabled():
        install_offline_guard()
        return True
    return False
