"""samia.runtime.client — thin client library for talking to samia-runtimed.

Layer 1 (Owns / Depends):
    Owns:    SamiaClient class (connect, send, receive, convenience methods)
    Depends: nothing — pure stdlib (socket, json, uuid, threading)

Layer 2 (What / Why):
    What: SamiaClient connects to the daemon's AF_UNIX socket and speaks
          the JSON-line protocol.  Public methods: health(), version(),
          echo(message), shutdown(), call(op, **args).  Auto-reconnect on
          broken socket (single retry, then raise).  Context-manager support.
          Default timeout 30s, configurable.
    Why:  Every consumer of the daemon (MCP server, perception bridge, CLI,
          future BBQ recall path) needs a clean way to call ops.  This is
          the single client implementation they all use.

Wire protocol (matches samia.runtime.ipc):
    Request:  {"op": str, "args": dict, "request_id": str} + newline
    Response: {"request_id": str, "ok": bool, "result": any, "error": str|null} + newline

Design doc: plans/sam_ia_runtime_design.md, section 1.2.
AUD26 Phase 26.1 — foundation.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import uuid
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def _default_sock_path() -> Path:
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        return Path(xdg) / "samia-runtimed.sock"
    return Path("/tmp") / "samia-runtimed.sock"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class SamiaClientError(Exception):
    """Raised when the daemon returns an error response."""


class DaemonNotRunning(SamiaClientError):
    """Raised when the daemon socket is not reachable."""


# ---------------------------------------------------------------------------
# SamiaClient
# ---------------------------------------------------------------------------

DEFAULT_TIMEOUT: float = 30.0


class SamiaClient:
    """Thin client for the STAM/TIDE runtime daemon.

    Parameters
    ----------
    sock_path : Path | None
        Path to the daemon's AF_UNIX socket.  Defaults to
        $XDG_RUNTIME_DIR/samia-runtimed.sock.
    timeout : float
        Socket timeout in seconds (default 30).
    """

    def __init__(
        self,
        sock_path: Path | str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self._sock_path = Path(sock_path) if sock_path else _default_sock_path()
        self._timeout = timeout
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()

    # -- Connection management --------------------------------------------

    # _connect — What: return the cached socket if live, else open+connect a fresh
    #     AF_UNIX stream to the daemon and cache it.
    def _connect(self) -> socket.socket:
        """Connect (or return existing connection)."""
        if self._sock is not None:
            return self._sock
        if not self._sock_path.exists():
            raise DaemonNotRunning(f"daemon socket not found: {self._sock_path}")
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self._timeout)
        try:
            s.connect(str(self._sock_path))
        except (ConnectionRefusedError, OSError) as exc:
            s.close()
            raise DaemonNotRunning(f"cannot connect to daemon: {exc}") from exc
        self._sock = s
        return s
    # _connect — Why: the socket is reused across calls (one connection per client), so
    #     the connect cost is paid once; an absent socket file vs a refused connection are
    #     both surfaced as DaemonNotRunning so callers handle "daemon down" uniformly.

    def _disconnect(self) -> None:
        """Close the socket if open."""
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    # -- Wire helpers -----------------------------------------------------

    @staticmethod
    def _send(sock: socket.socket, request: dict[str, Any]) -> None:
        """Send a JSON-line request (newline-terminated)."""
        data = json.dumps(request, separators=(",", ":")).encode("utf-8") + b"\n"
        sock.sendall(data)

    # _recv — What: accumulate recv chunks until the first newline, then decode that line
    #     as one JSON response object.
    @staticmethod
    def _recv(sock: socket.socket) -> dict[str, Any]:
        """Read one JSON-line response (newline-terminated)."""
        buf = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                raise ConnectionError("daemon closed connection")
            buf += chunk
            if b"\n" in buf:
                line, _ = buf.split(b"\n", 1)
                return json.loads(line.decode("utf-8"))
    # _recv — Why: the wire protocol is newline-framed, so a response can span multiple
    #     recv() reads (or arrive with the next response already buffered after the \n) —
    #     the loop reads until the frame delimiter and an empty chunk means the peer hung up.

    # -- Core RPC ---------------------------------------------------------

    def call(self, op: str, **args: Any) -> Any:
        """Send an op to the daemon and return the result.

        Performs a single auto-reconnect if the socket is broken.
        Raises SamiaClientError on daemon error, DaemonNotRunning if
        the daemon is unreachable.
        """
        request = {
            "op": op,
            "args": args,
            "request_id": uuid.uuid4().hex,
        }

        # SendRecvWithRetry — What: under the lock, send + recv once; on a broken socket
        #     drop the cached connection and retry exactly once before giving up.
        with self._lock:
            for attempt in range(2):
                sock = self._connect()
                try:
                    self._send(sock, request)
                    resp = self._recv(sock)
                    break
                except (ConnectionError, OSError):
                    self._disconnect()
                    if attempt == 1:
                        raise DaemonNotRunning("connection broken after retry")
            else:
                raise DaemonNotRunning("connection broken after retry")
        # SendRecvWithRetry — Why: the cached socket can have been closed by a daemon
        #     restart since the last call, so the single reconnect transparently recovers
        #     from that stale-socket case; the lock serializes calls so concurrent threads
        #     never interleave two requests on one connection (replies would be misrouted).

        # ResponseValidation — What: reject a reply whose request_id doesn't match what we
        #     sent, and convert an ok=false reply into a SamiaClientError.
        if resp.get("request_id") != request["request_id"]:
            raise SamiaClientError(
                f"request_id mismatch: sent {request['request_id']!r}, "
                f"got {resp.get('request_id')!r}"
            )
        if not resp.get("ok"):
            raise SamiaClientError(resp.get("error") or "unknown error")

        return resp.get("result")
        # ResponseValidation — Why: the request_id check is the defense against a desynced
        #     stream handing back a stale/foreign reply, and surfacing the daemon's error
        #     string as an exception keeps the daemon's failure modes from silently passing
        #     through as a None result.

    # -- Convenience methods -----------------------------------------------

    def health(self) -> dict[str, Any]:
        """Return daemon health dict (version, uptime, connected_clients, pid)."""
        return self.call("health")

    def version(self) -> str:
        """Return the daemon's version string."""
        return self.call("version")

    def echo(self, message: str) -> str:
        """Echo a message through the daemon (for testing)."""
        return self.call("echo", message=message)

    def shutdown(self) -> str:
        """Request graceful daemon shutdown."""
        return self.call("shutdown")

    # -- Lifecycle --------------------------------------------------------

    def close(self) -> None:
        """Close the socket connection."""
        self._disconnect()

    def __enter__(self) -> SamiaClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# --------------------------------------------------------------------------
# [Asthenosphere] samia.runtime.client
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      AUD26 Phase 26.1 — runtime client foundation
# Layer:      runtime (long-lived process)
# Role:       thin client library for samia-runtimed — SamiaClient connects to the
#             daemon's AF_UNIX socket, speaks the JSON-line request/response protocol
#             (health/version/echo/shutdown/call), auto-reconnects once on a broken
#             socket, and is the single client every consumer (MCP/perception/CLI)
#             shares.
# Stability:  stable — pure-stdlib socket client; wire protocol matches samia.runtime.ipc.
# ErrorModel: raises DaemonNotRunning when the socket is absent/unreachable and
#             SamiaClientError on a protocol/timeout failure; a broken socket gets ONE
#             reconnect retry before raising.
# Depends:    stdlib only (socket, json, uuid, threading, os, pathlib, typing).
# Exposes:    SamiaClient, SamiaClientError, DaemonNotRunning.
# Lines:      228
# Updated:    2026-06-14
# Status:     active
# --------------------------------------------------------------------------
