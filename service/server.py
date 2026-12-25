"""One world, served over HTTP, ticking whether or not anybody is looking (#36, §3.1 stage 2).

**The world advances in exactly one place: the ticker thread, running #32's `CatchUp`.** There is
no advance endpoint and no second loop. Watching shortens the wake interval and changes nothing
else, which is gate 2 on #35 as the owner decided it.

**One lock, held per call and per catch-up chunk, never across a whole catch-up.** A request
arriving mid-catch-up waits at most one chunk and then reads a world sitting at a tick boundary,
which is the only place a world may be read (§2.3). Holding the lock across a long absence's
catch-up would freeze the protocol for minutes.

**What "watched" means here is an open event stream.** Every request also counts as the player
looking, so a phone widget polling once a day resets the absence clock without holding anything
open. That matters because the absence clock is what decays the schedule (§2.4).

**A watching player may pause and fast-forward, and leaving undoes it** (#307, #292's decision 8).
`POST /pace` records a rate change on the world's `Timeline`, refused unless a stream is open. When
the last stream closes, the rate returns to the world's own at that moment, so a world paused and
forgotten keeps running. Each change is handed to `keep` before it takes effect, so the state
directory never holds a timeline older than the one the world is running under.

Standard library only, by the owner's decision on #36: `ThreadingHTTPServer` is enough for one
user and one world, and replacing it later sits behind the protocol where no client can see it.

**The game client is served from here too** (#292, decision 5; #306): a path that is not an API
route is a file of the built client, so one process and one origin serve the whole game and no
route needs a CORS policy.

**Only the world's own pages may use the API** (#335, option A). Sending no CORS headers stops
another site *reading* a response. It does not stop that site *sending* a request, and a browser
sends a `text/plain` POST cross-site without asking first. A name rebound to this machine is
same-origin with it, so CORS does not stop it reading either. So:

- a request must name this server in `Host`: a loopback name, or the address it is bound to;
- an API request must not come from another site, as `Origin` or `Sec-Fetch-Site` say;
- a POST must be `application/json`, which a browser will not send cross-site without asking.

The client's own files answer any site, so a link can open the game. Each request is bounded too:
its body, how long its connection may sit silent, and how many streams may be open.
"""

from __future__ import annotations

import contextlib
import json
import math
import queue
import re
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import unquote, urlsplit

import api
from api import wire
from scheduler import CatchUp, Progress, Timeline, WakeSchedule

# How often an idle stream sends a comment line. Writing is the only way a server learns that a
# client has gone, so without it a closed viewer would count as watching until the next wake.
_KEEPALIVE_SECONDS = 15.0

# How long one read or write on a connection may wait before the connection is dropped. On
# loopback nothing a client does honestly takes a measurable fraction of it. A stream writes every
# `_KEEPALIVE_SECONDS`, so this ends a stream whose client stopped reading; an idle keep-alive
# connection is closed after it, and a browser opens a new one.
_SOCKET_TIMEOUT_SECONDS = 30.0

# The largest request body read. The largest request is a fence or a name, a few hundred bytes.
_LARGEST_REQUEST_BYTES = 64 * 1024

# Progress events a stream holds for a client that has not read them yet. A client keeping up holds
# one. Past this the oldest is dropped: each carries the whole status, so the newest supersedes it.
_STREAM_BACKLOG = 32

# Streams open at once. A player has the game in a tab or two, and perhaps the viewer. A closed tab's
# stream lingers until its next write, at most `_KEEPALIVE_SECONDS`, so this leaves room for reloads.
_MOST_STREAMS = 16

# Names that reach this machine whatever DNS says, so no rebinding can produce them.
_LOOPBACK_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})

# What `Sec-Fetch-Site` says for a request a page of this origin made, or the player typed.
_OWN_SITE = frozenset({"same-origin", "none"})

# What the built client is made of, and what each is served as. A table rather than `mimetypes`,
# because on Windows `mimetypes` reads the registry, which commonly maps `.js` to `text/plain`, and
# a browser refuses to run a module served as text. An extension not listed is not served: the
# build emits nothing else, and anything else in the directory was not put there by it.
_CLIENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".json": "application/json",
    ".map": "application/json",
}


class Service:
    """A `Session`, the lock around it, and the ticker that keeps it caught up.

    timeline: the world's anchor and its rate changes so far (#307). It should be at the world's
        own rate, since nobody is watching a service that has not started.
    clock: seconds on the wall clock the anchor was taken on. This is the one place in the
        repository that reads one for the simulation's sake, and it only decides how many ticks
        are owed (§2.1). Passed in so tests can say what time it is.
    chunk: ticks per catch-up chunk. Batching never changes outcomes (#32), so this decides only
        how long a request may wait for the lock and how often the stream reports.
    fastest_ticks_per_second: the most a watching player may set the rate to (`Pacing`).
    keep: called with every new timeline before it takes effect, to record it (`service.state`).
    """

    def __init__(
        self,
        session: api.Session,
        timeline: Timeline,
        schedule: WakeSchedule,
        clock: Callable[[], float],
        chunk: int,
        *,
        fastest_ticks_per_second: float,
        keep: Callable[[Timeline], None],
    ) -> None:
        self.session = session
        self.schedule = schedule
        self.clock = clock
        self.fastest_ticks_per_second = fastest_ticks_per_second
        self.lock = threading.Lock()
        self._timeline = timeline
        self._keep = keep
        self._catchup = CatchUp(_Locked(session, self.lock), self, chunk)
        self._watchers: list[queue.Queue[Optional[Progress]]] = []
        # Guards the audience and the timeline together, because whether anyone is watching is
        # what decides whether a rate may be set: a request that saw a watcher must not land after
        # that watcher's leaving has already restored the world's own rate.
        self._watchers_lock = threading.Lock()
        self.last_seen = clock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._ticker: Optional[threading.Thread] = None
        self._failed = False

    # -- ticking ------------------------------------------------------------------------------

    @property
    def watched(self) -> bool:
        with self._watchers_lock:
            return bool(self._watchers)

    @property
    def timeline(self) -> Timeline:
        return self._timeline

    def due(self, now: float) -> int:
        """The tick due at `now`, from the timeline as it stands: what `CatchUp` reckons by."""
        return self._timeline.due(now)

    def next_interval(self) -> float:
        """Seconds until the next wake, as the schedule says for the world's current audience."""
        return self.schedule.interval(watched=self.watched, away=self.clock() - self.last_seen)

    def wake(self, now: float) -> int:
        """Pay what the world owes at `now`, announcing every chunk. Returns the ticks run.

        Stops at the next chunk boundary once `stop()` is called, so a shutdown during a long
        catch-up waits for one chunk rather than for the whole absence.

        **A tick that raises stops the world** (#333), and the session latches it (`Session.advance`).
        The traceback goes to stderr, the one record of what raised until #54 gives the service a
        log, and every watcher hears a last progress whose status says why. That progress's `owed`
        is what this run paid, since a stopped world will pay nothing more. Without this the
        ticker thread ended silently while every route went on answering 200.
        """
        done = 0
        try:
            for progress in self._catchup.run(now):
                done = progress.done
                self._announce(progress)
                if self._stop.is_set():
                    break
        except Exception:
            traceback.print_exc()
            self._failed = True
            with self.lock:
                status = self.session.status()
            self._announce(Progress(done=done, owed=done, status=status))
        return done

    @property
    def failed(self) -> bool:
        """Whether a tick has raised, which stops the ticker for good: see `wake`."""
        return self._failed

    def start(self) -> None:
        """Start the ticker. Its first wake is immediate, so a restarted service pays its
        downtime before it waits for anything."""
        self._ticker = threading.Thread(target=self._tick_forever, name="ticker", daemon=True)
        self._ticker.start()

    def stop(self) -> None:
        """Stop the ticker at the next chunk boundary and wait for it, then end every stream.

        Ending the streams is everyone leaving, so the world's own rate is restored here rather
        than whenever each stream's thread gets round to detaching: the snapshot saved after a stop
        must sit beside a timeline that is already back at the world's own rate.
        """
        self._stop.set()
        self._wake.set()
        if self._ticker is not None:
            self._ticker.join()
        with self._watchers_lock:
            self._retime(self._timeline.at_own_rate(self.clock()))
            for watcher in self._watchers:
                _offer(watcher, None)

    def _tick_forever(self) -> None:
        while not self._stop.is_set():
            self.wake(self.clock())
            # Not retried after a failure: the same state raises again, printing the same
            # traceback every wake for as long as the process runs.
            if self._failed:
                return
            self._wake.wait(timeout=self.next_interval())
            self._wake.clear()

    # -- watching -----------------------------------------------------------------------------

    def attach(self) -> queue.Queue[Optional[Progress]]:
        """Open a stream. Wakes the ticker, so the short interval applies from now rather than
        from whenever the long one would have ended.

        Raises `api.Refused` when `_MOST_STREAMS` are already open.
        """
        watcher: queue.Queue[Optional[Progress]] = queue.Queue(maxsize=_STREAM_BACKLOG)
        with self._watchers_lock:
            if len(self._watchers) >= _MOST_STREAMS:
                raise api.Refused(f"{_MOST_STREAMS} streams are already open; close one first")
            self._watchers.append(watcher)
        self.seen()
        self._wake.set()
        return watcher

    def detach(self, watcher: queue.Queue[Optional[Progress]]) -> None:
        """Close a stream. The last one closing is when the absence clock starts, and when a pause
        or fast-forward ends: the world's own rate resumes at that moment (#307)."""
        with self._watchers_lock:
            if watcher in self._watchers:
                self._watchers.remove(watcher)
            if not self._watchers:
                self._retime(self._timeline.at_own_rate(self.clock()))
        self.seen()

    def seen(self) -> None:
        self.last_seen = self.clock()

    # -- pace ---------------------------------------------------------------------------------

    def pace(self) -> api.Pace:
        timeline = self._timeline
        return api.Pace(
            ticks_per_second=timeline.ticks_per_second,
            own_ticks_per_second=timeline.own_ticks_per_second,
            fastest_ticks_per_second=self.fastest_ticks_per_second,
        )

    def set_pace(self, ticks_per_second: float) -> api.Pace:
        """Run the world at `ticks_per_second` from now, for as long as somebody watches.

        Raises `ValueError` for a rate that is not one, and `api.Refused` for one the world will
        not run at: past the fastest it sustains, or asked with nobody watching, since a pause
        that outlived the player would let them switch off the world running while they are away.
        """
        if not (math.isfinite(ticks_per_second) and ticks_per_second >= 0):
            raise ValueError(f"a rate is zero or a positive number of ticks, got {ticks_per_second}")
        if ticks_per_second > self.fastest_ticks_per_second:
            raise api.Refused(
                f"{ticks_per_second} ticks a second is past the fastest this world sustains "
                f"({self.fastest_ticks_per_second})"
            )
        with self._watchers_lock:
            if not self._watchers:
                raise api.Refused(
                    "only a watching player can change the pace: open the event stream first"
                )
            self._retime(self._timeline.at_rate(self.clock(), ticks_per_second))
        # A resume or a fast-forward should not wait out the interval the ticker is already in.
        self._wake.set()
        return self.pace()

    def _retime(self, timeline: Timeline) -> None:
        """Adopt `timeline`, recording it first. The caller holds `_watchers_lock`."""
        if timeline is self._timeline:
            return
        self._keep(timeline)
        self._timeline = timeline

    def _announce(self, progress: Progress) -> None:
        with self._watchers_lock:
            for watcher in self._watchers:
                _offer(watcher, progress)

    # -- serving ------------------------------------------------------------------------------

    def http_server(
        self, host: str, port: int, client: Optional[Path] = None
    ) -> ThreadingHTTPServer:
        """An HTTP server for this service. `port=0` picks a free one (`server.server_port`).

        client: the built game client's directory (`clients/web/dist`), served at `/` for every
            path that is not an API route. None serves the API alone, and `/` says so.
        """
        service = self

        class Handler(_Handler):
            pass

        Handler.service = service
        Handler.client = client.resolve() if client is not None else None
        Handler.names = _LOOPBACK_NAMES | {host.lower()}
        server = ThreadingHTTPServer((host, port), Handler)
        server.daemon_threads = True
        return server


def _name_in(host: str) -> str:
    """The name a `Host` header gives, lowercased and without its port: `[::1]:80` is `::1`."""
    if host.startswith("["):
        return host[1:].partition("]")[0].lower()
    name, colon, _port = host.rpartition(":")
    return (name if colon else host).lower()


def _offer(watcher: queue.Queue[Optional[Progress]], item: Optional[Progress]) -> None:
    """Queue `item` on a stream without waiting, dropping the oldest if the stream is full.

    Never blocks, because the caller holds `_watchers_lock`, and a stream's thread takes that lock
    to detach: waiting on it for room would wait forever. The caller holding the lock also makes it
    the only one putting, so the loop ends as soon as one item has been dropped.
    """
    while True:
        try:
            watcher.put_nowait(item)
            return
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                watcher.get_nowait()


class _Locked:
    """`Session`'s two catch-up calls, each under the service's lock: what `CatchUp` drives."""

    def __init__(self, session: api.Session, lock: threading.Lock) -> None:
        self._session = session
        self._lock = lock

    def advance(self, ticks: int) -> api.Status:
        with self._lock:
            return self._session.advance(ticks)

    def status(self) -> api.Status:
        with self._lock:
            return self._session.status()


# Read routes: a path, and the `Session` call that answers it. One table, consulted by the
# handler, so a route cannot exist without a call behind it or the other way round.
_READS: tuple[tuple[re.Pattern[str], Callable[..., object]], ...] = (
    (re.compile(r"^/world$"), lambda s: s.describe()),
    (re.compile(r"^/status$"), lambda s: s.status()),
    (re.compile(r"^/terrain$"), lambda s: s.terrain()),
    (re.compile(r"^/frame$"), lambda s: s.frame()),
    (re.compile(r"^/barriers$"), lambda s: s.barriers()),
    (re.compile(r"^/history$"), lambda s: s.history()),
    (re.compile(r"^/ledger$"), lambda s: s.ledger()),
    (re.compile(r"^/species$"), lambda s: s.species()),
    (re.compile(r"^/traits$"), lambda s: s.traits()),
    (re.compile(r"^/clusters$"), lambda s: s.clusters()),
    (re.compile(r"^/scenario$"), lambda s: s.scenario()),
    (re.compile(r"^/condition/([^/]+)$"), lambda s, mode: s.condition(mode)),
    (re.compile(r"^/field/([^/]+)$"), lambda s, layer: s.field(layer)),
    (re.compile(r"^/entity/(-?\d+)$"), lambda s, entity: s.inspect(int(entity))),
)

_WRITES: dict[str, Callable[[api.Session, Any], object]] = {
    "/quote": lambda s, request: s.quote(request),
    "/request": lambda s, request: s.request(request),
    "/name": lambda s, request: s.name(request),
}


class _Handler(BaseHTTPRequestHandler):
    service: Service
    client: Optional[Path] = None
    # The names this server answers to in `Host`: the loopback names and the address it is bound to.
    names: frozenset[str] = _LOOPBACK_NAMES
    protocol_version = "HTTP/1.1"
    # Read by `StreamRequestHandler.setup`, which sets it on the socket. `handle_one_request`
    # catches the timeout, wherever in a request it lands, and closes the connection.
    timeout = _SOCKET_TIMEOUT_SECONDS

    def do_GET(self) -> None:  # noqa: N802 - the name http.server dispatches on
        answer = self._read_route()
        if answer is None:
            if self._admitted(api=False):
                self._serve_client()
        elif self._admitted(api=True):
            answer()

    def _read_route(self) -> Optional[Callable[[], None]]:
        """What answers a GET of this path, or None for a file of the client."""
        if self.path == "/events":
            return self._stream
        if self.path == "/pace":
            return lambda: self._answer(self.service.pace, world=False)
        for pattern, call in _READS:
            match = pattern.match(self.path)
            if match:
                args = [unquote(group) for group in match.groups()]
                return lambda: self._answer(lambda: call(self.service.session, *args))
        return None

    def _admitted(self, *, api: bool) -> bool:
        """Whether to answer this request at all. If not, it is answered with 403 here.

        `Host` must be a name this server answers to, or a page at a name rebound to this machine
        is same-origin with it. An API request must also not come from another site. `Origin` must
        be this server's own, as `Host` names it, which is also what a page behind the client's
        development proxy sends (Vite forwards `Host` unchanged). `Sec-Fetch-Site` must say the
        same origin or none. `same-site` is refused, because every port on a machine is one site.

        An admitted request counts as the player looking. A refused one is no player's.
        """
        host = self.headers.get("Host", "")
        if _name_in(host) not in self.names:
            return self._refuse(f"this server does not answer to the name {host!r}")
        if api:
            origin = self.headers.get("Origin")
            if origin is not None and urlsplit(origin).netloc.lower() != host.lower():
                return self._refuse(f"the world answers only its own pages, not {origin}")
            site = self.headers.get("Sec-Fetch-Site")
            if site is not None and site not in _OWN_SITE:
                return self._refuse(f"the world answers only its own pages, not a {site} request")
        self.service.seen()
        return True

    def _refuse(self, reason: str) -> bool:
        self._reject(403, "PermissionError", reason)
        return False

    def _serve_client(self) -> None:
        """A file of the built client, or 404. `/` is its `index.html`.

        The path is resolved and must stay inside the client's directory, so `/../world.json`
        cannot read the state directory or anything else on a machine serving a public
        repository's code.
        """
        if self.client is None:
            self._error(404, "LookupError", f"no such route: {self.path}; the game client is not served")
            return
        relative = unquote(self.path.split("?", 1)[0]).lstrip("/") or "index.html"
        target = (self.client / relative).resolve()
        kind = _CLIENT_TYPES.get(target.suffix)
        if not target.is_relative_to(self.client) or kind is None or not target.is_file():
            self._error(404, "LookupError", f"no such route: {self.path}")
            return
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if not self._admitted(api=True):
            return
        call = _WRITES.get(self.path)
        if call is None and self.path != "/pace":
            self._reject(404, "LookupError", f"no such route: {self.path}")
            return
        body = self._body()
        if body is None:
            return
        try:
            request = wire.loads(body)
        except (ValueError, KeyError, TypeError) as bad:
            self._error(400, "ValueError", f"not a request: {bad}")
            return
        if call is None:
            self._answer(lambda: self._set_pace(request), world=False)
            return
        self._answer(lambda: call(self.service.session, request))

    def _body(self) -> Optional[bytes]:
        """The request's body, or None once it has been refused.

        JSON is required because it is what a browser will not send to another site without
        asking it first, and this server never says yes. A length is required, and must be
        digits, since `int` would also take `-1`, `+10` and `1_0`. A length past
        `_LARGEST_REQUEST_BYTES` is refused before anything is read.
        """
        if self.headers.get_content_type() != "application/json":
            self._reject(415, "ValueError", "a request is application/json")
            return None
        length = self.headers.get("Content-Length")
        if length is None:
            self._reject(411, "ValueError", "a request says its Content-Length")
            return None
        if not (length.isascii() and length.isdigit()):
            self._reject(400, "ValueError", f"not a length: {length!r}")
            return None
        if int(length) > _LARGEST_REQUEST_BYTES:
            self._reject(413, "ValueError", f"a request of {length} bytes is too large")
            return None
        return self.rfile.read(int(length))

    def _readable_length(self) -> Optional[int]:
        """This request's body length, if the body may be read: declared in digits, and within
        `_LARGEST_REQUEST_BYTES`. None if the length is missing, malformed or too large."""
        length = self.headers.get("Content-Length")
        if length is None or not (length.isascii() and length.isdigit()):
            return None
        return int(length) if int(length) <= _LARGEST_REQUEST_BYTES else None

    def _reject(self, code: int, kind: str, message: str) -> None:
        """Answer with an error before the request has been read, reading its body first if it
        may be read (#351).

        Closing a socket with a body still unread resets the connection, and the reset can reach
        the client before the answer does, so it learns only that something went wrong. A body
        within the limit costs no more to read than an accepted request's, and once it is read the
        connection goes on to the next request. A body that cannot be read, because its length is
        missing, malformed or too large, is left unread and the connection closed: kept open, its
        next request would be read from the middle of this one's body.
        """
        length = self._readable_length()
        if length is None:
            self.close_connection = True
        else:
            self.rfile.read(length)
        self._error(code, kind, message)

    def _set_pace(self, request: object) -> api.Pace:
        if not isinstance(request, api.PaceRequest):
            raise TypeError(f"/pace takes a PaceRequest, not {request!r}")
        return self.service.set_pace(request.ticks_per_second)

    def _answer(self, call: Callable[[], object], world: bool = True) -> None:
        """Answer with `call`'s value, or the error it raised. `world` says whether the call
        reads or writes the world and so must hold its lock. The pace does neither: it is the
        service's own, and setting it should not wait out a catch-up chunk."""
        try:
            with self.service.lock if world else contextlib.nullcontext():
                value = call()
        except api.Refused as refused:
            self._error(409, "Refused", str(refused))
            return
        except (ValueError, TypeError) as mistake:
            self._error(400, type(mistake).__name__, str(mistake))
            return
        self._send(200, wire.dumps(value))

    def _stream(self) -> None:
        """Server-sent events: one `progress` event per catch-up chunk, until the client leaves
        or the service stops."""
        try:
            watcher = self.service.attach()
        except api.Refused as full:
            self._error(503, "Refused", str(full))
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            while True:
                try:
                    progress = watcher.get(timeout=_KEEPALIVE_SECONDS)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                if progress is None:
                    return
                self.wfile.write(b"event: progress\ndata: " + wire.dumps(progress) + b"\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        finally:
            self.service.detach(watcher)
            self.close_connection = True

    def _error(self, code: int, kind: str, message: str) -> None:
        self._send(code, json.dumps({"error": message, "kind": kind}).encode("utf-8"))

    def _send(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Quiet. A request log is #54's observability, and printing one per frame from a
        watching viewer would bury anything that matters."""
