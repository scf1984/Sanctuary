"""The thin service (#36): one world, served over HTTP, ticking with nobody attached.

The tests drive time themselves. `Service.wake(now)` is the ticker's single step, so most tests
call it with a chosen `now` instead of waiting on a real clock. One test does run the ticker
thread for real, since "advances with no client connected" is a claim about that thread.
"""

import math
import threading
import time

import numpy as np
import pytest

import api
from api import CullRequest, Refused, SpeciesNameRequest
from scheduler import Anchor, Stage, Timeline, WakeSchedule
from service import Service
from tests.api.test_values import assert_plain

SCHEDULE = WakeSchedule(watched_interval=1.0, absent=(Stage(math.inf, 3_600.0),))
FASTEST = 6.0


def make_service(session, anchor, schedule, clock, chunk, kept=None):
    """A service whose recorded timelines land in `kept`, where a test can read them."""
    return Service(
        session,
        Timeline(anchor),
        schedule,
        clock,
        chunk,
        fastest_ticks_per_second=FASTEST,
        keep=(kept if kept is not None else []).append,
    )


class Clock:
    def __init__(self, now=1_000.0):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture
def kept():
    """Every timeline the served world's service recorded, in order."""
    return []


@pytest.fixture
def served(kept):
    """A service on a small demo world, an HTTP server on a free port, and a remote session."""
    clock = Clock()
    session = api.create("demo", seed=3, founders=40)
    service = make_service(session, Anchor(clock.now, 0, 1.0), SCHEDULE, clock, 10, kept)
    server = service.http_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    remote = api.connect(f"http://127.0.0.1:{server.server_port}")
    yield service, session, remote, clock
    service.stop()
    server.shutdown()
    server.server_close()


class TestTheWorldTicksOnItsOwn:
    def test_a_wake_pays_what_real_time_owes_with_no_client_attached(self, served):
        service, session, _remote, clock = served
        assert not service.watched

        clock.now += 37.0
        assert service.wake(clock.now) == 37

        assert session.status().tick == 37

    def test_the_ticker_thread_advances_the_world_with_nobody_connected(self):
        """The done-when, on a real thread and a real clock: no client, and the world moves."""
        session = api.create("demo", seed=3, founders=20)
        fast = WakeSchedule(watched_interval=0.05, absent=(Stage(math.inf, 0.05),))
        service = make_service(session, Anchor(time.time(), 0, 40.0), fast, time.time, 5)
        service.start()
        deadline = time.time() + 10.0
        while session.status().tick < 10 and time.time() < deadline:
            time.sleep(0.05)
        service.stop()

        assert session.status().tick >= 10

    def test_stopping_waits_for_a_chunk_boundary_not_for_the_whole_catch_up(self):
        session = api.create("demo", seed=3, founders=20)
        clock = Clock()
        service = make_service(session, Anchor(clock.now, 0, 1.0), SCHEDULE, clock, 5)
        service._stop.set()

        assert service.wake(clock.now + 10_000.0) == 5


def post(remote, path, payload):
    """(status, body) for a raw POST, so a test can send what no well-behaved client would."""
    import urllib.error
    import urllib.request

    request = urllib.request.Request(
        remote._url + path, data=payload, method="POST", headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as failed:
        return failed.code, failed.read()


class TestTheProtocol:
    def test_a_remote_frame_is_the_local_frame(self, served):
        service, session, remote, clock = served
        clock.now += 12.0
        service.wake(clock.now)

        assert remote.frame() == session.frame()
        assert remote.status() == session.status()
        assert remote.describe() == session.describe()

    def test_every_remote_read_is_a_plain_value(self, served):
        """#35's rule holds on the far side of the wire too."""
        _service, _session, remote, _clock = served
        info = remote.describe()
        some_id = int(remote.frame().ids.to_numpy()[0])

        for value in (
            remote.status(), info, remote.terrain(), remote.frame(), remote.barriers(),
            remote.history(), remote.inspect(some_id), remote.inspect(-1), remote.ledger(),
            remote.pace(), remote.species(), remote.traits(), remote.clusters(),
            *(remote.condition(m) for m in info.conditions),
            *(remote.field(f) for f in info.field_layers),
        ):
            assert_plain(value)

    def test_an_intervention_requested_remotely_lands_at_the_next_boundary(self, served):
        service, _session, remote, clock = served
        cull = CullRequest(species_id=0, count=2)
        quote = remote.quote(cull)

        remote.request(cull)
        clock.now += 1.0
        service.wake(clock.now)

        assert remote.ledger().records[-1].cost == quote.cost

    def test_a_request_of_the_wrong_type_is_refused_before_it_is_queued(self, served):
        """#334: a fractional cull used to be queued, charged at the boundary, and then raise inside
        the tick. Refused at the door, it never reaches the ledger and the world ticks on."""
        service, _session, remote, clock = served
        before = remote.ledger()

        status, body = post(remote, "/request", b'{"$type":"CullRequest","species_id":0,"count":1.5}')
        clock.now += 1.0
        service.wake(clock.now)

        assert status == 400
        assert b"count" in body
        assert remote.ledger().records == before.records
        assert remote.ledger().balance >= before.balance
        assert remote.status().tick > 0

    def test_a_species_named_remotely_is_named_at_once(self, served):
        """#314: a name is not an intervention, so it waits for no tick boundary."""
        _service, session, remote, _clock = served

        named = remote.name(SpeciesNameRequest(species_id=0, name="Grazers"))

        assert named.name == "Grazers"
        assert remote.species() == session.species()
        with pytest.raises(ValueError, match="no species 9"):
            remote.name(SpeciesNameRequest(species_id=9, name="Ghosts"))

    def test_a_served_world_cannot_be_driven_by_a_client(self, served):
        """One execution path (#32): the schedule advances a served world, and nothing else."""
        _service, _session, remote, _clock = served

        with pytest.raises(Refused, match="own schedule"):
            remote.advance(10)
        with pytest.raises(Refused):
            remote.save("anywhere.npz")
        with pytest.raises(Refused):
            remote.load("anywhere.npz")

    def test_a_remote_mistake_raises_what_a_local_one_would(self, served):
        _service, _session, remote, _clock = served

        with pytest.raises(ValueError, match="unknown condition"):
            remote.condition("ennui")
        with pytest.raises(ValueError, match="unknown field"):
            remote.field("nutrient_soup")

    def test_a_dead_animal_is_nobody_over_the_wire_too(self, served):
        _service, session, remote, _clock = served
        some_id = int(session.frame().ids.to_numpy()[0])
        session._world.store.release(np.array([some_id], dtype=np.int64))

        assert remote.inspect(some_id) is None

    def test_any_request_counts_as_the_player_looking(self, served):
        """A phone widget polling once a day resets the absence clock without holding a stream."""
        service, _session, remote, clock = served
        clock.now += 500.0

        remote.status()

        assert service.last_seen == clock.now


class TestWatching:
    def test_an_open_stream_is_what_watching_means(self, served):
        service, _session, remote, clock = served
        assert service.next_interval() == 3_600.0
        events = remote.events()
        received = []

        reader = threading.Thread(target=lambda: received.append(next(events)), daemon=True)
        reader.start()
        deadline = time.time() + 5.0
        while not service.watched and time.time() < deadline:
            time.sleep(0.01)
        assert service.watched
        assert service.next_interval() == 1.0

        clock.now += 3.0
        service.wake(clock.now)
        reader.join(timeout=5.0)

        assert received and received[0].status.tick == 3
        assert received[0].owed == 3

    def test_the_stream_reports_every_chunk(self, served):
        service, _session, remote, clock = served
        events = remote.events()
        received = []

        def read_three():
            for _ in range(3):
                received.append(next(events))

        reader = threading.Thread(target=read_three, daemon=True)
        reader.start()
        deadline = time.time() + 5.0
        while not service.watched and time.time() < deadline:
            time.sleep(0.01)
        clock.now += 25.0
        service.wake(clock.now)
        reader.join(timeout=5.0)

        assert [p.done for p in received] == [10, 20, 25]

    def test_closing_the_last_stream_starts_the_absence_clock(self, served):
        service, _session, _remote, clock = served
        watcher = service.attach()
        clock.now += 40.0

        service.detach(watcher)

        assert not service.watched
        assert service.last_seen == clock.now


def watch(service, remote):
    """Open a real event stream on a thread, returning once the service counts it as watching. It
    stays open until the service stops."""
    events = remote.events()
    reader = threading.Thread(target=lambda: next(events, None), daemon=True)
    reader.start()
    deadline = time.time() + 5.0
    while not service.watched and time.time() < deadline:
        time.sleep(0.01)
    assert service.watched


class TestPace:
    """#307: a watching player pauses and fast-forwards, and leaving resumes the world's own rate."""

    def test_the_pace_says_the_rate_and_the_range_offered(self, served):
        _service, _session, remote, _clock = served

        assert remote.pace() == api.Pace(
            ticks_per_second=1.0, own_ticks_per_second=1.0, fastest_ticks_per_second=FASTEST
        )

    def test_nobody_can_change_the_pace_of_a_world_they_are_not_watching(self, served):
        """Decision 8's follow-up: a pause that outlived the player would let them switch off the
        world running while they are away."""
        service, _session, remote, _clock = served

        with pytest.raises(Refused, match="watching"):
            remote.set_pace(0.0)
        assert service.timeline.changes == ()

    def test_a_watching_player_pauses_the_world(self, served):
        service, session, remote, clock = served
        watch(service, remote)
        clock.now += 5.0
        service.wake(clock.now)

        assert remote.set_pace(0.0).ticks_per_second == 0.0
        clock.now += 100.0
        service.wake(clock.now)

        assert session.status().tick == 5

    def test_a_watching_player_fast_forwards_the_world(self, served):
        service, session, remote, clock = served
        watch(service, remote)

        remote.set_pace(FASTEST)
        clock.now += 10.0
        service.wake(clock.now)

        assert session.status().tick == 60

    def test_no_rate_past_the_fastest_is_offered(self, served):
        service, _session, remote, _clock = served
        watch(service, remote)

        with pytest.raises(Refused, match="fastest"):
            remote.set_pace(FASTEST + 0.5)

    @pytest.mark.parametrize("rate", [-1.0, math.inf])
    def test_a_rate_that_is_not_one_is_a_mistake(self, served, rate):
        service, _session, remote, _clock = served
        watch(service, remote)

        with pytest.raises(ValueError, match="rate"):
            service.set_pace(rate)

    def test_only_a_pace_request_sets_the_pace(self, served):
        service, _session, remote, _clock = served
        watch(service, remote)

        with pytest.raises(TypeError, match="PaceRequest"):
            remote._post("/pace", CullRequest(species_id=0, count=1))

    def test_leaving_resumes_the_worlds_own_rate_at_that_moment(self, served):
        """A world paused and then closed keeps running, and owes nothing for the pause itself."""
        service, session, remote, clock = served
        watcher = service.attach()
        clock.now += 5.0
        remote.set_pace(0.0)
        clock.now += 300.0

        service.detach(watcher)
        clock.now += 20.0
        service.wake(clock.now)

        assert not service.watched
        assert service.timeline.ticks_per_second == 1.0
        assert service.timeline.changes[-1].wall_seconds == clock.now - 20.0
        assert session.status().tick == 25

    def test_every_change_is_recorded_before_it_takes_effect(self, served, kept):
        """The state directory must never hold a timeline older than the one the world runs by,
        or a crash would restart it owing a different number of ticks."""
        service, _session, remote, clock = served
        watcher = service.attach()
        clock.now += 1.0
        remote.set_pace(0.0)
        clock.now += 1.0
        remote.set_pace(3.0)
        clock.now += 1.0
        service.detach(watcher)

        assert [timeline.ticks_per_second for timeline in kept] == [0.0, 3.0, 1.0]
        assert kept[-1] == service.timeline

    def test_stopping_the_service_is_everyone_leaving(self, served, kept):
        """So the snapshot saved after a stop sits beside a timeline back at the world's own rate,
        whenever the stream threads get round to detaching."""
        service, _session, remote, _clock = served
        service.attach()
        remote.set_pace(0.0)

        service.stop()

        assert kept[-1].ticks_per_second == 1.0


class TestTheViewerOverTheProtocol:
    def test_one_frame_of_the_viewer_runs_against_a_served_world(self, served):
        """#36's done-when, "the viewer works over the protocol", as far as CI can reach: every
        per-frame call `app.py` makes, against a remote session. `app.py` itself imports pygame
        and is not collectable here (#110)."""
        from clients.viewer.render import (
            CONDITION_MODES,
            apply_water_overlay,
            barrier_segments,
            condition_colors,
            describe_entity,
            elevation_shading,
            field_overlay,
            live_positions,
            species_colors,
            world_to_screen,
        )

        service, _session, remote, clock = served
        info = remote.describe()
        terrain = remote.terrain()
        background = apply_water_overlay(elevation_shading(terrain), terrain.water_depth.to_numpy())
        previous = remote.frame()
        clock.now += 2.0
        service.wake(clock.now)
        current = remote.frame()

        x, y, _z = live_positions(previous, current, 0.5)
        px, _py = world_to_screen(x, y, info.width, info.height, 640, 480)
        for mode in CONDITION_MODES:
            colors = (
                species_colors(current.species.to_numpy())
                if mode == "species"
                else condition_colors(remote.condition(mode).values.to_numpy())
            )
            assert colors.shape == (current.ids.shape[0], 3)
        for layer in info.field_layers:
            assert field_overlay(background, remote.field(layer)).shape == background.shape
        barrier_segments(remote.barriers(), info.cell_size, info.width, info.height, 640, 480)
        some_id = int(current.ids.to_numpy()[0])
        assert describe_entity(some_id, remote.inspect(some_id))[0].startswith("entity")
        assert current.tick == previous.tick + 2
        assert px.shape == (current.ids.shape[0],)


@pytest.fixture
def client_served(tmp_path):
    """A service serving a stand-in client build: an index, a module, and a file the build would
    never emit. A secret sits beside the build, where a traversal would reach it."""
    build = tmp_path / "dist"
    (build / "assets").mkdir(parents=True)
    (build / "index.html").write_text("<!doctype html><title>Sanctuary</title>", encoding="utf-8")
    (build / "assets" / "main.js").write_text("export const x = 1;", encoding="utf-8")
    (build / "notes.txt").write_text("not part of a build", encoding="utf-8")
    (tmp_path / "world.json").write_text("{}", encoding="utf-8")
    clock = Clock()
    session = api.create("demo", seed=3, founders=20)
    service = make_service(session, Anchor(clock.now, 0, 1.0), SCHEDULE, clock, chunk=10)
    server = service.http_server("127.0.0.1", 0, build)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    service.stop()
    server.shutdown()
    server.server_close()


def fetch(url):
    """(status, content type, body) for a GET, whether or not it succeeded."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url) as response:
            return response.status, response.headers["Content-Type"], response.read()
    except urllib.error.HTTPError as failed:
        return failed.code, failed.headers["Content-Type"], failed.read()


class TestTheGameClientIsServedFromHere:
    """#292 decision 5: one process and one origin serve the game, so no route needs CORS."""

    def test_the_root_is_the_clients_index(self, client_served):
        status, kind, body = fetch(client_served + "/")
        assert status == 200
        assert kind.startswith("text/html")
        assert b"Sanctuary" in body

    def test_a_module_is_served_as_javascript(self, client_served):
        """Not `mimetypes`' answer: on Windows that can be text/plain, which a browser will not run."""
        status, kind, _ = fetch(client_served + "/assets/main.js")
        assert status == 200
        assert kind.startswith("text/javascript")

    def test_api_routes_still_answer(self, client_served):
        status, kind, body = fetch(client_served + "/status")
        assert status == 200
        assert kind == "application/json"
        assert b'"$type":"Status"' in body

    @pytest.mark.parametrize(
        "path", ["/../world.json", "/%2e%2e/world.json", "/assets/../../world.json"]
    )
    def test_nothing_outside_the_build_is_served(self, client_served, path):
        status, _, body = fetch(client_served + path)
        assert status == 404
        assert b"{}" != body

    def test_a_file_the_build_does_not_emit_is_not_served(self, client_served):
        assert fetch(client_served + "/notes.txt")[0] == 404

    def test_a_missing_file_is_404(self, client_served):
        assert fetch(client_served + "/assets/gone.js")[0] == 404

    def test_without_a_build_the_root_says_the_client_is_not_served(self, served):
        service, *_ = served
        server = service.http_server("127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            status, _, body = fetch(f"http://127.0.0.1:{server.server_port}/")
        finally:
            server.shutdown()
            server.server_close()
        assert status == 404
        assert b"not served" in body


def ask(base, method, path, headers=(), body=None, length=True):
    """(status, body) for a request built by hand, as a page on another site would build it.

    headers: extra headers, a `Host` among them replacing the one the connection would send.
    length: False sends no Content-Length at all, which no library does on its own.
    """
    import http.client
    from urllib.parse import urlsplit

    address = urlsplit(base)
    connection = http.client.HTTPConnection(address.hostname, address.port, timeout=10)
    try:
        headers = dict(headers)
        connection.putrequest(method, path, skip_host="Host" in headers, skip_accept_encoding=True)
        for name, value in headers.items():
            connection.putheader(name, value)
        if length and body is not None and "Content-Length" not in headers:
            connection.putheader("Content-Length", str(len(body)))
        connection.endheaders(body)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


JSON = {"Content-Type": "application/json"}
CULL = b'{"$type":"CullRequest","species_id":0,"count":2}'
ELSEWHERE = "https://elsewhere.example"


class TestOnlyTheWorldsOwnPagesReachIt:
    """#335: sending no CORS headers stops another site reading the world, not writing to it, and
    a name rebound to this machine is not another site at all as far as a browser can tell."""

    def test_a_cross_site_post_is_refused_before_it_is_queued(self, served):
        service, _session, remote, clock = served
        before = remote.ledger()

        status, body = ask(remote._url, "POST", "/request", {**JSON, "Origin": ELSEWHERE}, CULL)
        clock.now += 1.0
        service.wake(clock.now)

        assert status == 403
        assert b"elsewhere.example" in body
        assert remote.ledger().records == before.records

    def test_a_post_that_needs_no_preflight_is_refused(self, served):
        """A browser sends a `text/plain` body cross-site without asking first, and the body is
        JSON all the same. Requiring JSON's own type is what makes a browser ask."""
        service, _session, remote, clock = served
        before = remote.ledger()

        status, _ = ask(remote._url, "POST", "/request", {"Content-Type": "text/plain"}, CULL)
        clock.now += 1.0
        service.wake(clock.now)

        assert status == 415
        assert remote.ledger().records == before.records

    @pytest.mark.parametrize("site", ["cross-site", "same-site"])
    def test_a_browser_saying_the_request_is_from_another_site_is_refused(self, served, site):
        """`same-site` too: every port on this machine is one site, so a page that another local
        server serves is `same-site` to this one."""
        _service, _session, remote, _clock = served

        assert ask(remote._url, "GET", "/status", {"Sec-Fetch-Site": site})[0] == 403
        assert ask(remote._url, "POST", "/request", {**JSON, "Sec-Fetch-Site": site}, CULL)[0] == 403

    def test_the_worlds_own_pages_are_answered(self, served):
        """What the game client sends: its own origin, and `same-origin` from the browser."""
        service, _session, remote, clock = served
        own = {**JSON, "Origin": remote._url, "Sec-Fetch-Site": "same-origin"}

        assert ask(remote._url, "POST", "/request", own, CULL)[0] == 200
        clock.now += 1.0
        service.wake(clock.now)

        assert len(remote.ledger().records) == 1
        assert ask(remote._url, "GET", "/status", {"Sec-Fetch-Site": "none"})[0] == 200

    def test_a_name_rebound_to_this_machine_is_not_answered(self, served):
        """DNS rebinding: the page's origin is the rebound name, so it is same-origin with
        whatever answers there. Only the `Host` it sends tells it apart."""
        _service, _session, remote, _clock = served
        port = remote._url.rsplit(":", 1)[1]
        rebound = {"Host": f"attacker.example:{port}"}

        assert ask(remote._url, "GET", "/status", rebound)[0] == 403
        assert ask(remote._url, "GET", "/", rebound)[0] == 403
        assert ask(remote._url, "POST", "/request", {**JSON, **rebound}, CULL)[0] == 403

    @pytest.mark.parametrize("name", ["localhost", "127.0.0.1", "LocalHost"])
    def test_every_loopback_name_is_answered(self, served, name):
        _service, _session, remote, _clock = served
        port = remote._url.rsplit(":", 1)[1]

        assert ask(remote._url, "GET", "/status", {"Host": f"{name}:{port}"})[0] == 200

    def test_a_request_naming_no_host_is_refused(self, served):
        _service, _session, remote, _clock = served

        assert ask(remote._url, "GET", "/status", {"Host": ""})[0] == 403

    def test_a_cross_site_page_cannot_watch(self, served):
        """A stream is what lets a player set the pace, and what the cap on streams counts."""
        service, _session, remote, _clock = served

        status, _ = ask(remote._url, "GET", "/events", {"Origin": ELSEWHERE})

        assert status == 403
        assert not service.watched

    def test_a_refused_request_is_not_the_player_looking(self, served):
        service, _session, remote, clock = served
        clock.now += 500.0

        ask(remote._url, "GET", "/status", {"Sec-Fetch-Site": "cross-site"})

        assert service.last_seen < clock.now

    def test_the_game_opens_from_a_link_on_another_site(self, client_served):
        """Following a link is a cross-site navigation, and the client's files are no secret.
        Only the API is kept to the world's own pages."""
        status, body = ask(client_served, "GET", "/", {"Sec-Fetch-Site": "cross-site"})

        assert status == 200
        assert b"Sanctuary" in body


class TestARequestIsBounded:
    """#335: nothing a client sends can hold a thread, or memory, for as long as it likes."""

    def test_a_body_too_large_for_any_request_is_refused_unread(self, served):
        """Claimed and never sent: answered at once, which is only possible unread."""
        _service, _session, remote, _clock = served

        status, body = ask(remote._url, "POST", "/request", {**JSON, "Content-Length": "1000000000"}, b"")

        assert status == 413
        assert b"too large" in body

    @pytest.mark.parametrize("length", ["ten", "-1", "1_0", "+10", "²"])
    def test_a_length_that_is_not_one_is_refused(self, served, length):
        """Superscript two is a digit to `str.isdigit` and not to `int`, and headers arrive as
        Latin-1, so it is the one non-ASCII digit a client can send."""
        _service, _session, remote, _clock = served

        status, _ = ask(remote._url, "POST", "/request", {**JSON, "Content-Length": length}, b"")

        assert status == 400

    def test_a_request_with_no_length_is_refused(self, served):
        """Sent with no body: without a length, HTTP reads any bytes after the headers as the next
        request, and closing on them unread resets the connection, so the 411 could be lost to the
        reset (#351). A body whose length is unknown is refused unread by design."""
        _service, _session, remote, _clock = served

        assert ask(remote._url, "POST", "/request", JSON, length=False)[0] == 411

    @pytest.mark.parametrize(
        "headers, code",
        [({"Content-Type": "text/plain"}, 415), ({**JSON, "Origin": ELSEWHERE}, 403)],
    )
    def test_a_refusal_reads_the_body_and_the_connection_goes_on(self, served, headers, code):
        """#351: closing a socket with a body still unread resets the connection, and the reset
        could reach the client before the refusal did. A body small enough to accept is read, so
        the refusal arrives whole, and the same connection answers the next request."""
        import socket
        from urllib.parse import urlsplit

        _service, _session, remote, _clock = served
        address = urlsplit(remote._url)
        body = b" " * 8_000 + CULL
        refused = (
            f"POST /request HTTP/1.1\r\nHost: {address.netloc}\r\nContent-Length: {len(body)}\r\n"
            + "".join(f"{name}: {value}\r\n" for name, value in headers.items())
            + "\r\n"
        ).encode() + body
        then = f"GET /status HTTP/1.1\r\nHost: {address.netloc}\r\n\r\n".encode()

        with socket.create_connection((address.hostname, address.port), timeout=5) as raw:
            reader = raw.makefile("rb")
            answers = []
            for request in (refused, then):
                raw.sendall(request)
                answers.append(int(reader.readline().split()[1]))
                length = 0
                while (line := reader.readline()) not in (b"\r\n", b""):
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":")[1])
                reader.read(length)

        assert answers == [code, 200]

    def test_a_silent_connection_is_closed(self, served, monkeypatch):
        """A client that opens a connection and says nothing, or starts a request and stops, does
        not hold a thread forever."""
        import socket
        from urllib.parse import urlsplit

        from service import server

        assert 0 < server._Handler.timeout < math.inf
        monkeypatch.setattr(server._Handler, "timeout", 0.2)
        _service, _session, remote, _clock = served
        address = urlsplit(remote._url)
        unfinished = (
            f"POST /request HTTP/1.1\r\nHost: {address.netloc}\r\nContent-Type: application/json"
            "\r\nContent-Length: 10\r\n\r\n{"
        ).encode()

        for opening in (b"", unfinished):
            with socket.create_connection((address.hostname, address.port), timeout=5) as raw:
                raw.sendall(opening)
                started = time.time()
                while raw.recv(4096):
                    pass
                assert time.time() - started < 4.0

    def test_a_stream_nobody_reads_keeps_only_its_latest_news(self, served):
        """Each progress carries the whole status, so the newest supersedes the rest. Holding them
        all would let a client that stopped reading grow the service's memory a chunk at a time."""
        from service.server import _STREAM_BACKLOG

        service, _session, _remote, clock = served
        watcher = service.attach()

        clock.now += 10.0 * (_STREAM_BACKLOG + 5)
        service.wake(clock.now)

        held = [watcher.get_nowait() for _ in range(watcher.qsize())]
        assert len(held) == _STREAM_BACKLOG
        assert held[-1].done == held[-1].owed
        service.stop()
        assert watcher.get_nowait() is None

    def test_there_is_a_most_streams_open_at_once(self, served):
        from service.server import _MOST_STREAMS

        service, _session, remote, _clock = served
        watchers = [service.attach() for _ in range(_MOST_STREAMS)]

        with pytest.raises(Refused, match="streams"):
            service.attach()
        assert ask(remote._url, "GET", "/events")[0] == 503

        service.detach(watchers.pop())
        service.attach()


class TestATickThatRaises:
    """#333: the ticker used to die silently, while every route went on answering 200 about a
    world that would never move again."""

    def break_the_world(self, session, monkeypatch, after=0):
        loop = session._world.loop
        real = loop.advance
        calls = {"n": 0}

        def advance(ticks):
            calls["n"] += 1
            if calls["n"] > after:
                raise RuntimeError("a system broke")
            return real(ticks)

        monkeypatch.setattr(loop, "advance", advance)

    def test_the_world_stops_and_every_watcher_is_told_why(self, served, monkeypatch, capfd):
        service, session, _remote, clock = served
        self.break_the_world(session, monkeypatch, after=1)
        watcher = service.attach()

        clock.now += 25.0
        assert service.wake(clock.now) == 10

        news = [watcher.get_nowait() for _ in range(watcher.qsize())]
        assert [p.status.failure for p in news] == [None, "RuntimeError: a system broke"]
        assert news[-1].status.tick == 10
        assert news[-1].done == news[-1].owed == 10
        assert service.failed
        assert "RuntimeError: a system broke" in capfd.readouterr().err

    def test_a_stopped_world_is_reported_over_the_wire_and_refuses_writes(self, served, monkeypatch):
        service, session, remote, clock = served
        self.break_the_world(session, monkeypatch)
        clock.now += 5.0
        service.wake(clock.now)

        assert remote.status().failure == "RuntimeError: a system broke"
        assert remote.frame().ids.shape[0] > 0
        with pytest.raises(Refused, match="stopped at tick 0"):
            remote.request(CullRequest(species_id=0, count=2))

    def test_the_ticker_stops_rather_than_retrying(self, monkeypatch):
        """A tick that raised once raises again from the same state, and every retry would print
        the same traceback."""
        session = api.create("demo", seed=3, founders=20)
        clock = Clock()
        service = make_service(
            session, Anchor(clock.now - 30.0, 0, 1.0), SCHEDULE, clock, chunk=10
        )
        self.break_the_world(session, monkeypatch)

        service.start()
        service._ticker.join(timeout=10.0)

        assert not service._ticker.is_alive()
        assert service.failed
        service.stop()
