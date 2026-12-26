"""The wire codec (#36): every value a session returns survives the trip, and nothing else gets in."""

import json

import numpy as np
import pytest

import api
from api import Column, CullRequest, FenceRequest, IntroduceRequest, RazeRequest, wire
from tests.api.test_session import session_on


@pytest.fixture(scope="module")
def session():
    session = session_on(founders=20, seed=2)
    session.advance(25)
    return session


def every_read(session):
    info = session.describe()
    some_id = int(session.frame().ids.to_numpy()[0])
    return {
        "status": session.status(),
        "describe": info,
        "terrain": session.terrain(),
        "frame": session.frame(),
        "barriers": session.barriers(),
        "history": session.history(),
        "inspect": session.inspect(some_id),
        "inspect_missing": session.inspect(-1),
        "ledger": session.ledger(),
        "quote": session.quote(CullRequest(species_id=0, count=1)),
        **{f"condition_{m}": session.condition(m) for m in info.conditions},
        **{f"field_{f}": session.field(f) for f in info.field_layers},
    }


def test_every_read_comes_back_equal(session):
    for name, value in every_read(session).items():
        assert wire.loads(wire.dumps(value)) == value, name


def test_requests_come_back_equal():
    for request in (
        CullRequest(0, 3),
        IntroduceRequest(0, 40),
        FenceRequest(1.0, 2.0, 9.5, 7.25),
        RazeRequest(3.5, 4.0),
    ):
        assert wire.loads(wire.dumps(request)) == request


def test_a_progress_event_comes_back_equal():
    status = api.Status(tick=105, collapsed=False, living=40, splits=1, failure=None)
    progress = api.Progress(done=5, owed=9, status=status)

    assert wire.loads(wire.dumps(progress)) == progress


def test_a_decoded_column_holds_the_same_numbers():
    column = Column.of(np.arange(12, dtype=np.float32).reshape(3, 4))

    assert np.array_equal(wire.loads(wire.dumps(column)).to_numpy(), column.to_numpy())


def test_only_the_boundarys_own_types_decode():
    """A decoder that built whatever class a message named would be a door into the server."""
    with pytest.raises(ValueError, match="not a type the boundary carries"):
        wire.decode({"$type": "Popen", "args": ["calc"]})
    with pytest.raises(ValueError, match="not a type the boundary carries"):
        wire.decode({"no": "type"})


def test_a_value_the_boundary_does_not_carry_is_refused_on_the_way_out():
    with pytest.raises(TypeError):
        wire.encode(np.zeros(3))


def test_non_finite_numbers_are_refused_rather_than_sent_to_a_browser_that_cannot_parse_them():
    with pytest.raises(ValueError):
        wire.dumps(api.Quote(cost=float("inf"), refusal=None, wire=None))


def test_the_text_is_plain_json():
    """What a browser's `JSON.parse` reads (#292): no NaN, no Python-specific forms."""
    payload = wire.dumps(api.Status(tick=1, collapsed=False, living=2, splits=0, failure=None))

    assert json.loads(payload) == {
        "tick": 1, "collapsed": False, "living": 2, "splits": 0, "failure": None, "$type": "Status"
    }


class TestADecodedValueIsTheTypeItsFieldsDeclare:
    """#334: a dataclass checks no types, so the codec does, against each field's annotation.

    Every request a client sends arrives through `decode`. A field the session reads as an int
    that arrives as 1.5 is queued, charged and then raises inside a tick (#333), so a wrong type
    has to be refused here, as a 400, before anything can act on it.
    """

    def test_a_fractional_count_is_refused(self):
        with pytest.raises(TypeError, match="count"):
            wire.loads(b'{"$type":"CullRequest","species_id":0,"count":1.5}')

    def test_a_boolean_is_not_an_int(self):
        """JSON's `true` is Python's `True`, which is an int, and would name species 1."""
        with pytest.raises(TypeError, match="species_id"):
            wire.loads(b'{"$type":"SpeciesNameRequest","species_id":true,"name":"x"}')

    def test_a_boolean_is_not_a_float(self):
        with pytest.raises(TypeError, match="ticks_per_second"):
            wire.loads(b'{"$type":"PaceRequest","ticks_per_second":false}')

    @pytest.mark.parametrize("number", [b"NaN", b"Infinity", b"-Infinity", b"1e999"])
    def test_a_float_must_be_finite(self, number):
        """`json.loads` accepts the NaN and Infinity literals, and reads 1e999 as infinity."""
        with pytest.raises(ValueError, match="first_x"):
            wire.loads(b'{"$type":"FenceRequest","first_x":' + number + b',"first_y":0,"second_x":2,"second_y":2}')

    def test_an_integer_where_a_float_is_declared_arrives_as_a_float(self):
        """`JSON.stringify(2.0)` is "2", so a browser sends whole-numbered floats as integers."""
        fence = wire.loads(b'{"$type":"FenceRequest","first_x":1,"first_y":2,"second_x":9,"second_y":7}')

        assert fence == FenceRequest(1.0, 2.0, 9.0, 7.0)
        assert all(type(getattr(fence, name)) is float for name in ("first_x", "first_y", "second_x", "second_y"))

    def test_a_string_where_a_number_is_declared_is_refused(self):
        with pytest.raises(TypeError, match="first_y"):
            wire.loads(b'{"$type":"FenceRequest","first_x":0,"first_y":"a","second_x":2,"second_y":2}')

    def test_a_field_the_type_does_not_have_is_refused(self):
        """Dropping it silently would hide a client and a server that disagree about a shape."""
        with pytest.raises(TypeError, match="surplus"):
            wire.loads(b'{"$type":"CullRequest","species_id":0,"count":1,"surplus":3}')

    def test_a_missing_field_is_refused(self):
        with pytest.raises(TypeError, match="count"):
            wire.loads(b'{"$type":"CullRequest","species_id":0}')

    def test_a_nested_value_must_be_the_type_its_field_declares(self):
        status = '{"$type":"Pace","ticks_per_second":1,"own_ticks_per_second":1,"fastest_ticks_per_second":4}'
        with pytest.raises(TypeError, match="status"):
            wire.loads(('{"$type":"Progress","done":1,"owed":2,"status":' + status + "}").encode())

    def test_a_fixed_length_tuple_must_have_its_length(self):
        info = wire.encode(
            api.WorldInfo(
                name="w", seed=0, width=1.0, height=1.0, grid_shape=(2, 3), cell_size=1.0,
                gene_names=("size",), field_layers=(), conditions=(), cull_survivors=2,
                species_minimum=2,
            )
        )
        info["grid_shape"] = [2, 3, 4]
        with pytest.raises(ValueError, match="grid_shape"):
            wire.decode(info)

    def test_an_optional_field_takes_none_or_its_type_and_nothing_else(self):
        assert wire.loads(b'{"$type":"Quote","cost":1,"refusal":null,"wire":null}') == api.Quote(cost=1.0, refusal=None, wire=None)
        assert wire.loads(b'{"$type":"Quote","cost":1,"refusal":"no","wire":null}') == api.Quote(cost=1.0, refusal="no", wire=None)
        with pytest.raises(TypeError, match="refusal"):
            wire.loads(b'{"$type":"Quote","cost":1,"refusal":3,"wire":null}')

    def test_column_bytes_must_be_base64(self):
        with pytest.raises(ValueError, match="data"):
            wire.loads(b'{"$type":"Column","dtype":"<f4","shape":[1],"data":"not base64!"}')

    def test_a_run_of_numbers_is_held_to_the_same_rules_and_names_the_item_at_fault(self, session):
        """Number tuples are checked a whole list at a time for speed. A bad item still has to be
        refused, and named, exactly as it would be on its own."""
        sample = wire.encode(session.history()[-1])
        sample["species_divergence"] = [0.5, float("nan")]
        with pytest.raises(ValueError, match=r"species_divergence\[1\]"):
            wire.decode(sample)

        column = wire.encode(Column.of(np.zeros(3, dtype=np.float32)))
        for shape in ([True], [3.0]):
            column["shape"] = shape
            with pytest.raises(TypeError, match=r"shape\[0\]"):
                wire.decode(column)
