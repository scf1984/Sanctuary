"""The one encoding of `api.values` as JSON, shared by the service and every remote client (#36).

**One codec, used by both ends.** Gate 1 on #35 warned that a stream beside requests means "two
places a message shape is defined", and that the failure is a field added to one and not the
other. There is no shape defined here at all: a dataclass is encoded field by field from its own
definition and tagged with its type's name, so the shape is whatever `api.values` says it is,
read the same way on both sides.

- A frozen dataclass becomes an object holding its fields and a `"$type"`.
- A `Column` becomes its dtype, its shape and its bytes as base64. That is the cheapest text form
  of the packed bytes the owner chose on #35: about 2.1 MB a frame at 100,000 animals, against
  1.6 MB raw.
- A tuple becomes a JSON array and decodes back to a tuple, because every sequence in
  `api.values` is a tuple, and a list would compare unequal to the value it came from.

Only the types listed in `_TYPES` decode. Anything else is refused (§8.7). A decoder that built
whatever class a message named would be a remote-code door on a public repository's server.

**Every field is checked against its annotation as it decodes** (#334). A dataclass checks no
types, and every request a client sends arrives through here, so this is the one place a wrong one
can be stopped. A cull of 1.5 animals passed `Cull`'s own `count < 1` check, was charged at the
tick boundary, and then raised inside the tick (#333). Refused here, it is a 400 before anything
can act on it. An `int` is never a `bool`, though Python says it is, because JSON's `true` would
otherwise name species 1. A `float` must be finite, because `json.loads` reads `NaN` and
`Infinity`, and reads `1e999` as infinity. A field the type does not have is refused rather than
dropped, since dropping it hides a client and a server that disagree about a shape.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import json
import math
import types
import typing
from typing import Any

from api import values

_TYPES: dict[str, type] = {
    name: getattr(values, name)
    for name in values.__all__
    if isinstance(getattr(values, name), type) and dataclasses.is_dataclass(getattr(values, name))
}

# Each type's fields, as what each is declared as and the name an error gives it, resolved once.
# `localns` is what resolves a name another module imports only for type checking, such as
# `Progress.status`.
_FIELDS: dict[type, dict[str, tuple[Any, str]]] = {
    cls: {
        field.name: (typing.get_type_hints(cls, localns=_TYPES)[field.name], f"{cls.__name__}.{field.name}")
        for field in dataclasses.fields(cls)
    }
    for cls in _TYPES.values()
}


def encode(value: Any) -> Any:
    """`value` as JSON-compatible Python: dicts, lists, strings, numbers, booleans and None."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, values.Column):
        return {
            "$type": "Column",
            "dtype": value.dtype,
            "shape": list(value.shape),
            "data": base64.b64encode(value.data).decode("ascii"),
        }
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        name = type(value).__name__
        if _TYPES.get(name) is not type(value):
            raise TypeError(f"{name} is not a type the boundary carries")
        encoded = {f.name: encode(getattr(value, f.name)) for f in dataclasses.fields(value)}
        encoded["$type"] = name
        return encoded
    raise TypeError(f"cannot encode a {type(value).__module__}.{type(value).__name__}")


def decode(data: Any) -> Any:
    """The value `encode` produced `data` from. Raises TypeError for a value of the wrong type
    and ValueError for one of the right type that cannot be meant, naming the field either way."""
    if isinstance(data, dict):
        return _decode_object(data, None, "value")
    if isinstance(data, list):
        return tuple(decode(item) for item in data)
    if data is None or isinstance(data, (bool, int, float, str)):
        return data
    raise ValueError(f"cannot decode a {type(data).__name__}")


def _decode_object(data: dict[str, Any], expected: type | None, path: str) -> Any:
    """A tagged object as the dataclass it names, which must be `expected` when a field says."""
    name = data.get("$type")
    cls = _TYPES.get(name) if isinstance(name, str) else None
    if cls is None:
        raise ValueError(f"not a type the boundary carries: {name!r}")
    if expected is not None and cls is not expected:
        raise TypeError(f"{path} must be a {expected.__name__}, not a {name}")
    declared = _FIELDS[cls]
    surplus = sorted(data.keys() - declared.keys() - {"$type"})
    if surplus:
        raise TypeError(f"{name} has no field {', '.join(surplus)}")
    # A missing field is left to the constructor, which names it, and which knows the defaults.
    return cls(**{key: _decode_as(item, *declared[key]) for key, item in data.items() if key != "$type"})


def _decode_as(data: Any, hint: Any, path: str) -> Any:
    """`data` as the type `hint` declares, or an error naming `path`."""
    if hint is type(None):
        if data is not None:
            raise TypeError(f"{path} must be null, not {data!r}")
        return None
    if hint is bool:
        if not isinstance(data, bool):
            raise TypeError(f"{path} must be a bool, not {data!r}")
        return data
    if hint is int:
        if isinstance(data, bool) or not isinstance(data, int):
            raise TypeError(f"{path} must be an int, not {data!r}")
        return data
    if hint is float:
        # An int is a float that `JSON.stringify` wrote without its ".0".
        if isinstance(data, bool) or not isinstance(data, (int, float)):
            raise TypeError(f"{path} must be a number, not {data!r}")
        try:
            number = float(data)
        except OverflowError:
            number = math.inf
        if not math.isfinite(number):
            raise ValueError(f"{path} must be finite, not {data!r}")
        return number
    if hint is str:
        if not isinstance(data, str):
            raise TypeError(f"{path} must be a string, not {data!r}")
        return data
    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is types.UnionType:
        for branch in typing.get_args(hint):
            try:
                return _decode_as(data, branch, path)
            except (TypeError, ValueError):
                continue
        raise TypeError(f"{path} must be {hint}, not {data!r}")
    if origin is tuple:
        if not isinstance(data, list):
            raise TypeError(f"{path} must be a list, not {type(data).__name__}")
        items = typing.get_args(hint)
        if len(items) == 2 and items[1] is Ellipsis:
            numbers = _numbers(data, items[0])
            if numbers is not None:
                return numbers
            return tuple(_decode_as(item, items[0], f"{path}[{i}]") for i, item in enumerate(data))
        if len(data) != len(items):
            raise ValueError(f"{path} holds {len(items)} items, not {len(data)}")
        return tuple(_decode_as(item, kind, f"{path}[{i}]") for i, (item, kind) in enumerate(zip(data, items)))
    if hint is bytes:
        if not isinstance(data, str):
            raise TypeError(f"{path} must be base64 text, not {type(data).__name__}")
        try:
            return base64.b64decode(data, validate=True)
        except binascii.Error as bad:
            raise ValueError(f"{path} is not base64: {bad}") from None
    if hint in _FIELDS:
        if not isinstance(data, dict):
            raise TypeError(f"{path} must be a {hint.__name__}, not {data!r}")
        return _decode_object(data, hint, path)
    # Reached only by a type added to `api.values` with a field this codec cannot read yet.
    raise TypeError(f"{path} is declared {hint}, which the wire codec does not decode")


def _numbers(data: list[Any], kind: Any) -> tuple[Any, ...] | None:
    """`data` as a tuple of `kind` if it is a valid run of numbers, else None.

    The same rules as `_decode_as`, checked over the whole list at once. A metric history is
    mostly per-gene tuples of floats, and checking each element through `_decode_as` made decoding
    a 100-sample history take 12.4 ms instead of 2.9. The viewer reads the history every tick over
    `--connect`. None hands the list to the element-wise path, which names the item at fault.
    """
    # `type(x) is int` rather than `isinstance`, which would let a bool through.
    if kind is int and all(type(item) is int for item in data):
        return tuple(data)
    if kind is float and all(type(item) is float or type(item) is int for item in data):
        try:
            numbers = tuple(map(float, data))
        except OverflowError:
            return None
        if all(map(math.isfinite, numbers)):
            return numbers
    return None


def dumps(value: Any) -> bytes:
    """`value` as UTF-8 JSON. Refuses NaN and infinity, which `JSON.parse` in a browser rejects,
    so a value that cannot reach the browser client (#292) fails here, loudly, rather than there."""
    return json.dumps(encode(value), allow_nan=False, separators=(",", ":")).encode("utf-8")


def loads(payload: bytes) -> Any:
    return decode(json.loads(payload))
