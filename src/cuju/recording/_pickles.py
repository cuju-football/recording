# Copyright 2026 The cuju Authors
# SPDX-License-Identifier: Apache-2.0

# A GRF dump is a run of pickles, one for each step, and a pickle may name any function of any
# module for the reader to call. This reader maps the few classes that a dump holds, GRF's
# actions and numpy's arrays, to stand-ins of its own, so a pickle that names anything else stops
# the read before a call happens. It also counts the values that a file makes and the depth of
# their nesting, since a pickle may refer to one value many times.

from __future__ import annotations

import io
import math
import pickle
from typing import Any

import numpy as np

# The values that a file may make for each byte, beside a fixed allowance. A dump holds about one
# value for every eight bytes.
VALUES_PER_BYTE = 4
VALUES_ALLOWANCE = 1 << 20
# A step of GRF nests four deep.
MAX_DEPTH = 32
_TYPES = {'f8', 'f4', 'f2', 'i8', 'i4', 'i2', 'i1', 'u8', 'u4', 'u2', 'u1', 'b1'}


class RefusedError(Exception):
    pass


class _Action:
    def __init__(self, *arguments: Any) -> None:
        self.name: Any = None

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, tuple) and len(state) == 2:
            state = state[0] if isinstance(state[0], dict) else state[1]
        if isinstance(state, dict):
            self.name = state.get('_name')


class _BackendAction(int):
    pass


class _Type:
    def __init__(self, code: Any = None, align: Any = False, copy: Any = True) -> None:
        self.code, self.order = code, '|'

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, tuple) and len(state) > 1:
            self.order = state[1]


class _Array:
    def __init__(self, *arguments: Any) -> None:
        self.shape: Any = None
        self.type: Any = None
        self.data: Any = None

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, tuple) and len(state) == 5:
            _, self.shape, self.type, _, self.data = state


class _Scalar:
    def __init__(self, numpy_type: Any = None, data: Any = None) -> None:
        self.type, self.data = numpy_type, data


def _reconstruct(cls: Any, shape: Any, code: Any) -> _Array:
    return _Array()


def _frombuffer(buffer: Any, numpy_type: Any, shape: Any, order: Any) -> _Array:
    array = _Array()
    array.shape, array.type, array.data = shape, numpy_type, buffer
    return array


def _encode(text: Any, encoding: Any = 'utf-8') -> bytes:
    # Python 3 writes the bytes of a protocol 2 pickle as text that this function turns back.
    if not isinstance(text, str) or encoding not in ('latin1', 'latin-1'):
        raise RefusedError('bytes of another encoding than Latin-1')
    return text.encode('latin-1')


def _reconstructor(cls: Any, base: Any, state: Any) -> Any:
    if cls not in (_Action, _Array):
        raise RefusedError('an object of a class that a dump does not hold')
    return cls()


_GLOBALS: dict[tuple[str, str], Any] = {
    ('gfootball.env.football_action_set', 'CoreAction'): _Action,
    ('cuju.gfootball.env.football_action_set', 'CoreAction'): _Action,
    ('_gameplayfootball', 'e_BackendAction'): _BackendAction,
    ('gfootball_engine', 'e_BackendAction'): _BackendAction,
    ('cuju.gfootball_engine._gameplayfootball', 'e_BackendAction'): _BackendAction,
    ('cuju.gfootball_engine', 'e_BackendAction'): _BackendAction,
    ('numpy.core.multiarray', '_reconstruct'): _reconstruct,
    ('numpy._core.multiarray', '_reconstruct'): _reconstruct,
    ('numpy.core.numeric', '_frombuffer'): _frombuffer,
    ('numpy._core.numeric', '_frombuffer'): _frombuffer,
    ('numpy.core.multiarray', 'scalar'): _Scalar,
    ('numpy._core.multiarray', 'scalar'): _Scalar,
    ('numpy', 'ndarray'): _Array,
    ('numpy', 'dtype'): _Type,
    ('copyreg', '_reconstructor'): _reconstructor,
    ('copy_reg', '_reconstructor'): _reconstructor,
    ('_codecs', 'encode'): _encode,
}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        found = _GLOBALS.get((module, name))
        if found is None:
            raise RefusedError(f'{module}.{name}'[:200])
        return found

    def persistent_load(self, pid: Any) -> Any:
        raise RefusedError('a persistent reference')


class _Budget:
    def __init__(self, size: int) -> None:
        self.left = VALUES_PER_BYTE * size + VALUES_ALLOWANCE

    def spend(self, count: int) -> None:
        self.left -= count
        if self.left < 0:
            raise RefusedError(
                'more values than its size can hold, as a pickle that repeats itself'
            )


def _numpy_type(value: Any) -> np.dtype:
    if not isinstance(value, _Type) or not isinstance(value.code, str):
        raise RefusedError('an array without a numpy type')
    code = value.code.lstrip('<|=')
    if code not in _TYPES or value.order == '>':
        raise RefusedError(f'an array of the type {value.code!r}'[:200])
    found = np.dtype(code)
    return found.newbyteorder('<') if found.itemsize > 1 else found


def _array(value: _Array, budget: _Budget) -> np.ndarray:
    numpy_type = _numpy_type(value.type)
    shape = value.shape
    if not isinstance(shape, tuple) or not all(
        isinstance(size, int) and not isinstance(size, bool) and size >= 0 for size in shape
    ):
        raise RefusedError('an array without a shape')
    count = math.prod(shape)
    budget.spend(count)
    data = value.data
    if isinstance(data, str):
        # Python 2 wrote the bytes of an array as text of Latin-1.
        data = data.encode('latin-1')
    if not isinstance(data, (bytes, bytearray)) or len(data) != count * numpy_type.itemsize:
        raise RefusedError('an array whose bytes do not fit its shape')
    return np.frombuffer(bytes(data), numpy_type).reshape(shape).copy()


def _converted(value: Any, budget: _Budget, depth: int = 0) -> Any:
    if depth > MAX_DEPTH:
        raise RefusedError(f'values nested more than {MAX_DEPTH} deep')
    budget.spend(1)
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, _BackendAction):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, (bytes, bytearray)):
        budget.spend(len(value) // 8)
        return bytes(value)
    if isinstance(value, _Array):
        return _array(value, budget)
    if isinstance(value, _Scalar):
        numpy_type = _numpy_type(value.type)
        data = value.data.encode('latin-1') if isinstance(value.data, str) else value.data
        if not isinstance(data, bytes) or len(data) != numpy_type.itemsize:
            raise RefusedError('a numpy value whose bytes do not fit its type')
        return np.frombuffer(data, numpy_type)[0].item()
    if isinstance(value, _Action):
        if not isinstance(value.name, str):
            raise RefusedError('an action without a name')
        return value.name
    if isinstance(value, dict):
        found = {}
        for key, item in value.items():
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                raise RefusedError('a mapping whose keys are not names')
            found[key] = _converted(item, budget, depth + 1)
        return found
    if isinstance(value, list):
        return [_converted(item, budget, depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(_converted(item, budget, depth + 1) for item in value)
    raise RefusedError(f'a value of the type {type(value).__name__}'[:200])


def _load(stream: io.BytesIO, budget: _Budget) -> Any:
    try:
        loaded = _Unpickler(stream).load()
    except RefusedError:
        raise
    except EOFError:
        raise RefusedError('a file that ends inside a step') from None
    except RecursionError:
        raise RefusedError(f'values nested more than {MAX_DEPTH} deep') from None
    except pickle.UnpicklingError as error:
        raise RefusedError(f'data that is no pickle, {error}'[:200]) from None
    except (TypeError, ValueError, AttributeError, KeyError, IndexError, MemoryError) as error:
        raise RefusedError(f'a pickle that does not build, {type(error).__name__}'[:200]) from None
    try:
        return _converted(loaded, budget)
    except RecursionError:
        raise RefusedError(f'values nested more than {MAX_DEPTH} deep') from None


def steps(data: bytes) -> list[dict[str, Any]]:
    stream = io.BytesIO(data)
    budget = _Budget(len(data))
    found = []
    while stream.tell() < len(data):
        step = _load(stream, budget)
        if not isinstance(step, dict):
            raise RefusedError(f'a step of the type {type(step).__name__}'[:200])
        found.append(step)
    return found
