"""rlang's ``hash()``: xxHash's XXH3 128-bit hash (version 0.8.0, its
default secret, seed 0) of R's serialization of an object
(``R_Serialize``, version 3, the binary format, little-endian), with the
serialization's header (format, versions and native encoding) skipped,
printed as 32 lowercase hex digits, the high 64 bits first.

R objects are :class:`RObj` values (a type, its elements and its
attributes in order), written as serialize.c's ``WriteItem`` writes them:
a vector's packed flags (type, ``LEVELS``, the object, attribute and tag
bits), its length, its elements and then its attribute pairlist; a string
element (``CHARSXP``) its encoding bits (ASCII, else UTF-8) and bytes, or
-1 for ``NA``; a symbol once in full and afterwards as a reference to its
first writing.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

# SEXPTYPEs (Rinternals.h) and the administrative codes of serialize.c
_NILSXP, _SYMSXP, _LISTSXP, _CHARSXP = 0, 1, 2, 9
_LGLSXP, _INTSXP, _REALSXP, _STRSXP, _VECSXP = 10, 13, 14, 16, 19
_REFSXP, _NILVALUE_SXP = 255, 254
_IS_OBJECT_BIT_MASK = 1 << 8
_HAS_ATTR_BIT_MASK = 1 << 9
_HAS_TAG_BIT_MASK = 1 << 10
# CHARSXP charset bits (Defn.h)
_UTF8_MASK = 1 << 3
_ASCII_MASK = 1 << 6

_NA_INTEGER = -(2**31)
# R's NA_real_: a NaN whose low word is 1954
_NA_REAL = struct.pack("<Q", 0x7FF00000000007A2)

_TYPES = {
    "NULL": _NILSXP,
    "symbol": _SYMSXP,
    "logical": _LGLSXP,
    "integer": _INTSXP,
    "double": _REALSXP,
    "character": _STRSXP,
    "list": _VECSXP,
}


@dataclass
class RObj:
    """An R object: ``type`` (``"NULL"``, ``"symbol"``, ``"logical"``,
    ``"integer"``, ``"double"``, ``"character"`` or ``"list"``), its
    elements (None is ``NA``; a symbol's one element is its name) and its
    attributes as ``(name, RObj)`` pairs in order."""

    type: str
    values: list = field(default_factory=list)
    attributes: list = field(default_factory=list)


NULL = RObj("NULL")


def r_character(values, *attributes) -> RObj:
    return RObj("character", list(values), list(attributes))


def r_double(values, *attributes) -> RObj:
    return RObj("double", list(values), list(attributes))


def r_integer(values, *attributes) -> RObj:
    return RObj("integer", list(values), list(attributes))


def r_logical(values, *attributes) -> RObj:
    return RObj("logical", list(values), list(attributes))


def r_list(values, *attributes) -> RObj:
    return RObj("list", list(values), list(attributes))


def r_data_frame(columns: dict, *, rows=None, class_last: bool = False) -> RObj:
    """A data frame: its attributes ``names``, ``class`` and ``row.names``
    in the order vctrs' ``data_frame()`` sets them, or with ``class`` last
    as ``$<-.data.frame`` (which unsets and resets it) and
    ``[.data.frame`` leave it; the row names R's compact ``c(NA, -n)``,
    or ``rows`` (1-based) as ``[.data.frame`` keeps a subset's."""
    n = len(next(iter(columns.values())).values) if columns else 0
    names = ("names", r_character(columns))
    cls = ("class", r_character(["data.frame"]))
    row_names = ("row.names", r_integer([None, -n] if rows is None else rows))
    attrs = (names, row_names, cls) if class_last else (names, cls, row_names)
    return r_list(columns.values(), *attrs)


class _Writer:
    def __init__(self) -> None:
        self.out = bytearray()
        self.symbols: dict[str, int] = {}

    def integer(self, i: int) -> None:
        self.out += struct.pack("<i", i)

    def flags(self, sxp: int, levels: int, obj: bool, attr: bool, tag: bool) -> None:
        """``PackFlags``."""
        v = sxp | (levels << 12)
        if obj:
            v |= _IS_OBJECT_BIT_MASK
        if attr:
            v |= _HAS_ATTR_BIT_MASK
        if tag:
            v |= _HAS_TAG_BIT_MASK
        self.integer(v)

    def charsxp(self, s) -> None:
        if s is None:
            self.flags(_CHARSXP, 0, False, False, False)
            self.integer(-1)
            return
        b = s.encode("utf-8")
        self.flags(
            _CHARSXP, _ASCII_MASK if s.isascii() else _UTF8_MASK, False, False, False
        )
        self.integer(len(b))
        self.out += b

    def symbol(self, name: str) -> None:
        i = self.symbols.get(name)
        if i is not None:
            self.integer((i << 8) | _REFSXP)
            return
        self.symbols[name] = len(self.symbols) + 1
        self.integer(_SYMSXP)
        self.charsxp(name)

    def item(self, x: RObj) -> None:
        """``WriteItem``."""
        if x.type == "NULL":
            self.integer(_NILVALUE_SXP)
            return
        if x.type == "symbol":
            self.symbol(x.values[0])
            return
        sxp = _TYPES[x.type]
        attrs = x.attributes
        obj = any(name == "class" for name, _ in attrs)
        self.flags(sxp, 0, obj, bool(attrs), False)
        self.integer(len(x.values))
        if sxp == _STRSXP:
            for v in x.values:
                self.charsxp(v)
        elif sxp == _VECSXP:
            for v in x.values:
                self.item(v)
        elif sxp == _REALSXP:
            for v in x.values:
                self.out += _NA_REAL if v is None else struct.pack("<d", float(v))
        elif sxp in (_INTSXP, _LGLSXP):
            for v in x.values:
                self.integer(_NA_INTEGER if v is None else int(v))
        if attrs:
            self.pairlist(attrs)

    def pairlist(self, pairs) -> None:
        """An attribute pairlist: each node's flags, tag and value, then
        ``NULL``."""
        for name, value in pairs:
            self.flags(_LISTSXP, 0, False, False, True)
            self.symbol(name)
            self.item(value)
        self.integer(_NILVALUE_SXP)


def r_serialize_body(x: RObj) -> bytes:
    """``R_Serialize(x)`` in the binary format, version 3, without its
    header."""
    w = _Writer()
    w.item(x)
    return bytes(w.out)


# ---- XXH3 128-bit (xxhash.h, 0.8.0) -----------------------------------------

_M64 = (1 << 64) - 1
_PRIME32_1 = 0x9E3779B1
_PRIME32_2 = 0x85EBCA77
_PRIME32_3 = 0xC2B2AE3D
_PRIME64_1 = 0x9E3779B185EBCA87
_PRIME64_2 = 0xC2B2AE3D27D4EB4F
_PRIME64_3 = 0x165667B19E3779F9
_PRIME64_4 = 0x85EBCA77C2B2AE63
_PRIME64_5 = 0x27D4EB2F165667C5

_SECRET = bytes.fromhex(
    "b8fe6c3923a44bbe7c01812cf721ad1cded46de9839097db7240a4a4b7b3671f"
    "cb79e64eccc0e578825ad07dccff7221b8084674f743248ee03590e6813a264c"
    "3c2852bb91c300cb88d0658b1b532ea371644897a20df94e3819ef46a9deacd8"
    "a8fa763fe39c343ff9dcbbc7c70b4f1d8a51e04bcdb45931c89f7ec9d9787364"
    "eac5ac8334d3ebc3c581a0fffa1363eb170ddd51b7f0da49d316552629d4689e"
    "2b16be587d47a1fc8ff8b8d17ad031ce45cb3a8f95160428afd7fbcabb4b407e"
)
_SECRET_SIZE = 192
_STRIPE_LEN = 64
_SECRET_CONSUME_RATE = 8
_MIDSIZE_STARTOFFSET = 3
_MIDSIZE_LASTOFFSET = 17
_SECRET_SIZE_MIN = 136
_SECRET_LASTACC_START = 7
_SECRET_MERGEACCS_START = 11


def _r64(b: bytes, i: int) -> int:
    return int.from_bytes(b[i : i + 8], "little")


def _r32(b: bytes, i: int) -> int:
    return int.from_bytes(b[i : i + 4], "little")


def _mul128_fold64(a: int, b: int) -> int:
    p = a * b
    return (p & _M64) ^ (p >> 64)


def _xorshift64(v: int, shift: int) -> int:
    return v ^ (v >> shift)


def _avalanche(h: int) -> int:
    """``XXH3_avalanche``."""
    h = _xorshift64(h, 37)
    h = (h * 0x165667919E3779F9) & _M64
    return _xorshift64(h, 32)


def _xxh64_avalanche(h: int) -> int:
    h ^= h >> 33
    h = (h * _PRIME64_2) & _M64
    h ^= h >> 29
    h = (h * _PRIME64_3) & _M64
    h ^= h >> 32
    return h


def _swap32(x: int) -> int:
    return int.from_bytes(x.to_bytes(4, "little"), "big")


def _swap64(x: int) -> int:
    return int.from_bytes(x.to_bytes(8, "little"), "big")


def _rotl32(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def _mix16b(data: bytes, i: int, s: int, seed: int) -> int:
    """``XXH3_mix16B``."""
    return _mul128_fold64(
        _r64(data, i) ^ ((_r64(_SECRET, s) + seed) & _M64),
        _r64(data, i + 8) ^ ((_r64(_SECRET, s + 8) - seed) & _M64),
    )


def _mix32b(acc, data: bytes, i1: int, i2: int, s: int, seed: int):
    """``XXH128_mix32B``."""
    lo, hi = acc
    lo = (lo + _mix16b(data, i1, s, seed)) & _M64
    lo ^= (_r64(data, i2) + _r64(data, i2 + 8)) & _M64
    hi = (hi + _mix16b(data, i2, s + 16, seed)) & _M64
    hi ^= (_r64(data, i1) + _r64(data, i1 + 8)) & _M64
    return lo, hi


def _finish_mid(acc, n: int, seed: int):
    lo, hi = acc
    h_lo = (lo + hi) & _M64
    h_hi = (lo * _PRIME64_1 + hi * _PRIME64_4 + ((n - seed) & _M64) * _PRIME64_2) & _M64
    return _avalanche(h_lo), (0 - _avalanche(h_hi)) & _M64


def _len_0to16(data: bytes, n: int, seed: int):
    if n > 8:
        bitflipl = ((_r64(_SECRET, 32) ^ _r64(_SECRET, 40)) - seed) & _M64
        bitfliph = ((_r64(_SECRET, 48) ^ _r64(_SECRET, 56)) + seed) & _M64
        input_lo = _r64(data, 0)
        input_hi = _r64(data, n - 8)
        p = (input_lo ^ input_hi ^ bitflipl) * _PRIME64_1
        lo, hi = p & _M64, p >> 64
        lo = (lo + ((n - 1) << 54)) & _M64
        input_hi ^= bitfliph
        hi = (hi + input_hi + (input_hi & 0xFFFFFFFF) * (_PRIME32_2 - 1)) & _M64
        lo ^= _swap64(hi)
        p = lo * _PRIME64_2
        h_lo, h_hi = p & _M64, p >> 64
        h_hi = (h_hi + hi * _PRIME64_2) & _M64
        return _avalanche(h_lo), _avalanche(h_hi)
    if n >= 4:
        seed ^= _swap32(seed & 0xFFFFFFFF) << 32
        input_64 = _r32(data, 0) + (_r32(data, n - 4) << 32)
        bitflip = ((_r64(_SECRET, 16) ^ _r64(_SECRET, 24)) + seed) & _M64
        p = (input_64 ^ bitflip) * ((_PRIME64_1 + (n << 2)) & _M64)
        lo, hi = p & _M64, p >> 64
        hi = (hi + (lo << 1)) & _M64
        lo ^= hi >> 3
        lo = _xorshift64(lo, 35)
        lo = (lo * 0x9FB21C651E98DF25) & _M64
        lo = _xorshift64(lo, 28)
        return lo, _avalanche(hi)
    if n:
        c1, c2, c3 = data[0], data[n >> 1], data[n - 1]
        combinedl = (c1 << 16) | (c2 << 24) | c3 | (n << 8)
        combinedh = _rotl32(_swap32(combinedl), 13)
        bitflipl = ((_r32(_SECRET, 0) ^ _r32(_SECRET, 4)) + seed) & _M64
        bitfliph = ((_r32(_SECRET, 8) ^ _r32(_SECRET, 12)) - seed) & _M64
        return (
            _xxh64_avalanche(combinedl ^ bitflipl),
            _xxh64_avalanche(combinedh ^ bitfliph),
        )
    bitflipl = _r64(_SECRET, 64) ^ _r64(_SECRET, 72)
    bitfliph = _r64(_SECRET, 80) ^ _r64(_SECRET, 88)
    return _xxh64_avalanche(seed ^ bitflipl), _xxh64_avalanche(seed ^ bitfliph)


def _len_17to128(data: bytes, n: int, seed: int):
    acc = ((n * _PRIME64_1) & _M64, 0)
    if n > 32:
        if n > 64:
            if n > 96:
                acc = _mix32b(acc, data, 48, n - 64, 96, seed)
            acc = _mix32b(acc, data, 32, n - 48, 64, seed)
        acc = _mix32b(acc, data, 16, n - 32, 32, seed)
    acc = _mix32b(acc, data, 0, n - 16, 0, seed)
    return _finish_mid(acc, n, seed)


def _len_129to240(data: bytes, n: int, seed: int):
    rounds = n // 32
    acc = ((n * _PRIME64_1) & _M64, 0)
    for i in range(4):
        acc = _mix32b(acc, data, 32 * i, 32 * i + 16, 32 * i, seed)
    acc = (_avalanche(acc[0]), _avalanche(acc[1]))
    for i in range(4, rounds):
        acc = _mix32b(
            acc, data, 32 * i, 32 * i + 16, _MIDSIZE_STARTOFFSET + 32 * (i - 4), seed
        )
    acc = _mix32b(
        acc,
        data,
        n - 16,
        n - 32,
        _SECRET_SIZE_MIN - _MIDSIZE_LASTOFFSET - 16,
        (0 - seed) & _M64,
    )
    return _finish_mid(acc, n, seed)


def _accumulate_512(acc: list, data: bytes, i: int, s: int) -> None:
    for k in range(8):
        data_val = _r64(data, i + 8 * k)
        data_key = data_val ^ _r64(_SECRET, s + 8 * k)
        acc[k ^ 1] = (acc[k ^ 1] + data_val) & _M64
        acc[k] = (acc[k] + (data_key & 0xFFFFFFFF) * (data_key >> 32)) & _M64


def _scramble(acc: list, s: int) -> None:
    for k in range(8):
        a = _xorshift64(acc[k], 47) ^ _r64(_SECRET, s + 8 * k)
        acc[k] = (a * _PRIME32_1) & _M64


def _merge_accs(acc: list, s: int, start: int) -> int:
    r = start
    for k in range(4):
        r += _mul128_fold64(
            acc[2 * k] ^ _r64(_SECRET, s + 16 * k),
            acc[2 * k + 1] ^ _r64(_SECRET, s + 16 * k + 8),
        )
    return _avalanche(r & _M64)


def _hash_long(data: bytes, n: int):
    """``XXH3_hashLong_128b_internal`` with the default secret."""
    acc = [
        _PRIME32_3,
        _PRIME64_1,
        _PRIME64_2,
        _PRIME64_3,
        _PRIME64_4,
        _PRIME32_2,
        _PRIME64_5,
        _PRIME32_1,
    ]
    per_block = (_SECRET_SIZE - _STRIPE_LEN) // _SECRET_CONSUME_RATE
    block_len = _STRIPE_LEN * per_block
    nb_blocks = (n - 1) // block_len
    for b in range(nb_blocks):
        for k in range(per_block):
            _accumulate_512(
                acc, data, b * block_len + k * _STRIPE_LEN, k * _SECRET_CONSUME_RATE
            )
        _scramble(acc, _SECRET_SIZE - _STRIPE_LEN)
    stripes = ((n - 1) - block_len * nb_blocks) // _STRIPE_LEN
    for k in range(stripes):
        _accumulate_512(
            acc, data, nb_blocks * block_len + k * _STRIPE_LEN, k * _SECRET_CONSUME_RATE
        )
    _accumulate_512(
        acc, data, n - _STRIPE_LEN, _SECRET_SIZE - _STRIPE_LEN - _SECRET_LASTACC_START
    )
    lo = _merge_accs(acc, _SECRET_MERGEACCS_START, (n * _PRIME64_1) & _M64)
    hi = _merge_accs(
        acc,
        _SECRET_SIZE - 64 - _SECRET_MERGEACCS_START,
        ~(n * _PRIME64_2) & _M64,
    )
    return lo, hi


def xxh3_128(data: bytes) -> tuple[int, int]:
    """``XXH3_128bits(data)``: ``(low64, high64)``."""
    n = len(data)
    if n <= 16:
        return _len_0to16(data, n, 0)
    if n <= 128:
        return _len_17to128(data, n, 0)
    if n <= 240:
        return _len_129to240(data, n, 0)
    return _hash_long(data, n)


def rlang_hash(x: RObj) -> str:
    """rlang's ``hash(x)``."""
    lo, hi = xxh3_128(r_serialize_body(x))
    return f"{hi:016x}{lo:016x}"
