"""
R-style formula parser + design-matrix generator.

Consumes a formula string in R syntax — WR fixed-effects ops (+, -, *, :, /,
^, %in%, .), lme4 random-effect bars ((... | g), (... || g)), and mgcv smooth
constructors (s, te, ti, t2) — and emits whatever design matrices the formula
implies: X always, Z/Lambdat/theta if bars appear, per-smooth blocks if smooth
constructors appear.

The layers are tokenizer (:func:`tokenize`), parser (:func:`parse`), term
algebra (:func:`expand`, producing R-compatible term labels) and
materialization (:func:`materialize`, :func:`materialize_bars`,
:func:`materialize_smooths`). :func:`prepare_design` is the entry point every
model class consumes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import combinations
from types import MappingProxyType

from hea._rformat import _C_ESCAPES, r_encode_string

__all__ = [
    "BinOp",
    "Call",
    "Design",
    "Dot",
    "Empty",
    "ExpandedFormula",
    "Formula",
    "Literal",
    "Name",
    "Paren",
    "ParseError",
    "ReTerms",
    "SmoothBlock",
    "Subscript",
    "Term",
    "Token",
    "UnaryOp",
    "deparse",
    "expand",
    "is_matrix_col",
    "long_form_view",
    "materialize",
    "materialize_bars",
    "materialize_smooths",
    "matrix_to_2d",
    "normalize_data",
    "parse",
    "prepare_design",
    "tokenize",
]


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    value: str
    pos: int


class ParseError(ValueError):
    """Raised when a formula can't be tokenized or parsed."""


_SINGLE_OPS = {
    "~": "TILDE",
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "^": "CARET",
    ":": "COLON",
    "(": "LPAREN",
    ")": "RPAREN",
    ",": "COMMA",
    "=": "EQUALS",
    "$": "DOLLAR",
    "[": "LBRACKET",
    "]": "RBRACKET",
    "<": "LT",
    ">": "GT",
    "!": "BANG",
}


def _isdigit(c: str) -> bool:
    """C's ``isdigit``: 0-9 only, which is all gram.y reads as digits."""
    return "0" <= c <= "9"


def _skip_space(c: str) -> bool:
    """gram.y ``SkipSpace``: a space, tab or form feed, or a non-ASCII
    character R's tables class as blank."""
    return c in " \t\f" or (c >= "\x80" and iswblank(c))


def tokenize(src: str) -> list[Token]:
    """Split an R-flavoured formula string into tokens.

    Handles: WR operators, lme4 |/||, mgcv call syntax with kwargs, dotted
    identifiers (`stack.loss`), standalone `.` (all-vars sentinel), numbers,
    quoted strings, backticked identifiers, R keywords (TRUE, FALSE, NA), and
    %op% (custom infix like %in%).

    Characters are gram.y's: blanks are a space, tab, form feed or a wide
    blank of R's tables; a newline is skipped, as within the parentheses
    of the call a formula is given to, and ``#`` starts a comment; digits
    are ASCII; a symbol starts with ``.`` or an alphabetic character and
    goes on in alphanumerics, ``.`` and ``_`` (R's classes).
    """
    i, n = 0, len(src)
    out: list[Token] = []

    while i < n:
        c = src[i]

        if _skip_space(c) or c == "\n":
            i += 1
            continue

        if c == "#":
            while i < n and src[i] != "\n":
                i += 1
            continue

        if c == "|" and i + 1 < n and src[i + 1] == "|":
            out.append(Token("DOUBLE_BAR", "||", i))
            i += 2
            continue

        if c == "|":
            out.append(Token("BAR", "|", i))
            i += 1
            continue

        if c == "&" and i + 1 < n and src[i + 1] == "&":
            out.append(Token("DOUBLE_AMP", "&&", i))
            i += 2
            continue

        if c == "&":
            out.append(Token("AMP", "&", i))
            i += 1
            continue

        if i + 1 < n and src[i : i + 2] in ("==", "!=", "<=", ">="):
            kind = {"==": "EQEQ", "!=": "NEQ", "<=": "LE", ">=": "GE"}[src[i : i + 2]]
            out.append(Token(kind, src[i : i + 2], i))
            i += 2
            continue

        if c == "%":
            j = src.find("%", i + 1)
            if j == -1:
                raise ParseError(f"unterminated %op% at {i}")
            out.append(Token("PERCENT_OP", src[i : j + 1], i))
            i = j + 1
            continue

        if c == ":" and src[i + 1 : i + 2] == ":":
            # gram.y: ``::`` is NS_GET, ``:::`` NS_GET_INT
            if src[i + 2 : i + 3] == ":":
                out.append(Token("NS_GET_INT", ":::", i))
                i += 3
            else:
                out.append(Token("NS_GET", "::", i))
                i += 2
            continue

        if c in _SINGLE_OPS:
            out.append(Token(_SINGLE_OPS[c], c, i))
            i += 1
            continue

        if _isdigit(c) or (c == "." and i + 1 < n and _isdigit(src[i + 1])):
            j = _numeric_value(src, i)
            out.append(Token("NUMBER", src[i:j], i))
            i = j
            continue

        if c == '"' or c == "'":
            quote = c
            j = i + 1
            while j < n and src[j] != quote:
                j += 2 if src[j] == "\\" and j + 1 < n else 1
            if j >= n:
                raise ParseError(f"unterminated string at {i}")
            out.append(Token("STRING", src[i + 1 : j], i))
            i = j + 1
            continue

        if c == "`":
            j = i + 1
            while j < n and src[j] != "`":
                j += 1
            if j >= n:
                raise ParseError(f"unterminated backtick at {i}")
            out.append(Token("IDENT", src[i + 1 : j], i))
            i = j + 1
            continue

        if c == "." or iswalpha(c):
            j = i + 1
            while j < n and (src[j] in "._" or iswalnum(src[j])):
                j += 1
            ident = src[i:j]
            out.append(
                Token("DOT", ident, i) if ident == "." else Token("IDENT", ident, i)
            )
            i = j
            continue

        raise ParseError(f"unexpected character {c!r} at {i}")

    out.append(Token("EOF", "", n))
    return out


_DBL_MAX = 1.7976931348623157e308


def _numeric_value(src: str, i: int) -> int:
    """gram.y's ``NumericValue``: where the numeric constant that starts at
    ``src[i]`` ends, its ``L`` (integer) or ``i`` (complex) suffix
    included. Digits, one ``.`` and an ``e`` exponent, or ``0x`` and hex
    digits with a ``p`` exponent; a malformed exponent or a ``0x`` without
    digits is R's syntax error."""
    n = len(src)
    c = src[i]
    seendot = 1 if c == "." else 0
    seenexp = False
    last = c
    count = 1
    j = i + 1
    while True:
        c = src[j] if j < n else ""
        if not (c and (_isdigit(c) or c in ".eExXL")):
            break
        count += 1
        if c == "L":
            j += 1
            break
        if c in "xX":
            if count > 2 or last != "0":
                break
            j += 1
            nd = 0
            while j < n and (_isdigit(src[j]) or src[j] in "abcdefABCDEF."):
                if src[j] == ".":
                    if seendot:
                        raise ParseError(f"unexpected numeric constant at {i}")
                    seendot = 1
                j += 1
                nd += 1
            if nd == 0:
                raise ParseError(f"unexpected numeric constant at {i}")
            if j < n and src[j] in "pP":
                j += 1
                if not (j < n and (_isdigit(src[j]) or src[j] in "+-")):
                    raise ParseError(f"unexpected numeric constant at {i}")
                if src[j] in "+-":
                    j += 1
                nd = 0
                while j < n and _isdigit(src[j]):
                    j += 1
                    nd += 1
                if nd == 0:
                    raise ParseError(f"unexpected numeric constant at {i}")
            c = src[j] if j < n else ""
            if c == "L":
                j += 1
            break
        if c in "eE":
            if seenexp:
                break
            seenexp = True
            seendot = seendot if seendot == 1 else 2
            j += 1
            c = src[j] if j < n else ""
            if not (c and (_isdigit(c) or c in "+-")):
                raise ParseError(f"unexpected numeric constant at {i}")
            if c in "+-":
                j += 1
                c = src[j] if j < n else ""
                if not (c and _isdigit(c)):
                    raise ParseError(f"unexpected numeric constant at {i}")
        if c == ".":
            if seendot:
                break
            seendot = 1
        j += 1
        last = c
    if c == "i":
        j += 1
    return j


def _c_int(a: float) -> int:
    """C's ``(int) a`` as arm64 converts: toward zero, saturating at the
    int range, NaN to 0."""
    if math.isnan(a):
        return 0
    if a >= 2147483647.0:
        return 2147483647
    if a <= -2147483648.0:
        return -2147483648
    return int(a)


def _num_const(text: str, *, warn: bool = True) -> Literal:
    """gram.y's ``NumericValue``'s constant for the token ``text``: with an
    ``L`` suffix the integer (``mkInt``) when ``R_atof`` gives a whole
    number of the int range, else, with R's warning, the double;
    without, the double (``mkFloat``); with an ``i`` suffix the complex
    constant (``mkComplex``), a zero real part and the imaginary part
    ``R_atof`` reads."""
    if text.endswith("i"):
        return Literal(complex(0.0, _r_atof(text[:-1])), "complex")
    if not text.endswith("L"):
        exact_int = text.isdigit() and len(text) <= 15
        return Literal(int(text) if exact_int else _r_atof(text), "num")
    body = text[:-1]
    hexa = body[:2] in ("0x", "0X")
    seendot = "." in body
    # a hex digit can be an e, so a hex constant's exponent is its p
    seenexp = any(ch in body for ch in ("pP" if hexa else "eE"))
    a = _r_atof(body)
    b = _c_int(a)
    if a != b:
        if warn:
            if seendot and not seenexp:
                msg = f"integer literal {text} contains decimal; using numeric value"
            else:
                msg = f"non-integer value {text} qualified with L; using numeric value"
            warnings.warn(msg, UserWarning, stacklevel=3)
        return Literal(a, "num")
    if warn and seendot and not seenexp:
        warnings.warn(
            f"integer literal {text} contains unnecessary decimal point",
            UserWarning,
            stacklevel=3,
        )
    return Literal(b, "num", integer=True)


def _r_atof_hex(text: str) -> float:
    """util.c's ``R_strtod5`` for a ``0x`` constant: the hex digits
    accumulated as ``16 * ans + d``, those after a ``.`` counted four bits
    each, then scaled by two to the ``p`` exponent less those bits (the
    fraction divided out first when that would underflow the factor)."""
    n = len(text)
    ans = 0.0
    exph = -1
    i = 2
    while i < n:
        ch = text[i]
        if "0" <= ch <= "9":
            ans = 16 * ans + (ord(ch) - 48)
        elif "a" <= ch <= "f":
            ans = 16 * ans + (ord(ch) - 97 + 10)
        elif "A" <= ch <= "F":
            ans = 16 * ans + (ord(ch) - 65 + 10)
        elif ch == ".":
            exph = 0
            i += 1
            continue
        else:
            break
        if exph >= 0:
            exph += 4
        i += 1
    expn = 0
    if i < n and text[i] in "pP":
        i += 1
        expsign = 1
        if i < n and text[i] in "+-":
            expsign = -1 if text[i] == "-" else 1
            i += 1
        e = 0
        ndig = 0
        while i < n and _isdigit(text[i]):
            e = e * 10 + (ord(text[i]) - 48) if e < 9999 else e
            i += 1
            ndig += 1
        if ndig == 0:
            return float("nan")
        expn += expsign * e
    if ans != 0.0:
        p2 = 2.0
        if exph > 0:
            if expn - exph < -122:
                fac = 1.0
                k = exph
                while k:
                    if k & 1:
                        fac *= p2
                    k >>= 1
                    p2 *= p2
                ans /= fac
                p2 = 2.0
            else:
                expn -= exph
        fac = 1.0
        k = -expn if expn < 0 else expn
        while k:
            if k & 1:
                fac *= p2
            k >>= 1
            p2 *= p2
        ans = ans / fac if expn < 0 else ans * fac
    return ans


def _r_atof(text: str) -> float:
    """util.c's ``R_strtod5`` for a decimal numeric constant, as R's parser
    reads one, in double arithmetic: the digits accumulated as ``10 * ans +
    d`` (one contracted multiply-add, as R's build compiles it), then scaled by a power of ten built by repeated squaring (divided
    for a negative exponent, the scale inverted below ``1e-307``); a ``0x``
    constant by :func:`_r_atof_hex`."""
    if len(text) > 2 and text[0] == "0" and text[1] in "xX":
        return _r_atof_hex(text)
    i = 0
    n = len(text)
    ans = 0.0
    ndigits = 0
    expn = 0
    while i < n and _isdigit(text[i]):
        ans = _rfma(10.0, ans, float(ord(text[i]) - 48))
        i += 1
        ndigits += 1
    if i < n and text[i] == ".":
        i += 1
        while i < n and _isdigit(text[i]):
            ans = _rfma(10.0, ans, float(ord(text[i]) - 48))
            i += 1
            ndigits += 1
            expn -= 1
    if i < n and text[i] in "eE":
        i += 1
        expsign = 1
        if i < n and text[i] in "+-":
            expsign = -1 if text[i] == "-" else 1
            i += 1
        e = 0
        while i < n and _isdigit(text[i]):
            e = e * 10 + (ord(text[i]) - 48) if e < 9999 else e
            i += 1
        expn += expsign * e
    if expn + ndigits < -300:
        for _ in range(ndigits):
            ans /= 10.0
        expn += ndigits
    p10 = 10.0
    fac = 1.0
    if expn < -307:
        k = -expn
        while k:
            if k & 1:
                fac /= p10
            k >>= 1
            p10 *= p10
        ans *= fac
    elif expn < 0:
        k = -expn
        while k:
            if k & 1:
                fac *= p10
            k >>= 1
            p10 *= p10
        ans /= fac
    elif ans != 0.0:
        k = expn
        while k:
            if k & 1:
                fac *= p10
            k >>= 1
            p10 *= p10
        ans *= fac
    if ans > _DBL_MAX:
        return float("inf")
    return ans


@dataclass(slots=True)
class Name:
    ident: str


@dataclass(slots=True)
class Literal:
    value: int | float | complex | str | bool | None
    kind: str  # "num" | "complex" | "str" | "bool" | "NA"
    # an R integer constant (``1L``), which deparses with its ``L``
    integer: bool = False
    # a unary ``+`` written on a numeric constant: R's ``+`` call, which
    # evaluates to the constant and deparses with its sign
    plus: bool = False


@dataclass(slots=True)
class Dot:
    """The `.` sentinel — WR all-vars placeholder."""


@dataclass(slots=True)
class Empty:
    """A skipped positional arg, e.g. the middle slot in `C(f, , 1)`."""


@dataclass(slots=True)
class UnaryOp:
    op: str
    operand: Node


@dataclass(slots=True)
class BinOp:
    op: str
    left: Node
    right: Node


@dataclass(frozen=True, slots=True)
class Namespace:
    """The ``pkg::`` (gram.y's ``NS_GET``) or ``pkg:::`` (``NS_GET_INT``)
    before a call's function, and whether the package and the function
    were written as strings (``"pkg"::fn``, ``pkg::"fn"``), which deparse
    keeps."""

    pkg: str
    op: str = "::"
    pkg_str: bool = False
    fn_str: bool = False


@dataclass(slots=True)
class Call:
    """``fn(args..., name = value...)``. ``kwpos`` gives each named
    argument's place among the positional ones (the count before it), for
    R's matching of a name that is not a formal into ``...``. A name given
    twice keeps its first value in ``kwargs``, as ``[[`` finds it, and the
    call's arguments in the order written are then in ``items``. ``ns`` is
    the namespace a ``pkg::fn(...)`` call names: evaluation calls ``fn``
    from it, but a namespaced call is never one of the terms' specials
    (model.c matches those by a bare function symbol, and an offset by its
    text starting ``offset(``)."""

    fn: str
    args: list[Node]
    kwargs: dict[str, Node] = field(default_factory=dict)
    kwpos: dict[str, int] = field(default_factory=dict, compare=False, repr=False)
    items: tuple[tuple[str | None, Node], ...] | None = field(default=None, repr=False)
    ns: Namespace | None = None


@dataclass(slots=True)
class Paren:
    expr: Node


@dataclass(slots=True)
class Subscript:
    """`x[i]` — single-bracket indexing. Multi-index (`x[i, j]`) stored in `idx` as a list."""

    obj: Node
    idx: list[Node]


@dataclass(slots=True)
class Formula:
    lhs: Node | None
    rhs: Node


Node = Name | Literal | Dot | Empty | UnaryOp | BinOp | Call | Paren | Subscript


# R's gram.y precedence, loosest first: ``~``; ``|`` ``||``; ``&`` ``&&``;
# unary ``!`` (4); comparisons; binary ``+`` ``-``; ``*`` ``/``; ``%op%``;
# ``:``; unary ``-`` ``+`` (10); ``^`` (right-associative).
_BINOPS: dict[str, tuple[int, bool]] = {
    "TILDE": (1, False),
    "BAR": (2, False),
    "DOUBLE_BAR": (2, False),
    "AMP": (3, False),
    "DOUBLE_AMP": (3, False),
    "EQEQ": (5, False),
    "NEQ": (5, False),
    "LT": (5, False),
    "GT": (5, False),
    "LE": (5, False),
    "GE": (5, False),
    "PLUS": (6, False),
    "MINUS": (6, False),
    "STAR": (7, False),
    "SLASH": (7, False),
    "PERCENT_OP": (8, False),
    "COLON": (9, False),
    "CARET": (11, True),
}
_PREC_NOT = 4
_PREC_UMINUS = 10


class _Parser:
    __slots__ = ("i", "tokens")

    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.i = 0

    def peek(self, k: int = 0) -> Token:
        return self.tokens[self.i + k]

    def advance(self) -> Token:
        t = self.tokens[self.i]
        self.i += 1
        return t

    def expect(self, kind: str) -> Token:
        t = self.peek()
        if t.kind != kind:
            raise ParseError(f"expected {kind}, got {t.kind} ({t.value!r}) at {t.pos}")
        return self.advance()

    def parse_expr(self, min_prec: int) -> Node:
        left = self._parse_prefix()
        while True:
            t = self.peek()
            info = _BINOPS.get(t.kind)
            if info is None or info[0] < min_prec:
                break
            prec, right_assoc = info
            self.advance()
            next_min = prec if right_assoc else prec + 1
            right = self.parse_expr(next_min)
            left = BinOp(t.value, left, right)
        return left

    def _parse_prefix(self) -> Node:
        """A unary operator's operand holds the binary operators that bind
        tighter than it: ``-x^2`` is ``-(x^2)``, ``!a == b`` is
        ``!(a == b)``."""
        t = self.peek()
        if t.kind == "MINUS":
            self.advance()
            return UnaryOp("-", self.parse_expr(_PREC_UMINUS + 1))
        if t.kind == "PLUS":
            self.advance()
            operand = self.parse_expr(_PREC_UMINUS + 1)
            if (
                isinstance(operand, Literal)
                and operand.kind in ("num", "complex")
                and not operand.plus
            ):
                return replace(operand, plus=True)
            return UnaryOp("+", operand)
        if t.kind == "BANG":
            self.advance()
            return UnaryOp("!", self.parse_expr(_PREC_NOT + 1))
        return self._parse_postfix()

    def _parse_postfix(self) -> Node:
        left = self._parse_atom()
        while True:
            t = self.peek()
            if t.kind == "LBRACKET":
                self.advance()
                idx: list[Node] = []
                while self.peek().kind != "RBRACKET":
                    if self.peek().kind == "COMMA":
                        idx.append(Empty())
                        self.advance()
                        continue
                    idx.append(self.parse_expr(0))
                    if self.peek().kind == "COMMA":
                        self.advance()
                        continue
                    break
                self.expect("RBRACKET")
                left = Subscript(left, idx)
                continue
            if t.kind == "DOLLAR":
                self.advance()
                name_tok = self.expect("IDENT")
                left = BinOp("$", left, Name(name_tok.value))
                continue
            break
        return left

    def _parse_atom(self) -> Node:
        t = self.peek()
        if t.kind == "LBRACKET":
            self.advance()
            items: list[Node] = []
            while True:
                if self.peek().kind in ("COMMA", "RBRACKET"):
                    raise ParseError(
                        f"empty slot in [...] response list at {self.peek().pos}"
                    )
                items.append(self.parse_expr(0))
                if self.peek().kind != "COMMA":
                    break
                self.advance()
            self.expect("RBRACKET")
            return Call("cbind", items)
        if t.kind == "LPAREN":
            self.advance()
            e = self.parse_expr(0)
            self.expect("RPAREN")
            return Paren(e)
        if t.kind == "NUMBER":
            self.advance()
            return _num_const(t.value)
        if t.kind == "STRING":
            self.advance()
            if self.peek().kind in ("NS_GET", "NS_GET_INT"):
                return self._parse_namespaced(t)
            return Literal(t.value, "str")
        if t.kind == "DOT":
            self.advance()
            return Dot()
        if t.kind == "IDENT":
            self.advance()
            if self.peek().kind in ("NS_GET", "NS_GET_INT") and t.value not in (
                "TRUE",
                "FALSE",
                "NA",
            ):
                return self._parse_namespaced(t)
            if self.peek().kind == "LPAREN":
                return self._parse_call_tail(t.value)
            if t.value == "TRUE":
                return Literal(True, "bool")
            if t.value == "FALSE":
                return Literal(False, "bool")
            if t.value == "NA":
                return Literal(None, "NA")
            return Name(t.value)
        raise ParseError(f"unexpected token {t.kind} ({t.value!r}) at {t.pos}")

    def _parse_namespaced(self, pkg: Token) -> Node:
        """gram.y's ``SYMBOL NS_GET SYMBOL`` rules: a symbol or a string on
        each side of ``::`` or ``:::``. Followed by ``(`` it is the function
        of a call; alone it is the ``::`` call itself."""
        op = self.advance().value
        t = self.peek()
        if t.kind not in ("IDENT", "STRING"):
            raise ParseError(f"unexpected token {t.kind} ({t.value!r}) at {t.pos}")
        self.advance()
        pkg_str, fn_str = pkg.kind == "STRING", t.kind == "STRING"
        if self.peek().kind == "LPAREN":
            call = self._parse_call_tail(
                _decode_source_string(t.value) if fn_str else t.value
            )
            call.ns = Namespace(
                _decode_source_string(pkg.value) if pkg_str else pkg.value,
                op,
                pkg_str,
                fn_str,
            )
            return call
        left = Literal(pkg.value, "str") if pkg_str else Name(pkg.value)
        right = Literal(t.value, "str") if fn_str else Name(t.value)
        return BinOp(op, left, right)

    def _parse_call_tail(self, fn: str) -> Call:
        self.expect("LPAREN")
        args: list[Node] = []
        kwargs: dict[str, Node] = {}
        kwpos: dict[str, int] = {}
        items: list[tuple[str | None, Node]] = []
        repeated = False

        while self.peek().kind != "RPAREN":
            if self.peek().kind == "COMMA":
                args.append(Empty())
                items.append((None, args[-1]))
                self.advance()
                continue
            if self.peek().kind == "IDENT" and self.peek(1).kind == "EQUALS":
                name = self.advance().value
                self.advance()  # consume '='
                value = self.parse_expr(0)
                # an option is evaluated in the formula's environment, where
                # T and F are TRUE and FALSE; ``by`` names a data variable
                if (
                    name != "by"
                    and isinstance(value, Name)
                    and value.ident in ("T", "F")
                ):
                    value = Literal(value.ident == "T", "bool")
                items.append((name, value))
                if name in kwargs:
                    repeated = True
                else:
                    kwargs[name] = value
                    kwpos[name] = len(args)
            else:
                args.append(self.parse_expr(0))
                items.append((None, args[-1]))
            if self.peek().kind == "COMMA":
                self.advance()
                continue
            if self.peek().kind == "RPAREN":
                break
            t = self.peek()
            raise ParseError(
                f"expected , or ) in call to {fn!r}, got {t.kind} at {t.pos}"
            )

        self.expect("RPAREN")
        return Call(fn, args, kwargs, kwpos, tuple(items) if repeated else None)


@lru_cache(maxsize=1024)
def parse(src: str) -> Formula:
    """Parse an R-style formula string into an AST.

    Accepts one-sided (`~ x + y`) and two-sided (`y ~ x + y`) formulas. For a
    bare expression (no tilde), returns `Formula(lhs=None, rhs=expr)`.

    hea-dialect sugar: `[y1, y2]` is an alias for `cbind(y1, y2)` — identical
    semantics in every position, including the binomial `[succ, fail]`
    two-column form. `cbind` stays canonical; `deparse` and translate always
    emit `cbind(...)`, never `[...]`.

    The result is **cached by source string and shared** across callers, so
    treat the returned ``Formula`` and its AST nodes as immutable — never
    mutate them in place. ``expand`` rebuilds its output fresh from the parse
    (it never mutates the input), so this is safe; the repeated-fit workloads
    (bootstrap / CV / ``anova`` refits / ``simulate``) re-call with the same
    formula string and hit the cache instead of re-tokenizing/re-parsing.
    """
    tokens = tokenize(src)
    p = _Parser(tokens)

    if p.peek().kind == "TILDE":
        p.advance()
        rhs = p.parse_expr(0)
        p.expect("EOF")
        return Formula(lhs=None, rhs=rhs)

    expr = p.parse_expr(0)
    p.expect("EOF")
    if isinstance(expr, BinOp) and expr.op == "~":
        return Formula(lhs=expr.left, rhs=expr.right)
    return Formula(lhs=None, rhs=expr)


# names.c's PP_BINARY2 and PP_DOLLAR operators, which deparse.c writes
# without spaces; a user ``%op%`` deparses as PP_BINARY, spaced
_TIGHT_BINOPS = frozenset({"/", "^", "%%", "%/%", ":", "::", ":::", "$", "@"})

_R_SOURCE_ESCAPES = {
    "\\": "\\",
    '"': '"',
    "'": "'",
    "`": "`",
    **{v: k for k, v in _C_ESCAPES.items()},
}


def _decode_source_string(raw: str) -> str:
    """The value of a string literal from its source text between the
    quotes: R's single-character escapes resolved."""
    if "\\" not in raw:
        return raw
    out = []
    i = 0
    while i < len(raw):
        if raw[i] == "\\" and i + 1 < len(raw) and raw[i + 1] in _R_SOURCE_ESCAPES:
            out.append(_R_SOURCE_ESCAPES[raw[i + 1]])
            i += 2
            continue
        out.append(raw[i])
        i += 1
    return "".join(out)


def _quotify(name: str) -> str:
    """deparse.c's ``quotify(name, '`')``: a syntactic (or empty) name as
    is, any other name backquoted."""
    if not name or r_is_valid_name(name):
        return name
    return r_encode_string(name, "`")


@lru_cache(maxsize=1024)
def _deparse_num(value) -> str:
    """A numeric constant as ``deparse`` writes it: ``formatReal`` at
    ``DBL_DIG`` (15) significant digits."""
    from ._rformat import r_format_num

    return r_format_num([float(value)], digits=15)[0]


_TYPED_NA = frozenset(("NA_real_", "NA_integer_", "NA_character_"))


def interpret_gam_literals(formula):
    """A gam formula's constants as mgcv reads them. interpret.gam rebuilds
    the formula from the text of its terms (mgcv.r:304-308, 366-368, 388,
    392): each smooth is evaluated from its term label, and the response,
    parametric terms and offsets are pasted into new formulas. That text
    is ``deparse``'s, which writes a number at 15 significant digits and a
    typed ``NA`` as plain, logical, ``NA``. So each number that the round
    trip changes is replaced by its deparse, and each typed ``NA`` by
    ``NA``; the rest of the text is kept. A list or tuple of formulas is
    treated element by element; anything that is not a string is returned
    unchanged."""
    if isinstance(formula, (list, tuple)):
        return type(formula)(interpret_gam_literals(f) for f in formula)
    if not isinstance(formula, str):
        return formula
    out: list[str] = []
    last = 0
    for t in tokenize(formula):
        if t.kind == "NUMBER":
            if t.value.isdigit() and len(t.value) <= 15:
                continue
            lit = _num_const(t.value, warn=False)
            if lit.integer:
                continue
            if lit.kind == "complex":
                im = lit.value.imag
                if not math.isfinite(im):
                    continue
                text = _deparse_num(im)
                if _r_atof(text) == im:
                    continue
                text += "i"
            else:
                text = _deparse_num(lit.value)
                if _r_atof(text) == lit.value:
                    continue
        elif t.kind == "IDENT" and t.value in _TYPED_NA and formula[t.pos] != "`":
            text = "NA"
        else:
            continue
        out.append(formula[last : t.pos])
        out.append(text)
        last = t.pos + len(t.value)
    if not out:
        return formula
    out.append(formula[last:])
    return "".join(out)


def _deparse(node) -> str:
    if isinstance(node, Name):
        return _quotify(node.ident)
    if isinstance(node, Literal):
        if node.plus:
            text = _deparse(replace(node, plus=False))
            return f"+({text})" if node.kind == "complex" else f"+{text}"
        if node.integer:
            return f"{node.value}L"
        if node.kind == "num":
            return _deparse_num(node.value)
        if node.kind == "str":
            return r_encode_string(_decode_source_string(node.value), '"')
        if node.kind == "bool":
            return "TRUE" if node.value else "FALSE"
        if node.kind == "NA":
            return "NA"
        if node.kind == "complex":
            return _deparse_complex(node.value)
        return str(node.value)
    if isinstance(node, Dot):
        return "."
    if isinstance(node, Empty):
        return ""
    if isinstance(node, UnaryOp):
        return f"{node.op}{_deparse_operand(node.operand, node.op, None)}"
    if isinstance(node, BinOp):
        sep = node.op if node.op in _TIGHT_BINOPS else f" {node.op} "
        left = _deparse_operand(node.left, node.op, True)
        return f"{left}{sep}{_deparse_operand(node.right, node.op, False)}"
    if isinstance(node, Paren):
        return f"({_deparse(node.expr)})"
    if isinstance(node, Subscript):
        obj = _deparse_operand(node.obj, "[", True)
        return f"{obj}[{', '.join(_deparse(i) for i in node.idx)}]"
    if isinstance(node, Call):
        parts = [
            _deparse(v) if k is None else f"{k} = {_deparse(v)}"
            for k, v in _call_items(node)
        ]
        return f"{_call_fn_text(node, node.fn)}({', '.join(parts)})"
    raise TypeError(f"cannot deparse {type(node).__name__}")


def _deparse_complex(z: complex) -> str:
    """A complex constant as deparse writes it: ``EncodeComplex``'s
    ``Re+Imi``, the real part and the imaginary part's magnitude each
    ``formatReal``'d at 15 digits (formatComplex since R 4.4); with a NaN
    real or a non-finite imaginary part deparse.c's ``complex(real=,
    imaginary=)``."""
    if math.isnan(z.real) or not math.isfinite(z.imag):
        re, im = _deparse_num(z.real), _deparse_num(z.imag)
        return f"complex(real={re}, imaginary={im})"
    im = _deparse_num(abs(z.imag))
    sign = "-" if z.imag < 0 and im != "0" else "+"
    return f"{_deparse_num(z.real + 0.0)}{sign}{im}i"


# names.c's operators above PREC_SUM that deparse writes with an operand.
_ABOVE_SUM_OPS = frozenset(("*", "/", "^", ":", "$", "@", "::", ":::", "["))


def _complex_needs_parens(node, op: str, left: bool | None) -> bool:
    """deparse.c's ``needsparens`` for an operand that is a complex
    constant: under an operator tighter than ``+`` (a unary ``+`` or ``-``
    is a sign, tighter still; a user ``%op%`` is ``PREC_PERCENT``) or on
    the right of a binary ``+`` or ``-``. ``left`` is None for the operand
    of a unary operator."""
    if not (isinstance(node, Literal) and node.kind == "complex" and not node.plus):
        return False
    if left is None:
        return op in ("+", "-")
    if op in ("+", "-"):
        return not left
    return op in _ABOVE_SUM_OPS or (len(op) > 1 and op[0] == op[-1] == "%")


def _deparse_operand(node, op: str, left: bool | None) -> str:
    text = _deparse(node)
    return f"({text})" if _complex_needs_parens(node, op, left) else text


def _call_fn_text(node: Call, bare: str) -> str:
    """A call's function as deparse writes it: ``bare`` for a plain one;
    for a namespaced one the ``::`` call, ``pkg::fn``, each side a quoted
    string where it was written as one."""
    ns = node.ns
    if ns is None:
        return bare
    pkg = r_encode_string(ns.pkg, '"') if ns.pkg_str else _quotify(ns.pkg)
    fn = r_encode_string(node.fn, '"') if ns.fn_str else _quotify(node.fn)
    return f"{pkg}{ns.op}{fn}"


def map_call_args(node: Call, f) -> Call:
    """``node`` with ``f`` applied to each of its arguments: the same
    function, namespace and argument names, in the order written."""
    return Call(
        node.fn,
        [f(a) for a in node.args],
        {k: f(v) for k, v in node.kwargs.items()},
        dict(node.kwpos),
        None if node.items is None else tuple((k, f(v)) for k, v in node.items),
        node.ns,
    )


def _call_items(node: Call) -> list[tuple[str | None, Node]]:
    """A call's arguments in the order written, ``(None, value)`` for a
    positional one: each named argument after the ``kwpos`` positional ones
    that preceded it, at the end when its place is not recorded."""
    if node.items is not None:
        return list(node.items)
    nargs = len(node.args)
    out: list[tuple[str | None, Node]] = []
    for pos in range(nargs + 1):
        out.extend(
            (k, v) for k, v in node.kwargs.items() if node.kwpos.get(k, nargs) == pos
        )
        if pos < nargs:
            out.append((None, node.args[pos]))
    return out


def deparse(node) -> str:
    """Public deparser: canonical R-style source for any AST node."""
    return _deparse(node)


class _DeparseBuffer:
    """deparse.c's line buffer: ``print2buff`` tabs over by the indent at
    the start of a line (four spaces a level for four levels, then two) and
    counts every character written, the indent included; ``writeline``
    closes the line."""

    __slots__ = ("cutoff", "indent", "len", "line", "lines", "startline")

    def __init__(self, cutoff: int):
        self.cutoff = cutoff
        self.lines: list[str] = []
        self.line: list[str] = []
        self.len = 0
        self.indent = 0
        self.startline = True

    def put(self, text: str) -> None:
        if self.startline:
            self.startline = False
            for i in range(1, self.indent + 1):
                self.put("    " if i <= 4 else "  ")
        self.line.append(text)
        self.len += len(text.encode())

    def writeline(self) -> None:
        self.lines.append("".join(self.line))
        self.line = []
        self.len = 0
        self.startline = True

    def linebreak(self, lbreak: bool) -> bool:
        if self.len > self.cutoff:
            if not lbreak:
                lbreak = True
                self.indent += 1
            self.writeline()
        return lbreak

    def args(self, items) -> None:
        """``args2buff``: ``name = value`` or ``value``, comma-separated,
        breaking after a comma once the line is past the cutoff."""
        lbreak = False
        for k, (name, value) in enumerate(items):
            if name is not None:
                self.put(_quotify(name))
                self.put(" = ")
            if not isinstance(value, Empty):
                self.node(value)
            if k < len(items) - 1:
                self.put(", ")
                lbreak = self.linebreak(lbreak)
        if lbreak:
            self.indent -= 1

    def node(self, node) -> None:
        if isinstance(node, Formula):
            if node.lhs is None:
                self.put("~")
                self.node(node.rhs)
            else:
                self.node(BinOp("~", node.lhs, node.rhs))
        elif isinstance(node, BinOp):
            self.operand(node.left, node.op, True)
            if node.op in _TIGHT_BINOPS:
                self.put(node.op)
                self.operand(node.right, node.op, False)
            else:
                self.put(" ")
                self.put(node.op)
                self.put(" ")
                lbreak = self.linebreak(False)
                self.operand(node.right, node.op, False)
                if lbreak:
                    self.indent -= 1
        elif isinstance(node, UnaryOp):
            self.put(node.op)
            self.operand(node.operand, node.op, None)
        elif isinstance(node, Paren):
            self.put("(")
            self.node(node.expr)
            self.put(")")
        elif isinstance(node, Call):
            self.put(_call_fn_text(node, _quotify(node.fn)))
            self.put("(")
            self.args(_call_items(node))
            self.put(")")
        elif isinstance(node, Subscript):
            self.operand(node.obj, "[", True)
            self.put("[")
            self.args([(None, i) for i in node.idx])
            self.put("]")
        else:
            self.put(_deparse(node))

    def operand(self, node, op: str, left: bool | None) -> None:
        parens = _complex_needs_parens(node, op, left)
        if parens:
            self.put("(")
        self.node(node)
        if parens:
            self.put(")")


def deparse_lines(node, cutoff: int = 60) -> list[str]:
    """``deparse(expr)``'s lines: a line is broken after a spaced binary
    operator or an argument comma once it is longer than ``cutoff`` bytes,
    and the continuation indented one level per open break."""
    buf = _DeparseBuffer(cutoff)
    buf.node(node)
    buf.writeline()
    return buf.lines


def expand_double_verts(node):
    """reformulas' ``expandDoubleVerts`` on a formula's right-hand side, as
    ``lFormula`` applies it before storing the formula: each ``(lhs || g)``
    becomes ``((1 | g) + (0 + t | g) + ...)``, one ``0 + t`` per term label
    of ``~lhs`` and ``1`` while ``lhs`` keeps its intercept, reparsed from
    that text as R does."""
    if isinstance(node, Paren):
        return Paren(expand_double_verts(node.expr))
    if isinstance(node, BinOp):
        if node.op == "||":
            lhs_ef = _bar_lhs_to_ef(node.left)
            newtrms = (["1"] if lhs_ef.intercept else []) + [
                f"0+{t.label}" for t in lhs_ef.terms
            ]
            g = _deparse(node.right)
            return parse("~(" + ")+(".join(f"{t}|{g}" for t in newtrms) + ")").rhs
        return BinOp(
            node.op, expand_double_verts(node.left), expand_double_verts(node.right)
        )
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, expand_double_verts(node.operand))
    return node


@dataclass(frozen=True, slots=True)
class Term:
    atoms: tuple  # tuple[Node, ...] — empty tuple = intercept
    _key: frozenset = field(
        init=False,
        repr=False,
        compare=False,
        hash=False,
        default_factory=frozenset,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "_key", frozenset(_deparse(a) for a in self.atoms))

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Term):
            return NotImplemented
        return self._key == other._key

    @property
    def label(self) -> str:
        """R-style label: atom-key joined by ':'. Intercept → '(Intercept)'."""
        if not self.atoms:
            return "(Intercept)"
        return ":".join(_deparse(a) for a in self.atoms)

    def union(self, other: Term) -> Term:
        """Merge two terms. Preserve first-seen order; dedupe by atom key."""
        seen = {_deparse(a) for a in self.atoms}
        merged = list(self.atoms)
        for a in other.atoms:
            k = _deparse(a)
            if k not in seen:
                seen.add(k)
                merged.append(a)
        return Term(tuple(merged))


_EMPTY_TERM = Term(atoms=())


@dataclass(slots=True)
class ExpandedFormula:
    """Result of WR term expansion.

    Fixed-effect side is a list of Terms plus an intercept flag. RE bars from
    lme4 are separated out (each an unextracted BinOp with op '|' or '||');
    mgcv smooth calls (`s`/`te`/`ti`/`t2`) are extracted into `smooths`.
    `offsets` holds the inner arg of every `offset(...)` call — those never
    contribute to the design matrix but are added directly to the linear
    predictor at fit time.
    """

    intercept: bool
    terms: list[Term] = field(default_factory=list)
    bars: list[BinOp] = field(default_factory=list)
    offsets: list = field(default_factory=list)
    smooths: list[Call] = field(default_factory=list)

    @property
    def term_labels(self) -> list[str]:
        return [t.label for t in self.terms]


def _is_bar(node) -> bool:
    if isinstance(node, BinOp) and node.op in ("|", "||"):
        return True
    return (
        isinstance(node, Paren)
        and isinstance(node.expr, BinOp)
        and node.expr.op in ("|", "||")
    )


def _bar_node(node) -> BinOp:
    """Return the underlying BinOp from a bar (stripping a possible Paren)."""
    if isinstance(node, Paren):
        return node.expr
    return node


def _split_additive(node) -> list[tuple[int, object]]:
    """Flatten top-level + / - into a list of signed subexpressions."""
    out: list[tuple[int, object]] = []

    def walk(n, sign):
        if isinstance(n, BinOp) and n.op == "+":
            walk(n.left, sign)
            walk(n.right, sign)
        elif isinstance(n, BinOp) and n.op == "-":
            walk(n.left, sign)
            walk(n.right, -sign)
        elif isinstance(n, UnaryOp) and n.op == "-":
            walk(n.operand, -sign)
        elif isinstance(n, UnaryOp) and n.op == "+":
            walk(n.operand, sign)
        else:
            out.append((sign, n))

    walk(node, +1)
    return out


def _expand_non_additive(node, bars_as_terms: bool = False) -> list[Term]:
    """Expand a subexpression that has no top-level + or -; a bar as
    :func:`_expand_toplevel` takes it."""
    if _is_bar(node):
        return [Term((_bar_node(node),))] if bars_as_terms else []
    if isinstance(node, Paren):
        return _expand_toplevel(node.expr, bars_as_terms)
    if isinstance(node, BinOp):
        if node.op == "*":
            L = _expand_toplevel(node.left, bars_as_terms)
            R = _expand_toplevel(node.right, bars_as_terms)
            return _dedup(L + R + _interact(L, R))
        if node.op in (":", "%in%"):
            return _interact(
                _expand_toplevel(node.left, bars_as_terms),
                _expand_toplevel(node.right, bars_as_terms),
            )
        if node.op == "/":
            L = _expand_toplevel(node.left, bars_as_terms)
            R = _expand_toplevel(node.right, bars_as_terms)
            parent = _EMPTY_TERM
            for t in L:
                parent = parent.union(t)
            nested = [parent.union(t) for t in R]
            return _dedup(L + nested)
        if node.op == "^":
            if not (isinstance(node.right, Literal) and node.right.kind == "num"):
                return [Term((node,))]
            L = _expand_toplevel(node.left, bars_as_terms)
            return _power_expand(L, int(node.right.value))
    return [Term((node,))]


def _expand_toplevel(node, bars_as_terms: bool = False) -> list[Term]:
    """Expand at a level where + and - still count as formula operators.
    A random-effect bar is skipped, or with ``bars_as_terms`` a term of
    its own (one variable, as R's ``terms`` sees it)."""
    pieces = _split_additive(node)
    added: list[Term] = []
    removed: list[Term] = []
    for sign, sub in pieces:
        if _is_bar(sub):
            if bars_as_terms:
                (added if sign > 0 else removed).append(Term((_bar_node(sub),)))
            continue
        if isinstance(sub, Literal) and sub.kind == "num":
            if sub.value == 1:
                (added if sign > 0 else removed).append(_EMPTY_TERM)
                continue
            if sub.value == 0:
                (removed if sign > 0 else added).append(_EMPTY_TERM)
                continue
        sub_terms = _expand_non_additive(sub, bars_as_terms)
        for t in sub_terms:
            (added if sign > 0 else removed).append(t)

    result: list[Term] = []
    seen: set[Term] = set()
    for t in added:
        if t not in seen:
            seen.add(t)
            result.append(t)
    removed_set = set(removed)
    return [t for t in result if t not in removed_set]


def _interact(L: list[Term], R: list[Term]) -> list[Term]:
    return [lt.union(r) for lt in L for r in R]


def _power_expand(L: list[Term], n: int) -> list[Term]:
    out: list[Term] = []
    for k in range(1, n + 1):
        for combo in combinations(L, k):
            term = _EMPTY_TERM
            for t in combo:
                term = term.union(t)
            out.append(term)
    return _dedup(out)


def _dedup(ts: list[Term]) -> list[Term]:
    seen: set[Term] = set()
    out: list[Term] = []
    for t in ts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _collect_bars(node) -> list[BinOp]:
    """Find every `Paren(BinOp('|'|'||', ...))` reachable through + / - / unary."""
    bars: list[BinOp] = []

    def walk(n):
        if _is_bar(n):
            bars.append(_bar_node(n))
            return
        if isinstance(n, BinOp) and n.op in ("+", "-"):
            walk(n.left)
            walk(n.right)
        elif isinstance(n, UnaryOp):
            walk(n.operand)

    walk(node)
    return bars


# R's ExpandDots: for each operator, the operators of the value that put a
# ``.`` in parentheses as its left and as its right operand.
_DOT_PARENS = {
    "-": ({"+", "-"}, {"+", "-"}),
    "*": ({"+", "-"}, {"+", "-"}),
    "/": ({"+", "-"}, {"+", "-"}),
    ":": ({"+", "-", "*", "/"}, {"+", "-"}),
    "^": ({"+", "-", "*", "/", ":"}, {"+", "-"}),
}


def _expand_dot(node, data_columns: list[str], response_names: set[str]):
    """R's ``ExpandDots``: substitute every `Dot()` in the tree with `col1 +
    col2 + ...` over the non-response data columns, in parentheses where
    it is an operand of ``-``, ``*``, ``/``, ``:`` or ``^``. Returns a new
    node.
    """
    skip = response_names | {"rowname"}
    cols = [c for c in data_columns if c not in skip]
    if not cols:
        raise ValueError("dot expansion: no non-response columns available")
    expansion: object = Name(cols[0])
    for c in cols[1:]:
        expansion = BinOp("+", expansion, Name(c))
    op = expansion.op if isinstance(expansion, BinOp) else None

    def operand(n, ops):
        if isinstance(n, Dot) and op in ops:
            return Paren(expansion)
        return rewrite(n)

    def rewrite(n):
        if isinstance(n, Dot):
            return expansion
        if isinstance(n, BinOp):
            left_ops, right_ops = _DOT_PARENS.get(n.op, ((), ()))
            return BinOp(n.op, operand(n.left, left_ops), operand(n.right, right_ops))
        if isinstance(n, UnaryOp):
            ops = _DOT_PARENS["-"][0] if n.op == "-" else ()
            return UnaryOp(n.op, operand(n.operand, ops))
        if isinstance(n, Paren):
            return Paren(rewrite(n.expr))
        if isinstance(n, Call):
            return map_call_args(n, rewrite)
        return n

    return rewrite(node)


def _response_names(lhs) -> set[str]:
    """Collect bare names on the LHS so `.` expansion can skip them."""
    out: set[str] = set()

    def walk(n):
        if n is None:
            return
        if isinstance(n, Name):
            out.add(n.ident)
        elif isinstance(n, BinOp):
            walk(n.left)
            walk(n.right)
        elif isinstance(n, UnaryOp):
            walk(n.operand)
        elif isinstance(n, Paren):
            walk(n.expr)
        elif isinstance(n, Call):
            for a in n.args:
                walk(a)
            for v in n.kwargs.values():
                walk(v)

    walk(lhs)
    return out


def _source_var_order(node, bars: bool = False) -> dict[str, int]:
    """First-appearance order of atom leaves scanning the RHS left-to-right.
    A random-effect bar contributes nothing, or with ``bars`` itself, whole
    (R's ``terms`` takes ``a | g`` as one variable)."""
    order: dict[str, int] = {}

    def walk(n):
        if _is_bar(n):
            if bars:
                order.setdefault(_deparse(_bar_node(n)), len(order))
            return
        if isinstance(n, Paren):
            walk(n.expr)
            return
        if isinstance(n, UnaryOp) and n.op in ("+", "-"):
            walk(n.operand)
            return
        if isinstance(n, BinOp):
            if n.op in ("+", "-", "*", ":", "/", "%in%"):
                walk(n.left)
                walk(n.right)
                return
            if n.op == "^" and isinstance(n.right, Literal) and n.right.kind == "num":
                walk(n.left)  # power expansion: only base vars appear
                return
        order.setdefault(_deparse(n), len(order))

    walk(node)
    return order


# The formals after ``...`` of mgcv's smooth constructors (smooth.r:359, 375,
# 492, 614).
_SMOOTH_FORMALS = {
    "s": frozenset(("k", "fx", "bs", "m", "by", "xt", "id", "sp", "pc")),
    "te": frozenset(("k", "bs", "m", "d", "by", "fx", "np", "xt", "id", "sp", "pc")),
    "ti": frozenset(
        ("k", "bs", "m", "d", "by", "fx", "np", "xt", "id", "sp", "mc", "pc")
    ),
    "t2": frozenset(("k", "bs", "m", "d", "by", "xt", "id", "sp", "full", "ord", "pc")),
}


def _smooth_dots(call: Call) -> Call:
    """``call`` with R's argument matching for mgcv's ``s``/``te``/``ti``/
    ``t2``: their covariates come through ``...``, and R matches a named
    argument after ``...`` by its exact name only, so a name that is not a
    formal is a covariate, at its place in the call (``s(x, foo = w)`` is
    ``s(x, w)``)."""
    formals = _SMOOTH_FORMALS[call.fn]
    if call.items is not None:
        seen: set[str] = set()
        for name, _ in call.items:
            if name in formals and name in seen:
                raise ValueError(
                    f'formal argument "{name}" matched by multiple actual arguments'
                )
            if name is not None:
                seen.add(name)
    elif all(n in formals for n in call.kwargs):
        return call
    args: list[Node] = []
    kwargs: dict[str, Node] = {}
    kwpos: dict[str, int] = {}
    for name, value in _call_items(call):
        if name is None or name not in formals:
            args.append(value)
        else:
            kwargs[name] = value
            kwpos[name] = len(args)
    return Call(call.fn, args, kwargs, kwpos)


def _check_smooth_covariates(call: Call) -> None:
    """R's error for a constant among a smooth's covariates. mgcv puts the
    covariates into a formula for ``model.frame``, whose ``ExtractVars``
    rejects a constant other than 0 or 1 (a logical counts as a number; a
    sign is looked through); a 0 or 1 gets past it, and mgcv fails naming
    the term instead."""
    for a in call.args:
        node = a
        while isinstance(node, UnaryOp) and node.op in ("-", "+"):
            node = node.operand
        if not isinstance(node, Literal):
            continue
        if node.kind in ("num", "bool") and node.value in (0, 1):
            raise ValueError("replacement has length zero")
        raise ValueError("invalid model formula in ExtractVars")


def expand(
    formula: Formula,
    data_columns: list[str] | None = None,
) -> ExpandedFormula:
    """Expand a parsed formula's RHS into intercept + ordered term list + bars.

    If the RHS contains `.` (all-vars sentinel), `data_columns` is required;
    LHS-response names are automatically excluded from the expansion.
    """
    rhs = formula.rhs
    if _contains_dot(rhs):
        if data_columns is None:
            raise ValueError("formula contains '.' but no data_columns supplied")
        rhs = _expand_dot(rhs, data_columns, _response_names(formula.lhs))

    bars = _collect_bars(rhs)
    augmented = BinOp("+", Literal(1, "num"), rhs)
    all_terms = _expand_toplevel(augmented)
    intercept = _EMPTY_TERM in all_terms
    fixed_terms = [t for t in all_terms if t != _EMPTY_TERM]

    offsets: list = []
    smooths: list[Call] = []
    kept: list[Term] = []
    for t in fixed_terms:
        # model.c finds an offset by its text starting ``offset(`` and a
        # special by its bare function symbol, so a namespaced call is an
        # ordinary term
        if len(t.atoms) == 1 and isinstance(t.atoms[0], Call) and t.atoms[0].ns is None:
            c = t.atoms[0]
            if c.fn == "offset":
                if c.args:
                    offsets.append(c.args[0])
                continue
            if c.fn in _SMOOTH_FORMALS:
                c = _smooth_dots(c)
                _check_smooth_covariates(c)
                smooths.append(c)
                continue
        kept.append(t)

    var_order = _source_var_order(rhs)
    kept = [
        t
        if len(t.atoms) <= 1
        else Term(tuple(sorted(t.atoms, key=lambda a: var_order[_deparse(a)])))
        for t in kept
    ]

    kept.sort(key=lambda t: len(t.atoms))

    return ExpandedFormula(
        intercept=intercept,
        terms=kept,
        bars=bars,
        offsets=offsets,
        smooths=smooths,
    )


def _contains_dot(node) -> bool:
    if isinstance(node, Dot):
        return True
    if isinstance(node, BinOp):
        return _contains_dot(node.left) or _contains_dot(node.right)
    if isinstance(node, UnaryOp):
        return _contains_dot(node.operand)
    if isinstance(node, Paren):
        return _contains_dot(node.expr)
    return False


import contextlib
import contextvars
import itertools
import locale as _locale
import math
import warnings

import numpy as np
import polars as pl
from scipy.sparse import csc_array

from hea import _rlapack
from hea._bandchol import bandchol
from hea._crspl import crspl
from hea._dispatch import rs_fn
from hea._polars_compat import cat_pool
from hea._rfma import _mgcv_strict8_dot, _rfma, _rfma_dot, _rfma_vec
from hea._rformat import r_is_valid_name
from hea._rlinalg import (
    r_backsolve,
    r_chol,
    r_crossprod,
    r_eigen_sym,
    r_matprod,
    r_norm,
    r_qr_qy,
    r_solve,
    r_svd,
)
from hea._rlocale import iswalnum, iswalpha, iswblank
from hea._rmath1 import r_acos, r_cos, r_exp, r_expm1, r_log1p, r_sin, r_tan
from hea._rpow import _r_mod, _rpow, _rpow_ew, _rpow_int
from hea._rquantile import r_quantile7
from hea._rsplines import spline_design
from hea._rsum import r_colsums, r_mean, r_var
from hea._uniquecombs import _uniquecombs

_tp_eval_b_rs = rs_fn("tp_eval_b")
_tp_eval_E_rs = rs_fn("tp_eval_E")
_tp_col_sumsq_rs = rs_fn("tp_col_sumsq")
_tp_uz_rows_rs = rs_fn("tp_uz_rows")
# the fused per-row build of [eta | T] UZ
_tp_eval_x_rs = rs_fn("tp_eval_x")
_tp_matmult_ta_rs = rs_fn("tp_matmult_ta")
_dqrqty_rows_rs = rs_fn("dqrqty_rows")
_r_dstedc_rs = rs_fn("r_dstedc")
_tp_rlanczos_rs = rs_fn("tp_rlanczos")
_rksos_rs = rs_fn("rksos")


_ORDERED_COLS_CV: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "_hea_ordered_cols", default=frozenset()
)


_SPARSE_CONS_CV: contextvars.ContextVar[int] = contextvars.ContextVar(
    "_hea_sparse_cons", default=0
)
# gam(xt=), which the point constraint's ``sumConv`` reads
_GAM_XT_CV: contextvars.ContextVar[Mapping | None] = contextvars.ContextVar(
    "_hea_gam_xt", default=None
)
_MOD_CON_CV: contextvars.ContextVar[int] = contextvars.ContextVar(
    "_hea_mod_con", default=0
)


_MATRIX_ARG_CV: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_hea_matrix_arg", default=False
)

# ``(n, q)`` while a constructor holds a matrix argument whole, under
# ``xt$sumConv = FALSE`` (ExtractData's ``vecMat``, smooth.r:3718-3722): the
# covariate it reads is the n x q matrix, held as its long form ``c(X)``.
_WHOLE_MATRIX_CV: contextvars.ContextVar[tuple[int, int] | None] = (
    contextvars.ContextVar("_hea_whole_matrix", default=None)
)


def _whole_matrix(x: np.ndarray) -> tuple[int, int] | None:
    """The ``(n, q)`` of the matrix ``x`` is the long form of, or ``None``
    when a constructor reads ``x`` as a vector."""
    shape = _WHOLE_MATRIX_CV.get()
    if shape is None or x.size != shape[0] * shape[1]:
        return None
    return shape


def _r_unique(x: np.ndarray) -> np.ndarray:
    """The values of R's ``unique(x)`` for a constructor's covariate: the
    distinct values of a vector, or of a matrix held whole its distinct
    rows, compared as ``unique.matrix`` does by the ``as.character`` text
    of their values, the first of each kept in row order and returned as
    ``c()`` of the result."""
    from ._rformat import r_as_character

    shape = _whole_matrix(x)
    if shape is None:
        return np.unique(x)
    n, q = shape
    rows = np.asarray(x, dtype=float).reshape(q, n).T
    text = np.asarray(r_as_character(rows.ravel()), dtype=object).reshape(n, q)
    seen: set[tuple] = set()
    keep = []
    for i in range(n):
        key = tuple(text[i])
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return rows[keep].ravel(order="F")


def _r_unique_length(x: np.ndarray) -> int:
    """``length(unique(x))`` of a constructor's covariate (`_r_unique`)."""
    return int(_r_unique(x).size)


# mgcv's ``tero`` (bam.r:1900-1917) reorders te/ti/t2 margins so the largest
# basis (by ``bs.dim``, broken ties by latest position) is *last*. It runs
# only on the ``discrete=TRUE`` path (bam.r:2103-2129) before ``discrete.mf``,
# so both the per-margin ``compress.df`` shuffle order AND the tensor
# ``kron`` ordering reflect the reordered margins. ``bam(discrete=TRUE)``
# sets this around ``materialize_smooths``; ``_build_te_smooth`` consults it
# to swap ``specs`` before basis construction. The matching reorder of
# ``smooth_specs`` for ``discrete_mf`` happens in
# ``bam._smooth_specs_from_expanded`` (always sorted there since that helper
# only fires on the discrete path).
_TERO_CV: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_hea_tero", default=False
)


_BASIS_STATE_CV: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "_hea_basis_state", default=None
)


_MODEL_FRAME_VARS: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "_hea_model_frame_vars", default=None
)


@contextlib.contextmanager
def model_frame_vars(templates: Mapping):
    """Inside the block, an expression atom (``log(u)``, ``poly(x, 2)``,
    ``factor(g)``) whose deparse is a key of ``templates`` and a column of
    the data reads that column, as R's ``model.matrix`` reads the variables
    a model frame already holds instead of evaluating them again. Each
    template is the atom's block evaluated on the fit's data: its levels,
    contrasts and column suffixes code the column."""
    token = _MODEL_FRAME_VARS.set(dict(templates))
    try:
        yield
    finally:
        _MODEL_FRAME_VARS.reset(token)


def _model_frame_block(s: pl.Series, template):
    """A model-frame column as the block ``template`` describes."""
    if isinstance(template, _FactorBlock):
        index = {str(v): i for i, v in enumerate(template.levels)}
        codes = np.array([index[str(v)] for v in s.to_list()], dtype=np.int64)
        return _FactorBlock(
            codes=codes,
            levels=list(template.levels),
            ordered=template.ordered,
            label=template.label,
            forced_contrast=template.forced_contrast,
            how_many=template.how_many,
        )
    values = (
        matrix_to_2d(s) if is_matrix_col(s) else s.to_numpy().reshape(-1, 1)
    ).astype(float)
    return _NumBlock(
        values=values, suffixes=list(template.suffixes), label=template.label
    )


def _basis_capture_replay(label: str):
    """Return ``(store, state)`` for predvars capture/replay on a transform call."""
    cv = _BASIS_STATE_CV.get()
    if cv is None:
        return None, None
    return cv, cv.get(label)


# Capture channel for id-linked basis construction (mgcv's smoothCon
# ``n=``/``dataX=`` path, smooth.r:3888-3894). When set to a dict,
# ``_apply_by_and_absorb`` records the constructor output (raw X on the
# pooled basis-setup data, un-rescaled S list, raw basis, class) and
# returns no blocks; ``materialize_smooths``'s id machinery then rescales
# S against the pooled X once and re-enters per linked smooth with
# ``pre_scaled=True``.
_ID_RAW_CAPTURE: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "_hea_id_raw_capture", default=None
)


@contextlib.contextmanager
def with_ordered_cols(cols):
    """Context manager: inside the `with` block, the given column names are
    treated as R-style ordered factors (poly contrasts, drop-first in `by=`)."""
    token = _ORDERED_COLS_CV.set(frozenset(cols))
    try:
        yield
    finally:
        _ORDERED_COLS_CV.reset(token)


@contextlib.contextmanager
def model_frame_ordered(templates: Mapping):
    """Inside the block, the model-frame columns whose templates are ordered
    factors (``ordered(g)``) are ordered too, as R's model frame stores
    them, so a smooth set up on that frame reads them as ordered."""
    extra = {
        name
        for name, t in templates.items()
        if isinstance(t, _FactorBlock) and t.ordered
    }
    token = _ORDERED_COLS_CV.set(_ORDERED_COLS_CV.get() | extra)
    try:
        yield
    finally:
        _ORDERED_COLS_CV.reset(token)


def set_ordered_cols(cols):
    """Set the ordered-columns context without restoring on exit. Intended for
    test harnesses that reset per-test via a fixture rather than a `with`."""
    _ORDERED_COLS_CV.set(frozenset(cols))


# R's ``object$xlevels``: the factor levels the model was FIT with, keyed by
# the variable's deparsed name. ``lm``/``glm`` store it (lm.R:79, glm.R:130)
# and ``predict`` re-levels newdata against it (lm.R:695-696) so a prediction
# frame that happens to omit a level — or carry an unseen one — cannot silently
# re-code the contrast. Two context vars rather than threading a parameter
# through every ``factor()``/``C()``/``ordered()`` call site, matching how
# ``_ORDERED_COLS_CV``/``_CONTRASTS_CV`` already reach the same builder.
_XLEV_CV: contextvars.ContextVar[Mapping] = contextvars.ContextVar(
    "hea_xlevels", default=MappingProxyType({})
)
_XLEV_SINK_CV: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "hea_xlevels_sink", default=None
)


@contextlib.contextmanager
def with_xlevels(xlev):
    """Context manager: re-level factors to ``xlev`` (``{label: levels}``)
    instead of to the levels present in the data — R's
    ``model.frame(..., xlev=object$xlevels)``. Falsy ``xlev`` is a no-op."""
    token = _XLEV_CV.set(dict(xlev) if xlev else {})
    try:
        yield
    finally:
        _XLEV_CV.reset(token)


_XLEV_KEY = "__xlevels__"
_MFCLASS_KEY = "__dataclasses__"


@contextlib.contextmanager
def _xlevels_scope(basis_state):
    """Bind the xlevels map carried in ``basis_state`` as BOTH the source and
    the sink for this design build.
    """
    if basis_state is None:
        yield
        return
    xlev = basis_state.setdefault(_XLEV_KEY, {})
    src = _XLEV_CV.set(xlev)
    sink = _XLEV_SINK_CV.set(xlev)
    try:
        yield
    finally:
        _XLEV_CV.reset(src)
        _XLEV_SINK_CV.reset(sink)


@contextlib.contextmanager
def capture_xlevels():
    """Context manager yielding the dict that collects every factor block's
    levels built inside it — hea's ``.getXlevels(mt, mf)`` (models.R:753)."""
    sink: dict = {}
    token = _XLEV_SINK_CV.set(sink)
    try:
        yield sink
    finally:
        _XLEV_SINK_CV.reset(token)


_CONTRASTS_CV: contextvars.ContextVar[Mapping] = contextvars.ContextVar(
    "_hea_contrasts",
    default=MappingProxyType({}),
)


@contextlib.contextmanager
def with_contrasts(mapping):
    """Context manager: inside the `with` block, the given mapping is consulted
    by ``_factor_from_series`` to override the default treatment/poly contrast
    on bare factor references. Each value is either a contrast *name*
    (``"contr.sum"``, …) or a custom contrast *matrix* — an ``np.ndarray`` of
    shape ``(k, m)`` (R's ``contrasts.arg = list(f = matrix)``), optionally a
    ``(matrix, column_names)`` tuple for named columns. Empty mapping is a
    no-op."""
    token = _CONTRASTS_CV.set(dict(mapping) if mapping else {})
    try:
        yield
    finally:
        _CONTRASTS_CV.reset(token)


_DEFAULT_CONTRASTS_CV: contextvars.ContextVar[tuple[str, str]] = contextvars.ContextVar(
    "_hea_default_contrasts",
    default=("contr.treatment", "contr.poly"),
)


def set_default_contrasts(
    unordered: str = "contr.treatment", ordered: str = "contr.poly"
) -> None:
    """Set the default contrasts — R's ``options(contrasts = c(unordered,
    ordered))``. Applies to factors with no ``C(...)`` wrap or per-factor
    override. No restore-on-exit; use :func:`with_default_contrasts` for that."""
    _DEFAULT_CONTRASTS_CV.set((unordered, ordered))


@contextlib.contextmanager
def with_default_contrasts(
    unordered: str = "contr.treatment", ordered: str = "contr.poly"
):
    """Context manager form of :func:`set_default_contrasts` (R's
    ``options(contrasts=...)`` scoped to the ``with`` block)."""
    token = _DEFAULT_CONTRASTS_CV.set((unordered, ordered))
    try:
        yield
    finally:
        _DEFAULT_CONTRASTS_CV.reset(token)


def _factor_sort_key(x):
    return _locale.strxfrm(str(x))


try:
    _locale.setlocale(_locale.LC_COLLATE, "en_US.UTF-8")
except _locale.Error:
    pass  # fall back to whatever collation was already set


# base's bindings a formula variable falls back to when the data has no
# column of that name
_R_CONSTANTS = {
    "pi": math.pi,
    "T": 1.0,
    "F": 0.0,
}


def _namespace_constant(node: BinOp) -> float:
    """A ``base::pi`` variable: a constant of the base namespace, read from
    its frame for ``::`` and ``:::`` alike (envir.c's ``R_getNSValue``).
    hea has no other namespace's objects."""

    def text(n):
        if isinstance(n, Literal):
            return _decode_source_string(n.value)
        return n.ident

    pkg, name = text(node.left), text(node.right)
    if pkg == "base" and name in _R_CONSTANTS:
        return float(_R_CONSTANTS[name])
    raise NotImplementedError(f"namespaced variable {_deparse(node)} is not supported")


@dataclass(slots=True)
class _NumBlock:
    """Numeric atom: 2-D values (n, k), one suffix per col, single atom label."""

    values: np.ndarray
    suffixes: list[str]  # what gets appended to `label` per column
    label: str


@dataclass(slots=True)
class _FactorBlock:
    """Categorical atom: integer codes into `levels`, with optional forced contrast."""

    codes: np.ndarray  # (n,) int, each in range(len(levels))
    levels: list  # ordered list of level values
    ordered: bool
    label: str  # e.g. "Species" or "C(Species, contr.sum)"
    forced_contrast: str | None = None  # override for default treatment/poly
    how_many: int | None = None  # C(f, _, how.many): truncate contrast cols


def _as_float(x) -> np.ndarray:
    arr = np.asarray(x)
    if arr.dtype.kind in "ui":
        return arr.astype(float)
    if arr.dtype.kind == "b":
        return arr.astype(float)
    if arr.dtype.kind == "f":
        return arr
    return arr.astype(float)


def _series(data: pl.DataFrame, name: str) -> pl.Series:
    if name not in data.columns:
        raise KeyError(f"column {name!r} not in data")
    return data[name]


def _is_categorical(series: pl.Series) -> bool:
    dt = series.dtype
    if dt in (pl.Categorical, pl.Enum):
        return True
    if dt in (pl.String, pl.Utf8, pl.Object):
        return True
    return dt == pl.Boolean


def _r_level_text(v) -> str:
    """``as.character`` of one factor level value: a double at 15
    significant digits, a logical as ``TRUE``/``FALSE``."""
    from ._rformat import r_as_character_double

    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return r_as_character_double(float(v))


def _numeric_level_texts(uniq: list) -> list[str]:
    """factor()'s levels of numeric values (factor.R): the unique values in
    ``order()``'s order, NaN last, as text, duplicates of the text
    dropped."""
    nan = [v for v in uniq if isinstance(v, float) and math.isnan(v)]
    rest = sorted(v for v in uniq if not (isinstance(v, float) and math.isnan(v)))
    return list(dict.fromkeys(_r_level_text(v) for v in rest + nan[:1]))


def _factor_from_series(
    series: pl.Series, label: str, ordered_hint: bool = False
) -> _FactorBlock:
    """Build a factor block. With a fit's ``xlevels`` in scope, keyed by
    the variable's deparsed name (``g``, ``factor(g)``, ``ordered(g)``),
    the values are coded by those levels, as ``model.frame(..., xlev =
    object$xlevels)`` does (models.R:568-593); while a fit records them,
    the block's levels are added (``.getXlevels``, models.R:753-763)."""
    if series.dtype == pl.Boolean:
        # .getXlevels keeps the levels of factors and character vectors
        # only (models.R:753-763): a logical is never releveled
        return _factor_from_series_impl(series, label, ordered_hint)
    xl = _XLEV_CV.get().get(label)
    blk = (
        _relevel_to_xlevels(series, xl, label, ordered_hint)
        if xl is not None
        else _factor_from_series_impl(series, label, ordered_hint)
    )
    sink = _XLEV_SINK_CV.get()
    if sink is not None:
        sink.setdefault(label, list(blk.levels))
    return blk


def _relevel_to_xlevels(
    series: pl.Series, xl: list, label: str, ordered_hint: bool
) -> _FactorBlock:
    """R's ``model.frame`` xlev fix-up (models.R:568-593). A numeric
    variable's values are compared as the text factor() gives them."""
    vals = series.to_list()
    if series.dtype.is_numeric():
        uniq = [v for v in series.drop_nulls().unique().to_list()]
        present = _numeric_level_texts(uniq)
        vals = [None if v is None else _r_level_text(v) for v in vals]
    else:
        present = _factor_levels(series)
    known = set(xl)
    new = [v for v in present if v not in known]
    if new:
        # models.R:583-587: ngettext counts the new data's levels
        plural = "s" if len(present) != 1 else ""
        joined = ", ".join(str(v) for v in new)
        raise ValueError(f"factor {label} has new level{plural} {joined}")
    code_map = {lv: i for i, lv in enumerate(xl)}
    codes = np.array([-1 if v is None else code_map[v] for v in vals], dtype=int)
    return _FactorBlock(
        codes=codes,
        levels=list(xl),
        ordered=ordered_hint or (label in _ORDERED_COLS_CV.get()),
        label=label,
        forced_contrast=_CONTRASTS_CV.get().get(label),
    )


def _factor_from_series_impl(
    series: pl.Series, label: str, ordered_hint: bool = False
) -> _FactorBlock:
    dt = series.dtype
    if dt == pl.Boolean:
        null_mask = series.is_null().to_numpy() if series.null_count() > 0 else None
        codes = series.fill_null(False).to_numpy().astype(int)
        if null_mask is not None:
            codes = np.where(null_mask, -1, codes)
        ordered = ordered_hint or (label in _ORDERED_COLS_CV.get())
        forced = _CONTRASTS_CV.get().get(label)
        return _FactorBlock(
            codes=codes.astype(int, copy=False),
            levels=["FALSE", "TRUE"],
            ordered=ordered,
            label=label,
            forced_contrast=forced,
        )
    if dt in (pl.Categorical, pl.Enum):
        if dt == pl.Enum:
            full = dt.categories.to_list()
        else:
            full = cat_pool(series).to_list()
        codes_raw = series.to_physical().to_numpy()
        null_mask = series.is_null().to_numpy() if series.null_count() > 0 else None
        valid = codes_raw if null_mask is None else codes_raw[~null_mask]
        k_full = len(full)
        if valid.size == 0:
            levels = []
            codes = np.empty(0, dtype=np.int64)
        else:
            present_max = int(valid.max())
            if (
                present_max < k_full
                and valid.size >= k_full
                and np.all(
                    np.bincount(valid.astype(np.intp, copy=False), minlength=k_full) > 0
                )
            ):
                levels = full
                codes = codes_raw.astype(np.int64, copy=False)
            else:
                present = np.unique(valid)
                levels = [full[int(c)] for c in present]
                remap = np.full(k_full + 1, -1, dtype=np.int64)
                for new, old in enumerate(present):
                    remap[int(old)] = new
                codes = remap[codes_raw]
        if null_mask is not None:
            codes = np.where(null_mask, -1, codes)
        codes = codes.astype(int, copy=False)
        ordered = ordered_hint or (label in _ORDERED_COLS_CV.get())
        forced = _CONTRASTS_CV.get().get(label)
        return _FactorBlock(
            codes=codes,
            levels=levels,
            ordered=ordered,
            label=label,
            forced_contrast=forced,
        )
    values = series.to_numpy()
    null_mask = series.is_null().to_numpy() if series.null_count() > 0 else None
    if null_mask is not None:
        uniq = series.drop_nulls().unique().to_list()
    else:
        uniq = series.unique().to_list()
    if dt.is_numeric():
        # factor() matches the values to the levels by their text
        levels = _numeric_level_texts(uniq)
        values = np.array(
            [None if v is None else _r_level_text(v) for v in series.to_list()],
            dtype=object,
        )
    else:
        levels = sorted(uniq, key=_factor_sort_key)
    code_map = {lv: i for i, lv in enumerate(levels)}
    if null_mask is not None:
        codes = np.array(
            [
                -1 if null_mask[i] else code_map.get(values[i], -1)
                for i in range(len(values))
            ],
            dtype=int,
        )
    else:
        codes = np.array([code_map.get(v, -1) for v in values], dtype=int)
    ordered = ordered_hint or (label in _ORDERED_COLS_CV.get())
    forced = _CONTRASTS_CV.get().get(label)
    return _FactorBlock(
        codes=codes, levels=levels, ordered=ordered, label=label, forced_contrast=forced
    )


def _eval_maybe_string(node, data: pl.DataFrame) -> np.ndarray:
    """Like `_eval_numeric` but preserves string dtype for comparison branches."""
    if isinstance(node, Literal) and node.kind == "str":
        return np.full(len(data), node.value, dtype=object)
    if isinstance(node, Name):
        if node.ident in _R_CONSTANTS and node.ident not in data.columns:
            return np.full(len(data), float(_R_CONSTANTS[node.ident]))
        s = _series(data, node.ident)
        if s.dtype in (pl.Categorical, pl.Enum, pl.String, pl.Utf8, pl.Object):
            return s.to_numpy()
        return _as_float(s.to_numpy())
    return _eval_numeric(node, data)


def _eval_numeric(node, data: pl.DataFrame) -> np.ndarray:
    """Evaluate a node to a 1-D float array, assuming it's strictly numeric."""
    if isinstance(node, Paren):
        return _eval_numeric(node.expr, data)
    if isinstance(node, Name):
        if node.ident in _R_CONSTANTS and node.ident not in data.columns:
            return np.full(len(data), float(_R_CONSTANTS[node.ident]))
        s = _series(data, node.ident)
        return _as_float(s.to_numpy())
    if isinstance(node, Literal):
        if node.kind == "num":
            return np.full(len(data), float(node.value))
        if node.kind == "bool":
            return np.full(len(data), 1.0 if node.value else 0.0)
        if node.kind == "str":
            return np.full(len(data), node.value, dtype=object)
        if node.kind == "complex":
            return np.full(len(data), node.value)
        raise TypeError(f"non-numeric literal in numeric context: {node!r}")
    if isinstance(node, UnaryOp):
        v = _eval_numeric(node.operand, data)
        if node.op == "-":
            return -v
        if node.op == "+":
            return v
        if node.op == "!":
            return (v == 0).astype(float)
        raise TypeError(f"unsupported unary op {node.op!r}")
    if isinstance(node, BinOp):
        op = node.op
        if op == "$":
            if isinstance(node.left, Name) and isinstance(node.right, Name):
                return _as_float(_series(data, node.right.ident).to_numpy())
            raise TypeError("`$` only supported as `data$col`")
        if op in ("::", ":::"):
            return np.full(len(data), _namespace_constant(node))
        if op in ("==", "!=", "<", ">", "<=", ">="):
            lhs = _eval_maybe_string(node.left, data)
            r = _eval_maybe_string(node.right, data)
            # a number compared with text (a character vector or a factor's
            # levels, Ops.factor) is compared as its as.character text
            l_text, r_text = lhs.dtype.kind in "OUS", r.dtype.kind in "OUS"
            if l_text and not r_text:
                r = np.array([_r_level_text(v) for v in r], dtype=object)
            elif r_text and not l_text:
                lhs = np.array([_r_level_text(v) for v in lhs], dtype=object)
            if op == "==":
                return (lhs == r).astype(float)
            if op == "!=":
                return (lhs != r).astype(float)
            if op == "<":
                return (lhs < r).astype(float)
            if op == ">":
                return (lhs > r).astype(float)
            if op == "<=":
                return (lhs <= r).astype(float)
            if op == ">=":
                return (lhs >= r).astype(float)
        lhs = _eval_numeric(node.left, data)
        r = _eval_numeric(node.right, data)
        if op == "&":
            return ((lhs != 0) & (r != 0)).astype(float)
        if op == "|":
            return ((lhs != 0) | (r != 0)).astype(float)
        if op == "+":
            return lhs + r
        if op == "-":
            return lhs - r
        if op == "*":
            return lhs * r
        if op == "/":
            return lhs / r
        if op == "^":
            return _rpow_ew(lhs, r)
        raise TypeError(f"unsupported binop {op!r} in numeric context")
    if isinstance(node, Call):
        block = _eval_call(node, data)
        if isinstance(block, _FactorBlock):
            raise TypeError(
                f"factor-producing call {node.fn!r} used in numeric context"
            )
        if block.values.shape[1] != 1:
            raise TypeError(f"multi-column call {node.fn!r} used in numeric context")
        return block.values[:, 0]
    if isinstance(node, Subscript):
        base = _eval_numeric(node.obj, data)
        if (
            len(node.idx) == 1
            and isinstance(node.idx[0], Literal)
            and node.idx[0].kind == "num"
        ):
            i = int(node.idx[0].value) - 1  # R is 1-indexed
            return np.full(
                len(data), float(base[i]) if base.ndim == 1 else float(base[i, 0])
            )
        raise TypeError("complex subscripts not yet supported")
    raise TypeError(f"cannot numerically evaluate {type(node).__name__}")


_COMPARISON_OPS = frozenset({"==", "!=", "<", ">", "<=", ">="})


def _is_logical_node(node) -> bool:
    """True if `node` evaluates to a logical vector — R coerces those to a
    2-level factor `FALSE < TRUE` in a model frame (true for *computed*
    logicals too, e.g. `I(x > 0)`, `x > 0`, `!flag`), not a 0/1 numeric.
    Only the *top-level* op matters: `I((x>0) + (z>0))` is arithmetic → numeric.
    """
    while isinstance(node, Paren):
        node = node.expr
    if isinstance(node, BinOp) and node.op in _COMPARISON_OPS:
        return True
    return isinstance(node, UnaryOp) and node.op == "!"


def _apply_factor_levels_labels(
    blk: _FactorBlock, call: Call, s: pl.Series, label: str
) -> _FactorBlock:
    """Apply R's factor()/ordered() ``levels=`` (recode order) and ``labels=``
    (rename) kwargs to an already-built factor block.
    """
    has_levels = "levels" in call.kwargs
    has_labels = "labels" in call.kwargs
    if not has_levels and not has_labels:
        return blk
    if has_levels:
        # factor.R: the values are matched to the levels as text (match()
        # takes the first of a repeated level), an NA level dropped
        keys = [
            _r_level_text(v)
            for v in _eval_level_list(call.kwargs["levels"])
            if v is not None
        ]
        code_map: dict = {}
        for i, lv in enumerate(keys):
            code_map.setdefault(lv, i)
        codes = np.array(
            [
                -1 if v is None else code_map.get(_r_level_text(v), -1)
                for v in s.to_list()
            ],
            dtype=int,
        )
    else:
        keys = list(blk.levels)
        codes = blk.codes
    if not has_labels:
        return _FactorBlock(codes=codes, levels=keys, ordered=blk.ordered, label=label)
    labels = [_r_level_text(v) for v in _eval_level_list(call.kwargs["labels"])]
    if len(labels) == len(keys):
        # repeated labels merge their levels
        nlevs = list(dict.fromkeys(labels))
        remap = np.array([nlevs.index(lb) for lb in labels] + [-1], dtype=int)
        codes = remap[np.where(codes >= 0, codes, len(labels))]
        return _FactorBlock(codes=codes, levels=nlevs, ordered=blk.ordered, label=label)
    if len(labels) == 1:
        display = [f"{labels[0]}{i + 1}" for i in range(len(keys))]
        return _FactorBlock(
            codes=codes, levels=display, ordered=blk.ordered, label=label
        )
    raise ValueError(
        f"invalid 'labels'; length {len(labels)} should be 1 or {len(keys)}"
    )


def _logical_factor_block(node, data: pl.DataFrame, label: str) -> _FactorBlock:
    """Materialize a logical-valued atom as R's `FALSE < TRUE` 2-level factor."""
    v = _eval_numeric(node, data)  # 0.0 / 1.0 for comparisons and `!`
    s = pl.Series(np.asarray(v).astype(bool))
    return _factor_from_series(s, label=label)


# The R package exporting each function a formula term can call; ``dummy``
# and ``harmonic`` are hea's own.
_CALL_HOME: dict[str, str] = {
    **dict.fromkeys(
        (
            "I",
            "log",
            "exp",
            "sqrt",
            "abs",
            "cos",
            "sin",
            "tan",
            "expm1",
            "log1p",
            "log2",
            "log10",
            "round",
            "signif",
            "floor",
            "ceiling",
            "trunc",
            "sign",
            "scale",
            "factor",
            "as.factor",
            "ordered",
            "cut",
            "cbind",
        ),
        "base",
    ),
    **dict.fromkeys(("relevel", "C", "poly", "offset"), "stats"),
    **dict.fromkeys(("bs", "ns"), "splines"),
    **dict.fromkeys(("s", "te", "ti", "t2"), "mgcv"),
}
_HEA_CALLS = frozenset(("dummy", "harmonic"))


_C_CONTR_ABBREV = {
    "poly": "contr.poly",
    "helmert": "contr.helmert",
    "sum": "contr.sum",
    "treatment": "contr.treatment",
    "SAS": "contr.SAS",
}


def _check_namespace(call: Call) -> None:
    """envir.c's ``R_getNSValue`` on a ``pkg::fn`` or ``pkg:::fn`` call: in
    the base namespace or through ``:::`` the function must be bound in the
    namespace ("object 'fn' not found"), otherwise exported from it. hea
    knows the namespace of each function it evaluates and nothing else of
    a namespace, so another package or function is not resolved."""
    ns = call.ns
    if ns.pkg not in _CALL_HOME.values():
        raise NotImplementedError(
            f"unsupported call: {_call_fn_text(call, call.fn)}(…): "
            f"namespace {ns.pkg!r} is not modelled"
        )
    home = _CALL_HOME.get(call.fn)
    if home == ns.pkg:
        return
    if home is None and call.fn not in _HEA_CALLS:
        raise NotImplementedError(
            f"unsupported call: {_call_fn_text(call, call.fn)}(…)"
        )
    if ns.pkg == "base" or ns.op == ":::":
        raise ValueError(f"object '{call.fn}' not found")
    raise ValueError(f"'{call.fn}' is not an exported object from 'namespace:{ns.pkg}'")


def _eval_call(call: Call, data: pl.DataFrame):
    fn = call.fn
    label = _deparse(call)
    if call.ns is not None:
        _check_namespace(call)

    if fn == "I":
        if _is_logical_node(call.args[0]):
            return _logical_factor_block(call.args[0], data, label)
        v = _eval_numeric(call.args[0], data)
        return _NumBlock(values=v.reshape(-1, 1), suffixes=[""], label=label)

    if fn in (
        "log",
        "exp",
        "sqrt",
        "abs",
        "cos",
        "sin",
        "tan",
        "expm1",
        "log1p",
        "log2",
        "log10",
    ):
        v = _eval_numeric(call.args[0], data)
        if fn == "log":
            base_node = call.kwargs.get("base")
            if base_node is None and len(call.args) >= 2:
                base_node = call.args[1]
            if base_node is None:
                out = np.log(v)
            else:
                # R's logbase: log10 and log2 for those bases, else the ratio.
                b = np.broadcast_to(_eval_numeric(base_node, data), v.shape)
                out = np.where(
                    b == 10,
                    np.log10(v),
                    np.where(b == 2, np.log2(v), np.log(v) / np.log(b)),
                )
            return _NumBlock(values=out.reshape(-1, 1), suffixes=[""], label=label)
        f = {
            "exp": r_exp,
            "sqrt": np.sqrt,
            "abs": np.abs,
            "cos": r_cos,
            "sin": r_sin,
            "tan": r_tan,
            "expm1": r_expm1,
            "log1p": r_log1p,
            "log2": np.log2,
            "log10": np.log10,
        }[fn]
        return _NumBlock(values=f(v).reshape(-1, 1), suffixes=[""], label=label)

    if fn in ("round", "signif"):
        # round(x, digits = 0) and signif(x, digits = 6) are nmath's fround
        # and fprec
        from .R.nmath import fprec, fround_vec

        v = _eval_numeric(call.args[0], data)
        d_node = call.args[1] if len(call.args) >= 2 else call.kwargs.get("digits")
        digits = (
            (0.0 if fn == "round" else 6.0)
            if d_node is None
            else float(_eval_numeric(d_node, data)[0])
        )
        out = (
            fround_vec(v, digits)
            if fn == "round"
            else np.array([fprec(float(t), digits) for t in v])
        )
        return _NumBlock(values=out.reshape(-1, 1), suffixes=[""], label=label)

    if fn in ("floor", "ceiling", "trunc", "sign") and len(call.args) == 1:
        v = _eval_numeric(call.args[0], data)
        f = {"floor": np.floor, "ceiling": np.ceil, "trunc": np.trunc, "sign": np.sign}[
            fn
        ]
        return _NumBlock(values=f(v).reshape(-1, 1), suffixes=[""], label=label)

    if fn == "scale":
        v = _eval_numeric(call.args[0], data)
        store, st = _basis_capture_replay(label)
        if st is not None:  # replay training center/scale
            out = v.copy()
            if st["center"] is not None:
                out = out - st["center"]
            if st["scale"] is not None:
                out = out / st["scale"]
            return _NumBlock(values=out.reshape(-1, 1), suffixes=[""], label=label)
        center = call.kwargs.get("center")
        scale_ = call.kwargs.get("scale")
        c = (
            True
            if center is None
            else (isinstance(center, Literal) and center.value is True)
        )
        s = (
            True
            if scale_ is None
            else (isinstance(scale_, Literal) and scale_.value is True)
        )
        out = v.copy()
        center_val = scale_val = None
        if c:
            center_val = out.mean()
            out = out - center_val
        if s:
            n = out.shape[0]
            rms = float(np.sqrt(np.sum(out**2) / max(1, n - 1)))
            if rms != 0:
                scale_val = rms
                out = out / rms
        if store is not None:  # capture (R's scaled:center/scale)
            store[label] = {"center": center_val, "scale": scale_val}
        return _NumBlock(values=out.reshape(-1, 1), suffixes=[""], label=label)

    if fn in ("factor", "as.factor"):
        src = call.args[0]
        if isinstance(src, Name):
            s = _series(data, src.ident)
        else:
            s = pl.Series(_eval_numeric(src, data))
        ordered = False
        if "ordered" in call.kwargs:
            ok = call.kwargs["ordered"]
            ordered = isinstance(ok, Literal) and ok.value is True
        blk = _factor_from_series(
            s, label=label, ordered_hint=ordered or (fn == "ordered")
        )
        return _apply_factor_levels_labels(blk, call, s, label)

    if fn == "ordered":
        src = call.args[0]
        s = (
            _series(data, src.ident)
            if isinstance(src, Name)
            else pl.Series(_eval_numeric(src, data))
        )
        blk = _factor_from_series(s, label=label, ordered_hint=True)
        return _apply_factor_levels_labels(blk, call, s, label)

    if fn == "dummy":
        src = call.args[0]
        s = (
            _series(data, src.ident)
            if isinstance(src, Name)
            else pl.Series(_eval_numeric(src, data))
        )
        level_node = call.args[1] if len(call.args) >= 2 else call.kwargs.get("level")
        if isinstance(level_node, Literal):
            level = level_node.value
        elif isinstance(level_node, Name):
            level = level_node.ident
        else:
            raise TypeError("dummy(): second arg must be a literal level")
        values = (s.to_numpy() == level).astype(float).reshape(-1, 1)
        return _NumBlock(values=values, suffixes=[""], label=label)

    if fn == "relevel":
        # relevel.R: a character ref names a level, a number is its index
        inner = _eval_atom(call.args[0], data)
        if not isinstance(inner, _FactorBlock):
            raise ValueError("'relevel' only for (unordered) factors")
        if inner.ordered:
            raise ValueError("'relevel' only for unordered factors")
        ref_node = call.kwargs.get("ref")
        if ref_node is None and len(call.args) >= 2:
            ref_node = call.args[1]
        if isinstance(ref_node, Literal):
            ref = ref_node.value
        elif isinstance(ref_node, Name):
            ref = ref_node.ident
        else:
            raise TypeError("relevel(ref=) must be a literal")
        lev = list(inner.levels)
        if isinstance(ref, str):
            ref = lev.index(ref) + 1 if ref in lev else None
        if ref is None or (isinstance(ref, float) and math.isnan(ref)):
            raise ValueError("'ref' must be an existing level")
        if ref < 1 or ref > len(lev):
            raise ValueError(f"ref = {int(ref)} must be in 1L:{len(lev)}")
        ref_level = lev[int(ref) - 1]
        new_levels = [ref_level] + [lv for lv in lev if lv != ref_level]
        old_to_new = {lv: i for i, lv in enumerate(new_levels)}
        new_codes = np.array(
            [old_to_new[inner.levels[c]] if c >= 0 else -1 for c in inner.codes],
            dtype=int,
        )
        return _FactorBlock(
            codes=new_codes,
            levels=new_levels,
            ordered=inner.ordered,
            label=label,
        )

    if fn == "cut":
        x = _eval_numeric(call.args[0], data)
        breaks_node = call.args[1] if len(call.args) >= 2 else call.kwargs.get("breaks")
        if isinstance(breaks_node, Call) and breaks_node.fn == "c":
            breaks = np.array(
                [
                    float(a.value)
                    if isinstance(a, Literal)
                    else float(_eval_numeric(a, data)[0])
                    for a in breaks_node.args
                ],
                dtype=float,
            )
        elif isinstance(breaks_node, Literal) and breaks_node.kind == "num":
            nb = int(breaks_node.value)
            if nb < 2:
                raise ValueError("invalid number of intervals")
            lo, hi = float(x.min()), float(x.max())
            dx = hi - lo
            if dx == 0:
                dx = abs(lo)
                breaks = np.linspace(lo - dx / 1000, hi + dx / 1000, nb + 1)
            else:
                breaks = np.linspace(lo, hi, nb + 1)
                breaks[0] = lo - dx / 1000
                breaks[-1] = hi + dx / 1000
        else:
            raise TypeError(f"cut(): can't parse breaks from {breaks_node!r}")
        right_kw = call.kwargs.get("right")
        right = True if right_kw is None else bool(right_kw.value)
        incl_kw = call.kwargs.get("include.lowest")
        include_lowest = bool(incl_kw.value) if incl_kw is not None else False
        ord_kw = call.kwargs.get("ordered_result")
        ordered_result = bool(ord_kw.value) if ord_kw is not None else False

        labels_node = call.kwargs.get("labels")
        if (
            isinstance(labels_node, Literal)
            and labels_node.kind == "bool"
            and labels_node.value is False
        ):
            raise NotImplementedError(
                "cut(labels=FALSE) (integer codes) is not supported in a formula term"
            )
        if labels_node is not None:
            level_labels = [str(v) for v in _eval_level_list(labels_node)]
        else:
            dig_lab = _int_kw_or_arg(call, "dig.lab", 3)
            ch = [f"{b:.{dig_lab}g}" for b in breaks]
            for dig in range(dig_lab, max(12, dig_lab) + 1):
                ch = [f"{b:.{dig}g}" for b in breaks]
                if all(ch[i] != ch[i + 1] for i in range(len(ch) - 1)):
                    break
            if right:
                level_labels = [
                    f"({ch[i]},{ch[i + 1]}]" for i in range(len(breaks) - 1)
                ]
                if include_lowest and level_labels:
                    level_labels[0] = "[" + level_labels[0][1:]
            else:
                level_labels = [
                    f"[{ch[i]},{ch[i + 1]})" for i in range(len(breaks) - 1)
                ]
                if include_lowest and level_labels:
                    level_labels[-1] = level_labels[-1][:-1] + "]"

        idx = np.digitize(x, breaks, right=right) - 1
        if include_lowest:
            if right:
                idx = np.where(x == breaks[0], 0, idx)
            else:
                idx = np.where(x == breaks[-1], len(level_labels) - 1, idx)
        mask = (idx < 0) | (idx >= len(level_labels))
        idx = np.where(mask, -1, idx)
        return _FactorBlock(
            codes=idx.astype(int),
            levels=level_labels,
            ordered=ordered_result,
            label=label,
        )

    if fn == "C":
        inner = _eval_atom(call.args[0], data)
        if not isinstance(inner, _FactorBlock):
            if isinstance(call.args[0], Name):
                inner = _factor_from_series(
                    _series(data, call.args[0].ident), label=_deparse(call.args[0])
                )
            else:
                raise TypeError("C() requires a factor-like first argument")
        forced = None
        base_kw = call.kwargs.get("base")
        c = (
            call.args[1]
            if len(call.args) >= 2 and not isinstance(call.args[1], Empty)
            else call.kwargs.get("contr")
        )
        if isinstance(c, Name):
            # C.R: a bare poly, helmert, sum, treatment or SAS is that
            # contrast's function, any other name the function it names
            forced = _C_CONTR_ABBREV.get(c.ident, c.ident)
        elif isinstance(c, Literal) and c.kind == "str":
            forced = str(c.value)
        if (
            base_kw is not None
            and isinstance(base_kw, Literal)
            and base_kw.kind == "num"
        ):
            forced = f"contr.treatment:base={int(base_kw.value)}"
        how_many = None
        hm_kw = call.kwargs.get("how.many")
        if hm_kw is not None and isinstance(hm_kw, Literal) and hm_kw.kind == "num":
            how_many = int(hm_kw.value)
        elif (
            len(call.args) >= 3
            and isinstance(call.args[2], Literal)
            and call.args[2].kind == "num"
        ):
            how_many = int(call.args[2].value)
        return _FactorBlock(
            codes=inner.codes,
            levels=inner.levels,
            ordered=inner.ordered,
            label=label,
            forced_contrast=forced,
            how_many=how_many,
        )

    if fn == "poly":
        v = _eval_numeric(call.args[0], data)
        degree = (
            int(call.args[1].value)
            if len(call.args) >= 2 and isinstance(call.args[1], Literal)
            else int(call.kwargs["degree"].value)
            if "degree" in call.kwargs
            else 1
        )
        raw_k = call.kwargs.get("raw")
        is_raw = isinstance(raw_k, Literal) and raw_k.value is True
        if is_raw:
            cols = np.stack([_rpow(v, d) for d in range(1, degree + 1)], axis=1)
        else:
            store, st = _basis_capture_replay(label)
            if st is not None:  # replay training basis
                cols = _poly_orthogonal(v, degree, state=st)
            elif store is not None:  # capture
                st = {}
                cols = _poly_orthogonal(v, degree, state=st)
                store[label] = st
            else:
                cols = _poly_orthogonal(v, degree)
        suffixes = [str(d) for d in range(1, degree + 1)]
        return _NumBlock(values=cols, suffixes=suffixes, label=label)

    if fn == "bs":
        v = _eval_numeric(call.args[0], data)
        degree = _int_kw_or_arg(call, "degree", default=3)
        df = _int_kw_or_arg(call, "df", default=None)
        knots_node = call.kwargs.get("knots")
        if knots_node is None and len(call.args) >= 3:
            knots_node = call.args[2]
        intercept_kw = call.kwargs.get("intercept")
        intercept = isinstance(intercept_kw, Literal) and intercept_kw.value is True
        store, st = _basis_capture_replay(label)
        if st is not None:  # replay training knots/boundary
            interior, bnd = st["interior"], st["bnd"]
        else:
            interior = _parse_knots(knots_node, data)
            bnd = _parse_boundary(call.kwargs.get("Boundary.knots"), data, v)
            if df is not None and len(interior) == 0:
                n_interior = df - degree - (1 if intercept else 0)
                if n_interior > 0:
                    interior = _r_df_knots(v, n_interior, bnd, ns=False)
            if store is not None:
                store[label] = {"interior": interior, "bnd": bnd}
        cols = _bs_basis(v, degree, bnd, interior, None, intercept)
        suffixes = [str(i + 1) for i in range(cols.shape[1])]
        return _NumBlock(values=cols, suffixes=suffixes, label=label)

    if fn == "ns":
        v = _eval_numeric(call.args[0], data)
        df = _int_kw_or_arg(call, "df", default=None)
        knots_node = call.kwargs.get("knots")
        if df is None and len(call.args) >= 2 and isinstance(call.args[1], Literal):
            df = int(call.args[1].value)
        intercept_kw = call.kwargs.get("intercept")
        intercept = isinstance(intercept_kw, Literal) and intercept_kw.value is True
        store, st = _basis_capture_replay(label)
        if st is not None:  # replay training knots/boundary
            interior, bnd = st["interior"], st["bnd"]
        else:
            interior = _parse_knots(knots_node, data)
            bnd = _parse_boundary(call.kwargs.get("Boundary.knots"), data, v)
            if df is not None and len(interior) == 0:
                n_interior = df - 1 - (1 if intercept else 0)
                if n_interior > 0:
                    interior = _r_df_knots(v, n_interior, bnd, ns=True)
            if store is not None:
                store[label] = {"interior": interior, "bnd": bnd}
        cols = _ns_basis(v, bnd, interior, None, intercept)
        suffixes = [str(i + 1) for i in range(cols.shape[1])]
        return _NumBlock(values=cols, suffixes=suffixes, label=label)

    if fn == "harmonic":
        v = _eval_numeric(call.args[0], data)
        k_node = (
            call.args[1]
            if len(call.args) >= 2
            else call.kwargs.get("k", call.kwargs.get("K"))
        )
        if (
            not (isinstance(k_node, Literal) and k_node.kind == "num")
            or float(k_node.value) != int(k_node.value)
            or int(k_node.value) < 1
        ):
            got = None if k_node is None else getattr(k_node, "value", k_node)
            raise ValueError(f"harmonic(): k must be a positive integer, got {got!r}")
        K = int(k_node.value)
        p_node = call.args[2] if len(call.args) >= 3 else call.kwargs.get("period")
        if p_node is None:
            raise ValueError(
                "harmonic(): a positive `period=` is required "
                "(hea has no ts frequency to infer it from)"
            )
        period = (
            float(p_node.value)
            if isinstance(p_node, Literal) and p_node.kind == "num"
            else float(_eval_numeric(p_node, data)[0])
        )
        if period <= 0:
            raise ValueError(f"harmonic(): `period=` must be positive, got {period}")
        cols, suffixes = _harmonic_basis(v, K, period)
        return _NumBlock(values=cols, suffixes=suffixes, label=label)

    if fn == "offset" and len(call.args) == 1 and not call.kwargs:
        # stats' offset(object) returns object: a term only when it is not
        # found as an offset (model.c's prefix test on its text)
        return replace(_eval_atom(call.args[0], data), label=label)

    if fn in ("s", "te", "ti", "t2"):
        # a smooth specification is a list, which model.frame does not take
        # as a variable (model.c)
        raise ValueError(f"invalid type (list) for variable '{label}'")

    raise NotImplementedError(f"unsupported call: {_call_fn_text(call, fn)}(…)")


def _int_kw_or_arg(call, kw, default):
    node = call.kwargs.get(kw)
    if node is None:
        return default
    if isinstance(node, Literal) and node.kind == "num":
        return int(node.value)
    return default


def _parse_knots(node, data):
    if node is None:
        return np.array([], dtype=float)
    if isinstance(node, Call) and node.fn == "c":
        return np.array(
            [
                float(a.value)
                if isinstance(a, Literal)
                else float(_eval_numeric(a, data)[0])
                for a in node.args
            ],
            dtype=float,
        )
    if isinstance(node, Literal) and node.kind == "num":
        return np.array([float(node.value)], dtype=float)
    return np.array([], dtype=float)


def _parse_boundary(node, data, x):
    if node is None:
        return (float(x.min()), float(x.max()))
    if isinstance(node, Call) and node.fn == "c":
        vals = [
            float(a.value)
            if isinstance(a, Literal)
            else float(_eval_numeric(a, data)[0])
            for a in node.args
        ]
        return (vals[0], vals[1])
    return (float(x.min()), float(x.max()))


def _r_df_knots(x, n_interior: int, boundary, *, ns: bool) -> np.ndarray:
    """The interior knots ``splines::bs()``/``ns()`` place for ``df``:
    ``quantile(x[!outside], seq.int(0, 1, length.out = n + 2)[-c(1, n + 2)])``
    (type 7), then knots equal
    to a boundary knot shoved an eighth of the way to the nearest other
    knot - ``bs()`` warns when every knot sits on that boundary, ``ns()``
    stops."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    bk = np.sort(np.asarray(boundary, dtype=float))
    lout = n_interior + 2
    probs = np.arange(1, lout - 1) * (1.0 / (lout - 1))
    knots = r_quantile7(x[(x >= bk[0]) & (x <= bk[1])], probs)
    lr_eq = [knots.min() in (bk[0], bk[1]), knots.max() in (bk[0], bk[1])]
    if not any(lr_eq):
        return knots
    all_eq = [False, False]
    for side in (0, 1):
        if not lr_eq[side]:
            continue
        piv = bk[side]
        i_eq = knots == piv
        if np.all(i_eq):
            msg = f"all interior knots match {'left' if side == 0 else 'right'} boundary knot"
            if ns:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=3)
            all_eq[side] = True
        elif side == 0:
            knots[i_eq] = knots[i_eq] + (knots[knots > piv].min() - piv) / 8
        else:
            knots[i_eq] = knots[i_eq] - (piv - knots[knots < piv].max()) / 8
    if ns or not ((lr_eq[0] and all_eq[0]) or (lr_eq[1] and all_eq[1])):
        warnings.warn(
            "shoving 'interior' knots matching boundary knots to inside", stacklevel=3
        )
    return knots


def _bs_basis(x, degree, boundary, interior_knots, df, intercept):
    """R ``splines::bs()`` basis for x, given its interior knots and
    ``Boundary.knots``: ``splineDesign`` on the boundary knots repeated
    ``degree + 1`` times around the interior ones and, for x beyond a
    boundary knot, the Taylor expansion of every basis function about a
    pivot a quarter of the way into the end knot interval. Parametric-term
    helper for ``y ~ bs(x, df=10)``; mgcv's ``s(x, bs="bs")`` is
    :func:`_bs_design`."""
    ord_ = degree + 1
    if df is not None and len(interior_knots) == 0:
        n_interior = df - degree - (1 if intercept else 0)
        if n_interior > 0:
            interior_knots = _r_df_knots(x, n_interior, boundary, ns=False)
    x = np.asarray(x, dtype=float)
    bk = np.sort(np.asarray(boundary, dtype=float))
    ol = x < bk[0]
    orr = x > bk[1]
    outside = ol | orr
    Aknots = np.sort(
        np.concatenate([np.repeat(bk, ord_), np.asarray(interior_knots, dtype=float)])
    )
    if outside.any():
        derivs = np.arange(ord_)
        scalef = np.array([float(math.factorial(i)) for i in range(ord_)])
        basis = np.zeros((x.size, Aknots.size - degree - 1))
        e = 1 / 4
        for side, idx in ((ol, ord_), (orr, Aknots.size - ord_ - 1)):
            if not side.any():
                continue
            b = bk[0] if side is ol else bk[1]
            k_pivot = (1 - e) * b + e * Aknots[idx]
            dx = x[side] - k_pivot
            xl = np.column_stack(
                [np.ones(dx.size)] + [_rpow(dx, float(j)) for j in range(1, ord_)]
            )
            tt = spline_design(Aknots, np.repeat(k_pivot, ord_), ord_, derivs)
            basis[side] = r_matprod(xl, tt / scalef[:, None])
        inside = ~outside
        if inside.any():
            basis[inside] = spline_design(Aknots, x[inside], ord_)
    else:
        basis = spline_design(Aknots, x, ord_)
    if not intercept:
        basis = basis[:, 1:]
    return basis


def _ns_basis(x, boundary, interior_knots, df, intercept):
    """R ``splines::ns()`` basis for x, given its interior knots and
    ``Boundary.knots``: the cubic ``splineDesign`` basis (extended linearly
    beyond each boundary knot from its value and slope there), projected by
    ``qr.qty`` on ``qr(t(const))`` off the second derivatives at the two
    boundary knots, dropping the first two columns."""
    from .R.linalg import dqrdc2

    if df is not None and len(interior_knots) == 0:
        n_interior = df - 1 - (1 if intercept else 0)
        if n_interior > 0:
            interior_knots = _r_df_knots(x, n_interior, boundary, ns=True)
    x = np.asarray(x, dtype=float)
    bk = np.sort(np.asarray(boundary, dtype=float))
    interior_knots = np.asarray(interior_knots, dtype=float)
    ol = x < bk[0]
    orr = x > bk[1]
    outside = ol | orr
    Aknots = np.sort(np.concatenate([np.repeat(bk, 4), interior_knots]))
    if outside.any():
        basis = np.zeros((x.size, interior_knots.size + 4))
        for side, k_pivot in ((ol, bk[0]), (orr, bk[1])):
            if not side.any():
                continue
            xl = np.column_stack([np.ones(int(side.sum())), x[side] - k_pivot])
            tt = spline_design(Aknots, np.repeat(k_pivot, 2), 4, np.array([0, 1]))
            basis[side] = r_matprod(xl, tt)
        inside = ~outside
        if inside.any():
            basis[inside] = spline_design(Aknots, x[inside], 4)
    else:
        basis = spline_design(Aknots, x, 4)
    const = spline_design(Aknots, bk, 4, np.array([2, 2]))
    if not intercept:
        const = const[:, 1:]
        basis = basis[:, 1:]
    qr, qraux, _pv, rank = dqrdc2(np.ascontiguousarray(const.T))
    return _dqrsl_qty_rows(basis, qr, qraux, rank)[:, 2:]


def _harmonic_basis(x, K: int, period: float):
    """Raw Fourier/harmonic basis: ``K`` cos/sin pairs at ``period``."""
    x = np.asarray(x, dtype=float)
    cols, suffixes = [], []
    for j in range(1, K + 1):
        w = (2.0 * np.pi * j / period) * x
        cols.append(np.cos(w))
        suffixes.append(f"cos{j}")
        cols.append(np.sin(w))
        suffixes.append(f"sin{j}")
    return np.stack(cols, axis=1), suffixes


def _eval_level_list(node) -> list:
    """Extract a list of level labels from an AST node like c("a","b","c") or c(1,2,3)."""
    if isinstance(node, Call) and node.fn == "c":
        out = []
        for a in node.args:
            if isinstance(a, Literal):
                out.append(a.value)
            elif isinstance(a, Name):
                out.append(a.ident)
            else:
                raise TypeError(f"can't extract level from {a!r}")
        return out
    if isinstance(node, Literal):
        return [node.value]
    raise TypeError(f"level list expected, got {type(node).__name__}")


def _poly_orthogonal(
    x: np.ndarray, degree: int, state: dict | None = None
) -> np.ndarray:
    """R's ``poly(x, degree)`` (non-raw): the QR fit of the centred
    Vandermonde (:func:`hea.R.formula_helpers._poly_fit`), and at predict
    time ``predict.poly``'s three-term recurrence from the stored
    ``alpha``/``norm2`` (:func:`hea.R.formula_helpers._poly_predict`)."""
    from .R.formula_helpers import _poly_fit, _poly_predict

    x = np.asarray(x, dtype=float)
    if state and "alpha" in state:  # replay (predict)
        return _poly_predict(
            x, degree, {"alpha": state["alpha"], "norm2": state["norm2"]}
        )
    Z, alpha, norm2 = _poly_fit(x, degree)
    if state is not None:  # capture (fit)
        state["alpha"] = alpha
        state["norm2"] = norm2
    return Z


def _eval_atom(node, data: pl.DataFrame, cache: dict | None = None):
    """Per-atom entry point: returns _NumBlock or _FactorBlock."""
    mfv = _MODEL_FRAME_VARS.get()
    if mfv is not None and not isinstance(node, (Name, Literal)):
        key = _deparse(node)
        if key in mfv and key in data.columns:
            return _model_frame_block(data[key], mfv[key])
    if isinstance(node, Name):
        if cache is not None:
            hit = cache.get(node.ident)
            if hit is not None:
                return hit
        s = _series(data, node.ident)
        if _is_categorical(s):
            blk = _factor_from_series(s, label=node.ident)
        elif is_matrix_col(s):
            # a matrix variable: one column per matrix column, named by its
            # index as model.matrix names a matrix without column names
            M = matrix_to_2d(s).astype(float)
            blk = _NumBlock(
                values=M,
                suffixes=[str(j + 1) for j in range(M.shape[1])],
                label=node.ident,
            )
        else:
            blk = _NumBlock(
                values=_as_float(s.to_numpy()).reshape(-1, 1),
                suffixes=[""],
                label=node.ident,
            )
        if cache is not None:
            cache[node.ident] = blk
        return blk
    if isinstance(node, Literal):
        if node.kind == "num":
            return _NumBlock(
                values=np.full((len(data), 1), float(node.value)),
                suffixes=[""],
                label=_deparse(node),
            )
        raise TypeError(f"literal atom not supported: {node!r}")
    if isinstance(node, Paren):
        return _eval_atom(node.expr, data, cache)
    if isinstance(node, Call):
        return _eval_call(node, data)
    if isinstance(node, BinOp) and node.op == "$":
        if isinstance(node.left, Name) and isinstance(node.right, Name):
            key = (
                ("$", node.left.ident, node.right.ident) if cache is not None else None
            )
            if cache is not None:
                hit = cache.get(key)
                if hit is not None:
                    return hit
            s = _series(data, node.right.ident)
            if _is_categorical(s):
                blk = _factor_from_series(s, label=_deparse(node))
            else:
                blk = _NumBlock(
                    values=_as_float(s.to_numpy()).reshape(-1, 1),
                    suffixes=[""],
                    label=_deparse(node),
                )
            if cache is not None:
                cache[key] = blk
            return blk
        raise TypeError("`$` only supported as `df$col`")
    if isinstance(node, (UnaryOp, BinOp, Subscript)):
        if _is_logical_node(node):
            return _logical_factor_block(node, data, _deparse(node))
        v = _eval_numeric(node, data)
        return _NumBlock(values=v.reshape(-1, 1), suffixes=[""], label=_deparse(node))
    raise TypeError(f"cannot evaluate atom {type(node).__name__}")


def _contrast_full(k: int) -> np.ndarray:
    return np.eye(k)


def _contrast_treatment(k: int, base: int = 0) -> np.ndarray:
    """Reduced treatment coding: k-by-(k-1). Row `base` is all zeros."""
    M = np.eye(k)
    return np.delete(M, base, axis=1)


def _contrast_SAS(k: int) -> np.ndarray:
    return _contrast_treatment(k, base=k - 1)


def _contrast_sum(k: int) -> np.ndarray:
    """Reduced sum-to-zero coding: last level is -1 across all columns."""
    M = np.eye(k)[:, : k - 1].astype(float)
    M[-1, :] = -1
    return M


def _contrast_helmert(k: int) -> np.ndarray:
    """R's contr.helmert: column j compares level j+1 to mean of 1..j."""
    M = np.zeros((k, k - 1))
    for j in range(k - 1):
        M[: j + 1, j] = -1
        M[j + 1, j] = j + 1
    return M


def _contrast_poly(k: int) -> np.ndarray:
    """Orthogonal polynomial contrasts on equally-spaced levels 1..k."""
    x = np.arange(1, k + 1, dtype=float)
    return _poly_orthogonal(x, k - 1)


CONTRAST_FN_NAMES = (
    "contr.treatment",
    "contr.SAS",
    "contr.sum",
    "contr.helmert",
    "contr.poly",
)


_CONTRAST_FNS = {
    "contr.treatment": _contrast_treatment,
    "contr.SAS": _contrast_SAS,
    "contr.sum": _contrast_sum,
    "contr.helmert": _contrast_helmert,
    "contr.poly": _contrast_poly,
}


def _contrast_matrix(fb: _FactorBlock, reduced: bool) -> tuple[np.ndarray, list[str]]:
    """Return (contrast_matrix, column_suffixes) for a factor."""
    k = len(fb.levels)
    if reduced:
        name = fb.forced_contrast
        if isinstance(name, np.ndarray) or (
            isinstance(name, tuple)
            and len(name) == 2
            and isinstance(name[0], np.ndarray)
        ):
            if isinstance(name, tuple):
                M_in, colnames = (
                    np.asarray(name[0], dtype=float),
                    [str(c) for c in name[1]],
                )
            else:
                M_in, colnames = np.asarray(name, dtype=float), None
            if M_in.ndim != 2 or M_in.shape[0] != k:
                raise ValueError(
                    f"custom contrast matrix for {fb.label!r} must be "
                    f"({k}, m); got shape {M_in.shape}"
                )
            suffs = (
                colnames
                if colnames is not None
                else [str(i + 1) for i in range(M_in.shape[1])]
            )
            return _truncate_contrast(M_in, suffs, fb.how_many)
        if name is None:
            unordered_default, ordered_default = _DEFAULT_CONTRASTS_CV.get()
            name = ordered_default if fb.ordered else unordered_default
        if isinstance(name, str) and name.startswith("contr.treatment:base="):
            base = int(name.split("=")[1]) - 1  # R is 1-indexed
            M = _contrast_treatment(k, base=base)
            kept = [_r_level_text(fb.levels[i]) for i in range(k) if i != base]
            return _truncate_contrast(M, kept, fb.how_many)
        fn = _CONTRAST_FNS.get(name)
        if fn is None:
            raise ValueError(f"unknown contrast {name!r}")
        M = fn(k)
        if name == "contr.treatment":
            suffs = [_r_level_text(lv) for lv in fb.levels[1:]]
        elif name == "contr.SAS":
            suffs = [_r_level_text(lv) for lv in fb.levels[:-1]]
        elif name == "contr.sum" or name == "contr.helmert":
            suffs = [str(i + 1) for i in range(k - 1)]
        elif name == "contr.poly":
            suff = [".L", ".Q", ".C"] + [f"^{i}" for i in range(4, k)]
            suffs = suff[: k - 1]
        else:
            suffs = [_r_level_text(lv) for lv in fb.levels[1:]]
        return _truncate_contrast(M, suffs, fb.how_many)
    return _contrast_full(k), [_r_level_text(lv) for lv in fb.levels]


def _truncate_contrast(M: np.ndarray, suffs: list[str], how_many):
    if how_many is None or how_many >= M.shape[1]:
        return M, suffs
    return M[:, :how_many], suffs[:how_many]


def _encode_factor(fb: _FactorBlock, reduced: bool) -> _NumBlock:
    M, suffs = _contrast_matrix(fb, reduced=reduced)
    values = np.ascontiguousarray(M[fb.codes])
    return _NumBlock(values=values, suffixes=suffs, label=fb.label)


def _khatri_rao(blocks: list[_NumBlock]) -> _NumBlock:
    """Row-wise tensor product across atom blocks."""
    if len(blocks) == 1:
        blk = blocks[0]
        names = [blk.label + s for s in blk.suffixes]
        return _NumBlock(values=blk.values, suffixes=names, label=blk.label)

    n = blocks[0].values.shape[0]
    cur_values = blocks[0].values
    cur_names = [blocks[0].label + s for s in blocks[0].suffixes]
    for b in blocks[1:]:
        bn = [b.label + s for s in b.suffixes]
        new_v = np.empty((n, cur_values.shape[1] * b.values.shape[1]))
        new_names: list[str] = []
        col = 0
        for j, rn in enumerate(bn):
            for i, ln in enumerate(cur_names):
                new_v[:, col] = cur_values[:, i] * b.values[:, j]
                new_names.append(f"{ln}:{rn}")
                col += 1
        cur_values = new_v
        cur_names = new_names
    return _NumBlock(values=cur_values, suffixes=cur_names, label="")


class _TermCoding:
    """The state R's factor coding reads across a formula's terms: the
    variables of the terms already coded, which ``TermCode`` searches
    (model.c:1717-1750), and, in a model without an intercept, whether the
    first term with a factor is still to come (model.c:458-471)."""

    __slots__ = ("adjust_pending", "preceding")

    def __init__(self, intercept: bool):
        self.preceding: list[frozenset] = []
        self.adjust_pending = not intercept

    def add(self, term: Term) -> None:
        """Record a coded term for the terms after it."""
        self.preceding.append(term._key)


def _encode_term_marginals(
    term: Term,
    data: pl.DataFrame,
    coding: _TermCoding,
    cache: dict | None = None,
) -> list[_NumBlock]:
    """The term's per-atom column blocks, before the row-tensor product.
    (mgcv ``terms2tensor``, bam.r:2091-2174). Blocks come back in atom order,
    which ``_khatri_rao`` treats as fastest-varying first. A factor is coded
    by contrasts when the term without it is empty or lies within a term
    before it (``TermCode``, model.c:1717-1750), else by indicators; without
    an intercept the first factor of the first term that has one is coded by
    indicators (model.c:458-471). The caller records the term in ``coding``.
    """
    if not term.atoms:
        return [
            _NumBlock(
                values=np.ones((len(data), 1)), suffixes=["(Intercept)"], label=""
            )
        ]

    atom_blocks: list[_NumBlock | _FactorBlock] = [
        _eval_atom(a, data, cache) for a in term.atoms
    ]
    contrasts: list[bool] = []
    for i, blk in enumerate(atom_blocks):
        hole = frozenset(_deparse(a) for j, a in enumerate(term.atoms) if j != i)
        contrasts.append(not hole or any(hole <= t for t in coding.preceding))
    if coding.adjust_pending:
        for i, blk in enumerate(atom_blocks):
            if isinstance(blk, _FactorBlock) and len(blk.levels) > 1:
                contrasts[i] = False
                coding.adjust_pending = False
                break

    encoded_blocks: list[_NumBlock] = []
    for i, blk in enumerate(atom_blocks):
        if isinstance(blk, _FactorBlock):
            reduced = contrasts[i]
            if cache is not None:
                enc_key = ("enc", blk.label, reduced)
                enc = cache.get(enc_key)
                if enc is None:
                    enc = _encode_factor(blk, reduced=reduced)
                    cache[enc_key] = enc
                encoded_blocks.append(enc)
            else:
                encoded_blocks.append(_encode_factor(blk, reduced=reduced))
        else:
            encoded_blocks.append(blk)
    return encoded_blocks


def _encode_term(
    term: Term,
    data: pl.DataFrame,
    coding: _TermCoding,
    cache: dict | None = None,
) -> _NumBlock:
    """Encode a single term to its numeric column block."""
    return _khatri_rao(_encode_term_marginals(term, data, coding, cache))


def _collect_names(node, names: set[str]) -> None:
    """Gather every Name referenced in a term AST (callers keep those that
    are columns of their data)."""
    if node is None:
        return
    if isinstance(node, Name):
        names.add(node.ident)
    elif isinstance(node, BinOp):
        if node.op == "$":
            if isinstance(node.right, Name):
                names.add(node.right.ident)
            return
        _collect_names(node.left, names)
        _collect_names(node.right, names)
    elif isinstance(node, UnaryOp):
        _collect_names(node.operand, names)
    elif isinstance(node, Paren):
        _collect_names(node.expr, names)
    elif isinstance(node, Call):
        for a in node.args:
            _collect_names(a, names)
        for v in node.kwargs.values():
            _collect_names(v, names)
    elif isinstance(node, Subscript):
        _collect_names(node.obj, names)
        for i in node.idx:
            _collect_names(i, names)


def referenced_columns(expanded: ExpandedFormula) -> set[str]:
    """Every data-column Name referenced by any term, bar, offset, or smooth.

    Public helper used by the NA-omit paths in ``materialize`` /
    ``materialize_bars`` and by ``prepare_design`` (so prepare
    can align the response to the NA-cleaned X without relying on a
    shared index — polars has none). Smooths must be included so that
    ``prepare_design`` drops NAs on smooth-only variables (e.g.
    ``y ~ s(x)``) — otherwise the parametric design and the smooth basis
    produced by ``materialize_smooths`` end up with different row counts.
    """
    referenced: set[str] = set()
    for t in expanded.terms:
        for a in t.atoms:
            _collect_names(a, referenced)
    for b in expanded.bars:
        _collect_names(b, referenced)
    for o in expanded.offsets:
        _collect_names(o, referenced)
    for s in expanded.smooths:
        _collect_names(s, referenced)
    return referenced


def materialize(
    expanded: ExpandedFormula,
    data: pl.DataFrame,
    return_assign: bool = False,
    *,
    drop_na: bool = True,
    basis_state: dict | None = None,
):
    """Turn an expanded formula + data frame into a design matrix X.

    NA handling: with ``drop_na=True`` (default, R's `na.omit`), rows with
    missing values in any referenced column are dropped first. ``drop_na=False``
    (R's `na.pass`) keeps every row, so NA flows into X — used by
    ``prepare_design(na_action="pass")`` to keep X and y the same length.
    Column order: intercept (if on), then each term in `expanded.terms` order,
    with term-internal column order matching R's interaction convention (first
    atom's levels vary fastest). Column names follow R: `(Intercept)`, `x`,
    `fb`, `x:fb`, `I(x^2)`, etc.

    ``basis_state`` enables R's safe prediction (`predvars`): pass an empty dict
    on the fit pass to *capture* each `poly`/`bs`/`ns`/`scale` call's training
    parameters, then the *same* dict on the predict pass to *replay* them on new
    data (instead of recomputing knots/centering). ``None`` (default) recomputes.

    ``return_assign=True`` additionally returns R's ``model.matrix``
    ``assign`` attribute: one int per column — 0 for the intercept,
    ``i`` (1-based) for columns of ``expanded.terms[i-1]``. Exact by
    construction (columns are emitted term block by term block).
    """
    values, all_names, assign = _build_design(
        expanded, data, drop_na=drop_na, basis_state=basis_state
    )
    if values is None:
        return (pl.DataFrame(), []) if return_assign else pl.DataFrame()
    X = pl.from_numpy(values, schema=all_names, orient="row")
    return (X, assign) if return_assign else X


def _mf_class(col: pl.Series) -> str:
    """R's ``.MFclass`` (models.R:436-453) — the classes ``model.matrix``
    handles differently, so a fit/predict mismatch can be caught by name."""
    dt = col.dtype
    if dt == pl.Boolean:
        return "logical"
    if dt in (pl.Categorical, pl.Enum):
        return "factor"
    if dt == pl.Utf8:
        return "character"
    if is_matrix_col(col):
        return f"nmatrix.{matrix_to_2d(col).shape[1]}"
    if dt.is_numeric():
        return "numeric"
    return "other"


def _check_mf_classes(expanded: ExpandedFormula, data: pl.DataFrame, basis_state):
    """R's ``.checkMFClasses`` (models.R:401-434), invoked by ``predict.lm``
    between the model frame and the model matrix (lm.R:697).
    """
    if basis_state is None:
        return
    stored = basis_state.setdefault(_MFCLASS_KEY, {})
    referenced: set[str] = set()
    for t in expanded.terms:
        for a in t.atoms:
            _collect_names(a, referenced)
    for o in expanded.offsets:
        _collect_names(o, referenced)
    names = sorted(referenced & set(data.columns))
    new = {n: _mf_class(data[n]) for n in names}
    # R checks the model frame AFTER the xlev fix-up, and that fix-up coerces a
    # character column to a factor (models.R:573). So any variable carrying
    # xlevels is a factor by the time .checkMFClasses sees it.
    xlev = basis_state.get(_XLEV_KEY) or {}
    for k, v in new.items():
        if k in xlev and v in ("character", "factor"):
            new[k] = "factor"
    if not stored:
        stored.update(new)
        return
    old = {k: stored[k] for k in new if k in stored}
    wrong = [
        k
        for k in old
        if old[k] != new[k] and not (new[k] == "factor" and old[k] == "character")
    ]
    if not wrong:
        return
    if len(wrong) == 1:
        k = wrong[0]
        raise ValueError(
            f"variable '{k}' was fitted with type \"{old[k]}\" "
            f'but type "{new[k]}" was supplied'
        )
    joined = ", ".join(f"'{k}'" for k in wrong)
    raise ValueError(
        f"variables {joined} were specified with different types from the fit"
    )


def _is_single_value(node, columns: set[str]) -> bool:
    """Whether a model-frame variable evaluates to one value, as a
    constant, ``pi`` or ``x[1]`` does: no variable of the data outside a
    single-element subscript, through arithmetic and elementwise calls."""
    if isinstance(node, Paren):
        return _is_single_value(node.expr, columns)
    if isinstance(node, Literal):
        return True
    if isinstance(node, Name):
        return node.ident in _R_CONSTANTS and node.ident not in columns
    if isinstance(node, UnaryOp):
        return _is_single_value(node.operand, columns)
    if isinstance(node, BinOp):
        if node.op in ("::", ":::"):
            try:
                _namespace_constant(node)
            except NotImplementedError:
                return False
            return True
        if node.op == "$":
            return False
        return _is_single_value(node.left, columns) and _is_single_value(
            node.right, columns
        )
    if isinstance(node, Subscript):
        return (
            len(node.idx) == 1
            and isinstance(node.idx[0], Literal)
            and node.idx[0].kind == "num"
        )
    if isinstance(node, Call):
        values = [v for _, v in _call_items(node)]
        return bool(values) and all(_is_single_value(v, columns) for v in values)
    return False


def _check_variable_lengths(expanded: ExpandedFormula, data: pl.DataFrame):
    """model.c's ``modelframe``: every variable has as many rows as the
    first, the response, so one that evaluates to a single value is an
    error unless the data has one row."""
    columns = set(data.columns)
    variables = [a for t in expanded.terms for a in t.atoms]
    variables += [Call("offset", [o]) for o in expanded.offsets]
    for v in variables:
        name = _deparse(v)
        if name not in columns and _is_single_value(v, columns):
            raise ValueError(f"variable lengths differ (found for '{name}')")


def _build_design(
    expanded: ExpandedFormula,
    data: pl.DataFrame,
    *,
    drop_na: bool = True,
    basis_state: dict | None = None,
) -> tuple[np.ndarray | None, list[str], list[int]]:
    """Core design assembly — :func:`_build_design_impl` under the fit's
    predict-time state: factors coded on the fit's level set, and the
    variable types checked against the fit's."""
    with _xlevels_scope(basis_state):
        _check_mf_classes(expanded, data, basis_state)
        return _build_design_impl(
            expanded, data, drop_na=drop_na, basis_state=basis_state
        )


def _build_design_impl(
    expanded: ExpandedFormula,
    data: pl.DataFrame,
    *,
    drop_na: bool = True,
    basis_state: dict | None = None,
) -> tuple[np.ndarray | None, list[str], list[int]]:
    """Core design assembly shared by ``materialize`` and ``prepare_design``."""
    token = _BASIS_STATE_CV.set(basis_state)
    try:
        if drop_na:
            referenced = referenced_columns(expanded) & set(data.columns)
            ref_list = list(referenced)
            if ref_list and any(data[c].null_count() > 0 for c in ref_list):
                data = data.drop_nulls(subset=ref_list)
        if data.height != 1:
            _check_variable_lengths(expanded, data)

        blocks: list[_NumBlock] = []
        block_term_idx: list[int] = []  # R assign value per block
        coding = _TermCoding(expanded.intercept)
        atom_cache: dict = {}

        if expanded.intercept:
            blocks.append(_encode_term(_EMPTY_TERM, data, coding, atom_cache))
            block_term_idx.append(0)

        for i, t in enumerate(expanded.terms):
            blocks.append(_encode_term(t, data, coding, atom_cache))
            block_term_idx.append(i + 1)
            coding.add(t)

        if any(np.iscomplexobj(b.values) for b in blocks):
            # model.c's modelmatrix, naming a term's columns
            raise ValueError(
                "complex variables are not currently allowed in model matrices"
            )
        all_names: list[str] = []
        assign: list[int] = []
        for b, ti in zip(blocks, block_term_idx):
            all_names.extend(b.suffixes)
            assign.extend([ti] * b.values.shape[1])
        total = sum(b.values.shape[1] for b in blocks)
        if not blocks or total == 0:
            return None, all_names, assign
        n = blocks[0].values.shape[0]
        dtype = np.result_type(*(b.values for b in blocks))
        values = np.empty((n, total), dtype=dtype, order="F")
        c = 0
        for b in blocks:
            w = b.values.shape[1]
            values[:, c : c + w] = b.values
            c += w
        return values, all_names, assign
    finally:
        _BASIS_STATE_CV.reset(token)


@dataclass(slots=True)
class ReTerms:
    """Materialized random-effect side of a mixed-effects formula.

    Matches the layout lme4 produces internally:
      * ``Z``        — ``(n, q)`` sparse (CSC) RE design matrix, ``t(Zt)``
        with ``Zt`` as mkReTrms builds it: zeros dropped.
      * ``Lambdat``  — ``(q, q)`` sparse (CSC) integer template; each stored
        value is a 1-indexed θ position (lme4's ``Lind``) so callers can fill
        in real parameters later.
      * ``theta``    — ``(n_theta,)`` initial θ (identity: 1 on the diagonal
        of each per-level Cholesky factor, 0 off-diagonal).
      * ``flist_names`` / ``flist_levels`` / ``cnms`` / ``Gp`` — bookkeeping
        that mirrors lme4's ``reTrms`` fields for downstream consumers.
      * ``flist_codes`` — each grouping factor's 0-based level code per
        observation, ``reTrms$flist``'s columns.
      * ``term_names`` — each term's bar as R deparses it (``"0 + x | g"``),
        ``names(reTrms$Ztlist)``.
      * ``assign`` — each term's grouping factor as a 0-based position in
        ``flist_names``, ``attr(reTrms$flist, "assign")`` less one.
    """

    Z: csc_array
    Lambdat: csc_array
    theta: np.ndarray
    flist_names: list[str]
    flist_levels: dict[str, list]
    cnms: dict[str, object]
    Gp: list[int]
    flist_codes: dict[str, np.ndarray] = field(default_factory=dict)
    term_names: list[str] = field(default_factory=list)
    assign: list[int] = field(default_factory=list)


def _bar_lhs_to_ef(lhs_node) -> ExpandedFormula:
    """Treat a bar's LHS as the RHS of a fake formula and expand it."""
    return expand(Formula(lhs=None, rhs=lhs_node))


def _materialize_re_lhs(
    lhs_ef: ExpandedFormula, data: pl.DataFrame
) -> tuple[np.ndarray, list[str]]:
    """Materialize a bar's LHS as a dense (n, c) matrix + component names."""
    blocks: list[_NumBlock] = []
    coding = _TermCoding(lhs_ef.intercept)
    atom_cache: dict = {}
    if lhs_ef.intercept:
        blocks.append(_encode_term(_EMPTY_TERM, data, coding, atom_cache))
    for t in lhs_ef.terms:
        blocks.append(_encode_term(t, data, coding, atom_cache))
        coding.add(t)
    if not blocks:
        return np.zeros((len(data), 0)), []
    values = np.hstack([b.values for b in blocks])
    names: list[str] = []
    for b in blocks:
        names.extend(b.suffixes)
    return values, names


def _has_binop(node, op: str) -> bool:
    """reformulas' ``inForm(form, as.name(op))``: whether the operator
    ``op`` occurs anywhere in the expression."""
    if isinstance(node, BinOp):
        return node.op == op or _has_binop(node.left, op) or _has_binop(node.right, op)
    if isinstance(node, Paren):
        return _has_binop(node.expr, op)
    if isinstance(node, UnaryOp):
        return _has_binop(node.operand, op)
    if isinstance(node, Call):
        return any(_has_binop(a, op) for a in node.args) or any(
            _has_binop(v, op) for v in node.kwargs.values()
        )
    if isinstance(node, Subscript):
        return _has_binop(node.obj, op) or any(_has_binop(i, op) for i in node.idx)
    return False


def _expand_grp_var(node) -> list:
    """reformulas' ``expandGrpVar``: a bar's grouping expression split into
    the term labels of ``~ <grouping>``, in ``terms()``' order. When the
    expression contains ``/``, each label's ``:`` components are reversed
    and so is the list (``a/b`` gives ``[b:a, a]``, ``a/b/c`` gives
    ``[c:b:a, b:a, a]``). Each label comes back as the left-associative
    ``:`` chain R parses it into."""
    terms = [t.atoms for t in expand(Formula(lhs=None, rhs=node)).terms]
    if _has_binop(node, "/"):
        terms = [tuple(reversed(a)) for a in terms][::-1]
    out = []
    for atoms in terms:
        g = atoms[0]
        for a in atoms[1:]:
            g = BinOp(op=":", left=g, right=a)
        out.append(g)
    return out


def _eval_group(node, data: pl.DataFrame) -> tuple[np.ndarray, list, str]:
    """Resolve a bar's grouping expression → (codes, levels, label)."""
    if isinstance(node, Paren):
        return _eval_group(node.expr, data)
    if isinstance(node, Name):
        s = _series(data, node.ident)
        fb = _factor_from_series(s, label=node.ident)
        return fb.codes, fb.levels, node.ident
    if isinstance(node, BinOp) and node.op == ":":
        lc, lv, ln = _eval_group(node.left, data)
        rc, rv, rn = _eval_group(node.right, data)
        label = f"{ln}:{rn}"
        # reformulas' %i%: the levels are the observed combinations only,
        # ordered by levs_rank = length(levels(f2)) * f1 + f2.
        nr = len(rv)
        valid = (lc >= 0) & (rc >= 0)
        rank = np.asarray(lc, dtype=np.int64) * nr + rc
        observed, inv = np.unique(rank[valid], return_inverse=True)
        codes = np.full(len(lc), -1, dtype=int)
        codes[valid] = inv
        levels = [f"{lv[r // nr]}:{rv[r % nr]}" for r in observed.tolist()]
        return codes, levels, label
    if isinstance(node, Call):
        blk = _eval_atom(node, data)
        if isinstance(blk, _FactorBlock):
            return blk.codes, blk.levels, _deparse(node)
    try:
        v = _eval_numeric(node, data)
        s = pl.Series(v)
        fb = _factor_from_series(s, label=_deparse(node))
        return fb.codes, fb.levels, _deparse(node)
    except Exception as e:
        raise TypeError(f"can't resolve grouping {_deparse(node)!r}: {e}") from e


def _re_bar_terms(expanded: ExpandedFormula) -> list[tuple]:
    """The random-effect terms of ``expanded`` in the order ``lFormula``
    hands them to ``mkReTrms``, as ``(lhs, lhs_label, grouping)`` triples:
    each ``(lhs || g)`` becomes ``(1 | g)`` (when ``lhs`` keeps its
    intercept) and ``(0 + t | g)`` per term label ``t`` (reformulas'
    ``expandDoubleVerts``, run before ``findbars_x``), then each bar's
    grouping is split by :func:`_expand_grp_var`. ``lhs_label`` is the
    left-hand side as R deparses it."""
    out: list[tuple] = []
    for bar in expanded.bars:
        if not (isinstance(bar, BinOp) and bar.op in ("|", "||")):
            continue
        lhs_ef = _bar_lhs_to_ef(bar.left)
        if bar.op == "||":
            parts: list[tuple[ExpandedFormula, str]] = []
            if lhs_ef.intercept:
                parts.append(
                    (
                        ExpandedFormula(intercept=True, terms=[], bars=[], offsets=[]),
                        "1",
                    )
                )
            for t in lhs_ef.terms:
                parts.append(
                    (
                        ExpandedFormula(
                            intercept=False, terms=[t], bars=[], offsets=[]
                        ),
                        f"0 + {t.label}",
                    )
                )
        else:
            parts = [(lhs_ef, _deparse(bar.left))]
        groups = _expand_grp_var(bar.right)
        for lef, lhs_label in parts:
            for g_node in groups:
                out.append((lef, lhs_label, g_node))
    return out


def _reorder_terms(nl: list[int]) -> list[int]:
    """``mkReTrms``' ``reorder.terms`` permutation of the terms whose
    grouping factors have ``nl`` levels: ``rev(order(nl))`` when the counts
    rise anywhere, else the identity. ``order`` is stable, so terms with
    equal counts come out in reverse."""
    if any(b > a for a, b in itertools.pairwise(nl)):
        return sorted(range(len(nl)), key=nl.__getitem__)[::-1]
    return list(range(len(nl)))


@dataclass(slots=True)
class _SimpleBar:
    """One random-effects term as :func:`materialize_bars` collects it."""

    Z_lhs: np.ndarray  # (n, c)
    cnames: list[str]  # component names (length c)
    g_codes: np.ndarray  # (n,) int codes into g_levels
    g_levels: list
    g_label: str
    term_name: str


def materialize_bars(expanded: ExpandedFormula, data: pl.DataFrame) -> ReTerms:
    """Build lme4's Z / Λᵀ template / θ from the bars of an expanded formula.

    The terms are :func:`_re_bar_terms`' (lme4's ``lFormula``), put in
    ``mkReTrms``' order by :func:`_reorder_terms`. θ is initialized to the
    identity Cholesky factor.
    """
    referenced = referenced_columns(expanded) & set(data.columns)
    ref_list = list(referenced)
    if ref_list and any(data[c].null_count() > 0 for c in ref_list):
        data = data.drop_nulls(subset=ref_list)
    n = len(data)

    simple: list[_SimpleBar] = []
    lhs_cache: dict[int, tuple[np.ndarray, list[str]]] = {}
    for lef, lhs_label, g_node in _re_bar_terms(expanded):
        if id(lef) not in lhs_cache:
            lhs_cache[id(lef)] = _materialize_re_lhs(lef, data)
        Z_lhs, cnames = lhs_cache[id(lef)]
        if Z_lhs.shape[1] == 0:
            continue
        g_codes, g_levels, g_label = _eval_group(g_node, data)
        simple.append(
            _SimpleBar(
                Z_lhs=Z_lhs,
                cnames=cnames,
                g_codes=g_codes,
                g_levels=g_levels,
                g_label=g_label,
                term_name=f"{lhs_label} | {_deparse(g_node)}",
            )
        )
    simple = [simple[i] for i in _reorder_terms([len(sb.g_levels) for sb in simple])]

    # mkReTrms (mkReTrms.R) keeps Zt and Lambdat sparse. A term's Zt block is
    # KhatriRao(fac2sparse(ff), t(mm)) — one entry per observation and LHS
    # component, at row level * c + component — and Zt is drop0()'d; Lambdat
    # carries c(c+1)/2 entries per level. Both are assembled here from those
    # (row, column, value) triplets, Z as the transpose of Zt.
    z_rows: list[np.ndarray] = []
    z_cols: list[np.ndarray] = []
    z_vals: list[np.ndarray] = []
    lt_rows: list[np.ndarray] = []
    lt_cols: list[np.ndarray] = []
    lt_vals: list[np.ndarray] = []
    theta_parts: list[np.ndarray] = []
    theta_offset = 0

    Gp = [0]
    flist_names: list[str] = []
    flist_levels: dict[str, list] = {}
    flist_codes: dict[str, np.ndarray] = {}
    cnms: dict[str, object] = {}
    assign: list[int] = []

    for sb in simple:
        c = sb.Z_lhs.shape[1]
        k = len(sb.g_levels)
        n_theta_block = c * (c + 1) // 2
        q_off = Gp[-1]

        valid = sb.g_codes >= 0
        z_rows.append(np.repeat(np.flatnonzero(valid), c))
        z_cols.append((q_off + sb.g_codes[valid][:, None] * c + np.arange(c)).ravel())
        z_vals.append(sb.Z_lhs[valid].ravel())

        # Each level's c×c block holds θ positions over its upper triangle in
        # row order: the transpose of mkReTrms' column-major lower.tri order.
        ti, tj = np.triu_indices(c)
        level_off = q_off + np.arange(k)[:, None] * c
        lt_rows.append((level_off + ti).ravel())
        lt_cols.append((level_off + tj).ravel())
        lt_vals.append(np.tile(theta_offset + 1 + np.arange(ti.size), k))

        theta_block = np.zeros(n_theta_block)
        idx = 0
        for i in range(c):
            for j in range(i, c):
                idx += 1
                if i == j:
                    theta_block[idx - 1] = 1.0
        theta_parts.append(theta_block)

        theta_offset += n_theta_block
        Gp.append(q_off + k * c)

        gname = sb.g_label
        if gname not in flist_names:
            flist_names.append(gname)
            flist_levels[gname] = list(sb.g_levels)
            flist_codes[gname] = sb.g_codes
        assign.append(flist_names.index(gname))
        cnms_key = gname
        suffix = 0
        while cnms_key in cnms:
            suffix += 1
            cnms_key = f"{gname}.{suffix}"
        cnms[cnms_key] = sb.cnames if c > 1 else sb.cnames[0]

    q_total = Gp[-1]
    if q_total == 0:
        Z = csc_array((n, 0), dtype=np.float64)
        Lambdat = csc_array((0, 0), dtype=np.int64)
        theta = np.zeros(0)
    else:
        zv = np.concatenate(z_vals)
        nz = zv != 0
        Z = csc_array(
            (zv[nz], (np.concatenate(z_rows)[nz], np.concatenate(z_cols)[nz])),
            shape=(n, q_total),
        )
        Lambdat = csc_array(
            (
                np.concatenate(lt_vals).astype(np.int64),
                (np.concatenate(lt_rows), np.concatenate(lt_cols)),
            ),
            shape=(q_total, q_total),
        )
        theta = np.concatenate(theta_parts)

    return ReTerms(
        Z=Z,
        Lambdat=Lambdat,
        theta=theta,
        flist_names=flist_names,
        flist_levels=flist_levels,
        cnms=cnms,
        Gp=Gp,
        flist_codes=flist_codes,
        term_names=[sb.term_name for sb in simple],
        assign=assign,
    )


@dataclass(slots=True)
class SmoothBlock:
    """One per-smooth basis + penalty set.

    Produced by `materialize_smooths`. Matches what R's
    `smoothCon(..., absorb.cons=TRUE, scale.penalty=TRUE)` returns for each
    block under a given smooth.spec.

    `spec` carries the predict-time state (raw-basis evaluator + optional
    `by=` and absorb-constraint replays). It is the hea port of mgcv's
    `Predict.matrix.<class>` dispatch — calling `spec.predict_mat(new_data)`
    rebuilds the design rows for new x in the same parameterization the fit
    used.
    """

    label: str  # e.g. "s(x)", "s(Machine,Worker)"
    term: list[str]  # variable names referenced
    cls: str  # class name (e.g. "re.smooth.spec")
    X: np.ndarray  # basis matrix, (n, k)
    S: list[np.ndarray]  # penalty matrices, each (k, k)
    spec: BasisSpec | None = None  # predict-time replay state
    S_scale: list[float] | None = None
    # a tensor smooth's margin designs as constructed (mgcv
    # ``margin[[j]]$X``, after any np reparameterization), row for row with X
    margin_X: list[np.ndarray] | None = None
    # mgcv's ``plot.me``: False for a tensor product with a margin that
    # declares itself unplottable (``te.ok == 2``: re, mrf), which plot.gam
    # then leaves out
    plot_me: bool = True
    # a matrix-argument smooth before smoothCon: the constraint its
    # constructor or a point constraint supplies (``sm$C``), absorbed after
    # the summation; None for smoothCon's default centering
    sum_con: _SmoothCon | None = None
    # its prediction constraint ``sm$Cp`` (t2's), absorbed after the
    # summation into the prediction parameterization ``Xp``
    sum_cp: np.ndarray | None = None
    # mgcv's ``sm$rank`` where the model supplies it rather than the
    # penalties (a re smooth's ``xt$rank``, gam.side's recomputed ranks), one
    # per penalty; None where it is the rank of each penalty, which the fit
    # counts
    rank: list[int] | None = None
    # mgcv's ``sm$null.space.dim`` where the constructor declares it apart
    # from the penalties (re: 0); None where the fit counts it
    null_space_dim: int | None = None
    # summary.gam's ``fx`` (mgcv.r:4021-4022): an ``s(fx = TRUE)``'s
    # ``fixed``, or every margin of a te/ti fixed; such a term is tested by
    # testStat whatever its null space
    fixed: bool = False
    # mgcv's ``sm$dim`` where the constructor leaves it apart from the
    # number of terms: an fs smooth restores its term list after building
    # the base smooth but keeps the base's dimension (smooth.r:2053-2073);
    # None where it is ``len(term)``
    dim: int | None = None


class _RawBasis:
    """Per-bs raw basis evaluator. ``eval(data) → (n, k_pre)`` matrix.

    Concrete subclasses store whatever state mgcv's smooth.construct stashes
    in ``object$xt`` (knots, eigenvectors, scale factors, …) so the same
    basis can be evaluated on new data.
    """

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        raise NotImplementedError


@dataclass(slots=True)
class _RenamedRawBasis(_RawBasis):
    """View of a base raw basis under a repeat-``id`` smooth's covariate
    names — the evaluation half of mgcv's ``clone.smooth.spec``: the
    cloned smooth keeps the base smooth's basis state (knots, anchors)
    but reads its *own* columns. ``rename`` maps member name → base name.
    """

    raw: _RawBasis
    rename: dict[str, str]

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        cols = {}
        for member, base in self.rename.items():
            cols[base] = data[member].rename(base)
        return self.raw.eval(pl.DataFrame(cols))


@dataclass(slots=True)
class _AbsorbTransform:
    """Replay ``_absorb_sumzero`` on new-data rows, as mgcv's ``PredictMat``
    does with the stored ``qrc``: full path ``t(qr.qty(qrc, t(X)))[, -(1:j)]``;
    partial path (``indi`` set) the same on ``X[, indi]``, written back to
    ``indi[1:nz]``, then the columns ``indi[(nz+1):nx]`` dropped."""

    qr: np.ndarray | None = None
    qraux: np.ndarray | None = None
    rank: int = 0
    nc: int = 0
    indi: np.ndarray | None = None

    def apply(self, X: np.ndarray) -> np.ndarray:
        if self.qr is None:
            return X
        X = np.asarray(X, dtype=float)
        if self.indi is None:
            return _dqrsl_qty_rows(X, self.qr, self.qraux, self.rank)[:, self.nc :]
        nx = len(self.indi)
        nz = nx - self.nc
        X_new = X.copy()
        if nz > 0:
            X_new[:, self.indi[:nz]] = _dqrsl_qty_rows(
                X[:, self.indi], self.qr, self.qraux, self.rank
            )[:, self.nc : nx]
        return np.delete(X_new, self.indi[nz:nx], axis=1)


@dataclass(slots=True)
class _SweepDropTransform:
    """Replay mgcv's ``sparse.cons = -1`` constraint absorption.

    `bam(..., discrete=FALSE)` passes ``sparse.cons = -1`` to ``smoothCon``,
    which (instead of QR-rotating away the colSums(X) constraint) drops the
    minimum-variance column and de-means the rest:

        C    = colMeans(X)            # 1×p
        drop = argmin(var(X[, j]))    # ties → first
        X'   = X[, -drop] - C[-drop]  # broadcast
        S'   = S[-drop, -drop]

    Predict-time replay does the same drop + subtraction on new-data rows.
    """

    drop_idx: int
    C_minus: np.ndarray  # (p-1,) — colMeans(X) with the dropped col removed

    def apply(self, X: np.ndarray) -> np.ndarray:
        keep = np.ones(X.shape[1], dtype=bool)
        keep[self.drop_idx] = False
        return X[:, keep] - self.C_minus[None, :]


@dataclass(slots=True)
class _KronContrastTransform:
    """Replay smoothCon's Kronecker sum-to-zero contrasts, PredictMat's
    ``t(XZKr(X, m))`` (smooth.r:4416-4418): ``m`` are the contrast
    dimensions, the trailing identity dimension is ``ncol(X)/prod(m)``."""

    m: tuple[int, ...]

    def apply(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return _xz_kr_contrast(X, list(self.m), X.shape[1] // math.prod(self.m))


@dataclass(slots=True)
class _DropColTransform:
    """Replay smoothCon's set-to-zero constraint, PredictMat's
    ``X[, -qrc]`` (smooth.r:4419-4420), with ``col`` the 0-based column."""

    col: int

    def apply(self, X: np.ndarray) -> np.ndarray:
        return np.delete(np.asarray(X, dtype=float), self.col, axis=1)


@dataclass(frozen=True, slots=True)
class _SmoothCon:
    """A constructor's identifiability constraint ``sm$C`` as smoothCon
    absorbs it (smooth.r:4074-4170): ``"none"`` is a zero-row matrix,
    ``"matrix"`` the constraint rows ``C``, ``"kron"`` Kronecker sum-to-zero
    contrasts of dimensions ``m`` (a vector ``C``), ``"zero"`` the
    coefficient ``col`` (0-based) set to zero (a positive scalar ``C``).
    ``always`` is ``attr(sm$C, "always.apply")``, set by a point
    constraint (smooth.r:3675, 3678): a numeric ``by`` then keeps it."""

    kind: str
    C: np.ndarray | None = None
    m: tuple[int, ...] = ()
    col: int = -1
    always: bool = False


_NO_CON = _SmoothCon("none")


@dataclass(slots=True)
class _ByMask:
    """Replay ``by=`` masking. Factor: indicator ``by_col == level``. Numeric:
    multiply by ``by_col`` value. ``matrix_arg`` marks a matrix-argument
    smooth's ``by``, which a logical value leaves as ones.
    """

    expr: str
    kind: str  # "factor" | "numeric"
    level: object = None  # for factor; None for numeric
    matrix_arg: bool = False

    def apply(self, X: np.ndarray, data: pl.DataFrame) -> np.ndarray:
        col = _eval_by(self.expr, data, matrix_arg=self.matrix_arg)[0]
        if self.kind == "factor":
            arr = col.to_numpy() if isinstance(col, pl.Series) else col
            mask = (arr == self.level).astype(float)
            return X * mask[:, None]
        if isinstance(col, pl.Series):
            arr = col.to_numpy().astype(float)
        else:
            arr = np.asarray(col, dtype=float)
        return X * arr[:, None]


@dataclass(slots=True)
class BasisSpec:
    """Predict-time state for one SmoothBlock — chains raw → by → absorb → keep_cols.

    ``keep_cols`` is set by ``gam.side`` when overlapping smooths force the
    drop of linearly-dependent columns from this block's design (matches
    mgcv's ``fixDependence``). All other steps run unchanged.

    ``absorb`` is the constraint ``PredictMat`` replays, smoothCon's
    ``attr(sm, "qrc")``: the prediction constraint ``sm$Cp`` when the
    constructor gives one (t2, smooth.r:4061-4073, 4172-4178), the fit
    constraint otherwise. ``Xp`` and ``Sp`` are then the block's model
    matrix and penalties in that prediction basis (smoothCon's ``sm$Xp``,
    ``sm$Sp``): the model assembles mgcv's ``G$P`` from ``Xp``, and gam.side
    finds the columns to delete in the prediction basis from both; the
    fitted ``X`` keeps the fit constraint.

    ``mean_l1`` is smoothCon's ``sm$meanL1`` for a matrix-argument smooth
    whose by matrix has constant row sums ``L1`` (all ones without a by),
    which keeps its constraint: ``mean(L1)``, by which ``predict.gam``'s
    ``"iterms"`` scales the column means it adds.
    """

    raw: _RawBasis
    by: _ByMask | None = None
    absorb: (
        _AbsorbTransform
        | _SweepDropTransform
        | _KronContrastTransform
        | _DropColTransform
        | None
    ) = None
    keep_cols: np.ndarray | None = None
    Xp: np.ndarray | None = None
    Sp: list[np.ndarray] | None = None
    summation_dim: int | None = None
    matrix_vars: tuple[str, ...] | None = None
    # the smooth's covariates, which ExtractData's packing reads
    summation_term: tuple[str, ...] = ()
    mean_l1: float | None = None

    def predict_mat(self, data: pl.DataFrame, *, apply_by: bool = True) -> np.ndarray:
        # ``apply_by=False`` skips the ``by=`` step, reproducing mgcv's
        # plot-time convention of evaluating the term with the by variable
        # held at 1 (``by <- rep(1,n)``, plots.r:933/976). ``PredictMat``
        # then takes its numeric branch and multiplies through by 1
        # (smooth.r:4350), so the basis comes back unmasked/unscaled even
        # for a factor by. Doing it here rather than by synthesising a
        # by column covers a ``by`` given as an expression
        # (``as.numeric(g == "a")``), which has no single column to set.
        #
        # mgcv applies the summation convention from the PREDICT data's SHAPE,
        # not a stored flag: ``PredictMat`` row-sums the model matrix down to
        # ``n`` points only when it has more than ``n`` rows (smooth.r:4361),
        # so a length-``n`` vector and an ``(n, 1)`` matrix both mean "no
        # summation" and predict identically. Take the
        # long-form/summation branch only when this smooth's matrix variables
        # are actually supplied as matrix columns; plain vector columns (which
        # mgcv accepts for a summation smooth) fall through to the per-row
        # branch below, evaluating one term per row with no summation.
        matrix_vars = self.matrix_vars or ()
        if (
            self.summation_dim is not None
            and matrix_vars
            and any(v in data.columns and is_matrix_col(data[v]) for v in matrix_vars)
        ):
            # PredictMat (smooth.r:4330-4378): a sweep-and-drop constraint
            # acts on the basis before the by and the summation, which adds
            # the m blocks of rows in order, from the first block itself, or
            # from 0 as ``colSums`` when ExtractData packed the data; a QR
            # constraint is applied to the summed design.
            long_data, n, m = long_form_view(data, list(matrix_vars))
            X = self.raw.eval(long_data)
            sweep = isinstance(self.absorb, _SweepDropTransform)
            if sweep:
                X = self.absorb.apply(X)
            if self.by is not None and apply_by:
                X = self.by.apply(X, long_data)
            X3 = X.reshape(m, n, X.shape[1])
            packed = (
                _extract_data_pack(
                    data, list(self.summation_term), list(matrix_vars), n, m
                )
                is not None
            )
            X = 0.0 + X3[0] if packed else X3[0].copy()
            for col in range(1, m):
                X = X + X3[col]
            if self.absorb is not None and not sweep:
                X = self.absorb.apply(X)
            if self.keep_cols is not None:
                X = X[:, self.keep_cols]
            return X
        # a sweep-and-drop constraint acts before the by, any other after it
        # (PredictMat, smooth.r:4307-4315)
        X = self.raw.eval(data)
        sweep = isinstance(self.absorb, _SweepDropTransform)
        if sweep:
            X = self.absorb.apply(X)
        if self.by is not None and apply_by:
            X = self.by.apply(X, data)
        if self.absorb is not None and not sweep:
            X = self.absorb.apply(X)
        if self.keep_cols is not None:
            X = X[:, self.keep_cols]
        return X


@dataclass(slots=True)
class _CRRawBasis(_RawBasis):
    """`smooth.construct.cr.smooth.spec` — natural cubic regression spline."""

    term: str
    knots: np.ndarray

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        x = data[self.term].to_numpy().astype(float)
        return crspl(x, self.knots)[0]


@dataclass(slots=True)
class _CCRawBasis(_RawBasis):
    """`smooth.construct.cc.smooth.spec` — cyclic cubic regression spline."""

    term: str
    knots: np.ndarray
    BD: np.ndarray

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        x = data[self.term].to_numpy().astype(float)
        return _cc_basis(x, self.knots, self.BD)


@dataclass(slots=True)
class _PSRawBasis(_RawBasis):
    """`smooth.construct.ps.smooth.spec` — Eilers & Marx P-spline."""

    term: str
    knots: np.ndarray
    m0: int

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        x = data[self.term].to_numpy().astype(float)
        return _pspline_predict(x, self.knots, self.m0)


@dataclass(slots=True)
class _BSRawBasis(_RawBasis):
    """`smooth.construct.bs.smooth.spec` — mgcv's B-spline (NOT splines::bs)."""

    term: str
    knots: np.ndarray
    m0: int

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        x = data[self.term].to_numpy().astype(float)
        return _pspline_predict(x, self.knots, self.m0 - 1)


@dataclass(slots=True)
class _CPRawBasis(_RawBasis):
    """`smooth.construct.cp.smooth.spec` — cyclic P-spline."""

    term: str
    knots: np.ndarray
    ord_: int

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        x = data[self.term].to_numpy().astype(float)
        return _cp_predict(x, self.knots, self.ord_)


@dataclass(slots=True)
class _GPRawBasis(_RawBasis):
    """`smooth.construct.gp.smooth.spec` — Gaussian-process / Kammann–Wand.

    Stores the resolved kernel definition (`defn`), the centred knots
    (`xu_c`), the kept eigenvectors (`UZ`) and the covariate shift; predict
    is ``Predict.matrix.gp.smooth`` with that defn, so rho stays at its fit
    value.
    """

    term: list[str]
    shift: np.ndarray
    xu_c: np.ndarray
    defn: tuple[float, float, float]
    UZ: np.ndarray
    stationary: bool

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        x_full = np.column_stack([data[v].to_numpy().astype(float) for v in self.term])
        return _gp_predict(x_full, self.shift, self.xu_c, self.defn, self.UZ)


@dataclass(slots=True)
class _TPRawBasis(_RawBasis):
    """`smooth.construct.tp.smooth.spec` — thin-plate regression spline.

    Predict is mgcv's ``predict_tprs``: each row ``[η(||x_c - Xu_c||) |
    T(x_c)]`` mapped through the rescaled basis ``UZ W⁻¹`` (``tprs_setup``
    divides UZ's columns by ``w`` in place, so R's stored ``UZ`` is already
    scaled), one BLAS ``dgemv`` per row.
    """

    term: list[str]
    shift: np.ndarray
    Xu: np.ndarray  # unique, centered knot grid (nu, d)
    m: int
    d: int
    M: int
    k: int
    UZ: np.ndarray  # (nu + M, k)
    w: np.ndarray  # column-norm rescaling, length k

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        x_full = np.column_stack([data[v].to_numpy().astype(float) for v in self.term])
        x_c = x_full - self.shift
        eta0 = _tp_eta_const(self.m, self.d)
        return _tp_eval_X_raw(x_c, self.Xu, self.m, self.d, self.UZ / self.w, eta0)


@dataclass(slots=True)
class _TPDropNullRawBasis(_RawBasis):
    """tp with `m = c(m, 0)` (null space dropped). Wraps a full tp basis,
    keeps the first ``keep`` columns, and subtracts the fit-time column
    means — the centering mgcv applies in this branch (mgcv: smooth.r,
    `if (object$m[2]==0)`).
    """

    inner: _RawBasis
    keep: int
    col_means: np.ndarray  # fit-time column means, shape (keep,)

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        X = self.inner.eval(data)
        return X[:, : self.keep] - self.col_means[None, :]


@dataclass(slots=True)
class _RERawBasis(_RawBasis):
    """`smooth.construct.re.smooth.spec` — ``model.matrix(~ t1:t2:... - 1)``
    (Predict.matrix.random.effect, smooth.r): every factor in the term coded
    by indicators of its fit-time ``levels`` (no intercept, no main effects)
    and a matrix variable by its columns, one column per combination with
    the first variable varying fastest, each column the product over the
    term's variables in order of the indicators and the numeric columns;
    non-finite entries are 0. ``levels[i]`` is None for a numeric
    variable."""

    term: list[str]
    levels: list

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        n = data.shape[0]
        # each variable's columns in model.matrix: a factor's indicators of
        # its levels, a matrix variable's columns (``xt$sumConv = FALSE``
        # hands the constructor the matrix whole), a numeric vector itself
        var_cols = []
        for t, lv in zip(self.term, self.levels):
            col = data[t]
            if lv is not None:
                c = col.to_numpy()
                var_cols.append([(c == L).astype(float) for L in lv])
            elif is_matrix_col(col):
                M = matrix_to_2d(col)
                var_cols.append([M[:, j] for j in range(M.shape[1])])
            else:
                var_cols.append([col.to_numpy().astype(float)])
        combos = [
            tuple(reversed(c))
            for c in itertools.product(*(range(len(v)) for v in reversed(var_cols)))
        ]
        out = np.empty((n, len(combos)))
        for j, combo in enumerate(combos):
            v = np.ones(n)
            for i, k in enumerate(combo):
                v = v * var_cols[i][k]
            out[:, j] = v
        out[~np.isfinite(out)] = 0.0
        return out


@dataclass(slots=True)
class _MRFRawBasis(_RawBasis):
    """`smooth.construct.mrf.smooth.spec` — Markov random field indicator basis.

    The basis is a region indicator: ``model.matrix(~ factor(x, levels=k) - 1)``,
    one column per knot region (regions with no data included — they still get a
    column), values matched to the regions as text. Predict (``Predict.matrix.mrf.smooth``, smooth.r:2868-2875)
    re-evaluates the indicator on new data's region labels and, for a low-rank
    fit, post-multiplies by the reparameterization matrix ``P``.
    """

    term: str
    levels: list
    P: np.ndarray | None = None

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        _, vals = _mrf_level_texts(data[self.term])
        pos = {lev: j for j, lev in enumerate(self.levels)}
        out = np.zeros((len(vals), len(self.levels)))
        for i, v in enumerate(vals):
            if v in pos:
                out[i, pos[v]] = 1.0
        if self.P is not None:
            out = r_matprod(out, self.P)
        return out


@dataclass(slots=True)
class _FSRawBasis(_RawBasis):
    """`smooth.construct.fs.smooth.spec` — factor-smooth interaction.

    Predict replays mgcv's `Predict.matrix.fs.interaction`:
      1. base tp (or other) basis evaluated at new x via stored ``base_raw``
      2. nat.param(type=1) reparameterization via ``P`` (X_r = Xb @ P)
      3. block-wise duplicate across factor levels, masking by `data[fterm]`
    The full result has shape ``(n, p * nf)`` matching the fit-time block.
    """

    fterm: str
    flev: list
    p: int
    rank: int
    null_d: int
    base_raw: _RawBasis  # the inner tp/etc. raw basis
    P: np.ndarray  # nat.param transform: Xr = Xb %*% P

    @property
    def margins(self) -> list[_RawBasis]:
        """The term as a tensor product, as bam's discrete fit builds it
        (smooth.r:2128-2149): the factor's indicator columns
        (``model.matrix(~fterm - 1)``) and the base basis times ``P``."""
        return [
            _FactorDummyRawBasis(term=self.fterm, levels=list(self.flev)),
            _LinearTransformRawBasis(inner=self.base_raw, M=self.P),
        ]

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        Xb = self.base_raw.eval(data)
        Xr = r_matprod(Xb, self.P)
        n = Xr.shape[0]
        nf = len(self.flev)
        p = self.p
        out = np.zeros((n, p * nf))
        fac_arr = data[self.fterm].to_numpy()
        for j, lev in enumerate(self.flev):
            mask = (fac_arr == lev).astype(float)
            out[:, j * p : (j + 1) * p] = Xr * mask[:, None]
        return out


@dataclass(slots=True)
class _FactorDummyRawBasis(_RawBasis):
    """``model.matrix(~ term - 1)`` for a factor: one indicator column per
    level, in level order (the ``random.effect`` margin mgcv gives fs/re
    terms under discrete fitting)."""

    term: str
    levels: list

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        f = data[self.term].to_numpy()
        return np.column_stack([(f == lev).astype(float) for lev in self.levels])


@dataclass(slots=True)
class _AbsorbedRawBasis(_RawBasis):
    """Wrap a raw basis with smoothCon's constraint absorption, replayed by
    ``absorb`` (an :class:`_AbsorbTransform`) as ``PredictMat`` does."""

    inner: _RawBasis
    absorb: _AbsorbTransform

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        return self.absorb.apply(self.inner.eval(data))


@dataclass(slots=True)
class _LinearTransformRawBasis(_RawBasis):
    """Wrap a raw basis with a fixed post-multiplication: ``inner.eval(d) @ M``.

    Used by ti's centered margins (M = sum-to-zero Z) and te/ti's np=TRUE
    SVD reparameterization (M = XP).
    """

    inner: _RawBasis
    M: np.ndarray

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        return r_matprod(self.inner.eval(data), self.M)


@dataclass(slots=True)
class _TensorRawBasis(_RawBasis):
    """Row-wise Kronecker of margin raw bases — mgcv's
    ``tensor.prod.model.matrix`` for ``Predict.matrix.tensor.smooth``.

    Each margin produces an (n, p_i) matrix; the tensor row is their
    Khatri-Rao product (margin 0 outermost). Predict re-runs each margin
    on the new data and tensor-multiplies, identical to
    `_tensor_prod_X([m.eval(data) for m in margins])`.
    """

    margins: list[_RawBasis]

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        Xm = [m.eval(data) for m in self.margins]
        return _tensor_prod_X(Xm)


@dataclass(slots=True)
class _T2RawBasis(_RawBasis):
    """Wood's t2 tensor (``Predict.matrix.t2.smooth``): each margin's
    columns rotated by its stored ``nat.param`` ``P_i``, so the margin
    design splits into [range | null], then the ``t2.model.matrix``
    block-Kronecker product. The constraints are smoothCon's, applied
    after.

    Stored state mirrors ``_build_t2_smooth``:
      * ``margins``     — raw margin bases (no nat.param applied)
      * ``P_per_margin`` — per-margin nat.param transform, ``Xi_raw %*% P``
      * ``ranks``       — per-margin range size (range first, null after)
    """

    margins: list[_RawBasis]
    P_per_margin: list[np.ndarray]
    ranks: list[int]

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        Xm_np = [
            r_matprod(m.eval(data), P) for m, P in zip(self.margins, self.P_per_margin)
        ]
        X, _ = _t2_model_matrix(Xm_np, self.ranks)
        return X


@dataclass(slots=True)
class _SZRawBasis(_RawBasis):
    """`smooth.construct.sz.smooth.spec` — zero-center nested smooth, as
    ``Predict.matrix.sz.interaction`` evaluates it: the base smooth (tp by
    default) at the non-factor terms, one block of it per combination of
    the factors' levels. The Kronecker sum-to-zero contrasts (``XZKr``) are
    the smooth's constraint, applied by smoothCon and replayed through
    ``BasisSpec.absorb``.
    Stored state matches `_build_sz_smooth`: factor terms + their levels in
    schema order, the base raw evaluator, and the per-factor sizes.
    """

    term_full: list[str]
    ftermlist: list[str]
    flev: list[list]
    nf: list[int]
    base_raw: _RawBasis
    p0: int

    @property
    def margins(self) -> list[_RawBasis]:
        """The term as a tensor product, as bam's discrete fit builds it
        (smooth.r sz constructor): each factor's indicator columns, then the
        base basis; the sum-to-zero contrasts are applied to the product."""
        return [
            _FactorDummyRawBasis(term=ft, levels=list(lv))
            for ft, lv in zip(self.ftermlist, self.flev)
        ] + [self.base_raw]

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        Xb = self.base_raw.eval(data)
        n = Xb.shape[0]
        total_levels = int(np.prod(self.nf))
        p_full = self.p0 * total_levels
        fac_arrs = [data[ft].to_numpy() for ft in self.ftermlist]

        def _iter_combos():
            if not self.nf:
                yield ()
                return
            idx = [0] * len(self.nf)
            while True:
                yield tuple(idx)
                for d in range(len(self.nf) - 1, -1, -1):
                    idx[d] += 1
                    if idx[d] < self.nf[d]:
                        break
                    idx[d] = 0
                else:
                    return

        X = np.zeros((n, p_full))
        for blk_pos, combo in enumerate(_iter_combos()):
            mask = np.ones(n, dtype=float)
            for j, a in enumerate(combo):
                mask *= (fac_arrs[j] == self.flev[j][a]).astype(float)
            X[:, blk_pos * self.p0 : (blk_pos + 1) * self.p0] = Xb * mask[:, None]
        return X


def _smooth_bs(call: Call) -> str:
    """Pick the bs string for an s()/te()/ti()/t2() call."""
    if call.fn in ("te", "ti", "t2"):
        return "tensor"
    bs = call.kwargs.get("bs")
    if bs is None:
        return "tp"
    if isinstance(bs, Literal) and bs.kind == "str":
        return str(bs.value)
    return "tp"


def _smooth_term_vars(call: Call) -> list[str]:
    """Pluck variable names (or deparsed expressions) from an s(...)'s
    positional args.
    """
    names: list[str] = []
    for a in call.args:
        if isinstance(a, Name):
            names.append(a.ident)
        else:
            names.append(_deparse(a))
    return names


def _collect_name_idents(node, out: set[str]) -> None:
    """Walk an AST collecting every ``Name.ident`` reference. Used to map
    a smooth-arg expression like ``I(b.depth^.5)`` back to the underlying
    columns (``{"b.depth"}``) so NA-drop covers them and predict-time
    re-evaluation can request them."""
    if node is None:
        return
    if isinstance(node, Name):
        if node.ident not in _R_CONSTANTS:
            out.add(node.ident)
        return
    if isinstance(node, Literal):
        return
    if isinstance(node, Paren):
        _collect_name_idents(node.expr, out)
        return
    if isinstance(node, UnaryOp):
        _collect_name_idents(node.operand, out)
        return
    if isinstance(node, BinOp):
        _collect_name_idents(node.left, out)
        _collect_name_idents(node.right, out)
        return
    if isinstance(node, Call):
        for a in node.args:
            _collect_name_idents(a, out)
        for v in node.kwargs.values():
            _collect_name_idents(v, out)
        return


def _smooth_id_value(call: Call) -> str | None:
    """The smooth's ``id=`` linkage key as a canonical string, or None.
    mgcv keys its id machinery by ``as.character(id)`` (mgcv.r:1202), so
    ``id=1`` and ``id="1"`` link with each other. R's coercions are mirrored:
    whole-number doubles print without a decimal part, logicals print
    TRUE/FALSE.
    """
    node = call.kwargs.get("id")
    if node is None:
        return None
    if isinstance(node, Literal):
        v = node.value
        if v is None:
            return None
        if isinstance(v, bool):
            return "TRUE" if v else "FALSE"
        if isinstance(v, (int, float)):
            f = float(v)
            if f.is_integer():
                return str(int(f))
            return repr(f)
        return str(v)
    if isinstance(node, Name):
        if node.ident == "NULL":
            return None
        return node.ident
    return _deparse(node)


def _smooth_sp_value(call: Call) -> tuple[float, ...] | None:
    """The smooth's ``sp=`` argument (s/te/ti/t2): per-penalty supplied
    smoothing parameters, **negative = "estimate this one"** (mgcv
    gam.setup, mgcv.r:1417-1440). Returns a tuple of floats, or None
    when absent/NULL. Scalar ``sp=2`` and vector ``sp=c(2, -1)`` forms
    both parse; anything non-numeric is an error (mgcv would fail in
    its own way downstream)."""
    node = call.kwargs.get("sp")
    if node is None:
        return None
    if isinstance(node, Name) and node.ident == "NULL":
        return None

    def scalar(nd) -> float:
        if isinstance(nd, Paren):
            return scalar(nd.expr)
        if isinstance(nd, UnaryOp) and nd.op in ("-", "+"):
            v = scalar(nd.operand)
            return -v if nd.op == "-" else v
        if isinstance(nd, Literal) and nd.kind == "num":
            return float(nd.value)
        raise ValueError(
            f"sp= in {call.fn}() must be numeric (a scalar or c(...)); "
            f"got {_deparse(nd)!r}"
        )

    if isinstance(node, Call) and node.fn == "c":
        if node.kwargs:
            raise ValueError("sp=c(...) takes no named arguments")
        return tuple(scalar(a) for a in node.args)
    return (scalar(node),)


def _clone_smooth_spec(base: Call, member: Call) -> Call:
    """mgcv ``clone.smooth.spec`` (mgcv.r:730-765): a repeat-``id`` smooth
    is rebuilt from the *first* smooth with that id — same bs class, k, m,
    xt, fx, … — keeping only its own covariates and ``by``. Cloning
    ``base.fn`` too covers mgcv's "sloppy user" branch, where an ``s()``
    member linked to a ``te()`` base is reconstructed as a ``te`` over the
    member's terms (margin specs come along inside the cloned kwargs,
    since hea's tensor builders read margin bs/k/m from kwargs).
    """
    if len(member.args) != len(base.args):
        # mgcv's exact message (mgcv.r:735).
        raise ValueError("`id' linked smooths must have same number of arguments")
    kwargs = dict(base.kwargs)
    kwargs.pop("by", None)
    if "by" in member.kwargs:
        kwargs["by"] = member.kwargs["by"]
    return Call(fn=base.fn, args=list(member.args), kwargs=kwargs)


def _id_basis_frame(group_calls: list[Call], data: pl.DataFrame) -> pl.DataFrame:
    """Basis-setup data for an ``id`` group, as the base smooth's
    constructor sees it. gam.setup pools the j-th covariate of every
    linked smooth with ``cbind`` under the base smooth's term names
    (mgcv.r:1217-1227), a matrix argument giving all its columns.
    ExtractData reads each pooled covariate column after column, recycles
    the shorter ones as ``data.frame`` does, and keeps only the unique rows
    when the first covariate is a matrix of several columns
    (smooth.r:3708-3741, :func:`_pack_unique_rows`); smoothCon's
    ``dataX`` then evaluates the model matrix on each smooth's own data. A
    factor is pooled as a factor, where gam.setup's ``cbind`` would take
    its codes.
    """
    base_vars = _smooth_term_vars(group_calls[0])
    cols: dict[str, pl.Series] = {}
    widths: list[int] = []
    for j, bname in enumerate(base_vars):
        pieces: list[pl.Series] = []
        for c in group_calls:
            s = data[_smooth_term_vars(c)[j]]
            if is_matrix_col(s):
                a = matrix_to_2d(s).astype(float)
                pieces.extend(pl.Series(bname, a[:, k]) for k in range(a.shape[1]))
                continue
            if s.dtype.is_numeric() and s.dtype != pl.Float64:
                s = s.cast(pl.Float64)
            pieces.append(s.rename(bname))
        widths.append(len(pieces))
        cols[bname] = pl.concat(pieces) if len(pieces) > 1 else pieces[0]
    N = max(len(v) for v in cols.values())
    for bname, v in cols.items():
        if N % len(v):
            raise ValueError(
                "arguments imply differing number of rows: "
                + ", ".join(str(len(w)) for w in cols.values())
            )
        if len(v) < N:
            cols[bname] = pl.concat([v] * (N // len(v)))
    frame = pl.DataFrame(cols)
    if widths[0] > 1:
        pack = _pack_unique_rows([_pack_codes(frame[b]) for b in base_vars])
        if pack is not None:
            frame = frame[pack[0]]
    return frame


def _pack_codes(s: pl.Series) -> np.ndarray:
    """A covariate as ``uniquecombs`` compares it: a factor, string or
    logical by its codes (smooth.r:166-171), a number by its value."""
    if s.dtype == pl.Utf8:
        s = s.cast(pl.Categorical)
    if s.dtype == pl.Categorical or isinstance(s.dtype, pl.Enum):
        return s.to_physical().to_numpy().astype(float)
    return s.cast(pl.Float64).to_numpy()


def _smooth_arg_expr_map(expanded: ExpandedFormula) -> dict[str, Node]:
    """Walk every smooth Call (``s``/``te``/``ti``/``t2``) in ``expanded``
    and collect a ``{deparsed_text: ast_node}`` map for every non-``Name``
    positional argument. Same deparse text appears in
    :func:`_smooth_term_vars`, so the resulting map's keys line up with the
    column names the smooth builders ask for at fit/predict time.
    """
    out: dict[str, Node] = {}
    for c in expanded.smooths:
        for a in c.args:
            if isinstance(a, Name):
                continue
            key = _deparse(a)
            out.setdefault(key, a)
    return out


def _apply_smooth_arg_exprs(
    data: pl.DataFrame,
    expr_map: dict[str, Node],
) -> pl.DataFrame:
    """Materialise smooth-arg expressions into columns of ``data``."""
    if not expr_map:
        return data
    additions: dict[str, np.ndarray] = {}
    for synth_name, node in expr_map.items():
        if synth_name in data.columns:
            continue
        try:
            v = _eval_numeric(node, data)
        except Exception as e:
            raise ValueError(
                f"smooth-arg expression {synth_name!r} failed to evaluate "
                f"against data: {e}"
            ) from e
        additions[synth_name] = np.asarray(v, dtype=float)
    if additions:
        data = data.with_columns(
            [pl.Series(name, vals) for name, vals in additions.items()]
        )
    return data


def _smooth_label(call: Call) -> str:
    """Reproduce mgcv's smooth label (e.g. `s(x)`, `s(Machine,Worker)`)."""
    return f"{call.fn}({','.join(_smooth_term_vars(call))})"


def _smooth_by_expr(call: Call) -> str | None:
    """Return the `by=` expression as a string, or None if unset/NA."""
    by = call.kwargs.get("by")
    if by is None:
        return None
    if isinstance(by, Name) and by.ident == "NA":
        return None
    return _deparse(by)


def _r_all_vars(node, out: list[str]) -> list[str]:
    """R's ``all.vars``: the symbols of an expression, each once, in the
    order met; function names are not variables."""
    if isinstance(node, Name):
        if node.ident not in out:
            out.append(node.ident)
    elif isinstance(node, BinOp):
        _r_all_vars(node.left, out)
        _r_all_vars(node.right, out)
    elif isinstance(node, UnaryOp):
        _r_all_vars(node.operand, out)
    elif isinstance(node, Paren):
        _r_all_vars(node.expr, out)
    elif isinstance(node, Call):
        for _, v in _call_items(node):
            _r_all_vars(v, out)
    elif isinstance(node, Subscript):
        _r_all_vars(node.obj, out)
        for i in node.idx:
            _r_all_vars(i, out)
    return out


def _r_const_value(node: Node, fn: str):
    """An R constant written in a formula, as ``s()`` evaluates its ``pc``
    argument, in R's type: ``NULL`` is None, a double vector a float array,
    a logical one a bool array (an object array of bools and None when it
    holds ``NA``), a character one an object array of strings,
    ``matrix()`` a 2-D array filled by column unless ``byrow``, and
    ``list()`` a list of ``(name, value)`` pairs, ``name`` None for an
    unnamed element. ``c()`` concatenates its elements' values, a matrix
    column by column, at the highest of their types; any other expression
    is evaluated as a number."""
    if isinstance(node, Paren):
        return _r_const_value(node.expr, fn)
    if isinstance(node, Name) and node.ident == "NULL":
        return None
    if isinstance(node, Call) and node.fn == "list":
        return [(nm, _r_const_value(v, fn)) for nm, v in _call_items(node)]
    if isinstance(node, Call) and node.fn == "c":
        parts = []
        for _, v in _call_items(node):
            val = _r_const_value(v, fn)
            if val is None:
                continue
            if isinstance(val, list):
                raise NotImplementedError(f"pc= in {fn}(): c() of a list")
            parts.append(np.asarray(val).ravel(order="F"))
        return _r_c(parts) if parts else None
    if isinstance(node, Call) and node.fn == "matrix":
        # named arguments match their formals, the positional ones fill the
        # rest in order
        items = _call_items(node)
        args = {nm: v for nm, v in items if nm is not None}
        unknown = set(args) - {"data", "nrow", "ncol", "byrow"}
        if unknown:
            raise NotImplementedError(
                f"pc= in {fn}(): matrix() argument {min(unknown)!r}"
            )
        free = [f for f in ("data", "nrow", "ncol", "byrow") if f not in args]
        positional = [v for nm, v in items if nm is None]
        if len(positional) > len(free):
            raise NotImplementedError(f"pc= in {fn}(): matrix() with dimnames")
        args.update(zip(free, positional))
        data = (
            np.array([None], dtype=object)
            if "data" not in args
            else np.asarray(_r_const_value(args["data"], fn)).ravel(order="F")
        )

        def _dim(key):
            v = np.asarray(_r_const_value(args[key], fn), dtype=float).ravel()
            return int(v[0])

        if "nrow" in args and "ncol" in args:
            nr, nc = _dim("nrow"), _dim("ncol")
        elif "nrow" in args:
            nr = _dim("nrow")
            nc = math.ceil(data.size / nr)
        elif "ncol" in args:
            nc = _dim("ncol")
            nr = math.ceil(data.size / nc)
        else:
            nr, nc = data.size, 1
        byrow = "byrow" in args and bool(
            np.asarray(_r_const_value(args["byrow"], fn)).ravel()[0]
        )
        vals = np.resize(data, nr * nc)
        return vals.reshape((nr, nc), order="C" if byrow else "F")
    if isinstance(node, Literal) and node.kind == "bool":
        return np.array([bool(node.value)])
    if isinstance(node, Literal) and node.kind == "str":
        return np.array([node.value], dtype=object)
    if (isinstance(node, Literal) and node.kind == "NA") or (
        isinstance(node, Name) and node.ident == "NA"
    ):
        return np.array([None], dtype=object)
    if isinstance(node, Name) and node.ident in ("NA_real_", "NA_integer_"):
        return np.array([math.nan])
    try:
        v = np.asarray(_eval_numeric(node, pl.DataFrame({"": [0.0]})), dtype=float)
    except Exception as e:
        raise ValueError(
            f"pc= in {fn}() could not evaluate {_deparse(node)!r}: {e}"
        ) from e
    return v.ravel()


def _r_type(v: np.ndarray) -> int:
    """An R constant's type in ``c()``'s order: 0 logical, 1 double, 2
    character."""
    if v.dtype.kind == "b":
        return 0
    if v.dtype.kind in "fiu":
        return 1
    if all(x is None or isinstance(x, (bool, np.bool_)) for x in v.tolist()):
        return 0
    return 2


def _r_c(parts: list[np.ndarray]) -> np.ndarray:
    """``c()`` of constants: every part coerced to the highest type among
    them, a logical ``NA`` kept as None (NaN in a double)."""
    top = max(_r_type(p) for p in parts)
    vals = [x for p in parts for x in p.tolist()]
    if top == 1:
        return np.array([math.nan if x is None else float(x) for x in vals])
    if top == 0:
        if any(x is None for x in vals):
            return np.array(vals, dtype=object)
        return np.array(vals, dtype=bool)
    return np.array(
        [
            None
            if x is None or (isinstance(x, float) and math.isnan(x))
            else _r_level_text(x)
            for x in vals
        ],
        dtype=object,
    )


@dataclass(slots=True)
class _GeneralPointCon:
    """``pc`` as a list of lists (smooth.r:3640-3649): ``parts[0]`` the
    equality constraint and ``parts[1]``, when given, the inequality, each
    None or the list of ``(name, value)`` pairs that holds the named
    matrices of evaluation points, an unnamed weight matrix ``W`` and an
    unnamed right-hand side ``d``."""

    parts: list


def _smooth_point_con(
    call: Call,
) -> list[tuple[str | None, object]] | _GeneralPointCon | None:
    """The smooth's point constraint ``ret$point.con`` as s/te/ti/t2 make
    it from ``pc`` (smooth.r:480-486, 600-606, 656-662): the values in
    order with their names, an error when there are fewer values than
    covariates, and, when none is named, the names of the covariates'
    variables (``all.vars``) in turn, a value past them unnamed. ``t2``
    counts its covariates as s and te do: mgcv compares ``length(pc)``
    with its vector of margin dimensions there, which is an error for any
    t2 of more than one margin. None without ``pc``."""
    node = call.kwargs.get("pc")
    if node is None or (isinstance(node, Name) and node.ident == "NULL"):
        return None
    if isinstance(node, Call) and node.fn in ("c", "list"):
        items = _call_items(node)
        if node.fn == "list" and items:
            first = items[0][1]
            if isinstance(first, Call) and first.fn == "list":
                # a list of lists is a general constraint, which skips the
                # point constraint's checks (smooth.r:480-484)
                return _GeneralPointCon(
                    parts=[_r_const_value(v, call.fn) for _, v in items]
                )
        if node.fn == "c" and any(
            isinstance(v, Call) and v.fn in ("c", "list") for _, v in items
        ):
            raise NotImplementedError(
                f"pc= in {call.fn}() as a nested c() is not supported"
            )
    else:
        items = [(None, node)]
    if len(items) < len(call.args):
        raise ValueError("supply a value for each variable for a point constraint")
    names = [nm for nm, _ in items]
    if all(nm is None for nm in names):
        av: list[str] = []
        for a in call.args:
            av.extend(_r_all_vars(a, []))
        if len(av) > len(items):
            raise ValueError(
                f"'names' attribute [{len(av)}] must be the same length as "
                f"the vector [{len(items)}]"
            )
        names = av + [None] * (len(items) - len(av))
    return [(nm, _r_const_value(v, call.fn)) for nm, (_, v) in zip(names, items)]


def _point_con(
    call: Call, term: list[str], raw_basis: _RawBasis | None, label: str
) -> tuple[bool, np.ndarray | None]:
    """smooth.construct3's constraint from ``pc`` (smooth.r:3655-3679):
    whether one is requested, and its rows, which replace the
    constructor's constraint. None for the rows is ``sm$C <- NULL``, which
    leaves smoothCon its default (a general constraint with no equality
    part)."""
    pc = _smooth_point_con(call)
    if pc is None:
        return False, None
    if raw_basis is None:
        raise NotImplementedError(
            f"pc= point constraint on {label} needs a basis with a "
            "predict hook (unavailable for this smooth class)"
        )
    if isinstance(pc, _GeneralPointCon):
        return True, _general_con_rows(call, term, raw_basis, pc)
    return True, _con_basis(call, term, raw_basis, pc, pack=True)


def _general_con_rows(
    call: Call, term: list[str], raw_basis: _RawBasis, pc: _GeneralPointCon
) -> np.ndarray | None:
    """smooth.construct3's general constraint (smooth.r:3656-3675): for
    each part, last to first, ``C = sum_i X_i * W[, i]``, ``X_i`` the basis
    at the ``i``-th column of the named evaluation-point matrices, ``W``
    the first unnamed element when it is a matrix and the second
    otherwise. The first part's ``C`` is the constraint; the inequality's
    and the right-hand sides are unused by gam.

    The basis is evaluated at every point. mgcv indexes the rows of
    ``Predict.matrix3``'s ``X`` without its ``ind``, so points that
    ExtractData packs (fewer than 90% unique) run past its rows and R stops
    with "subscript out of bounds"."""
    C = None
    for a in reversed(pc.parts):
        if a is None or len(a) == 0:
            C = None
            continue
        Wb = [v for nm, v in a if not nm] if isinstance(a, list) else []
        if len(Wb) < 2:
            raise ValueError("subscript out of bounds")
        if isinstance(Wb[0], np.ndarray) and Wb[0].ndim == 2:
            W = Wb[0]
        else:
            W = Wb[1]
        X = _con_basis(call, term, raw_basis, a, pack=False)
        if not (isinstance(W, np.ndarray) and W.ndim == 2):
            raise ValueError("argument of length 0")
        if _r_type(W) == 2:
            raise ValueError("non-numeric argument to binary operator")
        W = np.array(
            [[math.nan if x is None else float(x) for x in row] for row in W.tolist()]
        )
        nr, nw = W.shape
        if X.shape[0] < nr * nw:
            raise ValueError("subscript out of bounds")
        C = X[:nr] * W[:, :1]
        for i in range(1, nw):
            C = C + X[i * nr : (i + 1) * nr] * W[:, i : i + 1]
    return C


def _con_basis(
    call: Call, term: list[str], raw_basis: _RawBasis, a: list, *, pack: bool
) -> np.ndarray:
    """``Predict.matrix3(object, a)$X`` (smooth.r:3699-3705): the basis at
    the points the list ``a`` of ``(name, value)`` pairs gives. ExtractData
    takes each of the smooth's terms with ``get.var`` (smooth.r:319-352):
    the first element of that name when it is numeric, else, when it is
    NULL, the term evaluated as an expression of the numeric elements
    (``s(log(x), pc = .5)`` at ``log(.5)``; a logical counts as numeric
    there), a matrix taken column by column. Naming the values after the
    terms fails when a term has none (smooth.r:3724). When ``pack`` and the
    first term is a matrix of several columns, and ``sumConv`` is not
    FALSE, the rows are cut to the unique combinations when fewer than 90%
    are unique (smooth.r:3725-3736). Values of different lengths stop with
    "arguments of smooth not same dimension", as the thin-plate bases do."""
    # the first element of each name, as ``[[`` and eval() find it
    first: dict[str, object] = {}
    for nm, v in a:
        if nm and nm not in first:
            first[nm] = v
    env_vals = {
        nm: np.asarray(v)
        for nm, v in first.items()
        if isinstance(v, np.ndarray) and v.dtype.kind in "fiub"
    }
    nodes = {(n.ident if isinstance(n, Name) else _deparse(n)): n for n in call.args}
    cols: list[np.ndarray] = []
    first_mat = False
    for i, t in enumerate(term):
        v = first.get(t)
        if v is None:
            v = _con_term_eval(nodes.get(t), env_vals)
        elif not (isinstance(v, np.ndarray) and v.dtype.kind in "fiu"):
            v = None
        if v is None:
            break
        if i == 0:
            first_mat = v.ndim == 2 and v.shape[1] > 1
        cols.append(np.asarray(v, dtype=float).ravel(order="F"))
    if len(cols) != len(term):
        raise ValueError(
            f"'names' attribute [{len(term)}] must be the same length as the "
            f"vector [{len(cols)}]"
        )
    if len({c.size for c in cols}) > 1:
        raise ValueError("arguments of smooth not same dimension")
    if pack and first_mat and _smooth_sum_conv(call, _GAM_XT_CV.get()):
        packed = _pack_unique_rows(cols)
        if packed is not None:
            cols = [c[packed[0]] for c in cols]
    frame = pl.DataFrame({t: c for t, c in zip(term, cols)})
    return np.asarray(raw_basis.eval(frame), dtype=float)


def _con_term_eval(
    node: Node | None, env_vals: dict[str, np.ndarray]
) -> np.ndarray | None:
    """``get.var``'s evaluation of a term in a constraint's values: None when
    a variable it uses is not among them or cannot be evaluated. Values of
    length one are recycled, as R's arithmetic does; an elementwise
    expression of a matrix keeps its shape."""
    if node is None:
        return None
    refs = list(dict.fromkeys(_r_all_vars(node, [])))
    if not refs or any(r not in env_vals for r in refs):
        return None
    sizes = {env_vals[r].size for r in refs}
    n = max(sizes)
    if not sizes <= {1, n}:
        return None
    env = pl.DataFrame(
        {
            r: np.resize(np.asarray(env_vals[r], dtype=float).ravel(order="F"), n)
            for r in refs
        }
    )
    try:
        out = np.asarray(_eval_numeric(node, env), dtype=float)
    except (KeyError, TypeError, ValueError, pl.exceptions.PolarsError):
        return None
    shapes = {env_vals[r].shape for r in refs if env_vals[r].size == n}
    if len(shapes) == 1:
        shape = next(iter(shapes))
        if len(shape) == 2 and out.size == n:
            return out.reshape(shape, order="F")
    return out


def _eval_by(
    by_expr: str, data: pl.DataFrame, *, matrix_arg: bool = False
) -> tuple[pl.Series | np.ndarray, bool]:
    """A smooth's ``by`` variable and whether it is an ordered factor.
    smoothCon takes it with ``get.var`` (smooth.r:3916-3921), which gives
    NULL for a value that is neither numeric nor a factor: a logical stops
    with "Can't find by variable", except under matrix arguments, where a
    NULL ``by`` is a column of ones."""
    kind, value, ordered = _by_value(by_expr.strip(), data)
    if kind == "logical":
        if not matrix_arg:
            raise ValueError("Can't find by variable")
        return np.ones(len(value)), False
    return value, ordered


def _by_value(
    expr: str, data: pl.DataFrame
) -> tuple[str, pl.Series | np.ndarray, bool]:
    """The value of a ``by`` variable's text as the model frame evaluates
    it: ``("numeric", values, False)``, ``("factor", series, ordered)`` or
    ``("logical", values, False)``. A column named by the text is taken as
    is; otherwise ``I()`` keeps its argument's type, ``as.numeric()`` gives
    a factor's codes and a logical's 0 and 1, a comparison, ``!``, ``&``
    or ``|`` gives a logical, and any other expression is evaluated as a
    model term, a factor as an Enum series of its levels."""
    if expr in data.columns:
        col = data[expr]
        if col.dtype == pl.Boolean:
            return "logical", col.to_numpy(), False
        if _is_factor_like(col):
            return "factor", col, _is_ordered_by(col)
        return "numeric", col, False
    node = parse(expr).rhs
    if isinstance(node, Paren) or (
        isinstance(node, Call) and node.fn == "I" and len(node.args) == 1
    ):
        return _by_value(
            _deparse(node.expr if isinstance(node, Paren) else node.args[0]), data
        )
    if (
        isinstance(node, Call)
        and node.fn in ("as.numeric", "as.double")
        and len(node.args) == 1
        and not node.kwargs
    ):
        kind, v, _ = _by_value(_deparse(node.args[0]), data)
        if kind == "factor":
            levels = _factor_levels(v)
            code = {lv: i + 1.0 for i, lv in enumerate(levels)}
            return (
                "numeric",
                np.array([code.get(x, math.nan) for x in v.to_list()]),
                False,
            )
        arr = v.to_numpy() if isinstance(v, pl.Series) else np.asarray(v)
        return "numeric", np.asarray(arr, dtype=float), False
    if _is_logical_node(node) or (
        isinstance(node, BinOp) and node.op in ("&", "&&", "|", "||")
    ):
        return "logical", _eval_numeric(node, data) != 0, False
    blk = _eval_atom(node, data)
    if isinstance(blk, _FactorBlock):
        levels = [_r_level_text(v) for v in blk.levels]
        vals = [levels[c] if c >= 0 else None for c in np.asarray(blk.codes).tolist()]
        return "factor", pl.Series(expr, vals, dtype=pl.Enum(levels)), bool(blk.ordered)
    if blk.values.shape[1] != 1:
        raise NotImplementedError(f"by={expr!r} evaluates to a matrix")
    return "numeric", blk.values[:, 0], False


def _is_factor_like(col: pl.Series | np.ndarray) -> bool:
    """Treat string / object / categorical columns as factor-ish."""
    if isinstance(col, pl.Series):
        return col.dtype in (pl.Categorical, pl.Enum, pl.String, pl.Utf8, pl.Object)
    return col.dtype.kind in ("O", "U", "S")


def _is_ordered_by(col: pl.Series) -> bool:
    """Whether a smooth's `by=` column is an R-style ordered factor."""
    name = getattr(col, "name", None)
    return bool(name) and name in _ORDERED_COLS_CV.get()


def _factor_levels(col: pl.Series) -> list:
    """R-style factor levels: sorted unique values (alphabetic for strings,
    numeric for numerics)."""
    if col.dtype in (pl.Categorical, pl.Enum):
        full = cat_pool(col).to_list()
        codes = col.drop_nulls().to_physical().to_numpy().astype(np.int64)
        present = np.unique(codes) if codes.size else np.empty(0, dtype=np.int64)
        return [full[int(c)] for c in present]
    uniq = col.drop_nulls().unique().to_list()
    if col.dtype.is_numeric():
        return sorted(uniq)
    return sorted(uniq, key=_factor_sort_key)


def _defer_matrix_block(
    call: Call,
    data: pl.DataFrame,
    X: np.ndarray,
    S_list: list[np.ndarray],
    cls: str,
    term: list[str],
    raw_basis: _RawBasis | None,
    label: str | None = None,
    con: _SmoothCon | None = None,
    Cp: np.ndarray | None = None,
) -> list[SmoothBlock]:
    """Matrix-argument (summation-convention) deferral.

    Returns the single RAW long-form block: ``X`` is the (n*m, p_raw) basis,
    ``S_list`` the symmetrised (but *un-scaled*) penalties, and the spec
    records the numeric ``by=`` (if any). ``_summation_apply_blocks`` then runs
    mgcv's ``smoothCon`` pipeline in order — scale.penalty on this long-form X
    (smooth.r:3879, *before* the by-multiply), by-multiply + summation
    (smooth.r:3997-4008), the centering constraint (dropped when the by-matrix
    row-sums vary, smooth.r:3925-3943) and check.rank (smooth.r:4035) on the
    row-summed (n, p) design.

    A factor ``by`` is rejected, as mgcv stops on one with matrix arguments
    (smooth.r:3970). ``con`` is the constructor's constraint (None for the
    default centering) and ``Cp`` its prediction constraint (t2's); a point
    constraint replaces ``con`` with the basis rows at its points, always
    applied (smooth.r:3655-3679), and under ``modCon = 2`` a supplied
    constraint is replaced by ``Cp`` (smooth.r:3856). Both are kept on the
    block for the summation step.
    """
    base_label = label if label is not None else _smooth_label(call)
    pc_requested, pc_C = _point_con(call, term, raw_basis, base_label)
    if pc_requested:
        con = None if pc_C is None else _SmoothCon("matrix", C=pc_C, always=True)
    if con is not None and Cp is not None and _MOD_CON_CV.get() == 2:
        con = _SmoothCon("matrix", C=Cp)
    by_expr = _smooth_by_expr(call)
    by_mask: _ByMask | None = None
    label = base_label
    if by_expr is not None:
        by_col = _eval_by(by_expr, data, matrix_arg=True)[0]
        if _is_factor_like(by_col):
            raise NotImplementedError(
                f"factor by= cannot be used with matrix-argument (summation "
                f"convention) smooths ({base_label}); mgcv stops here too "
                "(smooth.r:3970). Use a numeric by."
            )
        by_mask = _ByMask(expr=by_expr, kind="numeric", matrix_arg=True)
        label = f"{base_label}:{by_expr}"
    spec = (
        BasisSpec(raw=raw_basis, by=by_mask, absorb=None)
        if raw_basis is not None
        else None
    )
    fixed = _smooth_fixed(call)
    return [
        SmoothBlock(
            label=label,
            term=term,
            cls=cls,
            X=X,
            # smoothCon discards a fixed term's penalties before the
            # summation (smooth.r:3866-3868)
            S=[] if fixed else S_list,
            spec=spec,
            sum_con=con,
            sum_cp=Cp,
            fixed=fixed,
        )
    ]


def _apply_by_and_absorb(
    call: Call,
    data: pl.DataFrame,
    X: np.ndarray,
    S_list: list[np.ndarray],
    cls: str,
    term: list[str],
    raw_basis: _RawBasis | None = None,
    pre_scaled: bool = False,
    C_source: np.ndarray | None = None,
    S_scale: list[float] | None = None,
    label: str | None = None,
    con: _SmoothCon | None = None,
    Cp: np.ndarray | None = None,
    rank: int | None = None,
    attrs: Mapping[str, object] | None = None,
) -> list[SmoothBlock]:
    """mgcv's smoothCon (smooth.r:3790-4185) applied to a constructor's
    ``X`` and penalties: the point constraint, scale.penalty, the by
    variable, then absorb.cons, giving the SmoothBlock(s).

    ``con`` is the constructor's constraint ``sm$C``, None when it sets
    none, which gives the default centering ``colMeans(sm$X)`` (of
    ``C_source`` when the model matrix is evaluated on other data than the
    basis was set up on) or, under ``sparse.cons = -1``, sweep and drop.
    ``Cp`` is a separate prediction constraint ``sm$Cp`` (t2's): each block
    is then also formed in its basis (``Xp``), which prediction replays.
    The penalties are taken as the constructor returns them: smoothCon
    never symmetrizes, the constructors that need it (tp, cr, cc, tensor
    products) do so themselves. ``label`` is the smooth's label when the
    constructor changed it from the call's (``tero``). ``rank`` is the
    constructor's ``object$rank``, which only the capture records (a tensor
    product's margin, :func:`_te_margin`). ``attrs`` are the other
    ``SmoothBlock`` fields the constructor sets on its object (``margin_X``,
    ``plot_me``, ``fixed``, ``rank``, ``null_space_dim``), given to every
    block; smoothCon leaves them as the constructor set them.
    """
    _id_cap = _ID_RAW_CAPTURE.get()
    if _id_cap is not None:
        _id_cap.update(
            X=X,
            S=S_list,
            raw=raw_basis,
            cls=cls,
            con=con,
            Cp=Cp,
            rank=rank,
            attrs=dict(attrs or {}),
        )
        return []
    if _MATRIX_ARG_CV.get():
        return _set_block_attrs(
            _defer_matrix_block(
                call,
                data,
                X,
                S_list,
                cls,
                term,
                raw_basis,
                label=label,
                con=con,
                Cp=Cp,
            ),
            attrs,
        )
    base_label = label if label is not None else _smooth_label(call)

    pc_requested, pc_C = _point_con(call, term, raw_basis, base_label)
    if pc_requested:
        con = None if pc_C is None else _SmoothCon("matrix", C=pc_C, always=True)
    if con is not None and Cp is not None and _MOD_CON_CV.get() == 2:
        # a supplied constraint is replaced by the prediction one
        # (smooth.r:3856), so the smooth is fitted in its prediction basis
        con = _SmoothCon("matrix", C=Cp)
    sweep = con is None and _SPARSE_CONS_CV.get() == -1
    if con is None:
        C0 = r_colsums(C_source if C_source is not None else X, mean=True)
        con = _SmoothCon("matrix", C=C0.reshape(1, -1))

    if _smooth_fixed(call):
        # smoothCon discards a fixed term's penalties (smooth.r:3866-3868)
        S_list, S_scale = [], []
    if not pre_scaled:
        S_list, S_scale = _scale_penalty(X, S_list)
    elif S_scale is None:
        S_scale = [1.0] * len(S_list)

    by_expr = _smooth_by_expr(call)
    by_col, by_ordered = (None, False) if by_expr is None else _eval_by(by_expr, data)
    factor_by = by_col is not None and _is_factor_like(by_col)
    by_arr = None
    if by_col is not None and not factor_by:
        by_arr = np.asarray(
            by_col.to_numpy() if isinstance(by_col, pl.Series) else by_col,
            dtype=float,
        )
        # smooth.r:3925-3942: a numeric by removes the need for centering
        # unless it is constant, and leaves a constraint asked to be
        # always applied in place
        eps = float(np.finfo(float).eps)
        if not con.always and math.sqrt(r_var(by_arr)) > r_mean(by_arr) * eps * 1000.0:
            con, Cp, sweep = _NO_CON, None, False

    # sweep and drop acts on the basis before the by variable
    # (smooth.r:3947-3962)
    T_sweep = None
    if sweep:
        X, S_list, T_sweep = _absorb_sweep_drop(X, S_list, C_source=C_source)

    parts: list[tuple[np.ndarray | None, _ByMask | None, str]]
    if factor_by:
        levels = _factor_levels(by_col)
        if by_ordered and len(levels) > 1:
            levels = levels[1:]
        by_np = by_col.to_numpy()
        parts = [
            (
                (by_np == lev).astype(float),
                _ByMask(expr=by_expr, kind="factor", level=lev),
                f"{base_label}:{by_expr}{lev}",
            )
            for lev in levels
        ]
    elif by_arr is not None:
        parts = [
            (by_arr, _ByMask(expr=by_expr, kind="numeric"), f"{base_label}:{by_expr}")
        ]
    else:
        parts = [(None, None, base_label)]

    blocks: list[SmoothBlock] = []
    for w, mask, lab in parts:
        Xi = X if w is None else X * w[:, None]
        if sweep:
            X2, S2, T = Xi, list(S_list), T_sweep
        else:
            X2, S2, T = _absorb_con(Xi, S_list, con)
        Xp = Sp = None
        if Cp is not None:
            Xp, Sp, T = _absorb_sumzero(Xi, S_list, C=Cp, full=True)
        spec = (
            BasisSpec(raw=raw_basis, by=mask, absorb=T, Xp=Xp, Sp=Sp)
            if raw_basis is not None
            else None
        )
        blocks.append(
            SmoothBlock(
                label=lab,
                term=term,
                cls=cls,
                X=X2,
                S=S2,
                spec=spec,
                S_scale=S_scale,
                fixed=_smooth_fixed(call),
            )
        )
    return _set_block_attrs(blocks, attrs)


def _set_block_attrs(
    blocks: list[SmoothBlock], attrs: Mapping[str, object] | None
) -> list[SmoothBlock]:
    """Give every block the constructor's own ``SmoothBlock`` fields, each
    block its own copy of a list."""
    for block in blocks:
        for name, value in (attrs or {}).items():
            setattr(block, name, list(value) if isinstance(value, list) else value)
    return blocks


def _scale_penalty(
    X: np.ndarray,
    S_list: list[np.ndarray],
) -> tuple[list[np.ndarray], list[float]]:
    """smoothCon's ``scale.penalty = TRUE`` step (smooth.r:3879-3886):
    ``maXX <- norm(X, type = "I")^2``, then for each penalty
    ``maS <- norm(S)/maXX; S <- S/maS``, with ``maS`` returned as the
    ``S.scale`` that maps the scaled penalty back. ``S.scale`` stays 1 where
    the rescale does not apply (smooth.r:3877), including an all-zero ``X``
    or penalty, which R's division would turn into NaN.
    """
    if X.size == 0 or not S_list:
        return ([np.asarray(s, dtype=float) for s in S_list], [1.0] * len(S_list))
    nI = r_norm(X, "I")
    maXX = nI * nI
    out = []
    scales: list[float] = []
    for S in S_list:
        S = np.asarray(S, dtype=float)
        if S.size == 0:
            out.append(S)
            scales.append(1.0)
            continue
        normS = r_norm(S, "O")
        if normS == 0 or maXX == 0:
            out.append(S)
            scales.append(1.0)
        else:
            maS = normS / maXX
            out.append(S / maS)
            scales.append(maS)
    return out, scales


def _smooth_sum_conv(call: Call, xt: Mapping | None) -> bool:
    """ExtractData's ``vecMat`` (smooth.r:3718): an ``s()`` whose ``xt``
    sets ``sumConv`` takes its matrix arguments whole when it is FALSE,
    from the formula's ``xt = list(sumConv = )`` or ``gam(xt=)``; te, ti and
    t2 keep no ``xt`` of their own, so their matrix arguments are summed."""
    if call.fn != "s":
        return True
    node = call.kwargs.get("xt")
    out = True
    if isinstance(node, Call) and node.fn == "list" and "sumConv" in node.kwargs:
        v = node.kwargs["sumConv"]
        if not (isinstance(v, Literal) and v.kind in ("bool", "num")):
            raise ValueError(f"xt$sumConv must be TRUE or FALSE; got {_deparse(v)!r}")
        out = bool(v.value)
    spec = _smooth_xt(call, xt)
    if "sumConv" in spec:
        out = bool(spec["sumConv"])
    return out


def _smooth_xt(call: Call, xt: Mapping | None) -> dict:
    """One smooth's entries of ``gam(xt=)``, the channel for mgcv's
    object-valued ``xt`` that a formula string cannot carry: keyed by the
    smooth's variable, or by its label when it has several."""
    if not xt:
        return {}
    term = _smooth_term_vars(call)
    key = term[0] if len(term) == 1 else _smooth_label(call)
    return dict(xt.get(key) or {})


def _build_re_smooth(
    call: Call, data: pl.DataFrame, xt: Mapping | None = None
) -> list[SmoothBlock]:
    """`bs="re"` → `model.matrix(~ term1:term2:...-1, data)`, penalized by
    the identity or by the penalties ``xt`` supplies with their ranks
    (smooth.r:2571-2646)."""
    if call.kwargs.get("id") is not None:
        raise ValueError("random effects don't work with ids.")
    term_vars = _smooth_term_vars(call)
    spec = _smooth_xt(call, xt)
    levels = [
        _factor_levels(data[t]) if _is_factor_like(data[t]) else None for t in term_vars
    ]
    base_label = _smooth_label(call)
    raw: _RawBasis
    if _TERO_CV.get() and len(term_vars) > 1:
        # Under discrete fitting a multi-variable re is tensor.possible: one
        # model.matrix margin per variable, the widest (the first of equal
        # widths) swapped to the end, relabelled from the reordered terms
        # (smooth.r re constructor, bam.r:2261-2267); its coefficients follow
        # the tensor product's order.
        margins = [
            _RERawBasis(term=[t], levels=[lv]) for t, lv in zip(term_vars, levels)
        ]
        Xm = [m.eval(data) for m in margins]
        maxd, maxi = 0, 0
        for i, Xi in enumerate(Xm):
            if Xi.shape[1] > maxd:
                maxi, maxd = i, Xi.shape[1]
        order = list(range(len(margins)))
        if maxi < len(margins) - 1:
            order[maxi], order[-1] = order[-1], order[maxi]
            term_vars = [term_vars[i] for i in order]
            base_label = f"s({','.join(term_vars)})"
            if spec.get("S") is not None:
                raise ValueError(
                    "Please put term with most levels last in 're' to avoid "
                    "spoiling supplied penalties"
                )
        margins = [margins[i] for i in order]
        Xm = [Xm[i] for i in order]
        raw = _TensorRawBasis(margins=margins)
        X = _tensor_prod_X(Xm)
    else:
        raw = _RERawBasis(term=list(term_vars), levels=levels)
        X = raw.eval(data)
    bs_dim = X.shape[1]
    declared = None
    if spec.get("S") is None:
        S_list = [np.eye(bs_dim)]
        rank: int | list[int] = bs_dim
    else:
        Sx = spec["S"]
        S_list = [
            np.asarray(Si, dtype=float)
            for Si in (Sx if isinstance(Sx, (list, tuple)) else [Sx])
        ]
        for Si in S_list:
            if Si.ndim != 2 or Si.shape != (bs_dim, bs_dim):
                raise ValueError("supplied S matrices are wrong diminsion")
        if spec.get("rank") is None:
            raise ValueError(
                f"{base_label}: xt supplies S without its rank; give "
                "'rank', one per penalty"
            )
        declared = [int(r) for r in np.atleast_1d(spec["rank"])]
        if len(declared) != len(S_list):
            raise ValueError(
                f"{base_label}: xt 'rank' needs one entry per penalty in 'S'"
            )
        rank = declared if len(declared) > 1 else declared[0]
    # the re constructor sets no constraint and a null space of dimension
    # 0 whatever its penalties (smooth.r:2626-2628)
    attrs: dict[str, object] = {"null_space_dim": 0}
    if declared is not None:
        attrs["rank"] = list(declared)
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "re.smooth.spec",
        term_vars,
        raw_basis=raw,
        label=base_label,
        con=_NO_CON,
        rank=rank,
        attrs=attrs,
    )


def _pol2nb(polys: Mapping) -> dict[str, list[str]]:
    """Port of mgcv ``pol2nb`` (smooth.r:2668-2723): derive a neighbour list
    from boundary polygons. ``polys`` maps each region label to a 2-column
    vertex matrix (rows of NA separate disjoint sub-polygons of one region).
    Two regions are neighbours iff they share at least one vertex.
    """
    names = [str(name) for name in polys]
    n_poly = len(names)
    lo1 = np.empty(n_poly)
    hi1 = np.empty(n_poly)
    lo2 = np.empty(n_poly)
    hi2 = np.empty(n_poly)
    verts: list[np.ndarray] = []
    for i, key in enumerate(polys):
        m = np.asarray(polys[key], dtype=float)
        if m.ndim != 2 or m.shape[1] != 2:
            raise ValueError(
                f"mrf polys[{names[i]!r}] must be a 2-column vertex matrix"
            )
        m = m[~np.isnan(m).any(axis=1)]  # strip NA separator rows (rowSums NA)
        lo1[i], hi1[i] = m[:, 0].min(), m[:, 0].max()
        lo2[i], hi2[i] = m[:, 1].min(), m[:, 1].max()
        verts.append(_mgcv_ordered_unique(m))  # strip duplicate vertices
    nb: dict[str, list[str]] = {name: [] for name in names}
    for k in range(n_poly):
        ol1 = (
            ((lo1[k] <= hi1) & (lo1[k] >= lo1))
            | ((hi1[k] <= hi1) & (hi1[k] >= lo1))
            | ((lo1 <= hi1[k]) & (lo1 >= lo1[k]))
            | ((hi1 <= hi1[k]) & (hi1 >= lo1[k]))
        )
        ol2 = (
            ((lo2[k] <= hi2) & (lo2[k] >= lo2))
            | ((hi2[k] <= hi2) & (hi2[k] >= lo2))
            | ((lo2 <= hi2[k]) & (lo2 >= lo2[k]))
            | ((hi2 <= hi2[k]) & (hi2 >= lo2[k]))
        )
        ol = ol1 & ol2
        ol[k] = False
        cok = verts[k]
        for j in np.flatnonzero(ol):
            co = np.vstack([verts[j], cok])
            n_shared = co.shape[0] - _mgcv_ordered_unique(co).shape[0]
            if n_shared > 0:
                nb[names[k]].append(names[j])
    return {name: list(dict.fromkeys(neigh)) for name, neigh in nb.items()}


def _mrf_level_texts(col: pl.Series) -> tuple[list[str], list[str | None]]:
    """``as.factor(x)``'s levels and each value's level, as text: a number
    is matched by the text ``factor()`` gives it (factor.R), a factor keeps
    the levels the model frame left it (``drop.unused.levels``)."""
    if col.dtype.is_numeric() or col.dtype == pl.Boolean:
        levels = _numeric_level_texts(col.drop_nulls().unique().to_list())
        return levels, [None if v is None else _r_level_text(v) for v in col.to_list()]
    return [str(v) for v in _factor_levels(col)], [
        None if v is None else str(v) for v in col.to_list()
    ]


def _mrf_penalty_from_nb(nb: Mapping, levels: list[str]) -> np.ndarray:
    """The neighbourhood penalty (smooth.r:2795-2816). ``names(nb)`` are
    the regions; the entries of the first decide whether every entry gives
    neighbours by name (``which(nb.names %in% nb[[i]])``) or by 1-based
    position in ``nb``. Each region's diagonal is its number of entries,
    each neighbour other than itself -1."""
    names = [_r_level_text(key) for key in nb]
    entries = [list(np.ravel(np.asarray(v, dtype=object))) for v in nb.values()]
    first = entries[0] if entries else []
    by_index = len(first) > 0 and all(
        isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, (bool, np.bool_))
        for v in first
    )
    if by_index:
        index = [[int(v) for v in e] for e in entries]
    else:
        index = [
            [j + 1 for j, nm in enumerate(names) if nm in {str(v) for v in e}]
            for e in entries
        ]
    if sorted(names) != sorted(levels):
        raise ValueError(
            "mismatch between nb/polys supplied area names and data area names"
        )
    k = len(levels)
    pos = {lev: i for i, lev in enumerate(levels)}
    S = np.zeros((k, k))
    for i in range(k):
        ind = index[i]
        S[pos[names[i]], pos[names[i]]] = len(ind)
        for j in ind:
            if j == 0 or j == i + 1:
                continue
            if not 1 <= j <= len(names):
                raise ValueError("subscript out of bounds")
            S[pos[names[i]], pos[names[j - 1]]] = -1.0
    if np.any(S != S.T):
        raise ValueError("Something wrong with auto- penalty construction")
    return S


def _mrf_given_penalty(penalty, levels: list[str]) -> np.ndarray:
    """A supplied penalty, checked (smooth.r:2817-2830): square, one row per
    region, and a ``pl.DataFrame``'s column names (its rows named alike)
    must be the regions, its rows and columns then put in their order."""
    names = list(penalty.columns) if isinstance(penalty, pl.DataFrame) else None
    S = np.asarray(penalty.to_numpy() if names is not None else penalty, dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("supplied penalty not square!")
    if S.shape[1] != len(levels):
        raise ValueError("supplied penalty wrong dimension!")
    if names is not None:
        if list(levels) != sorted(names, key=_factor_sort_key):
            raise ValueError("penalty column names don't match supplied area names!")
        if sorted(names, key=_factor_sort_key) != names:
            order = [names.index(lev) for lev in levels]
            S = S[np.ix_(order, order)]
    return S


def _build_mrf_smooth(
    call: Call,
    data: pl.DataFrame,
    xt: Mapping | None = None,
    knots: Mapping | None = None,
) -> list[SmoothBlock]:
    """`bs="mrf"` — Markov random field smooth (smooth.construct.mrf.smooth.spec,
    smooth.r:2726-2866). The regions are the levels of ``gam(knots=)``'s
    entry for the covariate when there is one, which may name regions
    without data, else those of the covariate.
    """
    term_vars = _smooth_term_vars(call)
    if len(term_vars) != 1:
        raise ValueError("bs='mrf' takes exactly one (region) argument")
    term = term_vars[0]
    spec = _smooth_xt(call, xt)
    col = data[term]
    if not _is_factor_like(col):
        warnings.warn("argument of mrf should be a factor variable", stacklevel=2)
    x_levels, x_vals = _mrf_level_texts(col)
    kv = knots.get(term) if knots else None
    if kv is None:
        # k <- as.factor(levels(x)): the regions are x's levels as text,
        # sorted (smooth.r:2747-2750)
        k_levels = sorted(x_levels, key=_factor_sort_key)
    else:
        # ``as.factor(k)``: a factor keeps all of its levels, anything else
        # takes its sorted unique values (smooth.r:2751)
        ks = kv if isinstance(kv, pl.Series) else pl.Series(list(np.ravel(kv)))
        k_levels = (
            [str(v) for v in cat_pool(ks).to_list()]
            if ks.dtype == pl.Enum
            else _mrf_level_texts(ks)[0]
        )
    nlev = len(k_levels)
    k_node = call.kwargs.get("k")
    bs_dim = (
        int(k_node.value)
        if isinstance(k_node, Literal) and k_node.kind == "num"
        else -1
    )
    if bs_dim < 0:
        bs_dim = nlev  # default knots = all regions
    if bs_dim > nlev:
        raise ValueError("MRF basis dimension set too high")
    if any(lev not in k_levels for lev in x_levels):
        raise ValueError(
            "data contain regions that are not contained in the knot specification"
        )

    pos = {lev: j for j, lev in enumerate(k_levels)}
    X = np.zeros((len(x_vals), nlev))
    for i, v in enumerate(x_vals):
        if v in pos:
            X[i, pos[v]] = 1.0

    if not spec:
        raise ValueError(
            "penalty matrix, boundary polygons and/or neighbours list must be "
            "supplied in xt"
        )
    if spec.get("penalty") is not None:
        S = _mrf_given_penalty(spec["penalty"], k_levels)
    elif spec.get("nb") is not None:
        S = _mrf_penalty_from_nb(spec["nb"], k_levels)
    elif spec.get("polys") is not None:
        S = _mrf_penalty_from_nb(_pol2nb(spec["polys"]), k_levels)
    else:
        raise ValueError("no spatial information provided!")

    P = None
    if bs_dim < nlev:
        # Low-rank natural-parameter approximation (smooth.r:2838-2853): retain
        # the bs.dim least-penalized basis elements. Regions with no data get a
        # dummy observation first so X is full column rank for nat.param, then
        # the dummies are dropped from the returned model matrix.
        mi = np.flatnonzero(X.sum(axis=0) == 0)
        Xn = X
        if len(mi) > 0:
            dummy = np.zeros((len(mi), nlev))
            for r, c in enumerate(mi):
                dummy[r, int(c)] = 1.0
            Xn = np.vstack([dummy, X])
        Xr, D, Pmat, rp_rank = _nat_param(
            Xn,
            S,
            rank=None,
            type_=0,
            unit_fnorm=True,
            return_rank=True,
        )
        ind = np.arange(nlev - bs_dim, nlev)  # final bs.dim (least-penalized) cols
        Xr_data = Xr[len(mi) :, :] if len(mi) > 0 else Xr
        X = Xr_data[:, ind]
        P = Pmat[:, ind]
        in_range = ind[ind < rp_rank]
        S = np.diag(
            np.concatenate([D[in_range], np.zeros(int(np.sum(ind >= rp_rank)))])
        )
        rank = len(in_range)
    else:
        # the full-rank basis's penalty rank, counted (smooth.r:2856-2857)
        ev = r_eigen_sym(S, only_values=True)
        rank = int(np.sum(ev > float(np.finfo(float).eps) ** 0.8 * float(ev.max())))

    raw = _MRFRawBasis(term=term, levels=list(k_levels), P=P)
    return _apply_by_and_absorb(
        call,
        data,
        X,
        [S],
        "mrf.smooth",
        term_vars,
        raw_basis=raw,
        rank=rank,
    )


def _dqrsl_qty_rows(
    Y: np.ndarray, qr: np.ndarray, qraux: np.ndarray, rank: int
) -> np.ndarray:
    """R ``t(qr.qty(qrc, t(Y)))`` for a LINPACK ``qr``: ``dqrqty``, i.e.
    ``dqrsl`` with ``job = 1000`` on each row of ``Y`` as a column of
    ``t(Y)``. Each reflector is a BLAS ``ddot`` and ``daxpy`` on ``x(j:, j)``
    (with ``x(j,j)`` set to ``qraux(j)``) and ``qty(j:)``, addressed inside
    the factor and inside the row as ``dqrsl`` addresses them: the vendor
    BLAS rounds differently when an operand starts at another 16-byte
    alignment, and R hands ``.Fortran`` 16-byte-aligned copies."""
    Y = np.array(Y, dtype=float, order="C", copy=True)
    x = np.array(np.asarray(qr, dtype=float).T, order="C", copy=True)
    qraux = np.asarray(qraux, dtype=float)
    n = x.shape[1]
    if _dqrqty_rows_rs is not None:
        return np.asarray(_dqrqty_rows_rs(x, qraux, int(rank), Y))
    from ._rblas import daxpy, ddot

    for r in range(Y.shape[0]):
        qty = Y[r]
        for j in range(min(rank, x.shape[0], n - 1)):
            if qraux[j] == 0.0:
                continue
            temp = x[j, j]
            x[j, j] = qraux[j]
            t = -ddot(x[j, j:], qty[j:]) / x[j, j]
            qty[j:] = daxpy(x[j, j:], qty[j:], a=t)
            x[j, j] = temp
    return Y


def _absorb_sumzero(
    X: np.ndarray,
    S_list: list[np.ndarray],
    C_source: np.ndarray | None = None,
    C: np.ndarray | None = None,
    full: bool = False,
) -> tuple[np.ndarray, list[np.ndarray], _AbsorbTransform]:
    """mgcv smoothCon's ``absorb.cons=TRUE`` (smooth.r:4076-4120) for the
    sum-to-zero row ``C = colMeans(sm$X)`` (or a given ``C``). With every
    column constrained, ``qrc <- qr(t(C))`` and ``X Z``, ``Z'SZ`` come from
    ``qr.qty`` with the first row dropped; when some columns of ``C`` are
    zero only those (``indi``) are rotated and the last of them dropped.
    ``full`` takes the first route whatever ``C`` holds, as the prediction
    constraint ``qrcp <- qr(t(sm$Cp))`` does (smooth.r:4061-4073)."""
    from .R.linalg import dqrdc2

    _n, k = X.shape
    if k == 0:
        return X, list(S_list), _AbsorbTransform()
    if C is None:
        C = r_colsums(C_source if C_source is not None else X, mean=True)
    C = np.asarray(C, dtype=float).reshape(-1, k)
    j = C.shape[0]
    indi = np.flatnonzero(r_colsums(C) != 0)
    nx = len(indi)
    if nx < k and not full:
        nc = j
        nz = nx - nc
        qr, qraux, _pv, rank = dqrdc2(np.ascontiguousarray(C[:, indi].T))
        S_new = []
        for S in S_list:
            ZSZ = np.array(S, dtype=float, copy=True)
            if nz > 0:
                ZSZ[indi[:nz], :] = _dqrsl_qty_rows(
                    np.ascontiguousarray(S[indi, :].T), qr, qraux, rank
                ).T[nc:nx, :]
            ZSZ = np.delete(ZSZ, indi[nz:nx], axis=0)
            if nz > 0:
                ZSZ[:, indi[:nz]] = _dqrsl_qty_rows(ZSZ[:, indi], qr, qraux, rank)[
                    :, nc:nx
                ]
            S_new.append(np.delete(ZSZ, indi[nz:nx], axis=1))
        X_new = np.array(X, dtype=float, copy=True)
        if nz > 0:
            X_new[:, indi[:nz]] = _dqrsl_qty_rows(X[:, indi], qr, qraux, rank)[:, nc:nx]
        X_new = np.delete(X_new, indi[nz:nx], axis=1)
        return (
            X_new,
            S_new,
            _AbsorbTransform(qr=qr, qraux=qraux, rank=rank, nc=nc, indi=indi),
        )
    qr, qraux, _pv, rank = dqrdc2(np.ascontiguousarray(C.T))
    S_new = []
    for S in S_list:
        ZSZ = _dqrsl_qty_rows(
            np.ascontiguousarray(np.asarray(S, dtype=float).T), qr, qraux, rank
        ).T[j:, :]
        S_new.append(_dqrsl_qty_rows(ZSZ, qr, qraux, rank)[:, j:])
    X_new = _dqrsl_qty_rows(X, qr, qraux, rank)[:, j:]
    return X_new, S_new, _AbsorbTransform(qr=qr, qraux=qraux, rank=rank, nc=j)


def _absorb_con(
    X: np.ndarray, S_list: list[np.ndarray], con: _SmoothCon
) -> tuple[
    np.ndarray,
    list[np.ndarray],
    _AbsorbTransform | _KronContrastTransform | _DropColTransform | None,
]:
    """smoothCon's absorb.cons (smooth.r:4074-4170) of the constraint
    ``con`` into ``X`` and the penalties: QR for constraint rows, ``XZKr``
    on ``X`` and on both sides of each penalty for Kronecker contrasts,
    deletion of the column (and the penalties' row and column) for a
    set-to-zero constraint, nothing for a zero-row constraint."""
    if con.kind == "none":
        return X, list(S_list), None
    if con.kind == "matrix":
        return _absorb_sumzero(X, S_list, C=con.C)
    if con.kind == "kron":
        m = list(con.m)
        p0 = X.shape[1] // math.prod(m)
        S_new = [_xz_kr_contrast(_xz_kr_contrast(S, m, p0).T, m, p0).T for S in S_list]
        return _xz_kr_contrast(X, m, p0), S_new, _KronContrastTransform(m=con.m)
    if con.kind == "zero":
        keep = np.ones(X.shape[1], dtype=bool)
        keep[con.col] = False
        return (
            X[:, keep],
            [np.asarray(S, dtype=float)[np.ix_(keep, keep)] for S in S_list],
            _DropColTransform(col=con.col),
        )
    raise ValueError(f"unknown smooth constraint kind {con.kind!r}")


def _absorb_sweep_drop(
    X: np.ndarray,
    S_list: list[np.ndarray],
    C_source: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], _SweepDropTransform]:
    """Apply mgcv's ``sparse.cons = -1`` constraint absorption (sweep-drop):
    ``C = colMeans(sm$X)`` and the dropped column, the first of least
    variance, come from ``sm$X`` as constructed (``C_source`` when the
    model matrix is then replaced by another data set's, smooth.r:3822-3889),
    and ``X`` loses that column and has ``C`` swept from the rest."""
    _n, p = X.shape
    if p == 0:
        return (
            X,
            list(S_list),
            _SweepDropTransform(
                drop_idx=0,
                C_minus=np.empty(0),
            ),
        )
    Xc = X if C_source is None else np.asarray(C_source, dtype=float)
    C = r_colsums(Xc, mean=True)  # colMeans(sm$X)
    # apply(sm$X, 2, var); the first column of least variance is dropped
    nc = Xc.shape[0]
    vcol = np.array([r_var(Xc[:, j]) for j in range(p)]) if nc > 1 else np.zeros(p)
    drop = int(np.argmin(vcol))
    keep = np.ones(p, dtype=bool)
    keep[drop] = False
    C_minus = C[keep]
    X_new = X[:, keep] - C_minus[None, :]
    S_new = [S[np.ix_(keep, keep)] for S in S_list]
    return X_new, S_new, _SweepDropTransform(drop_idx=drop, C_minus=C_minus)


def _cr_default_k(call: Call) -> int:
    """Pick basis dim k for a cr smooth: kwarg `k=` if given, else 10."""
    k = call.kwargs.get("k")
    if isinstance(k, Literal) and k.kind == "num":
        return int(k.value)
    return 10


def _smooth_fixed(call: Call) -> bool:
    """The smooth specification's ``fixed`` that smoothCon reads
    (smooth.r:3866): ``s()`` sets it to ``fx`` (smooth.r:654); te, ti and
    t2 set none, their ``fx`` acting per margin in their constructors."""
    return call.fn == "s" and _cr_is_fixed(call)


def _cr_is_fixed(call: Call) -> bool:
    """Honor `fx = TRUE` ⇒ fixed / unpenalized."""
    fx = call.kwargs.get("fx")
    if isinstance(fx, Name) and fx.ident in ("TRUE", "T"):
        return True
    if isinstance(fx, Literal):
        if fx.kind == "bool" and fx.value:
            return True
        if fx.kind == "num" and fx.value:
            return True
    return False


def _cr_raw(
    call: Call,
    data: pl.DataFrame,
    term: list[str] | None = None,
    knots_vec: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Bare cr output (X, S_list, knots) — no scale.penalty, no absorb.cons."""
    if term is None:
        term = _smooth_term_vars(call)
    if len(term) != 1:
        raise ValueError("Basis only handles 1D smooths")
    x = data[term[0]].to_numpy().astype(float)
    nk = _cr_default_k(call)
    if nk < 3:  # smooth.r:1460-1462
        nk = 3
        warnings.warn(
            "basis dimension, k, increased to minimum possible\n", stacklevel=2
        )
    if knots_vec is None:
        xu = _r_unique(x) if _whole_matrix(x) else np.unique(x[~np.isnan(x)])
        if len(xu) < nk:
            raise ValueError(
                f"{term[0]} has insufficient unique values to support {nk} "
                "knots: reduce k."
            )
        # quantile(unique(x), seq(0, 1, length = nk)), smooth.r:1477
        probs = np.concatenate([[0.0], np.arange(1, nk - 1) * (1.0 / (nk - 1)), [1.0]])
        knots = r_quantile7(xu, probs)
    else:
        knots = np.asarray(knots_vec, dtype=float).ravel()
        if knots.size != nk:
            raise ValueError("number of supplied knots != k for a cr smooth")
    X, S, _F = crspl(x, knots)
    S_list = []
    if not _cr_is_fixed(call):
        S_list = [(S + S.T) / 2]  # smooth.r:1489
    return X, S_list, knots


def _build_cr_smooth(
    call: Call,
    data: pl.DataFrame,
    knots: dict | None = None,
) -> list[SmoothBlock]:
    """Build cubic regression spline (`bs="cr"`) smooth block."""
    term = _smooth_term_vars(call)
    kv = None if knots is None else knots.get(term[0])
    X, S_list, knots_vec = _cr_raw(call, data, term, knots_vec=kv)
    raw = _CRRawBasis(term=term[0], knots=knots_vec)
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "cr.smooth.spec",
        term,
        raw_basis=raw,
        rank=X.shape[1] - 2,  # nk - 2 (smooth.r:1502)
    )


def _shrink_null_penalty(
    S: np.ndarray,
    null_dim: int,
    cascade: bool,
    shrink: float = 0.1,
) -> np.ndarray:
    """mgcv shrinkage (``attr(object,'shrink')=0.1``): lift S's null-space
    eigenvalues so the whole smooth is penalised/shrinkable — the cs/ts
    bases. ``es <- eigen(S, symmetric=TRUE)``; ts sets the last
    ``null_dim`` values to ``values[k-M]*shrink``, cs (``cascade``) sets
    ``values[k-1] <- values[k-2]*shrink`` then ``values[k] <- values[k-1]*
    shrink``; ``S <- vectors %*% (values * t(vectors))``."""
    vals, V = r_eigen_sym(S)  # descending, as R's eigen
    k = vals.size
    if cascade:
        vals[k - 2] = vals[k - 3] * shrink
        vals[k - 1] = vals[k - 2] * shrink
    else:
        vals[k - null_dim :] = vals[k - null_dim - 1] * shrink
    return r_matprod(V, vals[:, None] * np.ascontiguousarray(V.T))


def _build_cs_smooth(
    call: Call,
    data: pl.DataFrame,
    knots: dict | None = None,
) -> list[SmoothBlock]:
    """`bs="cs"` — cubic regression spline with shrinkage (mgcv
    smooth.construct.cs: cr + ``shrink=0.1`` on the 2-dim null space)."""
    term = _smooth_term_vars(call)
    kv = None if knots is None else knots.get(term[0])
    X, S_list, knots_vec = _cr_raw(call, data, term, knots_vec=kv)
    if S_list:  # un-fixed: cr null.space.dim = 2, cascade rule
        S_list = [_shrink_null_penalty(S_list[0], null_dim=2, cascade=True)]
    raw = _CRRawBasis(term=term[0], knots=knots_vec)
    # with shrinkage the penalty has full rank nk (smooth.r:1504-1506)
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "cs.smooth",
        term,
        raw_basis=raw,
        rank=X.shape[1],
    )


def _cc_place_knots(x: np.ndarray, nk: int) -> np.ndarray:
    """mgcv's `place.knots` for cc: evenly-spaced knots over range of unique x."""
    xs = np.sort(_r_unique(x))
    n = len(xs)
    if nk > n:
        raise ValueError("more knots than unique data values is not allowed")
    if nk < 2:
        raise ValueError("too few knots")
    if nk == 2:
        return np.array([xs[0], xs[-1]], dtype=float)
    delta = (n - 1) / (nk - 1)
    i = np.arange(1, nk - 1)
    lbi = np.floor(delta * i).astype(int) + 1  # 1-based into xs
    frac = delta * i + 1 - lbi
    interior = xs[lbi - 1] * (1 - frac) + xs[lbi] * frac
    knots = np.empty(nk, dtype=float)
    knots[0] = xs[0]
    knots[-1] = xs[-1]
    knots[1:-1] = interior
    return knots


def _cc_getBD(knots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cyclic tridiagonal B and D, (nk-1) × (nk-1)."""
    nk = len(knots)
    h = np.diff(knots)  # length nk-1
    n = nk - 1
    B = np.zeros((n, n))
    D = np.zeros((n, n))
    B[0, 0] = (h[n - 1] + h[0]) / 3.0
    B[0, 1] = h[0] / 6.0
    B[0, n - 1] = h[n - 1] / 6.0
    D[0, 0] = -(1.0 / h[0] + 1.0 / h[n - 1])
    D[0, 1] = 1.0 / h[0]
    D[0, n - 1] = 1.0 / h[n - 1]
    for i in range(1, n - 1):
        B[i, i - 1] = h[i - 1] / 6.0
        B[i, i] = (h[i - 1] + h[i]) / 3.0
        B[i, i + 1] = h[i] / 6.0
        D[i, i - 1] = 1.0 / h[i - 1]
        D[i, i] = -(1.0 / h[i - 1] + 1.0 / h[i])
        D[i, i + 1] = 1.0 / h[i]
    B[n - 1, n - 2] = h[n - 2] / 6.0
    B[n - 1, n - 1] = (h[n - 2] + h[n - 1]) / 3.0
    B[n - 1, 0] = h[n - 1] / 6.0
    D[n - 1, n - 2] = 1.0 / h[n - 2]
    D[n - 1, n - 1] = -(1.0 / h[n - 2] + 1.0 / h[n - 1])
    D[n - 1, 0] = 1.0 / h[n - 1]
    return B, D


def _cc_cwrap(x0: float, x1: float, x: np.ndarray) -> np.ndarray:
    """mgcv ``cwrap(x0, x1, x)`` (smooth.r): x folded periodically into
    ``[x0, x1]`` with R's ``%%``."""
    h = x1 - x0
    out = np.array(x, dtype=float, copy=True)
    over = out > x1
    if np.any(over):
        out[over] = x0 + _r_mod(out[over] - x1, h)
    under = out < x0
    if np.any(under):
        out[under] = x1 - _r_mod(x0 - out[under], h)
    return out


def _cc_basis(x: np.ndarray, knots: np.ndarray, BD: np.ndarray) -> np.ndarray:
    """``Predict.matrix.cyclic.smooth``'s ``pred.mat`` (smooth.r:1659): the
    cyclic cubic basis at ``x`` (wrapped onto the knot range), the sum of
    its six row-scaled terms formed and added left to right as R does."""
    nk = len(knots)
    h = knots[1:] - knots[:-1]
    x = _cc_cwrap(float(knots[0]), float(knots[-1]), x)
    j = np.full(x.shape, nk, dtype=int)  # 1-based
    for i in range(nk, 1, -1):
        j[x <= knots[i - 1]] = i
    j1 = j - 1  # 1-based left knot
    hj = j1 - 1  # 0-based into h
    j_wrap = j.copy()
    j_wrap[j_wrap == nk] = 1
    j1_0 = j1 - 1
    j_0 = j_wrap - 1
    eye = np.eye(nk - 1)
    u = knots[j1] - x  # knots[j1+1] - x
    v = x - knots[j1 - 1]  # x - knots[j1]
    hh = h[hj]
    t1 = (BD[j1_0] * _rpow(u, 3.0)[:, None]) / (6 * hh)[:, None]
    t2 = (BD[j_0] * _rpow(v, 3.0)[:, None]) / (6 * hh)[:, None]
    t3 = BD[j1_0] * (hh * u / 6)[:, None]
    t4 = BD[j_0] * (hh * v / 6)[:, None]
    t5 = eye[j1_0] * (u / hh)[:, None]
    t6 = eye[j_0] * (v / hh)[:, None]
    return t1 + t2 - t3 - t4 + t5 + t6


def _cc_default_k(call: Call) -> int:
    k = call.kwargs.get("k")
    if isinstance(k, Literal) and k.kind == "num":
        return int(k.value)
    return 10


def _cc_is_fixed(call: Call) -> bool:
    fx = call.kwargs.get("fx")
    if isinstance(fx, Name) and fx.ident in ("TRUE", "T"):
        return True
    if isinstance(fx, Literal):
        if fx.kind == "bool" and fx.value:
            return True
        if fx.kind == "num" and fx.value:
            return True
    return False


def _cc_raw(
    call: Call,
    data: pl.DataFrame,
    term: list[str] | None = None,
    knots_vec: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    """Bare cc basis — returns ``(X, S_list, knots, BD)``, pre-absorb/by.
    Shared by ``_build_cc_smooth`` and the te/ti/t2 cc-margin path.
    """
    if term is None:
        term = _smooth_term_vars(call)
    if len(term) != 1:
        raise ValueError("Basis only handles 1D smooths")
    x = data[term[0]].to_numpy().astype(float)
    nk = _cc_default_k(call)
    if nk < 4:  # smooth.r:1609-1611
        nk = 4
        warnings.warn(
            "basis dimension, k, increased to minimum possible\n", stacklevel=2
        )
    if knots_vec is None:
        kn = _cc_place_knots(x, nk)
    else:
        kv = np.asarray(knots_vec, dtype=float).ravel()
        if kv.size == 2:
            kn = _cc_place_knots(np.concatenate([kv, x]), nk)
        elif kv.size == nk:
            kn = kv
        else:
            raise ValueError("number of supplied knots != k for a cc smooth")
    if _whole_matrix(x) and (knots_vec is None or kv.size == 2):
        # place.knots returns a 1-d array, which the basis evaluation then
        # combines with the matrix (smooth.r:1574, 1671)
        raise ValueError("non-conformable arrays")
    B, D = _cc_getBD(kn)
    BD = r_solve(B, D)
    X = _cc_basis(x, kn, BD)
    S_list: list[np.ndarray] = []
    if not _cc_is_fixed(call):
        S = r_matprod(np.ascontiguousarray(D.T), BD)
        S_list = [(S + S.T) / 2]  # smooth.r:1626
    return X, S_list, kn, BD


def _build_cc_smooth(
    call: Call,
    data: pl.DataFrame,
    knots: dict | None = None,
) -> list[SmoothBlock]:
    term = _smooth_term_vars(call)
    kv = None if knots is None else knots.get(term[0])
    X, S_list, kn, BD = _cc_raw(call, data, term, knots_vec=kv)
    raw = _CCRawBasis(term=term[0], knots=kn, BD=BD)
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "cc.smooth.spec",
        term,
        raw_basis=raw,
        rank=X.shape[1] - 1,  # ncol(X) - 1 (smooth.r:1634)
    )


def _eval_c_vec_ints(node) -> list[int] | None:
    """Parse `c(a, b, ...)` or a bare numeric literal into a list of ints.
    Returns None if the node isn't a recognizable numeric literal/vector.
    """
    if isinstance(node, Literal) and node.kind == "num":
        return [int(node.value)]
    if isinstance(node, Call) and node.fn == "c":
        out: list[int] = []
        for a in node.args:
            if isinstance(a, Literal) and a.kind == "num":
                out.append(int(a.value))
            else:
                return None
        return out
    return None


def _eval_c_vec_ints_na(node) -> list[int | None] | None:
    """`_eval_c_vec_ints` that also takes ``NA`` entries, as ``None``."""

    def _one(a):
        if isinstance(a, Literal) and a.kind == "num":
            return int(a.value)
        if (isinstance(a, Literal) and a.kind == "NA") or (
            isinstance(a, Name) and a.ident == "NA"
        ):
            return None
        raise LookupError

    try:
        if isinstance(node, Call) and node.fn == "c":
            return [_one(a) for a in node.args]
        return None if node is None else [_one(node)]
    except LookupError:
        return None


def _eval_c_vec_floats(node) -> list[float] | None:
    """Like `_eval_c_vec_ints` but preserves float precision.
    Also accepts a sign on a numeric literal (e.g. `c(-1, 0.5)`)."""

    def _lit(n):
        if isinstance(n, Literal) and n.kind == "num":
            return float(n.value)
        if isinstance(n, UnaryOp) and n.op in ("-", "+"):
            inner = _lit(n.operand)
            return None if inner is None else (-inner if n.op == "-" else inner)
        return None

    if isinstance(node, Call) and node.fn == "c":
        out: list[float] = []
        for a in node.args:
            v = _lit(a)
            if v is None:
                return None
            out.append(v)
        return out
    v = _lit(node)
    return None if v is None else [v]


def _ps_order_m(call: Call) -> tuple[int, int]:
    """The ps and cp ``p.order``: ``m = c(basis order, penalty order)``, a
    single value for both and 2 for each NA (smooth.r:1696-1698,
    1764-1766)."""
    vals = _eval_c_vec_ints_na(call.kwargs.get("m")) or [None]
    if len(vals) == 1:
        vals = vals * 2
    m = [2 if v is None else v for v in vals]
    return (m[0], m[1])


def _ps_default_k(call: Call, m0: int) -> int:
    k = call.kwargs.get("k")
    if isinstance(k, Literal) and k.kind == "num":
        return int(k.value)
    return max(10, m0 + 1)


def _bspline_data_warnings(X: np.ndarray, x: np.ndarray, bs_dim: int) -> None:
    """The ps and bs constructors' warnings on the data (smooth.r:1790-1793,
    1913-1916): a basis function no datum reaches, and fewer unique
    covariate values than the basis dimension."""
    if np.any(X.sum(axis=0) == 0):
        warnings.warn(
            "there is *no* information about some basis coefficients", stacklevel=3
        )
    if _r_unique_length(x) < bs_dim:
        warnings.warn(
            "basis dimension is larger than number of unique covariates", stacklevel=3
        )


def _ps_knots(
    x: np.ndarray,
    m0: int,
    k: int,
    xrange: tuple[float, float] | None = None,
) -> np.ndarray:
    """mgcv's evenly-spaced P-spline knot vector.
    nk interior knots + m0+1 extension on each side → nk + 2*m0 + 2 knots total.
    """
    nk = k - m0
    if nk <= 0:
        raise ValueError("basis dimension too small for b-spline order")
    if xrange is None:
        xl = float(np.min(x))
        xu = float(np.max(x))
    else:
        xl, xu = float(xrange[0]), float(xrange[1])
    xr = xu - xl
    xl -= xr * 0.001
    xu += xr * 0.001
    dx = (xu - xl) / (nk - 1)
    return np.linspace(xl - dx * (m0 + 1), xu + dx * (m0 + 1), nk + 2 * m0 + 2)


def _ps_basis(x: np.ndarray, knots: np.ndarray, m0: int) -> np.ndarray:
    """The ps constructor's model matrix, ``spline.des(k, x, m[1]+2, x*0)``:
    B-splines of order ``m0 + 2`` at x (smooth.r:1789)."""
    x = np.asarray(x, dtype=float)
    return spline_design(knots, x, m0 + 2, np.zeros(x.size, dtype=int))


def _pspline_predict(
    x: np.ndarray, knots: np.ndarray, m1: int, deriv: int = 0
) -> np.ndarray:
    """mgcv ``Predict.matrix.pspline.smooth`` (smooth.r:1836) for
    ``m[1] = m1``: B-splines of order ``m1 + 2`` inside the inner knot range
    ``[knots[m1+2], knots[nk-m1-1]]`` (1-based) and, beyond it, the linear
    extrapolation of the smooth from its value and slope at that end
    (derivative ``deriv`` of it; zero for ``deriv >= 2``)."""
    x = np.asarray(x, dtype=float)
    knots = np.asarray(knots, dtype=float)
    m = m1 + 1
    ll = knots[m]
    ul = knots[knots.size - m - 1]
    m = m + 1
    n = x.size
    ind = (x <= ul) & (x >= ll)
    if int(ind.sum()) == n:
        return spline_design(knots, x, m, np.full(n, deriv))
    D = spline_design(knots, np.array([ll, ll, ul, ul]), m, np.array([0, 1, 0, 1]))
    X = np.zeros((n, D.shape[1]))
    nin = int(ind.sum())
    if nin > 0:
        X[ind] = spline_design(knots, x[ind], m, np.full(nin, deriv))
    if deriv < 2:
        lo = x < ll
        if lo.any():
            X[lo] = (
                r_matprod(np.column_stack([np.ones(int(lo.sum())), x[lo] - ll]), D[0:2])
                if deriv == 0
                else np.tile(D[1], (int(lo.sum()), 1))
            )
        hi = x > ul
        if hi.any():
            X[hi] = (
                r_matprod(np.column_stack([np.ones(int(hi.sum())), x[hi] - ul]), D[2:4])
                if deriv == 0
                else np.tile(D[3], (int(hi.sum()), 1))
            )
    return X


def _ps_penalty(k: int, m1: int) -> np.ndarray:
    """D^T D where D is the m1-th-order finite-difference matrix on R^k."""
    D = np.eye(k)
    if m1 > 0:
        D = np.diff(D, n=m1, axis=0)
    return D.T @ D


def _ps_raw(
    call: Call,
    data: pl.DataFrame,
    term: list[str] | None = None,
    knots_vec: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, int]:
    """Bare ps basis — returns ``(X, S_list, knots, m0)``, pre-absorb/by.
    Shared by ``_build_ps_smooth`` and the te/ti/t2 ps-margin path.
    """
    if term is None:
        term = _smooth_term_vars(call)
    m = _ps_order_m(call)
    k = _ps_default_k(call, m[0])
    if k - m[0] <= 0:  # smooth.r:1769-1770
        raise ValueError("basis dimension too small for b-spline order")
    if len(term) != 1:
        raise ValueError("Basis only handles 1D smooths")
    x = data[term[0]].to_numpy().astype(float)
    if knots_vec is None:
        kn = _ps_knots(x, m[0], k)
    else:
        kv = np.asarray(knots_vec, dtype=float).ravel()
        n_full = (k - m[0]) + 2 * m[0] + 2
        if kv.size == 2:
            lo, hi = float(np.min(kv)), float(np.max(kv))
            if lo > float(np.min(x)) or hi < float(np.max(x)):
                raise ValueError("knot range does not include data")
            kn = _ps_knots(x, m[0], k, xrange=(lo, hi))
        elif kv.size == n_full:
            kn = kv
        else:
            raise ValueError(f"there should be  {n_full}  supplied knots")
    X = _ps_basis(x, kn, m[0])
    _bspline_data_warnings(X, x, k)
    S = _ps_penalty(k, m[1])
    return X, [S], kn, m[0]


def _build_ps_smooth(
    call: Call,
    data: pl.DataFrame,
    knots: dict | None = None,
) -> list[SmoothBlock]:
    term = _smooth_term_vars(call)
    kv = None if knots is None else knots.get(term[0])
    X, S_list, kn, m0 = _ps_raw(call, data, term, knots_vec=kv)
    raw = _PSRawBasis(term=term[0], knots=kn, m0=m0)
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "pspline.smooth",
        term,
        raw_basis=raw,
        rank=X.shape[1] - _ps_order_m(call)[1],  # bs.dim - m[2] (smooth.r:1825)
    )


def _cp_default_k(call: Call, m0: int) -> int:
    k = call.kwargs.get("k")
    if isinstance(k, Literal) and k.kind == "num":
        return int(k.value)
    return max(10, m0)


def _cp_basis(
    x: np.ndarray, knots: np.ndarray, ord_: int, derivs: int = 0
) -> np.ndarray:
    """mgcv ``cSplineDes(x, knots, ord, derivs)`` (smooth.r:296): the
    B-spline design on the knots with the last ``ord - 1`` intervals copied
    in front, plus, for x above ``knots[nk-ord+1]`` (1-based), the design at
    x moved back by one period."""
    x = np.array(x, dtype=float, copy=True)
    nk = len(knots)
    if ord_ < 2:
        raise ValueError("order too low")
    if nk < ord_:
        raise ValueError("too few knots")
    knots = np.sort(np.asarray(knots, dtype=float))
    k1 = knots[0]
    if x.min() < k1 or x.max() > knots[nk - 1]:
        raise ValueError("x out of range")
    xc = knots[nk - ord_]
    knots = np.concatenate([k1 - (knots[nk - 1] - knots[nk - ord_ : nk - 1]), knots])
    ind = x > xc
    X1 = spline_design(knots, x, ord_, derivs, outer_ok=True)
    x[ind] = x[ind] - knots.max() + k1
    if ind.sum():
        X2 = spline_design(knots, x[ind], ord_, derivs, outer_ok=True)
        X1[ind] = X1[ind] + X2
    return X1


def _cp_predict(x: np.ndarray, knots: np.ndarray, ord_: int) -> np.ndarray:
    """mgcv ``Predict.matrix.cpspline.smooth``: x outside the knot range
    wrapped by ``cwrap``, then ``cSplineDes``."""
    x = np.asarray(x, dtype=float)
    k0, k1 = float(np.min(knots)), float(np.max(knots))
    if x.min() < k0 or x.max() > k1:
        x = _cc_cwrap(k0, k1, x)
    return _cp_basis(x, knots, ord_)


def _cp_penalty(np_cols: int, p_ord: int) -> np.ndarray:
    """Cyclic mth-order difference penalty: diff the identity m times, then
    fold the first m columns onto the last m to close the loop."""
    De = np.eye(np_cols + p_ord)
    if p_ord > 0:
        for _ in range(p_ord):
            De = np.diff(De, axis=0)
        D = De[:, p_ord:].copy()
        D[:, np_cols - p_ord : np_cols] += De[:, :p_ord]
    else:
        D = De
    return D.T @ D


def _bs_order_m(call: Call) -> list[int]:
    """The bs ``p.order``, ``[basis order, penalty orders...]``: a single
    value m gives ``(m, max(0, m - 1))``; an NA basis order is one more
    than the first penalty order, ``(3, 2)`` when both are NA, and an NA
    penalty order is ``max(0, m[1] - 1)`` (smooth.r:1877-1880)."""
    vals = _eval_c_vec_ints_na(call.kwargs.get("m")) or [None]
    if len(vals) == 1:
        v = vals[0]
        vals = [v, None if v is None else max(0, v - 1)]
    if vals[0] is None:
        if vals[1] is None:
            vals = [3, 2]
        else:
            vals[0] = vals[1] + 1
    if vals[1] is None:
        vals[1] = max(0, vals[0] - 1)
    return list(vals)


def _bs_default_k(call: Call, m0: int) -> int:
    k = call.kwargs.get("k")
    if isinstance(k, Literal) and k.kind == "num":
        return int(k.value)
    return max(10, m0)


def _bs_knots_eval(
    x: np.ndarray,
    m0: int,
    k: int,
    xrange: tuple[float, float] | None = None,
) -> np.ndarray:
    """mgcv's default bs knot vector: nk = k - m0 + 1 interior + m0 extension
    on each side. Evenly spaced.
    """
    nk = k - m0 + 1
    if nk <= 0:
        raise ValueError("basis dimension too small for b-spline order")
    if xrange is None:
        xl = float(np.min(x))
        xu = float(np.max(x))
    else:
        xl, xu = float(xrange[0]), float(xrange[1])
    xr = xu - xl
    xl -= xr * 0.001
    xu += xr * 0.001
    dx = (xu - xl) / (nk - 1)
    return np.linspace(xl - dx * m0, xu + dx * m0, nk + 2 * m0)


def _bs_design(x: np.ndarray, knots: np.ndarray, m0: int, deriv: int = 0) -> np.ndarray:
    """``spline.des(knots, x, m0 + 1, derivs = deriv)$design``: B-splines of
    order ``m0 + 1`` at x, or their ``deriv``-th derivatives (the bs
    constructor's model matrix and penalty, smooth.r:1912)."""
    x = np.asarray(x, dtype=float)
    return spline_design(knots, x, m0 + 1, np.full(x.size, deriv))


def _bs_penalty(knots: np.ndarray, m0: int, m2: int) -> np.ndarray:
    """The ``bs`` smooth's penalty on the order-``m2`` derivative
    (``smooth.construct.bs.smooth.spec``, smooth.r): the derivative basis at
    ``pord + 1`` points per knot interval (``pord = m0 - m2``; interval
    midpoints when 0), the interval quadrature weights ``W1 = t(P) %*% H %*%
    P`` laid into the band of W, W's ``bandchol`` factor applied to that
    basis, then ``crossprod``, each step as mgcv writes it."""
    nk = len(knots) - 2 * m0
    k0 = knots[m0 : m0 + nk]
    pord = m0 - m2
    if pord < 0:
        raise ValueError("requested non-existent derivative in B-spline penalty")
    h = k0[1:] - k0[:-1]
    if pord == 0:
        k1 = (k0[1:] + k0[:-1]) / 2
        D = _bs_design(k1, knots, m0, deriv=m2)
        return r_crossprod(np.sqrt(h)[:, None] * D)
    h1 = np.repeat(h / pord, pord)
    k1 = np.cumsum(np.concatenate([[k0[0]], h1]).astype(np.longdouble)).astype(float)
    D = _bs_design(k1, knots, m0, deriv=m2)
    # seq(-1, 1, length = pord + 1)
    pts = np.concatenate([[-1.0], -1.0 + np.arange(1, pord) * (2.0 / pord), [1.0]])
    V = np.column_stack([_rpow(pts, float(j)) for j in range(pord + 1)])
    P = r_solve(V)
    s = np.arange(pord + 1)[:, None] + np.arange(pord + 1)[None, :]
    H = (1 + np.where(s % 2 == 0, 1.0, -1.0)) / (s + 1)
    W1 = r_matprod(r_matprod(np.ascontiguousarray(P.T), H), P)
    h = h / 2
    L = h.size
    ld0 = np.tile(np.diag(W1), L) * np.repeat(h, pord + 1)
    i1 = np.concatenate(
        [
            np.tile(np.arange(1, pord + 1), L)
            + np.repeat(np.arange(L) * (pord + 1), pord),
            [ld0.size],
        ]
    )
    ld = ld0[i1 - 1]
    # i0 <- 1:(length(h)-1)*pord+1; i2 <- 1:(length(h)-1)*(pord+1), where
    # 1:0 is c(1, 0) and the zero index drops out of ld0[i2]
    one_to = np.arange(1, L) if L >= 2 else np.array([1, 0])
    i0 = one_to * pord + 1
    i2 = one_to * (pord + 1)
    add = ld0[i2[i2 > 0] - 1]
    vals = ld[i0 - 1] + np.resize(add, i0.size)
    for idx, v in zip(i0, vals, strict=True):
        ld[idx - 1] = v
    B = np.zeros((pord + 1, ld.size))
    B[0] = ld
    for k in range(1, pord + 1):
        diwk = np.diag(W1, k)
        ind = np.arange(ld.size - k)
        band = np.repeat(h, pord) * np.tile(np.concatenate([diwk, np.zeros(k - 1)]), L)
        B[k, ind] = band[ind]
    B = bandchol(B)
    D1 = B[0][:, None] * D
    for k in range(1, pord + 1):
        ind = np.arange(D.shape[0] - k)
        D1[ind] = D1[ind] + B[k, ind][:, None] * D[ind + k]
    return r_crossprod(D1)


def _bs_raw(
    call: Call,
    data: pl.DataFrame,
    term: list[str] | None = None,
    knots_vec: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, int]:
    """Bare bs basis — returns ``(X, S_list, knots, m0)``, pre-absorb/by.
    Shared by ``_build_bs_smooth`` and the te/ti/t2 bs-margin path.
    """
    if term is None:
        term = _smooth_term_vars(call)
    m = _bs_order_m(call)
    m0 = m[0]
    bs_dim = _bs_default_k(call, m0)
    nk = bs_dim - m0 + 1
    if nk <= 0:  # smooth.r:1883-1884
        raise ValueError("basis dimension too small for b-spline order")
    if len(term) != 1:
        raise ValueError("Basis only handles 1D smooths")
    x = data[term[0]].to_numpy().astype(float)
    n_full = nk + 2 * m0
    if knots_vec is None:
        kn = _bs_knots_eval(x, m0, bs_dim)
    else:
        kv = np.asarray(knots_vec, dtype=float).ravel()
        if kv.size == 2:
            lo, hi = float(np.min(kv)), float(np.max(kv))
            if lo > float(np.min(x)) or hi < float(np.max(x)):
                raise ValueError("knot range does not include data")
            kn = _bs_knots_eval(x, m0, bs_dim, xrange=(lo, hi))
        elif kv.size == 4 and 4 < n_full:
            ks = np.sort(kv)
            dx = (ks[3] - ks[0]) / (nk - 1)
            lo_ext, hi_ext = ks[0] - dx * m0, ks[3] + dx * m0
            kn = np.concatenate(
                [
                    np.linspace(lo_ext, ks[0], m0 + 1),
                    np.linspace(ks[1], ks[2], max(0, nk - 2)),
                    np.linspace(ks[3], hi_ext, m0 + 1),
                ]
            )
        elif kv.size == n_full:
            kn = kv
        else:
            raise ValueError(f"there should be  {n_full}  supplied knots")
    X = _bs_design(x, kn, m0, deriv=0)
    _bspline_data_warnings(X, x, bs_dim)
    if len(set(m[1:])) < len(m[1:]):  # smooth.r:1927
        raise ValueError("multiple penalties of the same order is silly")
    S_list = [_bs_penalty(kn, m0, m2) for m2 in m[1:]]
    return X, S_list, kn, m0


def _build_bs_smooth(
    call: Call,
    data: pl.DataFrame,
    knots: dict | None = None,
) -> list[SmoothBlock]:
    term = _smooth_term_vars(call)
    kv = None if knots is None else knots.get(term[0])
    X, S_list, kn, m0 = _bs_raw(call, data, term, knots_vec=kv)
    raw = _BSRawBasis(term=term[0], knots=kn, m0=m0)
    # bs.dim - m2 (smooth.r:1975), one rank per penalty; the capture records
    # a single penalty's
    m2 = _bs_order_m(call)[1:]
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "Bspline.smooth",
        term,
        raw_basis=raw,
        rank=X.shape[1] - m2[0] if len(m2) == 1 else None,
    )


def _cp_raw(
    call: Call,
    data: pl.DataFrame,
    term: list[str] | None = None,
    knots_vec: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, int]:
    """Bare cp basis — returns ``(X, S_list, knots, ord_)``, pre-absorb/by.
    Shared by ``_build_cp_smooth`` and the te/ti/t2 cp-margin path.
    """
    if term is None:
        term = _smooth_term_vars(call)
    m = _ps_order_m(call)
    bs_dim = _cp_default_k(call, m[0])
    nk = bs_dim + 1
    if nk <= m[0]:  # smooth.r:1701-1702
        raise ValueError("basis dimension too small for b-spline order")
    if len(term) != 1:
        raise ValueError("Basis only handles 1D smooths")
    x = data[term[0]].to_numpy().astype(float)
    ord_ = m[0] + 2
    if knots_vec is None:
        kn = np.linspace(float(np.min(x)), float(np.max(x)), nk)
    else:
        kv = np.asarray(knots_vec, dtype=float).ravel()
        if kv.size == 2:
            lo, hi = float(np.min(kv)), float(np.max(kv))
            if lo > float(np.min(x)) or hi < float(np.max(x)):
                raise ValueError("knot range does not include data")
            kn = np.linspace(lo, hi, nk)
        elif kv.size == nk:
            kn = kv
        else:
            raise ValueError(f"there should be  {nk}  supplied knots")
    X = _cp_basis(x, kn, ord_)
    if np.any(X.sum(axis=0) == 0):  # smooth.r:1723-1725
        warnings.warn(
            "knot range is so wide that there is *no* information about some "
            "basis coefficients",
            stacklevel=2,
        )
    if m[1] > X.shape[1] - 1:
        raise ValueError("penalty order too high for basis dimension")
    S = _cp_penalty(X.shape[1], m[1])
    return X, [S], kn, ord_


def _build_cp_smooth(
    call: Call,
    data: pl.DataFrame,
    knots: dict | None = None,
) -> list[SmoothBlock]:
    term = _smooth_term_vars(call)
    kv = None if knots is None else knots.get(term[0])
    X, S_list, kn, ord_ = _cp_raw(call, data, term, knots_vec=kv)
    raw = _CPRawBasis(term=term[0], knots=kn, ord_=ord_)
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "cpspline.smooth",
        term,
        raw_basis=raw,
        rank=X.shape[1] - 1,  # np - 1 (smooth.r:1741)
    )


def _gp_p_order(call: Call) -> tuple[float, ...] | None:
    """The gp smooth's ``p.order`` (its ``m`` argument), or None when unset."""
    m_src = call.kwargs.get("m")
    vals = _eval_c_vec_floats(m_src) if m_src is not None else None
    return tuple(float(v) for v in vals) if vals else None


def _gp_apply_kernel(E: np.ndarray, type_: int, power_k: float) -> np.ndarray:
    if type_ == 1:  # spherical (compact support on [0,1])
        return (1.0 - 1.5 * E + 0.5 * _rpow_int(E, 3)) * (E <= 1.0)
    if type_ == 2:  # power exponential
        return r_exp(-_rpow(E, power_k))
    eE = r_exp(-E)
    if type_ == 3:  # Matern ν=1.5
        return (1.0 + E) * eE
    if type_ == 4:  # Matern ν=2.5
        return eE + (E * eE) * (1.0 + E / 3.0)
    if type_ == 5:  # Matern ν=3.5
        return eE + (E * eE) * (1.0 + 0.4 * E + E**2 / 15.0)
    raise ValueError(f"unknown GP kernel type {type_}")


def _gp_E(
    x: np.ndarray, xk: np.ndarray, defn: tuple[float, ...] | None
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """mgcv ``gpE(x, xk, defn)``: the kernel matrix between the rows of x and
    the knots xk, and the resolved ``defn = c(sign.type*type, rho, k)``.

    Distances are ``sqrt(rowSums((x_i - xk_j)^2))``, the squares summed over
    covariates in order as ``rowSums`` does. ``defn`` is mgcv's ``m``
    argument (``None`` for its default): type ``|round(defn[1])|`` (3 when
    absent), its sign marking the stationary form, range ``rho = defn[2]``
    (``max`` of the distances when absent or <= 0) and power-exponential
    ``k = defn[3]`` (1 when absent).
    """
    diff = x[:, None, :] - xk[None, :, :]
    sq = diff * diff
    acc = np.zeros(sq.shape[:2], dtype=np.longdouble)
    for j in range(sq.shape[2]):
        acc = acc + sq[:, :, j]
    E = np.sqrt(acc.astype(float))
    rho, power_k, sign_type = -1.0, 1.0, 1.0
    if not defn:
        type_ = 3
    else:
        type_ = abs(round(defn[0]))
        sign_type = float(np.sign(defn[0]))
    if defn is not None and len(defn) > 1:
        rho = float(defn[1])
    if defn is not None and len(defn) > 2:
        power_k = float(defn[2])
    if rho <= 0:
        rho = float(E.max())
    E = E / rho
    if type_ not in (1, 2, 3, 4, 5) or power_k > 2 or power_k <= 0:
        raise ValueError("incorrect arguments to GP smoother")
    return _gp_apply_kernel(E, type_, power_k), (sign_type * type_, rho, power_k)


def _gp_T(x_c: np.ndarray, stationary: bool) -> np.ndarray:
    """Polynomial null-space basis: [1] when stationary, else [1, x_1, ..., x_d]."""
    n = x_c.shape[0]
    if stationary:
        return np.ones((n, 1))
    return np.column_stack([np.ones(n), x_c])


def _gp_default_k(call: Call, d: int) -> int:
    """gp's basis dimension as given, else ``d + 1`` plus 10, 30 or 100 by
    dimension (smooth.r:3508-3509)."""
    k = _given_k(call)
    if k is None:
        k = d + 1 + {1: 10, 2: 30, 3: 100}.get(d, 100)
    return k


def _gp_predict(
    x: np.ndarray,
    shift: np.ndarray,
    knt: np.ndarray,
    defn: tuple[float, float, float],
    UZ: np.ndarray,
) -> np.ndarray:
    """mgcv ``Predict.matrix.gp.smooth``: ``cbind(gpE(x, knt) %*% UZ, gpT(x))``
    on the centred covariates, built in blocks of ``nrow(knt)`` rows as mgcv
    does (each block is its own ``%*%``)."""
    x = x - shift
    n, nk = x.shape[0], knt.shape[0]

    def block(xb: np.ndarray) -> np.ndarray:
        Eb, _ = _gp_E(xb, knt, defn)
        return np.hstack([r_matprod(Eb, UZ), _gp_T(xb, defn[0] < 0)])

    if n <= nk:
        return block(x)
    X = np.empty((n, UZ.shape[1] + (1 if defn[0] < 0 else x.shape[1] + 1)))
    for a in range(0, (n // nk) * nk, nk):
        X[a : a + nk] = block(x[a : a + nk])
    if n % nk:
        a = (n // nk) * nk
        X[a:] = block(x[a:])
    return X


def _build_gp_smooth(
    call: Call, data: pl.DataFrame, knots: Mapping | None = None
) -> list[SmoothBlock]:
    """mgcv ``smooth.construct.gp.smooth.spec``: knots are ``gam(knots=)``'s
    for the covariates, else the ordered unique covariate rows (a seeded
    ``max.knots`` subsample of them for large data), centred on
    ``colMeans(x)``; the radial basis is the ``k`` eigenvectors of
    largest-magnitude eigenvalue of ``gpE(knt, knt)`` from ``slanczos``
    (mgcv's Lanczos, tolerance ``eps^0.5``), and the model matrix is
    ``Predict.matrix.gp.smooth`` at the data."""
    term = _smooth_term_vars(call)
    d = len(term)
    x = np.column_stack([data[v].to_numpy().astype(float) for v in term])
    n = x.shape[0]
    p_order = _gp_p_order(call)
    stationary = p_order is not None and p_order[0] < 0
    max_knots, seed = _xt_max_knots_seed(call)

    # supplied knots, used only when every covariate has some
    # (smooth.r:3469-3484)
    knt = None
    nk = 0
    if knots is not None:
        cols = []
        for i, v in enumerate(term):
            kv = knots.get(v)
            if kv is None:
                nk = 0
                break
            a = np.asarray(kv, dtype=float).ravel()
            if i > 0 and nk != a.size:
                raise ValueError(
                    "components of knots relating to a single smooth must be "
                    "of same length"
                )
            nk = a.size
            cols.append(a)
        if nk > n:
            nk = 0
            warnings.warn(
                "more knots than data in an ms term: knots ignored.", stacklevel=2
            )
        if nk:
            knt = np.column_stack(cols)

    # the check reads ``bs.dim`` as given, -1 for the default (smooth.r:3487)
    xu = _mgcv_ordered_unique(x)
    k_given = _given_k(call)
    if k_given is not None and xu.shape[0] < k_given:
        raise ValueError(
            "A term has fewer unique covariate combinations than specified "
            "maximum degrees of freedom"
        )
    if nk == 0:
        nu = xu.shape[0]
        if n > max_knots and nu > max_knots:
            knt = xu[_RUnif(seed).sample_int(nu, max_knots)]
        else:
            knt = xu
        nk = knt.shape[0]

    shift = r_colsums(x, mean=True)
    knt_c = knt - shift
    E, defn = _gp_E(knt_c, knt_c, p_order)

    bs_dim = _gp_default_k(call, d)
    if bs_dim < d + 2:
        bs_dim = d + 2
        warnings.warn("basis dimension reset to minimum possible", stacklevel=2)
    null_space_dim = 1 if stationary else d + 1
    k = bs_dim - null_space_dim
    if k < nk:
        lam, UZ = _tp_rlanczos(E, k, -1, tol=float(np.finfo(float).eps) ** 0.5)
        D = np.diag(np.concatenate([lam, np.zeros(null_space_dim)]))
    else:
        D = np.zeros((bs_dim, bs_dim))
        D[:k, :k] = E
        UZ = np.eye(k)

    X = _gp_predict(x, shift, knt_c, defn, UZ)

    raw = _GPRawBasis(
        term=list(term),
        shift=shift,
        xu_c=knt_c,
        defn=defn,
        UZ=UZ,
        stationary=stationary,
    )
    return _apply_by_and_absorb(
        call,
        data,
        X,
        [D],
        "gp.smooth.spec",
        term,
        raw_basis=raw,
        rank=k,
    )


# ---- tp (thin-plate regression spline, Wood 2003) --------------------------
#
# Translated from mgcv/src/tprs.c (tprs_setup + eta_const + fast_eta + QT +
# HQmult). Outline:
#   1. Shift each covariate by its mean (`shift` = mean(x)).
#   2. Collapse duplicate rows: Xu = unique rows of (n × d) input.
#   3. Build E: E_ij = η(||Xu_i - Xu_j||) where η has closed form from mgcv.
#   4. Build T: polynomial basis of null space (1, x, x^2, ..., x^(m-1) in 1D;
#      generalized multivariate in higher d).
#   5. The k eigenpairs of E of largest magnitude, positive first and
#      negative last, from mgcv's Lanczos (`_tp_rlanczos`, mat.c Rlanczos).
#   6. TU = T' U (M × k). QT-factorize TU via Householder reflections.
#   7. Build X1 = U @ diag(v) @ Q, pad polynomial part with T.
#   8. Build UZ: first nu rows = U @ Q for radial cols, last M rows = identity
#      for polynomial cols.
#   9. Build S = Q' @ diag(v) @ Q (zero out polynomial part).
#   10. Rescale each X column so its RMS = 1 (equiv. to col-norm² = n),
#       apply the same scaling to UZ and S.
# The Lanczos port reproduces mgcv's Ritz vectors bit for bit, so each
# column's sign is mgcv's.


def _tp_eta_const(m: int, d: int) -> float:
    """`eta_const` from mgcv/src/tprs.c — the irrelevant constant for TPS basis."""
    pi = math.pi
    Ghalf = math.sqrt(pi)
    d2 = d // 2
    m2 = 2 * m
    if m2 <= d:
        raise ValueError("need 2m > d for thin-plate spline")
    if d % 2 == 0:
        f = 1.0 if (m + 1 + d2) % 2 == 0 else -1.0
        for _ in range(m2 - 1):
            f /= 2.0
        for _ in range(d2):
            f /= pi
        for i in range(2, m):
            f /= i
        for i in range(2, m - d2 + 1):
            f /= i
    else:
        f = Ghalf
        kk = m - (d - 1) // 2
        for i in range(kk):
            f /= -0.5 - i
        for _ in range(m):
            f /= 4.0
        for _ in range(d2):
            f /= pi
        f /= Ghalf
        for i in range(2, m):
            f /= i
    return f


def _tp_fast_eta(m: int, d: int, rsq: float, f0: float) -> float:
    """`fast_eta` from mgcv/src/tprs.c. `rsq` is distance SQUARED."""
    if rsq <= 0.0:
        return 0.0
    d2 = d // 2
    f = f0
    if d % 2 == 0:
        f *= math.log(rsq) * 0.5
        for _ in range(m - d2):
            f *= rsq
    else:
        for _ in range(m - d2 - 1):
            f *= rsq
        f *= math.sqrt(rsq)
    return f


def _tp_fast_eta_vec(m: int, d: int, rsq: np.ndarray, f0: float) -> np.ndarray:
    """Broadcasted `_tp_fast_eta`. Replicates the scalar form's iterated-
    multiplication order so the output matches bit-for-bit on shared ops
    (sign of Ritz vectors inside _tp_rlanczos is sensitive to any drift).
    """
    rsq = np.asarray(rsq, dtype=float)
    d2 = d // 2
    if d % 2 == 0:
        out = np.zeros_like(rsq)
        mask = rsq > 0.0
        if not np.any(mask):
            return out
        r = rsq[mask]
        f = np.log(r) * 0.5
        f *= f0
        for _ in range(m - d2):
            f *= r
        out[mask] = f
        return out
    f = np.full_like(rsq, f0)
    for _ in range(m - d2 - 1):
        f *= rsq
    f *= np.sqrt(rsq)
    return f


def _tp_null_space_dim(d: int, m: int) -> int:
    """Dim of penalty null space = C(m+d-1, d)."""
    if 2 * m <= d:
        m = 1
        while 2 * m < d + 2:
            m += 1
    M = 1
    for i in range(d):
        M *= d + m - 1 - i
    for i in range(2, d + 1):
        M //= i
    return M


def _tp_default_m(d: int) -> int:
    """Default wiggliness penalty order m for d-dim tp. mgcv uses m s.t.
    2m > d+1 — for d=1 that's m=2, d=2 it's m=2, d=3 it's m=3, etc."""
    m = 1
    while 2 * m < d + 2:
        m += 1
    return m


def _tp_order_m(call: Call, d: int) -> int:
    """Resolve `m=` kwarg for s(): integer → used directly (if 2m>d); else default.
    mgcv's rule: if 2m ≤ d, bump m up to smallest value with 2m > d+1.
    Also accepts `m=c(m, ...)` and takes the first entry.
    """
    m_src = call.kwargs.get("m")
    if isinstance(m_src, Literal) and m_src.kind == "num":
        m = int(m_src.value)
        if 2 * m <= d:
            return _tp_default_m(d)
        return m
    if isinstance(m_src, Call) and m_src.fn == "c" and m_src.args:
        first = m_src.args[0]
        if isinstance(first, Literal) and first.kind == "num":
            m = int(first.value)
            if 2 * m <= d:
                return _tp_default_m(d)
            return m
    return _tp_default_m(d)


def _tp_drop_null(call: Call) -> bool:
    """Detect `m=c(m, 0)` shrinkage — drop.null = M flag."""
    m_src = call.kwargs.get("m")
    if isinstance(m_src, Call) and m_src.fn == "c" and len(m_src.args) >= 2:
        second = m_src.args[1]
        if (
            isinstance(second, Literal)
            and second.kind == "num"
            and float(second.value) == 0.0
        ):
            return True
    return False


def _tp_gen_poly_powers(M: int, m: int, d: int) -> np.ndarray:
    """`gen_tps_poly_powers` — sequence of M polynomial exponent tuples
    (each of length d, sum < m) spanning the null space."""
    out = np.zeros((M, d), dtype=int)
    idx = [0] * d
    for i in range(M):
        out[i, :] = idx
        s = sum(idx)
        if s < m - 1:
            idx[0] += 1
        else:
            s -= idx[0]
            idx[0] = 0
            for j in range(1, d):
                idx[j] += 1
                s += 1
                if s == m:
                    s -= idx[j]
                    idx[j] = 0
                else:
                    break
    return out


def _tp_T(X: np.ndarray, m: int, d: int) -> np.ndarray:
    """`tpsT` — the polynomial null-space basis evaluated row-wise on X (n × d)."""
    M = _tp_null_space_dim(d, m)
    pi_pow = _tp_gen_poly_powers(M, m, d)
    n = X.shape[0]
    T = np.ones((n, M), dtype=float)
    # tpsT (tprs.c:155-156): x=1; for(k) for(z<pin[j,k]) x*=X[i,k]; — repeated
    # multiply into one accumulator, NOT `X**pk` (numpy's pow reassociates at
    # powers ≥4, diverging from mgcv even on x86). Vectorised over rows.
    for j in range(M):
        for k in range(d):
            for _ in range(int(pi_pow[j, k])):
                T[:, j] *= X[:, k]
    return T


def _tp_col_sumsq(X: np.ndarray) -> np.ndarray:
    """Column sums of squares as tprs.c:494 accumulates them: down the rows
    in order, `w += x*x` fused on arm64."""
    X = np.ascontiguousarray(X, dtype=float)
    if _tp_col_sumsq_rs is not None:
        return np.asarray(_tp_col_sumsq_rs(X))
    w = np.zeros(X.shape[1])
    for j in range(X.shape[0]):
        w = _rfma_vec(X[j], X[j], w)
    return w


def _tp_E(Xu: np.ndarray, m: int, d: int) -> np.ndarray:
    """`tpsE` — full η matrix on unique rows Xu (nu × d)."""
    nu = Xu.shape[0]
    eta0 = _tp_eta_const(m, d)
    if nu == 0:
        return np.zeros((0, 0))
    if _tp_eval_E_rs is not None:
        return _tp_eval_E_rs(np.ascontiguousarray(Xu), int(m), int(d), float(eta0))
    # Squared distances by the SAME sequential accumulate as tpsE (tprs.c:91-94):
    # `r=0; for(k) { x=Xu_i,k - Xu_j,k; r += x*x; }` → `fma(x,x,r)` on arm64. The
    # per-arch `_rfma_vec` fold mirrors that (NOT `(diff*diff).sum()`, whose
    # pairwise reduction drops the fused rounding and drifts ~1 ULP for d ≥ 2,
    # which rotates Ritz vectors inside near-degenerate eigenspaces). Fallback
    # path only — the rust `tp_eval_E` is primary; slow frompyfunc fma on arm64.
    diff = Xu[:, None, :] - Xu[None, :, :]
    rsq = np.zeros(diff.shape[:-1])
    for k in range(d):
        zk = diff[..., k]
        rsq = _rfma_vec(zk, zk, rsq)
    return _tp_fast_eta_vec(m, d, rsq, eta0)


def _tp_eval_X_raw(
    x_c: np.ndarray,
    Xu: np.ndarray,
    m: int,
    d: int,
    UZ: np.ndarray,
    eta0: float,
    *,
    _chunk_elems: int = 1 << 22,
) -> np.ndarray:
    """Build the (n, k) tp design block ``[η(‖x_i−Xu_j‖) | T(x_i)] @ UZ`` for
    mgcv's kernel-eval path (knots ≠ data; `XBuild`, tprs.c:560).
    """
    n = x_c.shape[0]
    nu = Xu.shape[0]
    M = UZ.shape[0] - nu
    if _tp_eval_x_rs is not None:
        pp = np.ascontiguousarray(_tp_gen_poly_powers(M, m, d).astype(np.int64))
        return np.asarray(
            _tp_eval_x_rs(
                np.ascontiguousarray(x_c),
                np.ascontiguousarray(Xu),
                int(m),
                int(d),
                float(eta0),
                pp,
                np.ascontiguousarray(UZ, dtype=float),
            )
        )
    if _tp_eval_b_rs is not None:
        pp = np.ascontiguousarray(_tp_gen_poly_powers(M, m, d).astype(np.int64))
        b = _tp_eval_b_rs(
            np.ascontiguousarray(x_c),
            np.ascontiguousarray(Xu),
            int(m),
            int(d),
            float(eta0),
            pp,
        )
        return _tp_uz_rows(b, UZ)
    E = np.empty((n, nu))
    chunk = max(1, _chunk_elems // max(nu, 1))
    Xu0 = np.ascontiguousarray(Xu[:, 0]) if d == 1 else None
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        xs = x_c[s:e]
        if d == 1:
            diff = xs[:, 0][:, None] - Xu0[None, :]  # (c, nu)
            rsq = diff * diff  # fma(z,z,0) ≡ z*z
        else:
            # XBuild distance (tprs.c:591): r=0; for(k) {z=…; r += z*z;} →
            # fma(z,z,r) on arm64. Sequential `_rfma_vec` fold (not the pairwise
            # `(diff*diff).sum()`) to stay 0-ulp to the rust `tp_eval_b` build.
            diff = xs[:, None, :] - Xu[None, :, :]  # (c, nu, d)
            rsq = np.zeros(diff.shape[:-1])
            for k in range(d):
                zk = diff[..., k]
                rsq = _rfma_vec(zk, zk, rsq)
        E[s:e] = _tp_fast_eta_vec(m, d, rsq, eta0)
    return _tp_uz_rows(np.hstack([E, _tp_T(x_c, m, d)]), UZ)


def _tp_uz_rows(B: np.ndarray, UZ: np.ndarray) -> np.ndarray:
    """``(UZ)'b`` for every row ``b`` of ``B``: one BLAS ``dgemv('T')`` per
    row, as tprs.c issues it in ``tprs_setup`` and ``predict_tprs``. A single
    ``B @ UZ`` (``dgemm``) rounds differently from those row calls."""
    B = np.ascontiguousarray(B, dtype=float)
    UZ = np.asarray(UZ, dtype=float)
    if _tp_uz_rows_rs is not None:
        return np.asarray(_tp_uz_rows_rs(B, np.ascontiguousarray(UZ)))
    from ._rblas import dgemv

    out = np.empty((B.shape[0], UZ.shape[1]))
    if UZ.shape[1] == 0:
        return out
    UZF = np.asfortranarray(UZ)
    for i in range(B.shape[0]):
        out[i] = dgemv(1.0, UZF, B[i], trans=1)
    return out


def _tp_qt(A_in: np.ndarray, full_q: bool = False) -> np.ndarray:
    """mgcv matrix.c ``QT(Q, A, fullQ)``: Householder factorization
    ``A Q = [0, T]`` of the n × m matrix A (n <= m), one reflector per row,
    each rotating row i's first ``m - i`` entries into its last.

    ``full_q=False`` returns the reflector storage (row i is ``u_i =
    p sqrt(g)``, as ``HQmult`` expects); ``full_q=True`` returns the m × m
    ``Q`` formed explicitly, the rows of an identity updated in place by
    each reflector ``(I - g p p')``. The loops keep C's order and the
    arithmetic of mgcv's arm64 build: ``lsq += p[j]*p[j]`` is a fused fold,
    the reflector dot ``x += p[k]*p1[k]`` is ``_mgcv_strict8_dot``, and the
    updates ``p1[k] += -x*p[k]`` are fused.
    """
    A = np.array(A_in, dtype=float, copy=True)
    n, m = A.shape
    Q = np.eye(m) if full_q else np.zeros((n, m))
    for i in range(n):
        cu = m - i
        p = A[i]
        mx = float(np.max(np.abs(p[:cu]))) if cu > 0 else 0.0
        if mx:
            p[:cu] = p[:cu] / mx
        lsq = math.sqrt(_rfma_dot(p[:cu], p[:cu]))
        if p[cu - 1] < 0.0:
            lsq = -lsq
        p[cu - 1] += lsq
        g = 1.0 / (lsq * p[cu - 1]) if lsq else 0.0
        lsq *= mx
        for j in range(i + 1, n):
            p1 = A[j]
            x = _mgcv_strict8_dot(p[:cu], p1[:cu]) * g
            p1[:cu] = _rfma_vec(-x, p[:cu], p1[:cu])
        if full_q:
            for j in range(m):
                p1 = Q[j]
                x = _mgcv_strict8_dot(p[:cu], p1[:cu]) * g
                p1[:cu] = _rfma_vec(-x, p[:cu], p1[:cu])
        else:
            g = math.sqrt(g)
            Q[i, :cu] = p[:cu] * g
            Q[i, cu:] = 0.0
        A[i, cu - 1] = -lsq
        A[i, : cu - 1] = 0.0
    return Q


def _tp_qt_factor(A_in: np.ndarray) -> np.ndarray:
    """``QT(Q, A, fullQ=0)``: the Householder vectors, one per row of A."""
    return _tp_qt(A_in, full_q=False)


def _tp_hqmult_right(
    C_in: np.ndarray, Z: np.ndarray, transposed: bool = False
) -> np.ndarray:
    """mgcv matrix.c ``HQmult(C, Z, p=0, t=transposed)``: ``C Q`` (or
    ``C Q'``) for ``Q = H_0 H_1 ...``, ``H_k = I - u_k u_k'``. Per
    reflector: ``Cu[i] = sum_j C[i][j] u[j]`` with the arithmetic of
    ``_mgcv_strict8_dot`` (the row dot is contiguous, so mgcv's build
    vectorizes it in order), then ``C[i][j] -= Cu[i] u[j]`` fused."""
    C = np.array(C_in, dtype=float, copy=True)
    nhh = Z.shape[0]
    order = range(nhh - 1, -1, -1) if transposed else range(nhh)
    L = C.shape[1]
    nv = L - L % 8 if L >= 8 else 0
    for k in order:
        u = Z[k]
        cu = np.zeros(C.shape[0])
        for j in range(nv):
            cu = cu + C[:, j] * u[j]
        for j in range(nv, L):
            cu = _rfma_vec(C[:, j], u[j], cu)
        C = _rfma_vec(-cu[:, None], u[None, :], C)
    return C


def _tp_hqmult_left_transposed(C_in: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """mgcv matrix.c ``HQmult(C, Z, p=1, t=1)``: ``Q' C`` for ``Q = H_0 H_1
    ...``. Per reflector: ``Cu[i] = sum_j C[j][i] u[j]`` as an in-order
    fused fold over the rows j (a strided loop mgcv's build leaves scalar),
    then ``C[i][j] -= Cu[j] u[i]`` fused."""
    C = np.array(C_in, dtype=float, copy=True)
    nhh = Z.shape[0]
    for k in range(nhh):
        u = Z[k]
        cu = np.zeros(C.shape[1])
        for j in range(C.shape[0]):
            cu = _rfma_vec(C[j, :], u[j], cu)
        C = _rfma_vec(-u[:, None], cu[None, :], C)
    return C


def _tp_matmult_tA(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """mgcv matrix.c ``matmult(C, A, B, tA=1, tB=0)``, ``C = A'B``: C is
    zeroed, then for each row k of A (in order) ``C[i][:] += A[k][i] B[k][:]``
    fused, so every entry is an in-order fused sum over k."""
    if _tp_matmult_ta_rs is not None:
        return np.asarray(
            _tp_matmult_ta_rs(np.asarray(A, dtype=float), np.asarray(B, dtype=float))
        )
    C = np.zeros((A.shape[1], B.shape[1]))
    for k in range(A.shape[0]):
        C = _rfma_vec(A[k][:, None], B[k][None, :], C)
    return C


def _tp_default_k(call: Call, d: int, m: int) -> int:
    """k = bs.dim: user-supplied `k=` kwarg, else mgcv's default (M + 8 for
    d=1, M + 27 for d=2, M + 100 for d=3; only d=1,2,3 relevant here).
    M here is computed from the resolved m (not the default m).
    """
    ksrc = call.kwargs.get("k")
    if isinstance(ksrc, Literal) and ksrc.kind == "num":
        return int(ksrc.value)
    M = _tp_null_space_dim(d, m)
    default = (8, 27, 100)[min(d, 3) - 1]
    return M + default


def _tp_is_fixed(call: Call) -> bool:
    fx = call.kwargs.get("fx")
    if isinstance(fx, Name) and fx.ident in ("TRUE", "T"):
        return True
    if isinstance(fx, Literal):
        if fx.kind == "bool" and fx.value:
            return True
        if fx.kind == "num" and fx.value:
            return True
    return False


def _mgcv_trisymeig(d: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mgcv's ``mgcv_trisymeig`` (mat.c:3579) with vectors, descending: the
    eigenpairs of the symmetric tridiagonal matrix with diagonal ``d`` and
    off-diagonal ``g``, from LAPACK ``dstedc('I')`` with the order reversed.

    The solve is the port of R's bundled LAPACK ``dstedc``, in Rust when the
    extension is present and otherwise its Python twin; both reproduce R's
    bit for bit.
    """
    d = np.ascontiguousarray(d, dtype=float)
    g = np.ascontiguousarray(g, dtype=float)
    w, zt, _info = (_r_dstedc_rs or _rlapack.r_dstedc)(d, g)
    V = zt.T
    return w[::-1].copy(), V[:, ::-1].copy()


def _tp_rlanczos(
    A: np.ndarray,
    m: int,
    lm: int,
    tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Port of mgcv/src/mat.c::Rlanczos (symmetric Lanczos with full
    reorthogonalization): the ``m`` largest and ``lm`` smallest eigenpairs
    of ``A``. ``lm < 0`` asks for the ``m`` eigenvalues of largest
    magnitude, positive first and negative last — tprs.c:408's
    ``minus = -1`` call, with ``tol = DBL_EPSILON^0.7``.

    The BLAS calls are mgcv's: ``dsymv`` (upper triangle) for ``z = A q_j``
    and ``ddot``/``daxpy`` for the two modified Gram-Schmidt passes, issued
    in the same order through scipy's BLAS (the library R links on this
    platform). The plain C loops — the start-vector norm, ``a_j = q_j'z``,
    ``b_j = ||z||``, the three-term update and the Ritz sums — run in index
    order with the contraction clang applies on arm64: ``z - a_j q_j`` and
    ``z - (a_j q_j + b_{j-1} q_{j-1})`` become ``fmsub`` and
    ``fsub(z, fmadd(a_j, q_j, b_{j-1} q_{j-1}))``. These bits decide the
    Lanczos tridiagonal, hence the iteration count and the sign of each
    Ritz vector, which is the sign of a ``tp`` basis column.

    Each convergence check solves the tridiagonal with ``mgcv_trisymeig``
    (mat.c:3579): R's LAPACK ``dstedc('I')``, eigenpairs in descending order
    (:func:`_mgcv_trisymeig`).
    """
    if tol is None:
        tol = float(np.finfo(float).eps) ** 0.7
    if _tp_rlanczos_rs is not None and A.shape[0] > 0:
        D_rs, U_rs = _tp_rlanczos_rs(
            np.ascontiguousarray(A, dtype=float), int(m), int(lm), float(tol)
        )
        return np.asarray(D_rs), np.asarray(U_rs)
    from ._rblas import daxpy, ddot, dsymv

    n = A.shape[0]
    eps_stop = tol

    biggest = False
    if lm < 0:
        biggest = True
        lm = 0

    f_check = (m + lm) // 2
    f_check = max(f_check, 10)
    kk = n // 10
    kk = max(kk, 1)
    f_check = min(f_check, kk)

    # mat.c's quick generator for a "somewhat randomized" start vector.
    jran, ia, ic, im_mod = 1, 106, 1283, 6075
    q0 = np.empty(n, dtype=float)
    bt = 0.0
    for i in range(n):
        jran = (jran * ia + ic) % im_mod
        xx = jran / im_mod - 0.5
        q0[i] = xx
        bt = _rfma(xx, xx, bt)
    bt = math.sqrt(bt)
    q: list[np.ndarray] = [q0 / bt]

    a = np.zeros(n)
    b = np.zeros(n)
    err = np.full(n, 1e300)
    At = A.T  # A is symmetric; the transpose is the Fortran-ordered view dsymv reads

    d: np.ndarray | None = None
    v: np.ndarray | None = None

    j = 0
    while j < n:
        z = dsymv(1.0, At, q[j], lower=0)
        xx = _rfma_dot(q[j], z)
        a[j] = xx
        if j == 0:
            z = _rfma_vec(-xx, q[j], z)
        else:
            yy = b[j - 1]
            z = z - _rfma_vec(xx, q[j], yy * q[j - 1])
            for _rep in range(2):
                for i in range(j + 1):
                    xx = -ddot(z, q[i])
                    z = daxpy(q[i], z, a=xx)
        b[j] = math.sqrt(_rfma_dot(z, z))
        if j < n - 1:
            q.append(z / b[j])

        if ((j >= m + lm) and (j % f_check == 0)) or (j == n - 1):
            d, v = _mgcv_trisymeig(a[: j + 1], b[:j])

            normTj = abs(d[0])
            normTj = max(normTj, abs(d[j]))
            for k in range(j + 1):
                err[k] = abs(b[j] * v[j, k])

            if j >= m + lm:
                max_err = normTj * eps_stop
                if biggest:
                    pi = 0
                    ni = 0
                    converged = True
                    while pi + ni < m:
                        if abs(d[pi]) >= abs(d[j - ni]):
                            if err[pi] > max_err:
                                converged = False
                                break
                            pi += 1
                        else:
                            if err[ni] > max_err:
                                converged = False
                                break
                            ni += 1
                    if converged:
                        m = pi
                        lm = ni
                        j += 1
                        break
                else:
                    ok = True
                    for i_chk in range(m):
                        if err[i_chk] > max_err:
                            ok = False
                    for i_chk in range(j, j - lm, -1):
                        if err[i_chk] > max_err:
                            ok = False
                    if ok:
                        j += 1
                        break
        j += 1

    assert d is not None and v is not None

    D_out = np.empty(m + lm)
    U_out = np.zeros((n, m + lm))
    for k_idx in range(m + lm):
        col = k_idx if k_idx < m else j - (lm + m - k_idx)
        D_out[k_idx] = d[col]
        u = np.zeros(n)
        for el in range(j):
            u = _rfma_vec(q[el], v[el, col], u)
        U_out[:, k_idx] = u
    return D_out, U_out


# ---- R RNG (knot subsampling parity) ----------------------------------------
#
# mgcv's tp/ds/sos constructors take a *seeded random* subsample of
# max.knots=2000 knots whenever a smooth has more than 2000 unique
# covariate locations (smooth.r:1286/3031/3239, via temp.seed(seed=1),
# misc.r:840 — i.e. RNGkind("Mersenne-Twister", sample.kind="Rejection")
# + set.seed(1) + sample(1:nu, 2000)). Matching mgcv's bases at large n
# therefore requires R's RNG bit-for-bit — the port lives in
# ``hea.R.rng.RMersenneTwister``. The shim below keeps this module's
# historical ``_RUnif`` entry point; it imports lazily because
# ``hea.R``'s __init__ pulls in modules that import this one.


def _RUnif(seed: int):
    """R's RNG after ``set.seed(seed)`` — see :class:`hea.R.rng.RMersenneTwister`."""
    from .R.rng import RMersenneTwister

    return RMersenneTwister(seed)


def _mgcv_ordered_unique(xm: np.ndarray) -> np.ndarray:
    """mgcv ``uniquecombs(x, ordered = TRUE)`` (smooth.r:156-236) of an (n
    x d) numeric matrix: its unique rows in R's order
    (:func:`hea._uniquecombs._uniquecombs`). The knots it yields, and the
    seeded subsample that indexes into them, follow that order."""
    xm = np.asarray(xm, dtype=float)
    names = [str(j) for j in range(xm.shape[1])]
    xu, _ = _uniquecombs({nm: xm[:, j] for j, nm in enumerate(names)}, names)
    return np.column_stack([xu[nm] for nm in names])


def _xt_max_knots_seed(call: Call) -> tuple[int, int]:
    """tp/ds/sos ``xt=list(max.knots=, seed=)`` — the large-n knot-
    subsample controls (smooth.r:1286-1302 tp, :3239-3266 ds,
    :3031-3050 sos). Defaults (2000, 1), mgcv's. ``sumConv`` is
    ExtractData's (:func:`_smooth_sum_conv`); any other ``xt`` entry is an
    error here — no other xt semantics are ported for these bases (never
    silent)."""
    node = call.kwargs.get("xt")
    mk, seed = 2000, 1
    if node is None or (isinstance(node, Name) and node.ident == "NULL"):
        return mk, seed
    if not (isinstance(node, Call) and node.fn == "list"):
        raise ValueError(
            f"xt= for {call.fn}() must be list(max.knots=, seed=); "
            f"got {_deparse(node)!r}"
        )

    def _int(nd, what):
        if isinstance(nd, Literal) and nd.kind == "num":
            return int(nd.value)
        raise ValueError(f"xt ${what} must be a number; got {_deparse(nd)!r}")

    for key, v in node.kwargs.items():
        if key == "max.knots":
            mk = _int(v, "max.knots")
        elif key == "seed":
            seed = _int(v, "seed")
        elif key != "sumConv":
            raise ValueError(
                f"unsupported xt entry {key!r} for {call.fn}() "
                "(ported: max.knots, seed, sumConv)"
            )
    if node.args:
        raise ValueError("xt=list(...) entries must be named (max.knots=, seed=)")
    return mk, seed


def _mgcv_knot_subsample(
    xm: np.ndarray, max_knots: int, seed: int = 1
) -> np.ndarray | None:
    """The shared large-n knot rule of mgcv's tp/ds/sos constructors:
    when n > max.knots *and* the unique locations nu > max.knots, return
    the seeded 2000-row subsample of the ordered unique locations (in
    sampled order, like ``xu[ind,]``); otherwise None (caller keeps its
    existing knot choice)."""
    n = xm.shape[0]
    if n <= max_knots:
        return None
    xu = _mgcv_ordered_unique(xm)
    nu = xu.shape[0]
    if nu <= max_knots:
        return None
    ind = _RUnif(seed).sample_int(nu, max_knots)
    return xu[ind]


def _tp_raw(
    call: Call,
    data: pl.DataFrame,
    term: list[str],
    knots: Mapping | None = None,
) -> tuple[np.ndarray, list[np.ndarray], int, int, int, dict]:
    """Bare `smooth.construct.tp.smooth.spec` output: no scale.penalty,
    no absorb.cons, no drop_null. Returns `(X_raw, S_list, M, k, rank, state)`
    where `rank = k - M` and ``state`` carries the predict-time replay
    fields (``shift``, ``Xu``, ``m``, ``d``, ``UZ``, ``w``). ``knots`` is
    ``gam(knots=)``, keyed by covariate.
    """
    d = len(term)
    x_full = np.column_stack([data[v].to_numpy().astype(float) for v in term])
    shift = np.array([r_mean(x_full[:, i]) for i in range(d)])
    x_c = x_full - shift
    n = x_c.shape[0]

    # supplied knots, shifted like the covariates (smooth.r:1268-1282); a
    # covariate without any contributes ``NULL - shift``, a zero-length
    # vector, so its count differs from the others'
    knt = None
    nk = 0
    if knots is not None:
        cols = []
        for i, v in enumerate(term):
            kv = knots.get(v)
            dum = (
                np.empty(0)
                if kv is None
                else np.asarray(kv, dtype=float).ravel() - shift[i]
            )
            if i > 0 and nk != dum.size:
                raise ValueError(
                    "components of knots relating to a single smooth must be "
                    "of same length"
                )
            nk = dum.size
            cols.append(dum)
        if nk > n:
            nk = 0
            warnings.warn(
                "more knots than data in a tp term: knots ignored.", stacklevel=2
            )
        elif nk:
            knt = np.column_stack(cols)

    m = _tp_order_m(call, d)
    M = _tp_null_space_dim(d, m)
    k = _tp_default_k(call, d, m)
    if k < M + 1:
        k = M + 1
        warnings.warn(
            "basis dimension, k, increased to minimum possible\n", stacklevel=2
        )

    # with no knots supplied, more than max.knots unique locations make the
    # knots a seeded subsample of the ordered unique rows
    # (smooth.r:1286-1302)
    mk_tp, seed_tp = _xt_max_knots_seed(call)
    if nk == 0:
        knt = _mgcv_knot_subsample(x_c, mk_tp, seed=seed_tp)
        nk = 0 if knt is None else knt.shape[0]
    # tprs_setup (tprs.c:350-357): fewer knots than k count as none and the
    # covariates serve, their rows indexing Xu; otherwise Xu is the knots,
    # Xd_strip's msort leaving them in lexicographic row order, and the
    # model matrix is the basis evaluated at the data (tprs.c:432)
    if nk >= k:
        Xu = np.unique(knt, axis=0)
        yxindex = None
    else:
        Xu, yxindex = np.unique(x_c, axis=0, return_inverse=True)
    nu = Xu.shape[0]
    if nu < k:
        raise ValueError(
            "A term has fewer unique covariate combinations than specified "
            "maximum degrees of freedom"
        )

    E = _tp_E(Xu, m, d)
    T_mat = _tp_T(Xu, m, d)

    pure_knot = nu == k

    if pure_knot:
        # tprs.c:390-397: UZ is QT's explicit Q for T', Z its reflectors.
        Q_full = _tp_qt(T_mat.T, full_q=True)
        Z_hh = _tp_qt(T_mat.T, full_q=False)

        UZ = np.zeros((nu + M, k))
        UZ[:nu, : k - M] = Q_full[:, : k - M]
        for i in range(M):
            UZ[(nu + M) - i - 1, k - i - 1] = 1.0

        eta0 = _tp_eta_const(m, d)
        X_raw = _tp_eval_X_raw(x_c, Xu, m, d, UZ, eta0)

        if _tp_is_fixed(call):
            S_list: list[np.ndarray] = []
        else:
            S = np.zeros((k, k))
            S[:nu, :nu] = E
            S = _tp_hqmult_right(S, Z_hh, transposed=False)
            S = _tp_hqmult_left_transposed(S, Z_hh)
            S[-M:, :] = 0.0
            S[:, -M:] = 0.0
            S_list = [S]
    else:
        v_k, U = _tp_rlanczos(E, k, -1)

        TU = _tp_matmult_tA(T_mat, U)
        Z_hh = _tp_qt_factor(TU)

        UZ = np.zeros((nu + M, k))
        UZ[:nu, :] = U
        UZ[:nu, :] = _tp_hqmult_right(UZ[:nu, :], Z_hh, transposed=False)
        UZ[:nu, k - M :] = 0.0
        for i in range(M):
            UZ[(nu + M) - i - 1, k - i - 1] = 1.0

        if yxindex is not None:
            X1 = U * v_k  # col-wise scaling
            X1 = _tp_hqmult_right(X1, Z_hh, transposed=False)
            X1[:, k - M :] = 0.0
            X1[:, k - M : k - M + M] = T_mat
            X_raw = X1[yxindex, :]
        else:
            eta0 = _tp_eta_const(m, d)
            X_raw = _tp_eval_X_raw(x_c, Xu, m, d, UZ, eta0)

        if _tp_is_fixed(call):
            S_list: list[np.ndarray] = []
        else:
            S = np.diag(v_k).astype(float)
            S = _tp_hqmult_right(S, Z_hh, transposed=False)
            S = _tp_hqmult_left_transposed(S, Z_hh)
            S[-M:, :] = 0.0
            S[:, -M:] = 0.0
            S_list = [S]

    # tprs.c:493-498 rescales column i to unit rms: `w += X[j][i]*X[j][i]` in
    # row order (fused on arm64), then row i and column i of S are divided by
    # w_i as i runs, so S[a][b] is divided by w_min(a,b) first. R then
    # symmetrises the returned S, `(S + t(S))/2`.
    w = np.sqrt(_tp_col_sumsq(X_raw) / n)
    w = np.where(w == 0, 1.0, w)
    X_raw = X_raw / w
    if S_list:
        idx = np.arange(k)
        lo = np.minimum.outer(idx, idx)
        hi = np.maximum.outer(idx, idx)
        S_list = [(S / w[lo]) / w[hi] for S in S_list]
        S_list = [(S + S.T) / 2.0 for S in S_list]

    state = {"shift": shift, "Xu": Xu, "m": m, "d": d, "UZ": UZ, "w": w, "M": M, "k": k}
    return X_raw, S_list, M, k, k - M, state


def _build_tp_smooth(
    call: Call, data: pl.DataFrame, knots: Mapping | None = None
) -> list[SmoothBlock]:
    """Build thin-plate regression spline (`bs="tp"`, the default) block."""
    term = _smooth_term_vars(call)
    X_raw, S_list, M, k, rank, state = _tp_raw(call, data, term, knots=knots)

    if _tp_drop_null(call):
        keep = k - M
        full_raw = _TPRawBasis(
            term=list(term),
            shift=state["shift"],
            Xu=state["Xu"],
            m=state["m"],
            d=state["d"],
            M=M,
            k=k,
            UZ=state["UZ"],
            w=state["w"],
        )
        X_raw = X_raw[:, :keep]
        col_means = r_colsums(X_raw, mean=True)
        X_raw = X_raw - col_means[None, :]
        S_list = [S[:keep, :keep] for S in S_list]
        S_list = [(S + S.T) / 2.0 for S in S_list]
        raw = _TPDropNullRawBasis(inner=full_raw, keep=keep, col_means=col_means)
        # the null space dropped and the columns centred, the constructor
        # sets no constraint (smooth.r:1363-1380)
        return _apply_by_and_absorb(
            call,
            data,
            X_raw,
            S_list,
            "tprs.smooth",
            term,
            raw_basis=raw,
            con=_NO_CON,
            rank=rank,
        )

    raw = _TPRawBasis(
        term=list(term),
        shift=state["shift"],
        Xu=state["Xu"],
        m=state["m"],
        d=state["d"],
        M=M,
        k=k,
        UZ=state["UZ"],
        w=state["w"],
    )
    return _apply_by_and_absorb(
        call,
        data,
        X_raw,
        S_list,
        "tprs.smooth",
        term,
        raw_basis=raw,
        rank=rank,
    )


def _build_ts_smooth(
    call: Call, data: pl.DataFrame, knots: Mapping | None = None
) -> list[SmoothBlock]:
    """`bs="ts"` — thin-plate spline with shrinkage (mgcv smooth.construct.ts:
    tp + ``shrink=0.1`` on the M-dim polynomial null space)."""
    term = _smooth_term_vars(call)
    X_raw, S_list, M, k, _rank, state = _tp_raw(call, data, term, knots=knots)
    if S_list:  # the shrinkage sits inside tp's ``!object$fixed`` (smooth.r:1340-1352)
        S_list = [_shrink_null_penalty(S_list[0], null_dim=M, cascade=False)]
    raw = _TPRawBasis(
        term=list(term),
        shift=state["shift"],
        Xu=state["Xu"],
        m=state["m"],
        d=state["d"],
        M=M,
        k=k,
        UZ=state["UZ"],
        w=state["w"],
    )
    # with shrinkage the null space is penalized: rank k (smooth.r:1359-1360)
    return _apply_by_and_absorb(
        call,
        data,
        X_raw,
        S_list,
        "ts.smooth",
        term,
        raw_basis=raw,
        rank=k,
    )


# ---- ds: Duchon spline (generalised thin-plate) -----------------------------
#
# Port of mgcv's smooth.construct.ds.smooth.spec. Isotropic R^d spline whose
# penalty has fractional Sobolev order m+s (``m = c(m, s)``; s=0 ⇒ thin-plate).
# Reuses tp's null-space polynomials (``_tp_gen_poly_powers``) — but NOT tp's
# m-bump, since Duchon's whole point is allowing m+s > d/2 with small m. The
# low-rank reduction (``_lowrank_kernel_reduce``) is shared with sos.


def _lowrank_kernel_reduce(
    K: np.ndarray,
    T: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """mgcv's ds/sos low-rank reduction (smooth.r:3323-3346 / :3069-3090).
    ``K`` (nk,nk) kernel, ``T`` (nk,M) null space, ``k`` target basis dim →
    ``(S (k,k), UZ (nk,k-M), null_dim, rank)``::

        er  <- slanczos(K, k, -1)          # k largest-magnitude eigenpairs
        U1  <- t(t(T) %*% er$vectors); qru <- qr(U1)
        S   <- qr.qty(qru, t(qr.qty(qru, diag(er$values))[-ind,]))[-ind,]
        UZ  <- t(qr.qty(qru, t(er$vectors))[-ind,])

    with ``ind = 1:M``; ``slanczos`` is mgcv's Rlanczos at ``tol = eps^0.5``
    and ``qr``/``qr.qty`` are LINPACK ``dqrdc2``/``dqrsl``. When ``k >=
    nk`` the eigen step is skipped: ``vectors = diag(k)`` and ``K`` is the
    penalty, which only fits together when ``k == nk``.

    The arrays keep their shape when a single penalized column is left
    (``k == M + 1``), where mgcv's ``[-ind, ]`` drops a one-row matrix to a
    vector and R stops: this is R's code with ``drop = FALSE``. ``k <= M``
    leaves no penalized column, and is an error.
    """
    from .R.linalg import dqrdc2

    nk = K.shape[0]
    M = T.shape[1]
    if k <= M:
        raise ValueError(
            f"basis dimension {k} leaves no penalized basis function beside "
            f"the {M}-dimensional null space"
        )
    if k < nk:
        vals, vecs = _tp_rlanczos(K, k, -1, tol=float(np.finfo(float).eps) ** 0.5)
        D = np.diag(vals)
    elif k == nk:
        vecs = np.eye(nk)
        D = np.asarray(K, dtype=float)
    else:
        # mgcv goes on with diag(k) as the vectors, and the penalty's
        # cbind(S, matrix(0, k - M, M)) meets an S of nk - M rows
        raise ValueError("number of rows of matrices must match (see arg 2)")
    U1 = np.ascontiguousarray(r_matprod(np.ascontiguousarray(T.T), vecs).T)  # (k, M)
    qr, qraux, _pv, rank_q = dqrdc2(U1)
    A = _dqrsl_qty_rows(np.ascontiguousarray(D.T), qr, qraux, rank_q).T[M:, :]
    S_core = _dqrsl_qty_rows(A, qr, qraux, rank_q).T[M:, :]
    S = np.zeros((k, k))
    S[: k - M, : k - M] = S_core
    UZ = _dqrsl_qty_rows(vecs, qr, qraux, rank_q)[:, M:]
    return S, UZ, M, k - M


def _duchon_E(
    x: np.ndarray,
    xk: np.ndarray,
    m: int,
    s: float,
    n: int,
) -> np.ndarray:
    """mgcv's ``DuchonE`` (smooth.r:3181): the kernel between the rows of
    ``x`` and ``xk``. ``d`` is ``sqrt(rowSums((x - xk)^2))``, the squares
    summed across columns left to right as ``rowSums`` does; with
    ``k = 2m + 2s - n``, ``E = d^k log(d)`` (0 at ``d == 0``) when ``k`` is
    even and ``d^k`` otherwise, ``^`` being R's (:func:`hea._rpow._rpow`),
    times ``1 - 2((floor(k/2) + 1) %% 2)``."""
    diff = x[:, None, :] - xk[None, :, :]
    sq = diff * diff
    acc = sq[..., 0]
    for j in range(1, sq.shape[-1]):
        acc = acc + sq[..., j]
    d = np.sqrt(acc)
    k = 2 * m + 2 * s - n
    if k % 2 == 0:
        pos = d != 0
        E = d.copy()
        dp = d[pos]
        E[pos] = _rpow(dp, k) * np.log(dp)
    else:
        E = _rpow(d, k)
    sign_e = 1 - 2 * ((math.floor(k / 2) + 1) % 2)
    return E * sign_e


def _duchon_T(X: np.ndarray, m: int, n: int) -> np.ndarray:
    """mgcv's ``DuchonT`` (smooth.r:3164): column ``i`` is the product over
    covariates of ``x[, j]^p[i, j]`` for the ``poly.pow`` exponents, built
    as ``y <- y * x[, j]^p[i, j]`` from ``y = 1`` with R's ``^``."""
    from math import comb

    M = comb(m + n - 1, n)
    pi_pow = _tp_gen_poly_powers(M, m, n)
    T = np.ones((X.shape[0], M), dtype=float)
    for j in range(M):
        y = np.ones(X.shape[0])
        for kk in range(n):
            y = y * _rpow(X[:, kk], float(pi_pow[j, kk]))
        T[:, j] = y
    return T


def _ds_order_ms(call: Call, d: int) -> tuple[int, float]:
    """Resolve ``m = c(m, s)`` for ds (mgcv corrections): m default 2 (≥1); s
    default 0, rounded to ½-integer, clamped to (−d/2, d/2); if m+s ≤ d/2 bump
    s = ½ + d/2 − m for a continuous function."""
    m_src = call.kwargs.get("m")
    vals = _eval_c_vec_floats(m_src) if m_src is not None else None
    m = vals[0] if vals else 2.0
    s = vals[1] if (vals and len(vals) > 1) else 0.0
    m = round(m)
    s = round(s * 2) / 2
    m = max(m, 1)
    if s >= d / 2:
        s = (d - 1) / 2
    if s <= -d / 2:
        s = -(d - 1) / 2
    if m + s <= d / 2:
        s = 0.5 + d / 2 - m
        if s >= d / 2:
            raise ValueError("ds smooth: no suitable s (m[2]); try increasing m[1]")
    return m, float(s)


def _given_k(call: Call) -> int | None:
    """A smooth's ``bs.dim`` as given: ``None`` when absent or negative,
    mgcv's signal for the constructor's default."""
    v = _signed_num(call.kwargs.get("k"))
    return None if v is None or v < 0 else int(v)


def _ds_default_k(call: Call, M: int, d: int) -> int:
    """ds's basis dimension (smooth.r:3313-3320): ``M`` plus 10, 30 or 100
    by dimension when not given, raised to ``M + 1`` with a warning."""
    k = _given_k(call)
    if k is None:
        defk = (10, 30, 100)
        k = M + defk[min(d, 3) - 1]
    if k < M + 1:
        warnings.warn("basis dimension reset to minimum possible", stacklevel=3)
        k = M + 1
    return k


@dataclass(slots=True)
class _DSRawBasis(_RawBasis):
    """`smooth.construct.ds.smooth.spec` — Duchon spline (predict replay)."""

    term: list[str]
    shift: np.ndarray
    knt: np.ndarray  # (nk, d) centered knots
    UZ: np.ndarray  # (nk, k-M)
    m: int
    s: float
    d: int

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        x = np.column_stack([data[v].to_numpy().astype(float) for v in self.term])
        return _ds_predict(x - self.shift, self.knt, self.UZ, self.m, self.s, self.d)


def _ds_predict(
    x_c: np.ndarray,
    knt: np.ndarray,
    UZ: np.ndarray,
    m: int,
    s: float,
    d: int,
) -> np.ndarray:
    """``Predict.matrix.duchon.spline`` (smooth.r:3361) on centred data:
    ``cbind(DuchonE(x, knt) %*% UZ, DuchonT(x))``, built in blocks of ``nk``
    rows (then the remainder) when there are more rows than knots, each
    product R's ``%*%`` on its block as mgcv issues it."""
    n = x_c.shape[0]
    nk = knt.shape[0]

    def block(xb: np.ndarray) -> np.ndarray:
        Eb = _duchon_E(xb, knt, m, s, d)
        return np.hstack([r_matprod(Eb, UZ), _duchon_T(xb, m, d)])

    if n > nk:
        n_chunk = n // nk
        parts = [block(x_c[i * nk : (i + 1) * nk]) for i in range(n_chunk)]
        if n > n_chunk * nk:
            parts.append(block(x_c[n_chunk * nk :]))
        return np.vstack(parts)
    return block(x_c)


def _ds_raw(
    call: Call,
    data: pl.DataFrame,
    term: list[str],
    knots: dict | None = None,
) -> tuple[np.ndarray, list[np.ndarray], _DSRawBasis, int]:
    from math import comb

    d = len(term)
    x = np.column_stack([data[t].to_numpy().astype(float) for t in term])
    # knots: explicit locations only if every covariate is keyed, and no
    # more of them than data (smooth.r:3220-3237)
    kdict = knots or {}
    kcols = [kdict.get(t) for t in term]
    knt = None
    if all(kc is not None for kc in kcols):
        arrs = [np.asarray(kc, dtype=float).ravel() for kc in kcols]
        if len({a.size for a in arrs}) != 1:
            raise ValueError(
                "components of knots relating to a single smooth must be of same length"
            )
        knt = np.column_stack(arrs)
        if knt.shape[0] > x.shape[0]:
            warnings.warn(
                "more knots than data in a ds term: knots ignored.", stacklevel=2
            )
            knt = None
    # the unique locations in uniquecombs order, checked against a given k,
    # and the knots when none are given: all of them, or above max.knots
    # the seeded subsample (smooth.r:3239-3266); the Lanczos reduction's
    # basis depends on the knots' order
    xu = _mgcv_ordered_unique(x)
    k_user = _given_k(call)
    if k_user is not None and xu.shape[0] < k_user:
        raise ValueError(
            "A term has fewer unique covariate combinations than specified "
            "maximum degrees of freedom"
        )
    if knt is None:
        mk_ds, seed_ds = _xt_max_knots_seed(call)
        nu = xu.shape[0]
        if x.shape[0] > mk_ds and nu > mk_ds:
            knt = xu[_RUnif(seed_ds).sample_int(nu, mk_ds)]
        else:
            knt = xu
    m, s = _ds_order_ms(call, d)
    M = comb(m + d - 1, d)
    k = _ds_default_k(call, M, d)
    shift = r_colsums(x, mean=True)  # object$shift <- colMeans(x)
    x_c = x - shift
    knt_c = knt - shift
    E_kk = _duchon_E(knt_c, knt_c, m, s, d)
    T_kk = _duchon_T(knt_c, m, d)
    S, UZ, _null, rank = _lowrank_kernel_reduce(E_kk, T_kk, k)
    X = _ds_predict(x_c, knt_c, UZ, m, s, d)
    raw = _DSRawBasis(term=list(term), shift=shift, knt=knt_c, UZ=UZ, m=m, s=s, d=d)
    return X, [S], raw, rank


def _build_ds_smooth(
    call: Call,
    data: pl.DataFrame,
    knots: dict | None = None,
) -> list[SmoothBlock]:
    """Build a Duchon spline (`bs="ds"`) — mgcv smooth.construct.ds."""
    term = _smooth_term_vars(call)
    X, S_list, raw, rank = _ds_raw(call, data, term, knots=knots)
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "duchon.spline",
        term,
        raw_basis=raw,
        rank=rank,
    )


def _rksos(z: np.ndarray) -> np.ndarray:
    """mgcv's ``rksos`` (misc.c:39) at each ``z = cos(gamma)``, with ``eps``
    the ``.Machine$double.eps`` ``makeR`` passes (smooth.r:2939): the
    reproducing kernel of Wendelberger's spline on the sphere. For ``z <= 0``
    (clamped at -1) ``1 - pi^2/6`` plus the dilogarithm series ``sum xi^k /
    k^2`` at ``xi = z/2 + 1/2``, stopping after the first term below
    ``eps``; else (clamped at 1) ``1 - log(1/2 + z/2) log(1/2 - z/2)``,
    contracted as R's build does, or 1 at ``z = 1``, minus the series at ``xi
    = 1/2 - z/2``, stopping once the running power falls below ``eps``. A
    series runs at most 999 terms. The extension maps the elements on
    separate threads; here they advance a term at a time together, each
    leaving once its own stopping test passes."""
    z = np.asarray(z, dtype=float)
    eps = float(np.finfo(float).eps)
    if _rksos_rs is not None:
        return np.asarray(_rksos_rs(np.ascontiguousarray(z).ravel(), eps)).reshape(
            z.shape
        )
    x = z.ravel()
    out = np.empty(x.size)
    dl1 = math.acos(0.0) * 2
    dl1 = dl1 * dl1 / 6
    lo = x <= 0.0
    xi = x[lo]
    xi = np.where(xi < -1.0, -1.0, xi) / 2 + 0.5
    out[lo] = _rksos_series(np.full(xi.size, 1.0 - dl1), xi, eps, add=True)
    hi = ~lo
    xi = x[hi]
    xi = np.where(xi > 1.0, 1.0, xi)
    rk = np.ones(xi.size)
    part = ~(xi / 2 >= 0.5)
    h = xi[part] / 2
    rk[part] = _rfma_vec(-np.log(0.5 + h), np.log(0.5 - h), 1.0)
    out[hi] = _rksos_series(rk, 0.5 - xi / 2, eps, add=False)
    return out.reshape(z.shape)


def _rksos_series(rk: np.ndarray, xi: np.ndarray, eps: float, add: bool):
    """``rksos``'s loop ``for (k = 1; k < 1000; k++) { xx = xk/(k*k); rk +=
    xx (or -xx); xk *= xi; if (xx < eps) break; }`` (or ``xk < eps``) from
    ``xk = xi``, for all elements at once: an element leaves when its test
    passes, keeping the ``rk`` of that pass."""
    rk = np.array(rk, dtype=float)
    idx = np.arange(rk.size)
    r, xk, xi = rk.copy(), xi.copy(), xi.copy()
    for k in range(1, 1000):
        xx = xk / float(k * k)
        r = r + xx if add else r - xx
        xk = xk * xi
        done = xx < eps if add else xk < eps
        if done.any():
            rk[idx[done]] = r[done]
            keep = ~done
            idx, r, xk, xi = idx[keep], r[keep], xk[keep], xi[keep]
            if idx.size == 0:
                return rk
    rk[idx] = r
    return rk


def _makeR(
    la: np.ndarray,
    lo: np.ndarray,
    lak: np.ndarray,
    lok: np.ndarray,
    m: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mgcv's `makeR`: geodesic reproducing-kernel matrix between points
    (la, lo) and knots (lak, lok) (degrees), plus the null-space bases at each
    (``attr T``/``Tc``). Returns ``(R (n,nk), T_la (n,p), T_lak (nk,p))`` with
    p = 4 for m=−1 (sphere linears) else 1. The trigonometric functions are
    R's (:mod:`hea._rmath1`), as the R code calls them."""
    p180 = np.pi / 180.0
    la_r = np.asarray(la, dtype=float) * p180
    lo_r = np.asarray(lo, dtype=float) * p180
    lak_r = np.asarray(lak, dtype=float) * p180
    lok_r = np.asarray(lok, dtype=float) * p180
    v = r_sin(la_r)[:, None] * r_sin(lak_r)[None, :] + r_cos(la_r)[:, None] * r_cos(
        lak_r
    )[None, :] * r_cos(lo_r[:, None] - lok_r[None, :])
    v = np.clip(v, -1.0, 1.0)
    gamma = r_acos(v)

    def _tcols(lar, lor):
        if m == -1:
            zc = r_sin(lar)
            xc = r_cos(lar) * r_sin(lor)
            yc = r_cos(lar) * r_cos(lor)
            return np.column_stack([np.ones_like(zc), xc, yc, zc])
        return np.ones((len(lar), 1))

    t_la = _tcols(la_r, lo_r)
    t_lak = _tcols(lak_r, lok_r)
    if m == -2:
        zz = 2.0 * r_sin(gamma / 2.0)
        zz = np.maximum(zz, np.finfo(float).tiny * 10)
        return -zz, t_la, t_lak
    if m == -1:
        zz = 2.0 * r_sin(gamma / 2.0)
        zz = np.maximum(zz, np.finfo(float).tiny * 10)
        return zz * zz * np.log(zz) / (8.0 * np.pi), t_la, t_lak
    if m == 0:
        return _rksos(r_cos(gamma)) / (4.0 * np.pi), t_la, t_lak
    zz = 1.0 - r_cos(gamma)
    eps = np.finfo(float).eps * 1e-4
    zz[zz < eps] = eps
    W = zz / 2.0
    C = np.sqrt(W)
    A = np.log(1.0 + 1.0 / C)
    C = C * 2.0
    if m == 1:
        q = 2.0 * A * W - C + 1.0
        R = (q - 0.5) / (2.0 * np.pi)
    elif m == 2:
        W2 = W * W
        q = A * (6.0 * W2 - 2.0 * W) - 3.0 * C * W + 3.0 * W + 0.5
        R = (q / 2.0 - 1.0 / 6.0) / (2.0 * np.pi)
    elif m == 3:
        W2 = W * W
        W3 = W2 * W
        q = (
            A * (60.0 * W3 - 36.0 * W2)
            + 30.0 * W2
            + C * (8.0 * W - 30.0 * W2)
            - 3.0 * W
            + 1.0
        ) / 3.0
        R = (q / 6.0 - 1.0 / 24.0) / (2.0 * np.pi)
    else:  # m == 4
        W2 = W * W
        W3 = W2 * W
        W4 = W3 * W
        q = (
            A * (70.0 * W4 - 60.0 * W3 + 6.0 * W2)
            + 35.0 * W3 * (1.0 - C)
            + C * 55.0 * W2 / 3.0
            - 12.5 * W2
            - W / 3.0
            + 0.25
        )
        R = (q / 24.0 - 1.0 / 120.0) / (2.0 * np.pi)
    return R, t_la, t_lak


def _signed_num(node) -> float | None:
    """The value of a numeric literal, signed or not; ``None`` for anything
    else."""
    if isinstance(node, Literal) and node.kind == "num":
        return float(node.value)
    if isinstance(node, UnaryOp) and node.op in ("-", "+"):
        v = _signed_num(node.operand)
        if v is not None:
            return -v if node.op == "-" else v
    return None


def _sos_order_m(call: Call) -> int:
    """sos's ``p.order`` (smooth.r:3062-3065): 0 when absent or NA, else
    rounded, then below -2 set to -1 and above 4 to 4."""
    m_src = call.kwargs.get("m")
    if m_src is None or (isinstance(m_src, Name) and m_src.ident == "NA"):
        return 0
    v = _signed_num(m_src)
    if v is None:
        raise ValueError(
            f"m= for s(bs='sos') must be a number; got {_deparse(m_src)!r}"
        )
    m = round(v)
    if m < -2:
        m = -1
    return min(m, 4)


def _sos_default_k(call: Call) -> int:
    """sos's ``bs.dim``: 50 when not given (smooth.r:3056)."""
    k = _given_k(call)
    return 50 if k is None else k


@dataclass(slots=True)
class _SOSRawBasis(_RawBasis):
    """`smooth.construct.sos.smooth.spec` — spline on the sphere (predict)."""

    term: list[str]
    la_k: np.ndarray
    lo_k: np.ndarray
    UZ: np.ndarray
    m: int
    xc_scale: np.ndarray

    def eval(self, data: pl.DataFrame) -> np.ndarray:
        la = data[self.term[0]].to_numpy().astype(float)
        lo = data[self.term[1]].to_numpy().astype(float)
        return _sos_predict_matrix(
            la, lo, self.la_k, self.lo_k, self.UZ, self.m, self.xc_scale
        )


def _sos_predict_matrix(la, lo, la_k, lo_k, UZ, m, xc_scale=None) -> np.ndarray:
    """mgcv's ``Predict.matrix.sos.smooth`` (smooth.r:3115-3145): for each
    block of ``nk`` rows (the number of knots), the last one shorter,
    ``cbind(makeR(...) %*% UZ, attr(, "T"))``, the blocks stacked; then each
    column times its ``xc.scale``, when there is one."""
    n, nk = la.size, la_k.size
    parts = []
    for a in range(0, n, nk) if n > nk else (0,):
        b = min(a + nk, n) if n > nk else n
        R, t_la, _ = _makeR(la[a:b], lo[a:b], la_k, lo_k, m)
        parts.append(np.hstack([r_matprod(R, UZ), t_la]))
    X = parts[0] if len(parts) == 1 else np.vstack(parts)
    if xc_scale is not None:
        X = X * xc_scale
    return X


def _sos_raw(
    call: Call,
    data: pl.DataFrame,
    term: list[str],
    knots: dict | None = None,
) -> tuple[np.ndarray, list[np.ndarray], _SOSRawBasis, int]:
    if len(term) != 2:
        raise ValueError("Can only deal with a sphere")
    la = data[term[0]].to_numpy().astype(float)
    lo = data[term[1]].to_numpy().astype(float)
    m = _sos_order_m(call)
    kdict = knots or {}
    kla, klo = kdict.get(term[0]), kdict.get(term[1])
    la_k = None
    if kla is not None and klo is not None:
        la_k = np.asarray(kla, dtype=float).ravel()
        lo_k = np.asarray(klo, dtype=float).ravel()
        if la_k.size != lo_k.size:
            raise ValueError(
                "components of knots relating to a single smooth must be of same length"
            )
        if la_k.size > la.size:
            warnings.warn(
                "more knots than data in an sos term: knots ignored.", stacklevel=2
            )
            la_k = None
    if la_k is None:
        # the unique locations, or above max.knots of them the seeded
        # subsample (smooth.r:3030-3054)
        xm = np.column_stack([la, lo])
        mk_sos, seed_sos = _xt_max_knots_seed(call)
        pts = _mgcv_knot_subsample(xm, mk_sos, seed=seed_sos)
        if pts is None:
            pts = _mgcv_ordered_unique(xm)
        la_k, lo_k = pts[:, 0], pts[:, 1]
    k = _sos_default_k(call)
    R_kk, _t, T_kk = _makeR(la_k, lo_k, la_k, lo_k, m)
    S, UZ, _nd, rank = _lowrank_kernel_reduce(R_kk, T_kk, k)
    X = _sos_predict_matrix(la, lo, la_k, lo_k, UZ, m)
    # xs <- as.numeric(apply(object$X, 2, sd)), the smallest set to 1
    xs = np.sqrt(np.array([r_var(X[:, j]) for j in range(X.shape[1])]))
    xs[xs == xs.min()] = 1.0
    xs = 1.0 / xs
    X = X * xs
    S = S * xs[:, None] * xs[None, :]
    raw = _SOSRawBasis(term=list(term), la_k=la_k, lo_k=lo_k, UZ=UZ, m=m, xc_scale=xs)
    return X, [S], raw, rank


def _build_sos_smooth(
    call: Call,
    data: pl.DataFrame,
    knots: dict | None = None,
) -> list[SmoothBlock]:
    """Build a spline on the sphere (`bs="sos"`) — mgcv smooth.construct.sos."""
    term = _smooth_term_vars(call)
    X, S_list, raw, rank = _sos_raw(call, data, term, knots=knots)
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "sos.smooth",
        term,
        raw_basis=raw,
        rank=rank,
    )


def _nat_param(
    X: np.ndarray,
    S: np.ndarray,
    rank: int | None = None,
    type_: int = 0,
    unit_fnorm: bool = True,
    return_rank: bool = False,
):
    """mgcv ``nat.param(X, S, rank, type, tol = eps^0.8, unit.fnorm)``: a
    reparameterization ``X P`` in which the penalty is diagonal (type 0), the
    identity on its range (types 1-3), with the unpenalized columns last.
    Returns ``(X, D, P)`` (and the rank when ``return_rank``).

    Types 2 and 3 take the eigen-decomposition of S directly; type 3 then
    rotates the null space so a constant vector comes last. Types 0 and 1
    go through R's ``qr(X)`` (LINPACK ``dqrdc2``) and the eigen-decomposition
    of ``R^-T S R^-1``. Every step is the R call mgcv makes — ``eigen``
    (``dsyevr``), ``%*%``, ``forwardsolve``/``backsolve``, ``qr.Q``,
    ``colSums`` and ``mean`` — since the eigenvector signs it fixes are the
    signs of the returned columns. With ``unit.fnorm`` the penalized and
    unpenalized blocks of X are each scaled to unit mean square; mgcv scales
    the matching rows of P for types 2-3 (columns for 0-1), which agrees with
    the columns of X because both blocks end with the same scale."""
    from .R.linalg import dqrdc2

    tol = float(np.finfo(float).eps) ** 0.8
    X = np.asarray(X, dtype=float)
    p = X.shape[1]

    def _fnorm_scale(M: np.ndarray) -> float:
        return 1.0 / math.sqrt(r_mean((M * M).ravel(order="F")))

    if type_ in (2, 3):
        vals, vecs = r_eigen_sym(S)
        if rank is None or rank < 1 or rank > S.shape[1]:
            rank = int(np.sum(vals > vals.max() * tol))
        null_exists = rank < p
        E = np.ones(p)
        with np.errstate(invalid="ignore"):
            E[:rank] = np.sqrt(vals[:rank])
        X = r_matprod(X, vecs)
        col_norm = r_colsums(X * X)
        col_norm = col_norm / (E * E)
        av_norm = r_mean(col_norm[:rank])
        if null_exists:
            for i in range(rank, p):
                E[i] = math.sqrt(col_norm[i] / av_norm)
        P = vecs / E[None, :]
        X = X / E[None, :]
        if null_exists and type_ == 3 and rank < p - 1:
            ind = np.arange(rank, p)
            rind = ind[::-1]
            Xn = X[:, ind]
            n = Xn.shape[0]
            one = np.ones((n, 1))
            Xn = Xn - r_matprod(one, r_matprod(one.T, Xn)) / n
            _, um_vecs = r_eigen_sym(r_matprod(np.ascontiguousarray(Xn.T), Xn))
            X[:, rind] = r_matprod(X[:, ind], um_vecs)
            P[:, rind] = r_matprod(P[:, ind], um_vecs)
        scale = 1.0
        if unit_fnorm:
            scale = _fnorm_scale(X[:, :rank])
            X[:, :rank] = X[:, :rank] * scale
            P[:rank, :] = P[:rank, :] * scale
            if null_exists:
                scalef = _fnorm_scale(X[:, rank:])
                X[:, rank:] = X[:, rank:] * scalef
                P[rank:, :] = P[rank:, :] * scalef
        D = np.full(rank, scale * scale)
        return (X, D, P, rank) if return_rank else (X, D, P)

    qr, qraux, _pivot, qrank = dqrdc2(X, tol=tol)
    n = qr.shape[0]
    kq = min(qr.shape)
    R = np.triu(qr[:kq, :])
    RSR = r_backsolve(
        np.ascontiguousarray(R.T),
        np.ascontiguousarray(
            r_backsolve(
                np.ascontiguousarray(R.T), np.ascontiguousarray(S.T), upper=False
            ).T
        ),
        upper=False,
    )
    vals, vecs = r_eigen_sym(RSR)
    if rank is None or rank < 1 or rank > S.shape[1]:
        rank = int(np.sum(vals > vals.max() * tol))
    null_exists = rank < p
    D = vals[:rank].copy()
    # qr.Q(qrx): qr.qy(qrx, D), D the n x min(dim) identity
    Q = r_qr_qy({"qr": qr, "rank": qrank, "qraux": qraux}, np.eye(n, kq))
    X = r_matprod(Q, vecs)
    P = r_backsolve(R, vecs)
    if type_ == 1:
        with np.errstate(invalid="ignore"):
            E = np.concatenate([np.sqrt(D), np.ones(p - D.size)])
        P = P / E[None, :]
        X = X / E[None, :]
        D = D * 0 + 1
    if unit_fnorm:
        scale = _fnorm_scale(X[:, :rank])
        X[:, :rank] = X[:, :rank] * scale
        P[:, :rank] = P[:, :rank] * scale
        D = D * (scale * scale)
        if null_exists:
            scalef = _fnorm_scale(X[:, rank:])
            X[:, rank:] = X[:, rank:] * scalef
            P[:, rank:] = P[:, rank:] * scalef
    return (X, D, P, rank) if return_rank else (X, D, P)


def _fs_base_spec(call: Call, term: list[str] | None = None) -> Call:
    """The base smooth an fs or sz smooth is built on (smooth.r:2008-2016,
    2195-2203): the smooth's own specification with the class ``xt`` names
    (tp when it names none) and the covariates ``term`` (all of them when
    None). A character ``xt`` is the class and the base sees no ``xt``; a
    list names it in ``bs`` and is passed on, less ``bs``, which only fs and
    sz read."""
    node = call.kwargs.get("xt")
    xt_node = None
    if node is None or (isinstance(node, Name) and node.ident == "NULL"):
        base = "tp"
    elif isinstance(node, Literal) and node.kind == "str":
        base = str(node.value)
    elif isinstance(node, Call) and node.fn == "list":
        bs = node.kwargs.get("bs")
        if bs is None:
            base = "tp"
        elif isinstance(bs, Literal) and bs.kind == "str":
            base = str(bs.value)
        else:
            raise ValueError(f"xt$bs must be a character string; got {_deparse(bs)!r}")
        rest = {k: v for k, v in node.kwargs.items() if k != "bs"}
        if rest or node.args:
            xt_node = Call(fn="list", args=list(node.args), kwargs=rest)
    else:
        raise ValueError(
            "xt= for an fs or sz smooth must be a basis name or list(bs=, ...); "
            f"got {_deparse(node)!r}"
        )
    kwargs = {k: v for k, v in call.kwargs.items() if k not in ("bs", "xt")}
    kwargs["bs"] = Literal(value=base, kind="str")
    if xt_node is not None:
        kwargs["xt"] = xt_node
    args = call.args if term is None else [Name(ident=t) for t in term]
    return Call(fn=call.fn, args=args, kwargs=kwargs)


def _fs_base_construct(
    call: Call,
    term: list[str],
    data: pl.DataFrame,
    knots: Mapping | None,
    xt: Mapping | None,
) -> dict:
    """``smooth.construct`` of an fs or sz smooth's base on the covariates
    ``term`` (smooth.r:2051-2054, 2237-2240): the constructor's model matrix
    ``X``, penalties ``S``, prediction basis ``raw`` and declared ``rank``,
    as :func:`_apply_by_and_absorb` records them before smoothCon."""
    cap: dict = {}
    token = _ID_RAW_CAPTURE.set(cap)
    try:
        _construct_smooth(_fs_base_spec(call, term), data, knots=knots, xt=xt)
    finally:
        _ID_RAW_CAPTURE.reset(token)
    if "X" not in cap or cap["raw"] is None:
        raise NotImplementedError(
            f"{_smooth_label(call)}: no prediction basis for its base smooth"
        )
    return cap


def _fs_find_factor(
    term: list[str], data: pl.DataFrame
) -> tuple[str | None, list[str]]:
    """Split a term list into (factor_var | None, non_factor_vars)."""
    fterm: str | None = None
    others: list[str] = []
    for v in term:
        col = data[v]
        if _is_factor_like(col):
            if fterm is not None:
                raise ValueError("fs smooths can only have one factor argument")
            fterm = v
        else:
            others.append(v)
    return fterm, others


def _build_fs_smooth(
    call: Call,
    data: pl.DataFrame,
    xt: Mapping | None = None,
    knots: Mapping | None = None,
) -> list[SmoothBlock]:
    """`bs="fs"` — factor-smooth interaction on the base smooth ``xt`` names
    (:func:`_fs_base_spec`). With no factor it is the base smooth, with only
    the factor a random effect (smooth.r:2024-2033)."""
    term = _smooth_term_vars(call)
    fterm, others = _fs_find_factor(term, data)
    if fterm is None:
        return _construct_smooth(_fs_base_spec(call), data, knots=knots, xt=xt)
    if not others:
        return _build_re_smooth(call, data, xt=xt)

    base = _fs_base_construct(call, others, data, knots, xt)
    Xb = np.asarray(base["X"], dtype=float)
    Sb_list = list(base["S"])
    if len(Sb_list) > 1:
        raise ValueError(
            '"fs" smooth cannot use a multiply penalized basis (wrong basis in xt)'
        )
    if not Sb_list:
        # a fixed base has no penalty for nat.param's ``object$S[[1]]``
        # (smooth.r:2067)
        raise ValueError("subscript out of bounds")
    Sb = Sb_list[0]
    rank = base["rank"]
    if rank is None:
        raise NotImplementedError(
            f"{_smooth_label(call)}: its base smooth declares no penalty rank"
        )
    null_d = Xb.shape[1] - rank
    if null_d == 0:
        # a base without a null space: ``for (i in 1:null.d)`` runs i = 1
        # and indexes past the penalty (smooth.r:2072-2075)
        raise ValueError("subscript out of bounds")

    Xr, D, P = _nat_param(Xb, Sb, rank=rank, type_=1, unit_fnorm=True)
    p = Xr.shape[1]

    fac_col = data[fterm]
    flev = _factor_levels(fac_col)
    nf = len(flev)
    n = Xr.shape[0]

    X = np.zeros((n, p * nf))
    fac_arr = fac_col.to_numpy()
    for j, lev in enumerate(flev):
        mask = (fac_arr == lev).astype(float)
        X[:, j * p : (j + 1) * p] = Xr * mask[:, None]

    range_block = np.concatenate([D, np.zeros(null_d)])
    S_range = np.diag(np.tile(range_block, nf))

    S_list: list[np.ndarray] = [S_range]
    for i in range(null_d):
        um = np.zeros(p)
        um[rank + i] = 1.0
        S_list.append(np.diag(np.tile(um, nf)))

    raw = _FSRawBasis(
        fterm=fterm,
        flev=list(flev),
        p=p,
        rank=rank,
        null_d=null_d,
        base_raw=base["raw"],
        P=P,
    )
    dummy = np.column_stack([(fac_arr == lev).astype(float) for lev in flev])
    # the fs constructor sets no constraint (smooth.r:2123)
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "fs.interaction",
        term,
        raw_basis=raw,
        con=_NO_CON,
        attrs={"margin_X": [dummy, Xr], "dim": len(others)},
    )


def _xz_kr_contrast(X: np.ndarray, m: list[int], inner_p: int) -> np.ndarray:
    """Port of mgcv's `XZKr(X, m)` (smooth.r:3747) — Kronecker sum-to-zero."""
    X = np.asarray(X, dtype=float).copy()
    n = X.shape[0]
    for mi in m:
        L = X.size // mi
        X = X.reshape(L, mi, order="F")
        X = (X[:, : mi - 1] - X[:, mi - 1 : mi]).T
    p = inner_p
    X = X.reshape(X.size // p, p, order="F")
    X = X.T  # matches mgcv's trailing `X <- t(X); dim(X) <- c(length(X)/n, n)`
    return X.reshape(X.size // n, n, order="F").T


def _build_sz_smooth(
    call: Call,
    data: pl.DataFrame,
    xt: Mapping | None = None,
    knots: Mapping | None = None,
) -> list[SmoothBlock]:
    """`bs="sz"` — mgcv's sz.smooth.spec: a smooth of the non-factor
    variables, on the base smooth ``xt`` names (:func:`_fs_base_spec`), for
    each combination of the factors' levels, constrained to sum to zero over
    each factor (the Kronecker contrasts ``XZKr``). With no factor it is the
    base smooth, with only factors a random effect (smooth.r:2211-2219)."""
    term = _smooth_term_vars(call)
    # every factor in the term (smooth.r sz constructor); none -> the base
    ftermlist = [t for t in term if _is_factor_like(data[t])]
    otherlist = [t for t in term if t not in ftermlist]
    if not ftermlist:
        return _construct_smooth(_fs_base_spec(call), data, knots=knots, xt=xt)
    if not otherlist:
        return _build_re_smooth(call, data, xt=xt)

    base = _fs_base_construct(call, otherlist, data, knots, xt)
    Xb = np.asarray(base["X"], dtype=float)
    Sb_list = list(base["S"])
    if len(Sb_list) > 1:
        raise ValueError(
            '"sz" smooth cannot use a multiply penalized basis (wrong basis in xt)'
        )
    if not Sb_list:
        # a fixed base has no penalty for ``object$S[[1]]`` (smooth.r:2283)
        raise ValueError("subscript out of bounds")
    S_base = Sb_list[0]
    p0 = Xb.shape[1]
    n = Xb.shape[0]

    flev: list[list] = []
    nf: list[int] = []
    fac_arrs: list[np.ndarray] = []
    for ft in ftermlist:
        fcol = data[ft]
        lv = _factor_levels(fcol)
        flev.append(lv)
        nf.append(len(lv))
        fac_arrs.append(fcol.to_numpy())

    total_levels = int(np.prod(nf))
    p_full = p0 * total_levels

    X = np.zeros((n, p_full))

    def _iter_factor_indices():
        if not nf:
            yield ()
            return
        idx = [0] * len(nf)
        while True:
            yield tuple(idx)
            for d in range(len(nf) - 1, -1, -1):
                idx[d] += 1
                if idx[d] < nf[d]:
                    break
                idx[d] = 0
            else:
                return

    for blk_pos, combo in enumerate(_iter_factor_indices()):
        mask = np.ones(n, dtype=float)
        for j, a in enumerate(combo):
            mask *= (fac_arrs[j] == flev[j][a]).astype(float)
        X[:, blk_pos * p0 : (blk_pos + 1) * p0] = Xb * mask[:, None]

    has_id = call.kwargs.get("id") is not None
    S_list: list[np.ndarray] = []
    if has_id:
        S_combined = np.zeros((p_full, p_full))
        for b in range(total_levels):
            S_combined[b * p0 : (b + 1) * p0, b * p0 : (b + 1) * p0] += S_base
        S_list.append(S_combined)
    else:
        for b in range(total_levels):
            S_b = np.zeros((p_full, p_full))
            S_b[b * p0 : (b + 1) * p0, b * p0 : (b + 1) * p0] = S_base
            S_list.append(S_b)

    raw = _SZRawBasis(
        term_full=list(term),
        ftermlist=list(ftermlist),
        flev=[list(lv) for lv in flev],
        nf=list(nf),
        base_raw=base["raw"],
        p0=p0,
    )
    margin_X = [
        np.column_stack([(fa == lev).astype(float) for lev in lv])
        for fa, lv in zip(fac_arrs, flev)
    ] + [Xb]
    # the constraint is the Kronecker product of sum-to-zero contrasts over
    # the factors, ``object$C <- c(0, nf)`` (smooth.r:2307)
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "sz.interaction",
        term,
        raw_basis=raw,
        con=_SmoothCon("kron", m=tuple(nf)),
        attrs={"margin_X": margin_X},
    )


# ---- ad (adaptive P-spline) -------------------------------------------------
#
# Port of mgcv's smooth.construct.ad.smooth.spec (smooth.r:2435).
#
# The construction of the spline basis is the same as `ps`, but the single
# penalty is replaced with multiple adaptive penalties. In 1D, the k-th
# adaptive penalty is `Db^T diag(V[:, k]) Db` where Db is the 2nd-order
# finite difference on a k_pen-length coefficient grid and V is a smaller
# ps basis of penalty-coefficient weights. In 2D, a tensor of two ps
# bases is built (matching `te(...,bs="ps",...,np=FALSE)` in mgcv), then
# a discretized thin-plate penalty (`Drr^T Drr + Dcc^T Dcc + Dcr^T Dcr`
# from `D2`) is optionally weighted element-wise by V columns to produce
# kp[0]*kp[1] adaptive penalties. The unweighted (m=1 kp.tot=1) case is a
# single fixed penalty.


def _ad_Db_1d(nk: int) -> np.ndarray:
    """2nd-order finite difference matrix on R^nk — mgcv's `diff(diff(diag(nk)))`."""
    D = np.eye(nk)
    return np.diff(np.diff(D, axis=0), axis=0)


def _ad_D2(ni: int, nj: int) -> dict:
    """Port of mgcv's `D2(ni, nj)` (smooth.r:2377)."""
    Ind = np.arange(ni * nj).reshape(nj, ni).T  # column-major like R
    rmt = np.tile(np.arange(1, ni + 1), nj)
    cmt = np.repeat(np.arange(1, nj + 1), ni)

    def _mfil(shape, rows, flat_cols, vals):
        M = np.zeros(shape, dtype=float)
        M[rows, flat_cols] = vals
        return M

    ci0 = Ind[1 : ni - 1, 0:nj].ravel(order="F")
    n_ci = len(ci0)
    rows = np.arange(n_ci)
    Drr = _mfil((n_ci, ni * nj), rows, ci0, -2.0)
    ci_back = Ind[0 : ni - 2, 0:nj].ravel(order="F")
    Drr[rows, ci_back] = 1.0
    ci_fwd = Ind[2:ni, 0:nj].ravel(order="F")
    Drr[rows, ci_fwd] = 1.0
    rr_ri = rmt[ci0]
    rr_ci = cmt[ci0]

    ci0 = Ind[0:ni, 1 : nj - 1].ravel(order="F")
    n_ci = len(ci0)
    rows = np.arange(n_ci)
    Dcc = _mfil((n_ci, ni * nj), rows, ci0, -2.0)
    ci_back = Ind[0:ni, 0 : nj - 2].ravel(order="F")
    Dcc[rows, ci_back] = 1.0
    ci_fwd = Ind[0:ni, 2:nj].ravel(order="F")
    Dcc[rows, ci_fwd] = 1.0
    cc_ri = rmt[ci0]
    cc_ci = cmt[ci0]

    ci0 = Ind[1 : ni - 1, 1 : nj - 1].ravel(order="F")
    n_ci = len(ci0)
    rows = np.arange(n_ci)
    cr_ri = rmt[ci0]
    cr_ci = cmt[ci0]
    Dcr = np.zeros((n_ci, ni * nj))
    s = np.sqrt(0.125)
    ci_mm = Ind[0 : ni - 2, 0 : nj - 2].ravel(order="F")
    Dcr[rows, ci_mm] = s
    ci_pp = Ind[2:ni, 2:nj].ravel(order="F")
    Dcr[rows, ci_pp] = s
    ci_mp = Ind[0 : ni - 2, 2:nj].ravel(order="F")
    Dcr[rows, ci_mp] = -s
    ci_pm = Ind[2:ni, 0 : nj - 2].ravel(order="F")
    Dcr[rows, ci_pm] = -s

    return {
        "Drr": Drr,
        "Dcc": Dcc,
        "Dcr": Dcr,
        "rr_ri": rr_ri,
        "rr_ci": rr_ci,
        "cc_ri": cc_ri,
        "cc_ci": cc_ci,
        "cr_ri": cr_ri,
        "cr_ci": cr_ci,
        "rmt": rmt,
        "cmt": cmt,
    }


_AD_BASE_CLS = {
    "ps": "pspline.smooth",
    "cr": "cr.smooth.spec",
    "cc": "cc.smooth.spec",
    "cp": "cpspline.smooth",
}


def _ad_xt_bs(call: Call) -> str:
    """The ad smooth's basis, ``object$xt$bs`` (smooth.r:2437-2443): its
    first element when it is one of cc, cr, ps and cp, else ps."""
    xt = call.kwargs.get("xt")
    bs = None
    if isinstance(xt, Call) and xt.fn == "list" and "bs" in xt.kwargs:
        vals = _te_arg_vec(xt.kwargs["bs"])
        bs = vals[0] if vals else None
    if bs is None:
        return "ps"
    return bs if bs in ("cc", "cr", "ps", "cp") else "ps"


def _ad_te_call(term: list[str], bs: str, k: list, m: list, **extra) -> Call:
    """``te(term..., bs=bs, k=k, m=m, ...)`` as the ad constructor builds it."""
    kwargs: dict = {
        "bs": Literal(value=bs, kind="str"),
        "k": Call(fn="c", args=[Literal(value=v, kind="num") for v in k], kwargs={}),
        "m": Call(fn="c", args=[Literal(value=v, kind="num") for v in m], kwargs={}),
    }
    kwargs.update(extra)
    return Call(fn="te", args=[Name(ident=t) for t in term], kwargs=kwargs)


def _ad_raw_build(
    call: Call,
    data: pl.DataFrame,
    knots: dict | None = None,
) -> tuple[np.ndarray, list[np.ndarray], _RawBasis, dict | None]:
    """``smooth.construct.ad.smooth.spec`` (smooth.r:2434-2558), pre-by and
    pre-constraint: returns ``(X, S_list, raw, tensor)``.

    One covariate: the base smooth is the ``xt$bs`` basis (ps, cr, cc or
    cp) with ``bs.dim`` (default 40) and ``p.order = c(2, 2)``. The penalty
    basis size ``k = m[1]`` (default 5) selects the penalties: none for
    ``k <= 0``, the base smooth's own for ``k = 1``, else ``t(Db) %*%
    (V[, i] * Db)`` for each column of ``V``, with ``Db`` the second
    differences of the identity and ``V`` evaluated at ``1:(nk-2)/nk`` --
    ``cbind(1, x)`` for ``k = 2``, an unpenalized ``bsp`` basis (cp for a
    cyclic base, else ps) with ``m = 1`` for ``k = 3`` and ``m = 2`` above.

    Two covariates: the base smooth is ``te(x, z, bs=bs, k=k, m=2)``
    without reparameterization (``k`` default 15 per margin), so the result
    is a tensor smooth labelled ``te(x,z)``, returned with its margins in
    ``tensor``. ``kp = m`` (default 3 per margin) gives none for
    ``prod(kp) <= 0``, one penalty from the three difference matrices of
    ``D2`` for ``prod(kp) = 1``, else ``prod(kp)`` penalties weighted by the
    first ``prod(kp)`` columns of a ``te(i, j, bs=bsp, k=kp, m=min(min(kp)-2,
    1))`` basis at the difference rows' grid positions."""
    term = _smooth_term_vars(call)
    d = len(term)
    if d > 2:
        raise ValueError("the adaptive smooth class is limited to 1 or 2 covariates.")
    bs = _ad_xt_bs(call)
    bsp = "cp" if bs in ("cc", "cp") else "ps"
    k_vals = _te_arg_vec(call.kwargs.get("k")) or [-1]
    p_order = _te_arg_vec(call.kwargs.get("m")) or [None]

    if d == 1:
        bs_dim = -1 if k_vals[0] is None else round(float(k_vals[0]))
        if bs_dim < 0:
            bs_dim = 40
        k_pen = 5 if p_order[0] is None else round(float(p_order[0]))
        base = {
            "term": [term[0]],
            "bs": bs,
            "k": bs_dim,
            "m": Call(
                fn="c",
                args=[Literal(value=2, kind="num"), Literal(value=2, kind="num")],
                kwargs={},
            ),
            "fx": False,
        }
        X, S_base, _predict, _noterp, raw = _te_build_margin_raw(
            base, data, knots=knots
        )
        nk = X.shape[1]
        if k_pen >= nk - 2:
            raise ValueError("penalty basis too large for smoothing basis")
        if k_pen <= 0:
            return X, [], raw, None
        if k_pen == 1:
            return X, S_base, raw, None
        x = np.arange(1, nk - 1, dtype=float) / nk
        if k_pen == 2:
            V = np.column_stack([np.ones(nk - 2), x])
        else:
            pen = {
                "term": ["x"],
                "bs": bsp,
                "k": k_pen,
                "m": Literal(value=1 if k_pen == 3 else 2, kind="num"),
                "fx": True,
            }
            V = _te_build_margin_raw(pen, pl.DataFrame({"x": x}))[0]
        Db = _ad_Db_1d(nk)
        # t(Db) %*% (V[, i] * Db), R's matprod (smooth.r:2484)
        S_pen = [r_matprod(Db.T, V[:, i : i + 1] * Db) for i in range(k_pen)]
        return X, S_pen, raw, None

    k = [15 if (v is None or v < 0) else round(float(v)) for v in k_vals]
    if len(k) == 1:
        k = [k[0], k[0]]
    specs = _te_parse_margins(_ad_te_call(term, bs, k, [2]), data)
    X, _S_te, raw, Xm, _no_con, _plot_me, _decl = _te_construct(
        specs, data, mc_list=[False] * len(specs), do_np=False, knots=knots
    )
    kp = p_order if len(p_order) == 2 else [p_order[0], p_order[0]]
    kp = [3 if v is None else round(float(v)) for v in kp]
    kp_tot = kp[0] * kp[1]
    k_tot = (k[0] - 2) * (k[1] - 2)
    if kp_tot > k_tot:
        raise ValueError("penalty basis too large for smoothing basis")
    S_list: list[np.ndarray] = []
    if kp_tot > 0:
        Db = _ad_D2(k[0], k[1])
        Drr, Dcc, Dcr = Db["Drr"], Db["Dcc"], Db["Dcr"]
        if kp_tot == 1:
            # D2's list is (Dcc, Drr, Dcr) (smooth.r:2431, 2523-2524)
            S_list = [
                r_matprod(Dcc.T, Dcc) + r_matprod(Drr.T, Drr) + r_matprod(Dcr.T, Dcr)
            ]
        else:
            if kp_tot == 3:
                # mgcv's planar branch builds V but not Vrr/Vcc/Vcr
                raise ValueError("object 'Vrr' not found")
            if min(kp) < 2:
                raise ValueError("penalty basis too small")
            m = min(min(kp) - 2, 1)
            inner = _ad_te_call(
                ["i", "j"],
                bsp,
                kp,
                [m, m],
                fx=Literal(value=True, kind="bool"),
                np=Literal(value=False, kind="bool"),
            )
            grid = pl.DataFrame(
                {"i": Db["rmt"].astype(float), "j": Db["cmt"].astype(float)}
            )
            ispecs = _te_parse_margins(inner, grid)
            _X2, _S2, raw2, _Xm2, _nc2, _pm2, _decl2 = _te_construct(
                ispecs, grid, mc_list=[False] * len(ispecs), do_np=False
            )

            def _v(ri, ci):
                return raw2.eval(
                    pl.DataFrame({"i": ri.astype(float), "j": ci.astype(float)})
                )

            Vrr = _v(Db["rr_ri"], Db["rr_ci"])
            Vcc = _v(Db["cc_ri"], Db["cc_ci"])
            Vcr = _v(Db["cr_ri"], Db["cr_ci"])
            S_list = [
                r_matprod(Drr.T, Vrr[:, i : i + 1] * Drr)
                + r_matprod(Dcc.T, Vcc[:, i : i + 1] * Dcc)
                + r_matprod(Dcr.T, Vcr[:, i : i + 1] * Dcr)
                for i in range(kp_tot)
            ]
    if S_list and S_list[0].shape[0] != X.shape[1]:
        raise ValueError("'qr' and 'y' must have the same number of rows")
    tensor = {"label": f"te({','.join(term)})", "margin_X": Xm}
    return X, S_list, raw, tensor


def _build_ad_smooth(
    call: Call, data: pl.DataFrame, knots: dict | None = None
) -> list[SmoothBlock]:
    """`bs="ad"` — adaptive smooth (1D or 2D); a 2-D one is mgcv's tensor
    smooth, labelled ``te(x,z)``."""
    term = _smooth_term_vars(call)
    X, S_list, raw, tensor = _ad_raw_build(call, data, knots=knots)
    if tensor is None:
        return _apply_by_and_absorb(
            call, data, X, S_list, _AD_BASE_CLS[_ad_xt_bs(call)], term, raw_basis=raw
        )
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        "tensor.smooth",
        term,
        raw_basis=raw,
        label=tensor["label"],
        attrs={"margin_X": tensor["margin_X"]},
    )


# ---- te / ti / t2 (tensor-product smooths) ---------------------------------
#
# Port of mgcv's te()/ti()/t2() specifications and their constructors at
# smooth.r:359-711 (wrappers) and smooth.r:741-887 (tensor.smooth.spec),
# plus t2 pieces at smooth.r:911+.
#
# te:  margins built raw (no marginal absorb.cons); Khatri-Rao X;
#      Kronecker-lifted penalties; outer absorb.cons.
# ti:  like te but inter=TRUE — each margin is centered (absorb.cons) first
#      (subject to `mc` kwarg), and the outer absorb.cons is skipped.
# t2:  Wood's alternative: split each margin into null + range, form
#      block-structured X and list of block-ridge penalties.


def _te_cast_bool(node) -> bool:
    if isinstance(node, Name) and node.ident in ("TRUE", "T", "FALSE", "F"):
        return node.ident in ("TRUE", "T")
    if isinstance(node, Literal):
        if node.kind == "bool":
            return bool(node.value)
        if node.kind == "num":
            return bool(node.value)
    raise ValueError(f"expected boolean, got {node!r}")


def _te_arg_scalar(node):
    """One element of a literal ``te()`` argument: a number, string or
    logical, ``None`` for ``NA``."""
    if isinstance(node, Literal):
        return None if node.kind == "NA" else node.value
    if isinstance(node, UnaryOp) and node.op in ("-", "+"):
        v = _te_arg_scalar(node.operand)
        return None if v is None or node.op == "+" else -v
    if isinstance(node, Name) and node.ident in ("TRUE", "T", "FALSE", "F"):
        return node.ident in ("TRUE", "T")
    if isinstance(node, Name) and node.ident == "NA":
        return None
    raise ValueError(f"te() argument element {node!r} is not a literal")


def _r_as_logical1(v) -> bool | None:
    """R's ``as.logical`` of one element from :func:`_te_arg_scalar`: a
    number is TRUE unless 0 (NaN is NA); a string is TRUE for "T", "TRUE",
    "true" and "True", FALSE for "F", "FALSE", "false" and "False", NA
    otherwise; None (NA) stays NA."""
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, str):
        if v in ("T", "TRUE", "true", "True"):
            return True
        if v in ("F", "FALSE", "false", "False"):
            return False
        return None
    return None if math.isnan(v) else v != 0


def _te_arg_vec(node) -> list | None:
    """The elements of a literal or ``c(...)`` ``te()`` argument, ``None``
    when the argument is absent."""
    if node is None:
        return None
    items = node.args if isinstance(node, Call) and node.fn == "c" else [node]
    return [_te_arg_scalar(a) for a in items]


def _te_parse_margins(call: Call, data: pl.DataFrame) -> list[dict]:
    """Parse a te/ti/t2 call into a list of margin specs, by ``te()``'s
    argument checks (smooth.r:398-447; ``t2()``'s are the same): a bad
    ``d``, ``k``, ``fx``, ``bs`` or ``m`` is replaced by its default, with
    mgcv's warning where mgcv gives one."""
    term = _smooth_term_vars(call)
    dim = len(term)
    d_vals = _te_arg_vec(call.kwargs.get("d"))
    if d_vals is None or any(v is None for v in d_vals):
        d_list = [1] * dim
    else:
        d_list = [round(float(v)) for v in d_vals]
        if any(v <= 0 for v in d_list) or sum(d_list) != dim:
            warnings.warn("something wrong with argument d.", stacklevel=3)
            d_list = [1] * dim
    n_bases = len(d_list)

    k_default = [5**di for di in d_list]
    k_vals = _te_arg_vec(call.kwargs.get("k"))
    if k_vals is None or any(v is None for v in k_vals):
        k_list = k_default
    else:
        k_vals = [round(float(v)) for v in k_vals]
        ok = True
        if any(v < 3 for v in k_vals):
            ok = False
            warnings.warn(
                "one or more supplied k too small - reset to default", stacklevel=3
            )
        if len(k_vals) == 1 and ok:
            k_list = k_vals * n_bases
        else:
            if len(k_vals) != n_bases:
                ok = False
            k_list = k_vals if ok else k_default

    fx_vals = _te_arg_vec(call.kwargs.get("fx"))
    if fx_vals is None or any(v is None for v in fx_vals):
        fx_list = [False] * n_bases
    elif len(fx_vals) == 1:
        fx_list = [bool(fx_vals[0])] * n_bases
    elif len(fx_vals) != n_bases:
        warnings.warn("dimension of fx is wrong", stacklevel=3)
        fx_list = [False] * n_bases
    else:
        fx_list = [bool(v) for v in fx_vals]

    bs_list = _te_arg_vec(call.kwargs.get("bs")) or ["cr"]
    if len(bs_list) == 1:
        bs_list = bs_list * n_bases
    if len(bs_list) != n_bases:
        warnings.warn("bs wrong length and ignored.", stacklevel=3)
        bs_list = ["cr"] * n_bases
    bs_list = [str(b) for b in bs_list]
    for i in range(n_bases):
        if d_list[i] > 1 and bs_list[i] in ("cr", "cs", "ps", "cp"):
            bs_list[i] = "tp"

    m_src = call.kwargs.get("m")
    if isinstance(m_src, Call) and m_src.fn == "list":
        m_list: list = list(m_src.args)
        if len(m_list) != n_bases:
            warnings.warn("m wrong length and ignored.", stacklevel=3)
            m_list = [Literal(value=0, kind="num")] * n_bases
    else:
        m_vals = _te_arg_vec(m_src) or [None]
        if len(m_vals) == 1:
            m_vals = m_vals * n_bases
        if len(m_vals) != n_bases:
            warnings.warn("m wrong length and ignored.", stacklevel=3)
            m_vals = [0] * n_bases
        m_list = [
            None if v is None else Literal(value=max(v, 0), kind="num") for v in m_vals
        ]

    specs = []
    j = 0
    for i in range(n_bases):
        j1 = j + d_list[i]
        specs.append(
            {
                "term": term[j:j1],
                "bs": bs_list[i],
                "k": k_list[i],
                "m": m_list[i],
                "fx": fx_list[i],
            }
        )
        j = j1
    return specs


def _tero_order(specs: list[dict]) -> list[int]:
    """mgcv ``tero`` (bam.r:2037-2054): the margin order with the largest
    ``bs.dim`` (the last of equals) swapped to the end."""
    order = list(range(len(specs)))
    if len(specs) < 2:
        return order
    maxd = -1
    maxi = 0
    for i, spec in enumerate(specs):
        if int(spec["k"]) >= maxd:
            maxi = i
            maxd = int(spec["k"])
    order[maxi], order[-1] = order[-1], order[maxi]
    return order


def _apply_tero(specs: list[dict]) -> list[dict]:
    """Apply mgcv's ``tero`` margin reorder (bam.r:2037-2054)."""
    return [specs[i] for i in _tero_order(specs)]


def _te_make_margin_call(spec: dict) -> Call:
    """Build a synthetic `s(term..., k=..., bs=..., m=...)` Call for a single
    margin so we can reuse the existing bs-specific raw helpers. ``fx`` is
    not passed, as ``te()`` does not pass it to its margins (smooth.r:462);
    the tensor constructor drops an ``fx`` margin's penalties once the
    tensor penalties are formed (smooth.r:830)."""
    args: list = [Name(ident=t) for t in spec["term"]]
    kwargs: dict = {}
    kwargs["k"] = Literal(value=spec["k"], kind="num")
    kwargs["bs"] = Literal(value=spec["bs"], kind="str")
    if spec["m"] is not None:
        kwargs["m"] = spec["m"]
    return Call(fn="s", args=args, kwargs=kwargs)


def _te_build_margin_raw(
    spec: dict,
    data: pl.DataFrame,
    knots: Mapping | None = None,
) -> tuple[np.ndarray, list[np.ndarray], object, bool, _RawBasis]:
    """Build the bare margin (no absorb.cons) — returns
    `(X, S_list, predict, noterp, raw)`. `noterp=True` signals that this
    basis is already "nicely parameterised" and the tensor constructor
    should skip the np=TRUE SVD reparameterization (matches mgcv's
    `noterp` attribute on cr / cc / cs). ``raw`` is the corresponding
    `_RawBasis` for predict-time replay. ``knots`` is ``gam(knots=)``,
    keyed by covariate, which te gives each margin (smooth.r:758-766).
    """
    mcall = _te_make_margin_call(spec)
    bs = spec["bs"]
    term = spec["term"]
    knots_vec = knots.get(term[0]) if knots and len(term) == 1 else None
    if bs == "cr":
        X, S_list, kn = _cr_raw(mcall, data, term, knots_vec=knots_vec)
        raw = _CRRawBasis(term=term[0], knots=kn)

        def _predict(x_new: np.ndarray) -> np.ndarray:
            return crspl(np.asarray(x_new, dtype=float), kn)[0]

        return X, S_list, _predict, True, raw
    if bs == "cc":
        X, S_list, kn, BD = _cc_raw(mcall, data, term, knots_vec=knots_vec)
        raw = _CCRawBasis(term=term[0], knots=kn, BD=BD)

        def _predict(x_new: np.ndarray) -> np.ndarray:
            return _cc_basis(np.asarray(x_new, dtype=float), kn, BD)

        return X, S_list, _predict, True, raw
    if bs == "cp":
        X, S_list, kn, ord_ = _cp_raw(mcall, data, term, knots_vec=knots_vec)
        raw = _CPRawBasis(term=term[0], knots=kn, ord_=ord_)

        def _predict(x_new: np.ndarray) -> np.ndarray:
            return _cp_predict(np.asarray(x_new, dtype=float), kn, ord_)

        return X, S_list, _predict, False, raw
    if bs == "ps":
        X, S_list, kn, m0 = _ps_raw(mcall, data, term, knots_vec=knots_vec)
        raw = _PSRawBasis(term=term[0], knots=kn, m0=m0)

        def _predict(x_new: np.ndarray) -> np.ndarray:
            return _pspline_predict(np.asarray(x_new, dtype=float), kn, m0)

        return X, S_list, _predict, False, raw
    if bs == "bs":
        X, S_list, kn, m0 = _bs_raw(mcall, data, term, knots_vec=knots_vec)
        raw = _BSRawBasis(term=term[0], knots=kn, m0=m0)

        def _predict(x_new: np.ndarray) -> np.ndarray:
            return _pspline_predict(np.asarray(x_new, dtype=float), kn, m0 - 1)

        return X, S_list, _predict, False, raw
    if bs == "tp":
        X, S_list, M, k, _rank, state = _tp_raw(mcall, data, term, knots=knots)
        raw = _TPRawBasis(
            term=list(term),
            shift=state["shift"],
            Xu=state["Xu"],
            m=state["m"],
            d=state["d"],
            M=M,
            k=k,
            UZ=state["UZ"],
            w=state["w"],
        )

        def _predict(x_new: np.ndarray) -> np.ndarray:
            df = pl.DataFrame({term[0]: np.asarray(x_new, dtype=float)})
            return raw.eval(df)

        return X, S_list, _predict, False, raw
    if bs == "ad":
        # Adaptive (multi-penalty) margin — a hea extension beyond mgcv, which
        # refuses multi-penalty te margins (smooth.r:773). The raw construction
        # returns several penalties; the tensor builder lifts each one and skips
        # np-reparam (multi-penalty has no mgcv reparam analog).
        X, S_list, raw, _tensor = _ad_raw_build(mcall, data)

        def _predict(x_new: np.ndarray, _raw=raw, _term=term) -> np.ndarray:
            xn = np.asarray(x_new, dtype=float)
            cols = (
                {_term[0]: xn}
                if xn.ndim == 1
                else {_term[c]: xn[:, c] for c in range(len(_term))}
            )
            return _raw.eval(pl.DataFrame(cols))

        return X, S_list, _predict, False, raw
    raise NotImplementedError(f"te/ti margin with bs={bs!r} not yet supported")


# a margin's ``te.ok`` where its constructor sets one (fs, sz: 0; re, mrf: 2;
# smooth.r:2117, 2302, 2635, 2862), and the classes whose constructor sets
# ``noterp`` (cr and cs, cc, re, mrf; smooth.r:1512, 1638, 2640, 2863), by
# the class labels hea's constructors give
_MARGIN_TE_OK = {
    "fs.interaction": 0,
    "sz.interaction": 0,
    "re.smooth.spec": 2,
    "mrf.smooth": 2,
}
_MARGIN_NOTERP = frozenset(
    ("cr.smooth.spec", "cs.smooth", "cc.smooth.spec", "re.smooth.spec", "mrf.smooth")
)


@dataclass(slots=True)
class _TeMargin:
    """A tensor product's margin as its class's constructor leaves it
    (``smooth.construct(object$margin[[i]], dat, knt)``, smooth.r:765 and
    1050): the model matrix, the penalties, the basis prediction replays,
    ``predict`` evaluating that basis at values of a one-covariate margin,
    and the constructor's ``noterp``, ``te.ok`` (1 for NULL), penalty
    ``rank`` (None for the classes :func:`_te_build_margin_raw` builds),
    whether its constraint ``C`` has no rows, and its ``null.space.dim``
    where it declares one apart from its penalty (re: 0)."""

    X: np.ndarray
    S: list[np.ndarray]
    raw: _RawBasis
    predict: Callable[[np.ndarray], np.ndarray]
    noterp: bool
    te_ok: int
    rank: int | None
    no_con: bool
    null_space_dim: int | None = None


def _r_penalty_rank(S: np.ndarray) -> int:
    """A constructor's penalty rank for the classes that declare the rank
    of their own penalty: the eigenvalues of ``S`` above ``eps^0.8`` times
    the largest."""
    w = r_eigen_sym(S, only_values=True)
    return int(np.sum(w > float(np.finfo(float).eps) ** 0.8 * float(w[0])))


def _te_margin_built_here(spec: dict) -> bool:
    """Whether :func:`_te_build_margin_raw` builds the margin: cr, cc, cp,
    ps, bs, ad, and a tp that keeps its null space."""
    bs = spec["bs"]
    if bs == "tp":
        return not _tp_drop_null(_te_make_margin_call(spec))
    return bs in ("cr", "cc", "cp", "ps", "bs", "ad")


def _te_margin(
    spec: dict,
    data: pl.DataFrame,
    knots: dict | None = None,
    xt: Mapping | None = None,
) -> _TeMargin:
    """``smooth.construct`` on a te/ti/t2 margin. A class
    :func:`_te_build_margin_raw` builds comes from there; any other from its
    own constructor (:func:`_construct_smooth`), taken before smoothCon."""
    term = spec["term"]
    if _te_margin_built_here(spec):
        X, S, predict, noterp, raw = _te_build_margin_raw(spec, data, knots=knots)
        te_ok = 0 if spec["bs"] == "ad" else 1
        return _TeMargin(X, S, raw, predict, noterp, te_ok, None, False)
    cap: dict = {}
    margin_call = _te_make_margin_call(spec)
    token = _ID_RAW_CAPTURE.set(cap)
    try:
        _construct_smooth(margin_call, data, knots=knots, xt=xt)
    finally:
        _ID_RAW_CAPTURE.reset(token)
    raw = cap["raw"]

    def _predict(x_new: np.ndarray, _raw=raw, _t=term[0]) -> np.ndarray:
        return _raw.eval(pl.DataFrame({_t: np.asarray(x_new, dtype=float)}))

    con = cap["con"]
    return _TeMargin(
        X=np.asarray(cap["X"], dtype=float),
        S=list(cap["S"]),
        raw=raw,
        predict=_predict,
        noterp=cap["cls"] in _MARGIN_NOTERP,
        te_ok=_MARGIN_TE_OK.get(cap["cls"], 1),
        rank=cap["rank"],
        no_con=con is not None and con.kind == "none",
        # the re constructor declares no null space whatever its penalty
        # (smooth.r:2626)
        null_space_dim=0 if cap["cls"] == "re.smooth.spec" else None,
    )


def _te_margin_centred(mg: _TeMargin, *, built_here: bool) -> _TeMargin:
    """A ti margin through ``smoothCon(..., absorb.cons = TRUE)``
    (smooth.r:761-763): scale.penalty, then the sum-to-zero absorption of
    :func:`_absorb_sumzero`, none when the constructor's ``C`` has no rows
    (smooth.r:4076-4080). ``built_here``: the margin comes from
    :func:`_te_build_margin_raw`, whose penalties are symmetrized here as
    their constructors do; any other constructor already left them as
    smoothCon takes them."""
    S_sym = [(S + S.T) / 2.0 for S in mg.S] if built_here else list(mg.S)
    S_scaled, _ = _scale_penalty(mg.X, S_sym)
    if mg.no_con:
        return replace(mg, S=S_scaled)
    X, S_list, absorb = _absorb_sumzero(mg.X, S_scaled)
    inner = mg.predict

    def _predict(x_new: np.ndarray) -> np.ndarray:
        return absorb.apply(np.asarray(inner(x_new)))

    return replace(
        mg,
        X=X,
        S=S_list,
        raw=_AbsorbedRawBasis(inner=mg.raw, absorb=absorb),
        predict=_predict,
    )


def _te_margin_check(mg: _TeMargin, spec: dict, *, ad_margin: bool = False) -> None:
    """The tensor constructors' checks on a margin (smooth.r:768-774,
    1053-1058): a class unusable as a margin, and more than one penalty.
    ``ad_margin`` admits an ad margin, which mgcv refuses on both counts and
    hea's te and ti build."""
    if ad_margin and spec["bs"] == "ad":
        return
    if mg.te_ok == 0:
        raise ValueError("attempt to use unsuitable marginal smooth class")
    if len(mg.S) > 1:
        raise ValueError(
            "Sorry, tensor products of smooths with multiple penalties are "
            "not supported."
        )


def _te_reparam_margin(
    X: np.ndarray, S_list: list[np.ndarray], x_vals: np.ndarray, predict_basis
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray | None]:
    """Reparameterize a margin to spread basis evenly in x (matches mgcv's
    `np=TRUE` path at smooth.r:796-822).
    """
    np_cols = X.shape[1]
    lo, hi = float(np.min(x_vals)), float(np.max(x_vals))
    # seq(min(x), max(x), length = np)
    knt = np.concatenate(
        [[lo], lo + np.arange(1, np_cols - 1) * ((hi - lo) / (np_cols - 1)), [hi]]
    )
    P = predict_basis(knt)
    sv = r_svd(P)
    d = sv["d"]
    if d[-1] / d[0] < float(np.finfo(float).eps) ** 0.66:
        warnings.warn("reparameterization unstable for margin: not done", stacklevel=2)
        return X, S_list, None
    # sv$v %*% (t(sv$u)/sv$d), then Xm %*% XP and t(XP) %*% Sm %*% XP
    XP = r_matprod(sv["v"], np.ascontiguousarray(sv["u"].T) / d[:, None])
    X_new = r_matprod(X, XP)
    XPt = np.ascontiguousarray(XP.T)
    S_new = [r_matprod(r_matprod(XPt, S), XP) for S in S_list]
    return X_new, S_new, XP


def _tensor_prod_X(Xm: list[np.ndarray]) -> np.ndarray:
    """Row-wise Kronecker / Khatri-Rao product of margin X matrices, mgcv's
    `tensor.prod.model.matrix`: ith row = X[0][i,] %x% X[1][i,] %x% ...
    (margin 0 outermost). Formed from the last margin back, as
    ``mgcv_tensor_mm`` (mat.c:299-334) does, so with three or more margins
    each entry is ``X[0] * (X[1] * (... * X[m-1]))``."""
    n = Xm[0].shape[0]
    out = Xm[-1]
    for Xk in reversed(Xm[:-1]):
        out = (Xk[:, :, None] * out[:, None, :]).reshape(n, Xk.shape[1] * out.shape[1])
    return out


def _tensor_prod_S(
    Sm_lists: list[list[np.ndarray]],
) -> tuple[list[np.ndarray], list[int]]:
    """mgcv ``tensor.prod.penalties`` (smooth.r): each marginal penalty
    Kronecker-lifted over the identities of the other margins, in margin
    order, then made exactly symmetric as ``(M + t(M))/2``; a single margin's
    penalty is returned as it is. A margin with several penalties (mgcv
    stops on those, smooth.r:773) has each one lifted. Also returns the
    margin each penalty came from."""
    m = len(Sm_lists)
    if m == 1:
        return [np.asarray(S, dtype=float) for S in Sm_lists[0]], [0] * len(Sm_lists[0])
    dims = [Sm_lists[i][0].shape[0] for i in range(m)]
    out: list[np.ndarray] = []
    pen_margin: list[int] = []
    for i in range(m):
        for S in Sm_lists[i]:
            M: np.ndarray | None = None
            for j in range(m):
                blk = S if j == i else np.eye(dims[j])
                M = blk if M is None else np.kron(M, blk)
            assert M is not None
            out.append(0.5 * (M + M.T))  # always square (kron of squares)
            pen_margin.append(i)
    return out, pen_margin


def _te_construct(
    specs: list[dict],
    data: pl.DataFrame,
    *,
    mc_list: list[bool],
    do_np: bool,
    knots: dict | None = None,
    xt: Mapping | None = None,
) -> tuple[np.ndarray, list[np.ndarray], _TensorRawBasis, list[np.ndarray], bool, bool]:
    """``smooth.construct.tensor.smooth.spec`` (smooth.r:741-887) on margin
    specs: each margin built (centred when its ``mc`` is set) and checked,
    reparameterized when ``np``, its penalty scaled by its largest
    eigenvalue; returns the row tensor product ``X``, the tensor penalties
    less those of ``fx`` margins, the predict-time raw basis, the margin
    designs, whether a margin's constraint has no rows (so a te needs none,
    smooth.r:778), ``plot.me``, and the tensor's declared ``(rank,
    null.space.dim)`` when a margin declares its own, else None (the fit
    counts them from the penalties, which gives the same numbers)."""
    Xm: list[np.ndarray] = []
    Sm_lists: list[list[np.ndarray]] = []  # per-margin penalty lists (≥1)
    margin_raws: list[_RawBasis] = []
    no_con = False
    plot_me = True
    d: list[int] = []
    r: list[float] = []
    declares = False
    for i, spec in enumerate(specs):
        mg = _te_margin(spec, data, knots=knots, xt=xt)
        if mc_list[i]:
            mg = _te_margin_centred(mg, built_here=_te_margin_built_here(spec))
        _te_margin_check(mg, spec, ad_margin=True)
        # d[i], r[i], nr[i] (smooth.r:775-777): only a margin that declares
        # its null space apart from its penalty (re) moves the tensor's
        # from the count
        declares = declares or mg.null_space_dim is not None
        if len(mg.S) == 1:
            d.append(mg.S[0].shape[0])
            r.append(mg.rank if mg.rank is not None else _r_penalty_rank(mg.S[0]))
        if mg.te_ok == 2:
            plot_me = False
        no_con = no_con or mg.no_con
        Xi, Si_list, raw_i = mg.X, mg.S, mg.raw

        # np=TRUE SVD reparam — 1-D, single-penalty, non-noterp margins only
        # (ad is multi-penalty and has no mgcv reparam analog, mgcv stopping
        # on it at smooth.r:773, so it keeps the parameterisation as built)
        if do_np and len(spec["term"]) == 1 and not mg.noterp and len(Si_list) == 1:
            x_vals = data[spec["term"][0]].to_numpy().astype(float)
            Xi, Si_list, XP = _te_reparam_margin(Xi, Si_list, x_vals, mg.predict)
            if XP is not None:
                raw_i = _LinearTransformRawBasis(inner=raw_i, M=XP)

        scaled = []
        for S in Si_list:
            # Sm[[i]]/eigen(Sm[[i]], symmetric=TRUE, only.values=TRUE)$values[1]
            top = float(r_eigen_sym(S, only_values=True)[0])
            scaled.append(S / top if top > 0 else S)

        Xm.append(Xi)
        Sm_lists.append(scaled)
        margin_raws.append(raw_i)

    X = _tensor_prod_X(Xm)
    S_list, pen_margin = _tensor_prod_S(Sm_lists)

    declared = None
    if declares and len(d) == len(specs):
        # r <- max.rank*r/d (smooth.r:826-827), less the fx margins', and
        # null.space.dim <- prod(nr) (smooth.r:882), 0 with an re margin
        max_rank = math.prod(d)
        declared = (
            [int(max_rank * r[i] / d[i]) for i in range(len(d)) if not specs[i]["fx"]],
            0,
        )
    for idx in reversed(range(len(S_list))):
        if specs[pen_margin[idx]]["fx"]:
            del S_list[idx]
    raw = _TensorRawBasis(margins=margin_raws)
    return X, S_list, raw, Xm, no_con, plot_me, declared


def _build_te_smooth(
    call: Call,
    data: pl.DataFrame,
    *,
    inter: bool = False,
    mc: list[bool] | None = None,
    matrix_arg: bool = False,
    knots: dict | None = None,
    xt: Mapping | None = None,
) -> list[SmoothBlock]:
    """`te(...)` / `ti(...)` constructor."""
    specs = _te_parse_margins(call, data)
    n_bases = len(specs)

    if inter:
        # ``object$mc[i]`` for each margin (smooth.r:746-764): no recycling,
        # entries past the last margin unused, a missing or NA one an error
        mc_list = (
            [True] * n_bases
            if mc is None
            else [mc[i] if i < len(mc) else None for i in range(n_bases)]
        )
        if any(v is None for v in mc_list):
            raise ValueError("missing value where TRUE/FALSE needed")
    else:
        mc_list = [False] * n_bases
    # tero (bam.r:2037-2054, applied to every tensor.smooth.spec - te and ti
    # - at bam.r:2259): on the discrete=True path the margins (with their
    # ``mc``) are reordered so the largest ``bs.dim`` is last, the last of
    # equals winning. The non-discrete path keeps the user's order.
    label = _smooth_label(call)
    term_all = _smooth_term_vars(call)
    if _TERO_CV.get():
        order = _tero_order(specs)
        if order != list(range(n_bases)):
            # tero relabels a reordered tensor from its margins' terms
            specs = [specs[i] for i in order]
            mc_list = [mc_list[i] for i in order]
            term_all = [t for sp in specs for t in sp["term"]]
            label = f"{call.fn}({','.join(term_all)})"

    np_flag = call.kwargs.get("np")
    do_np = True
    if np_flag is not None:
        do_np = _te_cast_bool(np_flag)

    X, S_list, tensor_raw, Xm, no_con, plot_me, declared = _te_construct(
        specs, data, mc_list=mc_list, do_np=do_np, knots=knots, xt=xt
    )
    cls = "tensor.smooth"

    # an interaction's margins carry the constraints, the term none
    # (smooth.r:879), and a te needs none when a margin's constraint has
    # no rows (smooth.r:778)
    con = _NO_CON if inter or no_con else None
    attrs: dict[str, object] = {
        "plot_me": plot_me,
        "fixed": all(sp["fx"] for sp in specs),
    }
    if not matrix_arg:
        attrs["margin_X"] = Xm
    if declared is not None:
        attrs["rank"], attrs["null_space_dim"] = list(declared[0]), declared[1]
    return _apply_by_and_absorb(
        call,
        data,
        X,
        S_list,
        cls,
        term_all,
        raw_basis=tensor_raw,
        label=label,
        con=con,
        attrs=attrs,
    )


def _build_ti_smooth(
    call: Call,
    data: pl.DataFrame,
    knots: dict | None = None,
    matrix_arg: bool = False,
    xt: Mapping | None = None,
) -> list[SmoothBlock]:
    """`ti(...)` — like te but each margin is centered (absorb.cons
    applied) before the tensor, and the outer absorb.cons is skipped.
    """
    mc_src = call.kwargs.get("mc")
    if mc_src is None or (isinstance(mc_src, Name) and mc_src.ident == "NULL"):
        mc_vals = None
    else:
        mc_vals = [_r_as_logical1(v) for v in _te_arg_vec(mc_src)]
    return _build_te_smooth(
        call,
        data,
        inter=True,
        mc=mc_vals,
        matrix_arg=matrix_arg,
        knots=knots,
        xt=xt,
    )


def _t2_margin_raw_and_rank(
    spec: dict,
    data: pl.DataFrame,
    knots: Mapping | None = None,
) -> tuple[np.ndarray, np.ndarray, int, _RawBasis]:
    """Build a t2 margin (no absorb.cons) and return `(X, S, rank, raw)`.
    The marginal penalty rank determines the range/null split used by
    `t2.model.matrix`. ``raw`` is the corresponding `_RawBasis` for the
    bare margin (predict-time replay). ``knots`` is ``gam(knots=)``, keyed
    by covariate, which t2 gives each margin (smooth.r:1045-1051).
    """
    mcall = _te_make_margin_call(spec)
    bs = spec["bs"]
    term = spec["term"]
    knots_vec = knots.get(term[0]) if knots and len(term) == 1 else None
    if bs == "cr":
        X, S_list, kn = _cr_raw(mcall, data, term, knots_vec=knots_vec)
        S = 0.5 * (S_list[0] + S_list[0].T)
        rank = X.shape[1] - 2
        raw = _CRRawBasis(term=term[0], knots=kn)
        return X, S, rank, raw
    if bs == "cc":
        X, S_list, kn, BD = _cc_raw(mcall, data, term, knots_vec=knots_vec)
        S = 0.5 * (S_list[0] + S_list[0].T)
        rank = X.shape[1] - 1  # cc null.space.dim = 1
        raw = _CCRawBasis(term=term[0], knots=kn, BD=BD)
        return X, S, rank, raw
    if bs == "cp":
        X, S_list, kn, ord_ = _cp_raw(mcall, data, term, knots_vec=knots_vec)
        S = 0.5 * (S_list[0] + S_list[0].T)
        rank = X.shape[1] - 1  # cp null.space.dim = 1
        raw = _CPRawBasis(term=term[0], knots=kn, ord_=ord_)
        return X, S, rank, raw
    if bs == "ps":
        X, S_list, kn, m0 = _ps_raw(mcall, data, term, knots_vec=knots_vec)
        S = 0.5 * (S_list[0] + S_list[0].T)
        rank = X.shape[1] - _ps_order_m(mcall)[1]  # null.space.dim = penalty order
        raw = _PSRawBasis(term=term[0], knots=kn, m0=m0)
        return X, S, rank, raw
    if bs == "bs":
        X, S_list, kn, m0 = _bs_raw(mcall, data, term, knots_vec=knots_vec)
        S = 0.5 * (S_list[0] + S_list[0].T)
        rank = X.shape[1] - _bs_order_m(mcall)[1]  # null.space.dim = penalty order
        raw = _BSRawBasis(term=term[0], knots=kn, m0=m0)
        return X, S, rank, raw
    if bs == "tp":
        X, S_list, M, k, rank, state = _tp_raw(mcall, data, term, knots=knots)
        S = 0.5 * (S_list[0] + S_list[0].T)
        raw = _TPRawBasis(
            term=list(term),
            shift=state["shift"],
            Xu=state["Xu"],
            m=state["m"],
            d=state["d"],
            M=M,
            k=k,
            UZ=state["UZ"],
            w=state["w"],
        )
        return X, S, rank, raw
    raise NotImplementedError(f"t2 margin with bs={bs!r} not yet supported")


def _t2_model_matrix(
    Xm: list[np.ndarray],
    ranks: list[int],
) -> tuple[np.ndarray, list[int]]:
    """Port of mgcv's `t2.model.matrix` with `full=FALSE, ord=NULL`."""
    n = Xm[0].shape[0]

    def _row_kron(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        pa, pb = A.shape[1], B.shape[1]
        return (A[:, :, None] * B[:, None, :]).reshape(n, pa * pb)

    r0 = ranks[0]
    Z0 = Xm[0][:, :r0]
    null0_exists = r0 < Xm[0].shape[1]
    blocks: list[np.ndarray] = [Z0]
    if null0_exists:
        blocks.append(Xm[0][:, r0:])
    no_null = not null0_exists

    for i in range(1, len(Xm)):
        ri = ranks[i]
        Zi = Xm[i][:, :ri]
        null_i_exists = ri < Xm[i].shape[1]
        if not null_i_exists:
            no_null = True
        Ni = Xm[i][:, ri:] if null_i_exists else None
        new_blocks: list[np.ndarray] = []
        for Xii in blocks:
            new_blocks.append(_row_kron(Xii, Zi))
        if null_i_exists:
            for Xii in blocks:
                new_blocks.append(_row_kron(Xii, Ni))
        blocks = new_blocks

    sub_cols = [B.shape[1] for B in blocks]
    X = np.concatenate(blocks, axis=1)
    if not no_null:
        sub_cols = sub_cols[:-1]
    return X, sub_cols


def _build_t2_smooth(
    call: Call,
    data: pl.DataFrame,
    knots: dict | None = None,
    xt: Mapping | None = None,
) -> list[SmoothBlock]:
    """`t2(...)` — Wood's alternative tensor product
    (``smooth.construct.t2.smooth.spec``, smooth.r:1033-1135)."""
    specs = _te_parse_margins(call, data)

    Xm: list[np.ndarray] = []
    ranks: list[int] = []
    margin_raws: list[_RawBasis] = []
    P_per_margin: list[np.ndarray] = []
    no_con = False
    plot_me = True
    for spec in specs:
        if _te_margin_built_here(spec) and spec["bs"] != "ad":
            Xi_raw, Si, ri, raw_i = _t2_margin_raw_and_rank(spec, data, knots=knots)
        else:
            mg = _te_margin(spec, data, knots=knots, xt=xt)
            _te_margin_check(mg, spec)
            if mg.te_ok == 2:
                plot_me = False
            no_con = no_con or mg.no_con
            assert mg.rank is not None
            Xi_raw, Si, ri, raw_i = mg.X, mg.S[0], mg.rank, mg.raw
        Xi_np, _D, P_i = _nat_param(Xi_raw, Si, rank=ri, type_=3, unit_fnorm=True)
        Xm.append(Xi_np)
        ranks.append(ri)
        margin_raws.append(raw_i)
        P_per_margin.append(P_i)

    X_raw_full, sub_cols = _t2_model_matrix(Xm, ranks)
    nsc = len(sub_cols)
    p = X_raw_full.shape[1]

    cx = [0]
    for s in sub_cols:
        cx.append(cx[-1] + s)
    S_list: list[np.ndarray] = []
    for j in range(nsc):
        D = np.zeros(p)
        D[cx[j] : cx[j + 1]] = 1.0
        S_list.append(np.diag(D))

    # the penalties' null space: the columns after the penalized ones
    nup = sum(sub_cols)
    null_dim = p - nup
    cls = "t2.smooth"
    label = _smooth_label(call)
    term_all = _smooth_term_vars(call)

    t2_raw = _T2RawBasis(margins=margin_raws, P_per_margin=P_per_margin, ranks=ranks)
    # The constraint acts on the null space only (smooth.r:1112-1116):
    # none without one or when a margin's constraint has no rows
    # (smooth.r:1072-1073), the last coefficient set to zero when it has
    # dimension 1, else the sum to zero over the null columns, absorbed by
    # the partial (indi) route. Prediction uses the sum to zero over all
    # columns, ``Cp = colSums(X)`` (smooth.r:1127-1128).
    if no_con or null_dim == 0:
        con, Cp = _NO_CON, None
    else:
        Cp = r_colsums(X_raw_full).reshape(1, -1)
        if null_dim == 1:
            con = _SmoothCon("zero", col=p - 1)
        else:
            C = np.concatenate([np.zeros(nup), r_colsums(X_raw_full[:, nup:])])
            con = _SmoothCon("matrix", C=C.reshape(1, -1))
    return _apply_by_and_absorb(
        call,
        data,
        X_raw_full,
        S_list,
        cls,
        term_all,
        raw_basis=t2_raw,
        label=label,
        con=con,
        Cp=Cp,
        attrs={"plot_me": plot_me},
    )


def _smooth_matrix_vars(call: Call, data: pl.DataFrame) -> list[str]:
    """Collect the matrix-typed arg variables for one smooth call."""
    out: list[str] = []
    cols = set(data.columns)
    for a in call.args:
        if isinstance(a, Name) and a.ident in cols and is_matrix_col(data[a.ident]):
            out.append(a.ident)
    return out


def _check_rank(
    X: np.ndarray,
    S_list: list[np.ndarray],
) -> tuple[
    np.ndarray, list[np.ndarray], np.ndarray | None, list[int] | None, int | None
]:
    """smoothCon's ``check.rank`` after the summation convention
    (smooth.r:4275-4297): R's pivoted Cholesky of ``crossprod(X)`` plus the
    penalties, each over its one norm, gives the rank ``r``; the columns
    past ``r`` are dropped from X and every penalty, whose ranks are then
    their own pivoted Choleskys' and the smooth's null space that of the
    reduced penalty sum. Returns ``(X, S_list, keep_mask, ranks,
    null_space_dim)``, the last three None when nothing is dropped. A term
    without penalties (``fx = TRUE``) fails at ``sml[[1]]$S[[1]]``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        XX = r_crossprod(X)
        XX = XX / r_norm(XX)
        if not S_list:
            raise ValueError("subscript out of bounds")
        St = S_list[0] / r_norm(S_list[0])
        for S in S_list[1:]:
            St = St + S / r_norm(S)
    _R, _piv, r = r_chol(XX + St, pivot=True)
    p = XX.shape[1]
    if r >= p:
        return X, S_list, None, None, None
    keep = np.arange(p) < r
    S_new = [S[np.ix_(keep, keep)] for S in S_list]
    ranks = [r_chol(S, pivot=True)[2] for S in S_new]
    null_space_dim = r - r_chol(St[np.ix_(keep, keep)], pivot=True)[2]
    return X[:, keep], S_new, keep, ranks, null_space_dim


def _extract_data_pack(
    data: pl.DataFrame,
    term: list[str],
    matrix_vars: list[str],
    n: int,
    m: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """mgcv ``ExtractData`` packing for a matrix-argument smooth
    (smooth.r:3708-3741). When the first term is a matrix, the stacked
    covariate rows - R's column-major long form, row ``l*n + i`` - are
    reduced by ``uniquecombs`` (smooth.r:156-235) to their unique
    combinations in first-occurrence order, compared by value for a single
    variable and by their ``as.character`` text for several, a factor by its
    level codes. A vector term is recycled over the matrix columns, as
    ``data.frame`` does. The packing is kept only if it leaves fewer than
    ``0.9*n*m`` rows.

    Returns ``(rows, ind)`` in that long form (:func:`long_form_view`):
    ``rows[u]`` is the row holding unique combination ``u`` and ``ind[r]``
    the combination of row ``r``; ``None`` when nothing is packed.
    """
    if not term or term[0] not in matrix_vars:
        return None
    cols = []
    for v in term:
        if v in matrix_vars:
            cols.append(matrix_to_2d(data[v]).astype(float).T.reshape(-1))
            continue
        col = data[v]
        if _is_factor_like(col):
            # uniquecombs compares a factor by its level codes (smooth.r:173)
            code = {lv: i + 1.0 for i, lv in enumerate(_factor_levels(col))}
            vals = np.array([code.get(x, math.nan) for x in col.to_list()])
        else:
            vals = col.to_numpy().astype(float)
        cols.append(np.tile(vals, m))
    return _pack_unique_rows(cols)


def _pack_unique_rows(cols: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    """ExtractData's packing of the covariate columns ``cols``, all of one
    length ``N`` (smooth.r:3726-3735): ``uniquecombs`` (smooth.r:156-235)
    gives their unique rows in order of first occurrence, compared by value
    for one column and by their ``as.character`` text for several, and the
    packing is kept only if fewer than ``0.9*N`` rows are unique. Returns
    ``(rows, ind)`` as :func:`_extract_data_pack` does."""
    from ._rformat import r_as_character

    N = len(cols[0])
    if len(cols) == 1:
        _u, first, inv = np.unique(cols[0], return_index=True, return_inverse=True)
    else:
        codes = []
        for c in cols:
            vals, inv_c = np.unique(c, return_inverse=True)
            _k, key_id = np.unique(np.array(r_as_character(vals)), return_inverse=True)
            codes.append(np.asarray(key_id).reshape(-1)[np.asarray(inv_c).reshape(-1)])
        _u, first, inv = np.unique(
            np.column_stack(codes), axis=0, return_index=True, return_inverse=True
        )
    first = np.asarray(first).reshape(-1)
    order = np.argsort(first, kind="stable")
    if not len(order) < N * 0.9:
        return None
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return first[order], rank[np.asarray(inv).reshape(-1)]


def _summation_apply_blocks(
    blocks: list[SmoothBlock],
    n: int,
    m: int,
    matrix_vars: list[str],
    long_data: pl.DataFrame,
    no_outer_cons: bool = False,
    pack_ind: np.ndarray | None = None,
    X_basis: np.ndarray | None = None,
) -> list[SmoothBlock]:
    """mgcv ``smoothCon`` for a matrix-argument (summation convention) smooth
    (smooth.r:3770-4051), on each raw block. ``b.X`` is the constructor's
    ``sm$X``: one row per unique covariate combination when the data were
    packed (``pack_ind`` maps every long-form row to its combination), else
    one row per long-form row. ``X_basis`` is the constructor's ``sm$X``
    when ``b.X`` is its prediction matrix on other data (smoothCon's
    ``dataX``, a smooth with an ``id``): the constraint, the column a
    sweep-and-drop removes and the penalty scaling come from it, as they
    are fixed before ``dataX`` replaces ``sm$X`` (smooth.r:3822-3893). In
    smoothCon's order:

    * ``C = colMeans(sm$X)`` (smooth.r:3829) and, for ``sparse.cons = -1``,
      the least-variable column to drop (smooth.r:3836-3837), unless the
      block carries a constraint of its own (``sum_con``);
    * scale.penalty from ``sm$X`` (smooth.r:3879-3886);
    * the constraint is dropped when the row sums ``L1`` of the by matrix
      vary, unless it is always applied (a point constraint), in which case
      ``meanL1`` is not kept either (smooth.r:3923-3943);
    * sweep-and-drop, if used, is applied to ``sm$X`` before the by and the
      summation (smooth.r:3942-3962);
    * by-multiply and summation over the ``m`` columns, accumulated in order
      as ``colSums`` does (smooth.r:3997-4024);
    * the constraint is absorbed into the summed design
      (smooth.r:4076-4120), and ``check.rank`` (smooth.r:4035) follows.
    """
    out: list[SmoothBlock] = []
    mvars = tuple(matrix_vars)
    sparse_cons = _SPARSE_CONS_CV.get()
    eps = float(np.finfo(float).eps)
    for b in blocks:
        X0 = b.X
        if pack_ind is None and X0.shape[0] != n * m:
            raise RuntimeError(
                f"matrix-arg summation: builder for {b.label!r} returned X "
                f"with {X0.shape[0]} rows, expected n*m = {n * m}"
            )
        if pack_ind is not None and X0.shape[0] <= int(pack_ind.max()):
            raise RuntimeError(
                f"matrix-arg summation: builder for {b.label!r} returned X "
                f"with {X0.shape[0]} rows for {int(pack_ind.max()) + 1} "
                "unique covariate combinations"
            )
        p0 = X0.shape[1]
        Xb = X0 if X_basis is None else X_basis
        C0 = r_colsums(Xb, mean=True) if p0 else np.zeros(0)
        S_list = list(b.S)
        S_list, S_scale = _scale_penalty(Xb, S_list)
        drop_cons = False
        by_mask = b.spec.by if b.spec is not None else None
        by_arr = None
        if by_mask is not None:
            by_col = _eval_by(by_mask.expr, long_data, matrix_arg=by_mask.matrix_arg)[0]
            by_arr = (
                by_col.to_numpy()
                if isinstance(by_col, pl.Series)
                else np.asarray(by_col)
            )
            by_arr = by_arr.astype(float)
        # smooth.r:3917-3933: L1 the row sums of the by matrix, all ones
        # without a by
        con = b.sum_con
        supplied = con is not None and con.kind != "none"
        mean_l1 = None
        if supplied and con.always:
            drop_cons = False
        else:
            by_mat = np.ones((n, m)) if by_arr is None else by_arr.reshape(m, n).T
            L1 = r_matprod(by_mat, np.ones((m, 1)))[:, 0]
            sd_L1 = math.sqrt(r_var(L1)) if n > 1 else 0.0
            drop_cons = sd_L1 > r_mean(L1) * eps * 1000.0
            mean_l1 = None if drop_cons else r_mean(L1)
        abs_T = None
        use_cons = (
            not no_outer_cons
            and not (con is not None and con.kind == "none")
            and not drop_cons
            and p0 > 0
        )
        if use_cons and sparse_cons == -1 and not supplied:
            vcol = (
                np.array([r_var(Xb[:, j]) for j in range(p0)])
                if Xb.shape[0] > 1
                else np.zeros(p0)
            )
            drop = int(np.argmin(vcol))
            keep = np.ones(p0, dtype=bool)
            keep[drop] = False
            X0 = X0[:, keep] - C0[keep][None, :]
            S_list = [S[np.ix_(keep, keep)] for S in S_list]
            abs_T = _SweepDropTransform(drop_idx=drop, C_minus=C0[keep])
        X_long = X0[pack_ind] if pack_ind is not None else X0
        if by_arr is not None:
            X_long = X_long * by_arr[:, None]
        X3 = X_long.reshape(m, n, X_long.shape[1])
        X_summed = 0.0 + X3[0] if pack_ind is not None else X3[0].copy()
        for col in range(1, m):
            X_summed = X_summed + X3[col]
        # the prediction constraint, absent when the fit's is dropped
        # (smooth.r:3932), first and on the summed design (smooth.r:4060-4073)
        Xp = Sp = abs_Tp = None
        if b.sum_cp is not None and not drop_cons:
            Xp, Sp, abs_Tp = _absorb_sumzero(X_summed, S_list, C=b.sum_cp, full=True)
        if use_cons and supplied:
            X_summed, S_list, abs_T = _absorb_con(X_summed, S_list, con)
        elif use_cons and sparse_cons != -1:
            X_summed, S_list, abs_T = _absorb_sumzero(X_summed, S_list, C=C0)
        if abs_Tp is not None:
            abs_T = abs_Tp
        X_summed, S_list, keep_mask, ranks, nsd = _check_rank(X_summed, S_list)
        if keep_mask is not None and Xp is not None:
            # check.rank drops the same columns of Xp and Sp (smooth.r:4289-4290)
            Xp = Xp[:, keep_mask]
            Sp = [S[np.ix_(keep_mask, keep_mask)] for S in Sp]
        if b.spec is not None:
            b.spec.summation_dim = m
            b.spec.matrix_vars = mvars
            b.spec.summation_term = tuple(b.term)
            b.spec.absorb = abs_T
            b.spec.mean_l1 = mean_l1
            b.spec.Xp, b.spec.Sp = Xp, Sp
            if keep_mask is not None:
                if b.spec.keep_cols is not None:
                    composed = np.zeros_like(b.spec.keep_cols)
                    composed[b.spec.keep_cols] = keep_mask
                    b.spec.keep_cols = composed
                else:
                    b.spec.keep_cols = keep_mask
        # smoothCon changes only the smooth's X, penalties and their scale,
        # and after a check.rank drop its ranks and null space
        # (smooth.r:3897-3941, 4031-4047, 4275-4297); its other fields stay
        if ranks is None:
            out.append(replace(b, X=X_summed, S=S_list, S_scale=S_scale))
        else:
            out.append(
                replace(
                    b,
                    X=X_summed,
                    S=S_list,
                    S_scale=S_scale,
                    rank=ranks,
                    null_space_dim=nsd,
                )
            )
    return out


def _construct_smooth(
    call: Call,
    d: pl.DataFrame,
    *,
    knots: dict | None = None,
    xt: Mapping | None = None,
    matrix_arg: bool = False,
) -> list[SmoothBlock]:
    """``smooth.construct``'s dispatch on the smooth's class, each
    constructor then run through smoothCon (:func:`_apply_by_and_absorb`).
    ``knots`` and ``xt`` are :func:`materialize_smooths`'s."""
    if call.fn in ("te", "ti", "t2"):
        if call.fn == "te":
            return _build_te_smooth(call, d, matrix_arg=matrix_arg, knots=knots, xt=xt)
        if call.fn == "ti":
            return _build_ti_smooth(call, d, knots=knots, matrix_arg=matrix_arg, xt=xt)
        return _build_t2_smooth(call, d, knots=knots, xt=xt)
    bs = _smooth_bs(call)
    if bs == "re":
        return _build_re_smooth(call, d, xt=xt)
    if bs == "cr":
        return _build_cr_smooth(call, d, knots=knots)
    if bs == "cs":
        return _build_cs_smooth(call, d, knots=knots)
    if bs == "cc":
        return _build_cc_smooth(call, d, knots=knots)
    if bs == "tp":
        return _build_tp_smooth(call, d, knots=knots)
    if bs == "ts":
        return _build_ts_smooth(call, d, knots=knots)
    if bs == "ds":
        return _build_ds_smooth(call, d, knots=knots)
    if bs == "sos":
        return _build_sos_smooth(call, d, knots=knots)
    if bs == "ps":
        return _build_ps_smooth(call, d, knots=knots)
    if bs == "cp":
        return _build_cp_smooth(call, d, knots=knots)
    if bs == "bs":
        return _build_bs_smooth(call, d, knots=knots)
    if bs == "gp":
        return _build_gp_smooth(call, d, knots=knots)
    if bs == "fs":
        return _build_fs_smooth(call, d, xt=xt, knots=knots)
    if bs == "sz":
        return _build_sz_smooth(call, d, xt=xt, knots=knots)
    if bs == "ad":
        return _build_ad_smooth(call, d, knots=knots)
    if bs == "mrf":
        return _build_mrf_smooth(call, d, xt=xt, knots=knots)
    raise NotImplementedError(
        f"smooth bs={bs!r} (class dispatch for {_smooth_label(call)}) "
        "not yet implemented"
    )


def materialize_smooths(
    expanded: ExpandedFormula,
    data: pl.DataFrame,
    *,
    sparse_cons: int = 0,
    tero: bool = False,
    knots: dict | None = None,
    xt: Mapping | None = None,
    mod_con: int = 0,
    id_links_bases: bool = True,
) -> list[list[SmoothBlock]]:
    """Materialize each smooth in `expanded.smooths` to one or more blocks.

    Returns a list parallel to `expanded.smooths`; each entry is the list of
    SmoothBlock that mgcv's smoothCon returns for that spec. Most smooths
    produce exactly one block; `by = <factor>` with `id` yields n_levels.

    Smooth args may be plain column names (``s(x)``) or expressions
    (``s(I(b.depth^.5))``, ``s(log(x))``). Expressions are deparsed to a
    synthesised column name, NA-dropped on their underlying source
    columns, then materialised into ``data`` once before the per-smooth
    builders run. Predict-time replay uses the same machinery via
    :func:`_apply_smooth_arg_exprs` against the new dataframe.

    Matrix-typed arguments (``Array(Float64, m)`` columns — mgcv's
    summation convention, Wood §7.4.1) trigger a long-form expansion: the
    per-bs builder is dispatched against an n*m-row view of ``data``, then
    each returned block's X is row-block-summed back to (n, p). The
    block's BasisSpec records ``summation_dim=m`` so :meth:`predict_mat`
    replays the same expansion at predict time.

    ``sparse_cons`` (default 0, matching ``gam`` and ``bam(discrete=TRUE)``):
    selects mgcv's ``smoothCon(sparse.cons=...)`` regime. ``-1`` switches the
    identifiability constraint absorber to sweep-drop, the path
    ``bam(discrete=FALSE)`` follows. Stored in a context var consumed inside
    ``_apply_by_and_absorb`` and ``_summation_apply_blocks``.

    ``mod_con`` is gam.setup's ``modCon``: 2 (bam) fits a smooth with a
    separate prediction constraint (t2) in its prediction basis.

    ``id_links_bases`` is gam.setup's ``idLinksBases``: when False a smooth
    with an ``id`` is set up on its own data like any other, and only its
    smoothing parameters are linked (gam.control's ``idLinksBases``, and
    ``bam(discrete = TRUE)``, bam.r:2402).

    ``knots`` (mgcv's ``gam(..., knots=list(...))``): a dict keyed by covariate
    name, handed to every constructor, which reads its covariates' entries
    the mgcv way (``smooth.construct.*``): cr/cc/ps/cp/bs/ad a knot vector or
    a length-2 range, tp/ds/sos/gp the basis's knot locations, mrf its
    regions. te/ti/t2 hand it to their margins and fs/sz to their base
    smooth; re ignores it.
    """
    referenced: set[str] = set()
    for c in expanded.smooths:
        for a in c.args:
            if isinstance(a, Name):
                if a.ident in data.columns:
                    referenced.add(a.ident)
            else:
                _collect_name_idents(a, referenced)
    referenced &= set(data.columns)
    if referenced:
        ref_no_matrix = [c for c in referenced if not is_matrix_col(data[c])]
        if ref_no_matrix:
            data = data.drop_nulls(subset=ref_no_matrix)

    expr_map = _smooth_arg_expr_map(expanded)
    if expr_map:
        data = _apply_smooth_arg_exprs(data, expr_map)

    def _dispatch(
        call: Call,
        d: pl.DataFrame,
        *,
        matrix_arg: bool = False,
    ) -> list[SmoothBlock]:
        return _construct_smooth(call, d, knots=knots, xt=xt, matrix_arg=matrix_arg)

    # ---- id pre-pass (mgcv gam.setup, mgcv.r:1199-1229) -------------------
    # Under idLinksBases, repeat-id smooths are cloned from the first smooth
    # with that id (same bs/k/m/xt; own term/by), and every smooth with an
    # id builds its basis from the POOLED covariate values of its group and
    # evaluates its model matrix on its own data by the prediction path
    # (smoothCon's n=/dataX= path, smooth.r:3888-3894), a group of one
    # included, so linked terms share knots AND penalty scaling. The sp
    # linkage itself (one λ per group, mgcv's L matrix) lives in the
    # fitters.
    calls = list(expanded.smooths)
    id_groups: dict[str, list[int]] = {}
    for i, c in enumerate(calls):
        idv = _smooth_id_value(c) if id_links_bases else None
        if idv is not None:
            id_groups.setdefault(idv, []).append(i)
    call_group: dict[int, str] = {}
    for idv, members in id_groups.items():
        base_call = calls[members[0]]
        for i in members:
            call_group[i] = idv
        for i in members[1:]:
            calls[i] = _clone_smooth_spec(base_call, calls[i])
    id_shared: dict[str, dict] = {}

    def _summation_vars(call: Call) -> list[str]:
        mvars = _smooth_matrix_vars(call, data)
        if mvars and not _smooth_sum_conv(call, xt) and _smooth_bs(call) == "re":
            # the re constructor's model.matrix gives one column per
            # matrix column and n rows, so smoothCon sums nothing
            # (smooth.r:3897)
            return []
        return mvars

    def _dispatch_matrix(call: Call, mvars: list[str]) -> list[SmoothBlock]:
        long_data, n_orig, m = long_form_view(data, mvars)
        whole = not _smooth_sum_conv(call, xt)
        # under xt$sumConv = FALSE ExtractData leaves the matrices whole and
        # unpacked, and the constructor reads them as matrices
        pack = (
            None
            if whole
            else _extract_data_pack(data, _smooth_term_vars(call), mvars, n_orig, m)
        )
        build_data = long_data if pack is None else long_data[pack[0]]
        ma_token = _MATRIX_ARG_CV.set(True)
        wm_token = _WHOLE_MATRIX_CV.set((n_orig, m) if whole else None)
        try:
            blocks = _dispatch(call, build_data, matrix_arg=True)
        finally:
            _WHOLE_MATRIX_CV.reset(wm_token)
            _MATRIX_ARG_CV.reset(ma_token)
        return _summation_apply_blocks(
            blocks,
            n_orig,
            m,
            mvars,
            long_data,
            no_outer_cons=(call.fn == "ti"),
            pack_ind=None if pack is None else pack[1],
        )

    def _dispatch_id_linked(idv: str, i: int) -> list[SmoothBlock]:
        group = id_groups[idv]
        base_call = calls[group[0]]
        call_i = calls[i]
        mvars_i = _summation_vars(call_i)
        rec = id_shared.get(idv)
        if rec is None:
            basis_frame = _id_basis_frame([calls[j] for j in group], data)
            cap: dict = {}
            cap_token = _ID_RAW_CAPTURE.set(cap)
            try:
                _dispatch(
                    base_call,
                    basis_frame,
                    matrix_arg=bool(_summation_vars(base_call)),
                )
            finally:
                _ID_RAW_CAPTURE.reset(cap_token)
            if ("X" not in cap or cap.get("raw") is None) and len(group) == 1:
                if mvars_i:
                    return _dispatch_matrix(call_i, mvars_i)
                return _dispatch(call_i, data)
            if "X" not in cap or cap.get("raw") is None:
                raise NotImplementedError(
                    f"{_smooth_label(base_call)}: id= linkage is not "
                    "implemented for this smooth class (constructor does "
                    "not expose a shareable raw basis)."
                )
            # mgcv rescales S against the pooled-construction X *before*
            # the dataX replacement (smooth.r:3870-3877) so all linked
            # smooths carry identical penalties (and the same S.scale —
            # clone.smooth.spec copies the whole smooth object).
            cap["S_scaled"], cap["S_scale"] = _scale_penalty(cap["X"], cap["S"])
            rec = id_shared[idv] = cap
        base_vars = _smooth_term_vars(base_call)
        my_vars = _smooth_term_vars(call_i)
        raw_i = (
            rec["raw"]
            if my_vars == base_vars
            else _RenamedRawBasis(
                raw=rec["raw"],
                rename=dict(zip(my_vars, base_vars)),
            )
        )
        if mvars_i:
            # Predict.matrix3 on the smooth's own data, which ExtractData
            # reads in long form and packs as at construction; smoothCon
            # then applies the by variable and the summation
            # (smooth.r:3888-3894, 3895-3904)
            long_i, n_i, m_i = long_form_view(data, mvars_i)
            pack_i = _extract_data_pack(data, my_vars, mvars_i, n_i, m_i)
            build_i = long_i if pack_i is None else long_i[pack_i[0]]
            X_i = np.asarray(raw_i.eval(build_i), dtype=float)
            ma_token = _MATRIX_ARG_CV.set(True)
            try:
                raw_blocks = _apply_by_and_absorb(
                    call_i,
                    data,
                    X_i,
                    list(rec["S"]),
                    rec["cls"],
                    my_vars,
                    raw_basis=raw_i,
                    con=rec.get("con"),
                    attrs=rec.get("attrs"),
                )
            finally:
                _MATRIX_ARG_CV.reset(ma_token)
            return _summation_apply_blocks(
                raw_blocks,
                n_i,
                m_i,
                mvars_i,
                long_i,
                no_outer_cons=(call_i.fn == "ti"),
                pack_ind=None if pack_i is None else pack_i[1],
                X_basis=rec["X"],
            )
        eval_frame = pl.DataFrame(
            [data[mv].rename(bv) for mv, bv in zip(my_vars, base_vars)]
        )
        X_i = np.asarray(rec["raw"].eval(eval_frame), dtype=float)
        S_i = [np.array(S, dtype=float, copy=True) for S in rec["S_scaled"]]
        # ``C_source=rec["X"]``: mgcv fixes the sum-to-zero constraint from
        # the pooled-construction X (smooth.r:3848) before the dataX
        # replacement, so every linked smooth absorbs against the SAME
        # constraint vector — without this the absorbed bases differ
        # non-orthogonally and log|H+S|/log|S|+ (hence the REML score)
        # shift by a constant even though the fit is identical.
        return _apply_by_and_absorb(
            call_i,
            data,
            X_i,
            S_i,
            rec["cls"],
            my_vars,
            raw_basis=raw_i,
            pre_scaled=True,
            C_source=rec["X"],
            S_scale=list(rec["S_scale"]),
            con=rec.get("con"),
            Cp=rec.get("Cp"),
            attrs=rec.get("attrs"),
        )

    token = _SPARSE_CONS_CV.set(int(sparse_cons))
    tero_token = _TERO_CV.set(bool(tero))
    mod_con_token = _MOD_CON_CV.set(int(mod_con))
    xt_token = _GAM_XT_CV.set(xt)
    try:
        out: list[list[SmoothBlock]] = []
        for i, call in enumerate(calls):
            if i in call_group:
                blocks = _dispatch_id_linked(call_group[i], i)
            elif mvars := _summation_vars(call):
                blocks = _dispatch_matrix(call, mvars)
            else:
                blocks = _dispatch(call, data)
            out.append(blocks)
        return out
    finally:
        _GAM_XT_CV.reset(xt_token)
        _TERO_CV.reset(tero_token)
        _MOD_CON_CV.reset(mod_con_token)
        _SPARSE_CONS_CV.reset(token)


# ---------------------------------------------------------------------------
# Matrix-argument carrier (mgcv summation convention support)
# ---------------------------------------------------------------------------
#
# mgcv lets you pass an n×m matrix as a `s()` / `te()` argument; the smooth's
# linear-predictor contribution at row i becomes ``Σ_k f(X[i, k], …)`` —
# integrating the smooth over the second dimension. Wood §7.4.1's chicago
# distributed-lag model (`te(pm10, lag, k=c(10,5))` with both as n×6) is the
# canonical example.
#
# Carrier: a polars ``Array(Float64, m)`` column. The user can either build
# the DataFrame directly with such columns or pass a dict of mixed 1-D / 2-D
# arrays to ``normalize_data`` which packs them. ``Array`` (fixed-shape) is
# preferred over ``List`` so ``.to_numpy()`` returns a contiguous (n, m)
# float matrix without iterating row-by-row.


def is_matrix_col(s: pl.Series) -> bool:
    """True if ``s`` is a fixed-shape Array(Float64, m) column."""
    dt = s.dtype
    return isinstance(dt, pl.Array) and dt.inner == pl.Float64


def matrix_to_2d(s: pl.Series) -> np.ndarray:
    """Materialize an ``Array(Float64, m)`` series as an (n, m) ndarray."""
    if not is_matrix_col(s):
        raise TypeError(
            f"column {s.name!r} is not a matrix column (got dtype {s.dtype})"
        )
    return s.to_numpy().astype(float)


def normalize_data(
    data: pl.DataFrame | Mapping[str, np.ndarray | list | pl.Series],
) -> pl.DataFrame:
    """Convert a polars DataFrame or a dict of arrays into a polars
    DataFrame where 2-D ndarray entries become ``Array(Float64, m)``
    columns (matrix-arg carriers) and 1-D entries become ``Float64``.

    Mirrors mgcv's ``data=list(...)`` convention where matrix entries
    encode the summation-convention dimension. Pass-through if ``data``
    is already a polars DataFrame — caller is responsible for any matrix
    columns being typed as ``Array(Float64, m)``.
    """
    if isinstance(data, pl.DataFrame):
        return data
    if not isinstance(data, Mapping):
        raise TypeError(
            f"data must be a polars DataFrame or a mapping of arrays, "
            f"got {type(data).__name__}"
        )

    n_ref: int | None = None
    series: dict[str, pl.Series] = {}
    for name, val in data.items():
        if isinstance(val, pl.Series):
            arr = val
            n_here = arr.len()
            series[name] = arr
        else:
            arr_np = np.asarray(val)
            if arr_np.ndim == 1:
                n_here = arr_np.shape[0]
                series[name] = pl.Series(name, arr_np)
            elif arr_np.ndim == 2:
                n_here, m = arr_np.shape
                series[name] = pl.Series(
                    name,
                    arr_np.astype(float),
                    dtype=pl.Array(pl.Float64, m),
                )
            else:
                raise ValueError(
                    f"data column {name!r}: ndim must be 1 or 2, got ndim={arr_np.ndim}"
                )
        if n_ref is None:
            n_ref = n_here
        elif n_here != n_ref:
            raise ValueError(
                f"data column {name!r} has length {n_here}, "
                f"expected {n_ref} (mismatched row counts across columns)"
            )
    return pl.DataFrame(series)


def long_form_view(
    data: pl.DataFrame,
    matrix_vars: list[str],
) -> tuple[pl.DataFrame, int, int]:
    """Expand a DataFrame to long form for matrix-arg evaluation, in R's
    order: a matrix argument is read as the vector ``c(X)``, column after
    column, so for each row i of the original (n rows) and each k in
    0..m-1 the long-form position is ``k*n + i``:

      * matrix variables: position ``k*n + i`` carries ``data[var][i, k]``.
      * scalar variables: recycled m times, as R recycles a length-n vector
        against ``n*m`` values — position ``k*n + i`` carries
        ``data[var][i]``.

    Returns ``(long_df, n, m)``. All ``matrix_vars`` must be matrix
    columns of identical width m; the function raises otherwise.
    """
    if not matrix_vars:
        raise ValueError("long_form_view requires at least one matrix variable")
    arrs: list[np.ndarray] = []
    widths: set[int] = set()
    for v in matrix_vars:
        a = matrix_to_2d(data[v])
        arrs.append(a)
        widths.add(a.shape[1])
    if len(widths) != 1:
        raise ValueError(
            f"matrix variables {matrix_vars} have inconsistent widths "
            f"{sorted(widths)} — summation convention requires identical m"
        )
    n = arrs[0].shape[0]
    m = widths.pop()
    long_cols: dict[str, np.ndarray] = {}
    for v, a in zip(matrix_vars, arrs):
        long_cols[v] = a.T.reshape(n * m).astype(float)
    matrix_set = set(matrix_vars)
    for col in data.columns:
        if col in matrix_set:
            continue
        s = data[col]
        if is_matrix_col(s):
            a = matrix_to_2d(s)
            if a.shape != (n, m):
                long_cols[col] = np.tile(a[:, 0], m)
            else:
                long_cols[col] = a.T.reshape(n * m)
        else:
            long_cols[col] = np.tile(s.to_numpy(), m)
    return pl.DataFrame(long_cols), n, m


@dataclass(slots=True)
class Design:
    """Bundle returned by ``prepare_design``.

    Attributes
    ----------
    expanded : ExpandedFormula
        Output of ``formula.expand`` for the parsed formula. Pass this
        to downstream materializers (``materialize_bars`` for gmm,
        ``materialize_smooths`` for gam) so they share the same parse.
    data : polars.DataFrame
        Input data with rows dropped where the response or any
        RHS-referenced column is NA. Row positions align with ``X``
        and ``y``.
    X : polars.DataFrame
        Materialized fixed-effect design with R-canonical column names.
    y : polars.Series or None
        Response column, with NA rows dropped. For non-trivial LHS
        expressions, holds the *evaluated* response (e.g. log(y));
        the Series name is the deparsed LHS source. ``None`` for a
        one-sided formula (``~ x``).
    response : str or None
        Response label — bare column name for ``y ~ ...`` formulas,
        deparsed LHS source (e.g. ``"medFPQ^0.25"``) otherwise; ``None``
        for a one-sided formula.
    keep : numpy.ndarray or None
        Boolean mask over the input rows of those kept by the NA policy,
        ``None`` when every row is kept.
    """

    expanded: ExpandedFormula
    data: pl.DataFrame
    X: pl.DataFrame
    y: pl.Series
    response: str
    param_assign: list[int] = None
    X_values: np.ndarray | None = None
    X_names: list[str] | None = None
    keep: np.ndarray | None = None


_LHS_FUNCS: dict[str, callable] = {
    "log": np.log,
    "log2": np.log2,
    "log10": np.log10,
    "exp": r_exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
}


def _lhs_referenced_cols(node, columns: set[str]) -> set[str]:
    """Walk an LHS AST and collect ``Name`` idents that exist in ``data``."""
    out: set[str] = set()

    def visit(n):
        if isinstance(n, Name):
            if n.ident in columns:
                out.add(n.ident)
            return
        if isinstance(n, Literal):
            return
        if isinstance(n, Paren):
            visit(n.expr)
            return
        if isinstance(n, UnaryOp):
            visit(n.operand)
            return
        if isinstance(n, BinOp):
            visit(n.left)
            visit(n.right)
            return
        if isinstance(n, Call):
            for a in n.args:
                visit(a)
            for v in n.kwargs.values():
                visit(v)
            return

    visit(node)
    return out


def _eval_lhs_values(node, data: pl.DataFrame):
    """An LHS AST's values in R's arithmetic: IEEE ``+ - * /``, ``R_pow``
    for ``^``, libm for the functions (nulls read as NaN)."""
    if isinstance(node, Name):
        if node.ident not in data.columns:
            raise KeyError(f"LHS references unknown column {node.ident!r}")
        return data[node.ident].to_numpy().astype(float)
    if isinstance(node, Literal):
        if node.kind != "num":
            raise NotImplementedError(f"LHS literal kind {node.kind!r} not supported")
        return float(node.value)
    if isinstance(node, Paren):
        return _eval_lhs_values(node.expr, data)
    if isinstance(node, UnaryOp):
        e = _eval_lhs_values(node.operand, data)
        if node.op == "-":
            return -np.asarray(e, dtype=float)
        if node.op == "+":
            return e
        raise NotImplementedError(f"LHS unary op {node.op!r} not supported")
    if isinstance(node, BinOp):
        L = np.asarray(_eval_lhs_values(node.left, data), dtype=float)
        R = np.asarray(_eval_lhs_values(node.right, data), dtype=float)
        if node.op == "+":
            return L + R
        if node.op == "-":
            return L - R
        if node.op == "*":
            return L * R
        if node.op == "/":
            return L / R
        if node.op == "^":
            return _rpow_ew(L, R)
        raise NotImplementedError(f"LHS binary op {node.op!r} not supported")
    if isinstance(node, Call):
        if node.ns is not None:
            _check_namespace(node)
        if node.kwargs:
            raise NotImplementedError(
                f"LHS call {node.fn}() with kwargs is not supported"
            )
        if node.fn == "I":
            if len(node.args) != 1:
                raise ValueError("I() takes exactly one argument")
            return _eval_lhs_values(node.args[0], data)
        if node.fn == "cbind":
            raise NotImplementedError(
                "multi-column response cbind() (e.g. for binomial trials) "
                "is not yet supported on the LHS"
            )
        if node.fn in _LHS_FUNCS:
            if len(node.args) != 1:
                raise ValueError(f"{node.fn}() takes exactly one argument on LHS")
            v = np.asarray(_eval_lhs_values(node.args[0], data), dtype=float)
            return _LHS_FUNCS[node.fn](v)
        raise NotImplementedError(
            f"LHS function {node.fn}() not supported "
            f"(allowed: I, {', '.join(sorted(_LHS_FUNCS))})"
        )
    raise NotImplementedError(f"LHS contains unsupported node {type(node).__name__}")


def _eval_lhs_series(node, data: pl.DataFrame, name: str) -> pl.Series:
    """The response an LHS expression gives on ``data`` as a Series called
    ``name``: a column (possibly in ``I()``/parentheses) as it is, otherwise
    :func:`_eval_lhs_values`'s doubles, null wherever a referenced column
    is."""
    inner = node
    while isinstance(inner, Paren) or (
        isinstance(inner, Call) and inner.fn == "I" and len(inner.args) == 1
    ):
        inner = inner.expr if isinstance(inner, Paren) else inner.args[0]
    if isinstance(inner, Name):
        if inner.ident not in data.columns:
            raise KeyError(f"LHS references unknown column {inner.ident!r}")
        return data[inner.ident].alias(name)
    with np.errstate(all="ignore"):
        v = _eval_lhs_values(node, data)
    s = pl.Series(
        name, np.broadcast_to(np.asarray(v, dtype=float), (len(data),)).copy()
    )
    null = np.zeros(len(data), dtype=bool)
    for c in _lhs_referenced_cols(node, set(data.columns)):
        null |= data[c].is_null().to_numpy()
    if null.any():
        s = s.scatter(np.flatnonzero(null), None)
    return s


def _na_mask_with_matrix_cols(
    data: pl.DataFrame,
    na_cols: set[str],
) -> np.ndarray:
    """Boolean keep-mask for rows with no NA across ``na_cols``."""
    n = data.height
    keep = np.ones(n, dtype=bool)
    for col in na_cols:
        s = data[col]
        if is_matrix_col(s):
            a = matrix_to_2d(s)
            keep &= ~np.any(np.isnan(a), axis=1)
        else:
            arr = s.to_numpy()
            if np.issubdtype(arr.dtype, np.floating):
                keep &= ~np.isnan(arr)
            else:
                keep &= ~s.is_null().to_numpy()
    return keep


def _multivariate_lhs_specs(lhs) -> list[tuple[str, Node]] | None:
    """Response columns for a multivariate LHS, else ``None``."""
    if isinstance(lhs, Call) and lhs.fn == "cbind" and not lhs.kwargs:
        return [(deparse(a), a) for a in lhs.args]
    return None


def prepare_design(
    formula: str,
    data: pl.DataFrame | Mapping[str, np.ndarray | list | pl.Series],
    *,
    contrasts: Mapping[str, str] | None = None,
    na_action: str = "omit",
    basis_state: dict | None = None,
) -> Design:
    """Parse a formula, expand, and materialize the fixed-effect design.

    ``na_action`` mirrors R's ``na.action`` for rows with NA in the response or
    any referenced column:

    * ``"omit"`` (default, R's ``na.omit``) / ``"exclude"`` — drop NA rows; the
      design is complete-case. (``exclude`` differs from ``omit`` only in that R
      *pads accessors back to the original length*, which is the model's job —
      ``prepare_design`` builds the same complete-case design for both.)
    * ``"fail"`` (R's ``na.fail``) — raise if any NA is present.
    * ``"pass"`` (R's ``na.pass``) — keep every row untouched (NA flows into
      ``X``/``y``).

    All three outputs (``Design.data``, ``Design.X``, ``Design.y``) share the
    same row ordering.

    A one-sided formula (``~ x``, R's ``model.matrix(~ x, data)``) builds
    the design alone. The LHS may be either a bare column name or a small
    expression R/mgcv accepts: arithmetic (``y/100``, ``y^0.25``), unary minus,
    one-arg transforms (``log``, ``log2``, ``log10``, ``exp``,
    ``sqrt``, ``abs``), and ``I(expr)``. The deparsed LHS becomes
    the response label (``Design.response``) so downstream printers
    can show e.g. ``medFPQ^0.25`` rather than a placeholder name.

    ``data`` may be a polars DataFrame or a mapping of name → 1-D / 2-D
    ndarray; 2-D entries become matrix columns (``Array(Float64, m)``),
    enabling mgcv's matrix-argument summation convention for ``s()`` and
    ``te()`` smooths (Wood §7.4.1's distributed-lag models).

    ``contrasts`` mirrors R's ``model.matrix(contrasts.arg=)`` — a mapping from
    factor-column name to either a contrast *name* (``"contr.sum"``, …) or a
    custom contrast *matrix* (``np.ndarray`` of shape ``(k, m)``, or a
    ``(matrix, column_names)`` tuple), overriding the default coding for
    matching bare-name factor references. The process-wide default pair is
    :func:`set_default_contrasts` (R's ``options(contrasts)``). In-formula
    ``C(...)`` wraps still win (R semantics).
    """
    data = normalize_data(data)
    f_parsed = parse(formula)

    columns = set(data.columns)
    if f_parsed.lhs is None:
        response_label = None
        lhs_cols = set()
    elif isinstance(f_parsed.lhs, Name):
        response_label = f_parsed.lhs.ident
        lhs_cols = {f_parsed.lhs.ident} & columns
    else:
        response_label = deparse(f_parsed.lhs)
        lhs_cols = _lhs_referenced_cols(f_parsed.lhs, columns)

    expanded = expand(f_parsed, data_columns=list(data.columns))

    _na = {
        "omit": "omit",
        "na.omit": "omit",
        "exclude": "omit",
        "na.exclude": "omit",
        "fail": "fail",
        "na.fail": "fail",
        "pass": "pass",
        "na.pass": "pass",
    }.get(str(na_action))
    if _na is None:
        raise ValueError(
            "na_action must be one of 'omit' / 'exclude' / 'fail' "
            f"/ 'pass'; got {na_action!r}"
        )
    na_cols = (referenced_columns(expanded) | lhs_cols) & columns
    row_keep = None
    if na_cols and _na != "pass":
        keep = _na_mask_with_matrix_cols(data, na_cols)
        if not keep.all():
            if _na == "fail":
                raise ValueError("missing values in object")  # R: na.fail
            data_clean = data.filter(pl.Series(keep))
            row_keep = keep
        else:
            data_clean = data
    else:
        data_clean = data  # "pass": keep NA rows untouched

    if f_parsed.lhs is None:
        y = None
    elif isinstance(f_parsed.lhs, Name):
        y = data_clean[f_parsed.lhs.ident]
    else:
        y = _eval_lhs_series(f_parsed.lhs, data_clean, response_label)

    with with_contrasts(contrasts):
        X_values, X_names, param_assign = _build_design(
            expanded, data_clean, drop_na=False, basis_state=basis_state
        )
    X = (
        pl.DataFrame()
        if X_values is None
        else pl.from_numpy(X_values, schema=X_names, orient="row")
    )
    return Design(
        expanded=expanded,
        data=data_clean,
        X=X,
        y=y,
        response=response_label,
        param_assign=param_assign,
        X_values=X_values,
        X_names=X_names,
        keep=row_keep,
    )
