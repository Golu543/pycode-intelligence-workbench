"""Static upper bounds for a deliberately small subset of built-in str calls."""

import ast
from dataclasses import dataclass
from typing import Callable, Optional

from app.analyzers.complexity_classes import ComplexityClass


# Parameters are positional unless listed in the keyword set. All names refer
# to built-in methods of an established str receiver, never to arbitrary
# user methods with the same spelling.
STRING_METHODS = {
    "find": (("sub", "start", "end"), 1, ()),
    "rfind": (("sub", "start", "end"), 1, ()),
    "partition": (("sep",), 1, ()),
    "rpartition": (("sep",), 1, ()),
    "split": (("sep", "maxsplit"), 0, ("sep", "maxsplit")),
    "rsplit": (("sep", "maxsplit"), 0, ("sep", "maxsplit")),
    "replace": (("old", "new", "count"), 2, ("count",)),
    "join": (("iterable",), 1, ()),
}


@dataclass(frozen=True)
class StringMethodCost:
    time: ComplexityClass
    auxiliary: ComplexityClass
    result: ComplexityClass
    explanation: str


def _fixed_text(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _fixed_index(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) is int


def _term(*factors: str) -> ComplexityClass:
    # Unit factors denote source constants, not runtime cost dimensions.
    expression = "*".join(factor for factor in factors if factor != "1") or "1"
    return ComplexityClass.from_big_o(f"O({expression})")


def _size(node: ast.AST, variable: str) -> str:
    return "1" if _fixed_text(node) else variable


def _bind(method: str, call: ast.Call) -> Optional[dict[str, ast.AST]]:
    parameters, required, keywords = STRING_METHODS[method]
    if len(call.args) > len(parameters) or any(isinstance(a, ast.Starred) for a in call.args):
        return None
    bound = dict(zip(parameters, call.args))
    for keyword in call.keywords:
        if keyword.arg not in keywords or keyword.arg in bound:
            return None
        bound[keyword.arg] = keyword.value
    if any(name not in bound for name in parameters[:required]):
        return None
    if any(not _fixed_index(bound[name]) for name in ("start", "end", "count", "maxsplit") if name in bound):
        return None
    return bound


def model_string_method(
    call: ast.Call, builtin_type: Callable[[ast.AST], Optional[str]]
) -> Optional[StringMethodCost]:
    """Model valid direct calls from proven evidence; never evaluate source."""
    if not isinstance(call.func, ast.Attribute):
        return None
    method = call.func.attr
    receiver = call.func.value
    if method not in STRING_METHODS or builtin_type(receiver) != "str":
        return None
    bound = _bind(method, call)
    if bound is None:
        return None

    source = _size(receiver, "s")
    constant = ComplexityClass.constant()
    if method == "join":
        items = bound["iterable"]
        if isinstance(items, (ast.Tuple, ast.List)):
            if any(
                isinstance(item, ast.Starred) or builtin_type(item) != "str"
                for item in items.elts
            ):
                return None
            cardinality = "1"
            text = "1" if all(_fixed_text(item) for item in items.elts) else "t"
            separators = _term(source) if len(items.elts) >= 2 else constant
            auxiliary = constant
        else:
            kind = builtin_type(items)
            if kind not in {"list", "tuple", "str"}:
                return None
            # For exact str iteration the item count and total text length
            # share a dimension. CPython materializes its characters for join.
            cardinality = _size(items, "k")
            text = cardinality if kind == "str" else "t"
            separators = _term(cardinality, source)
            auxiliary = _term(cardinality) if kind == "str" else constant
        result = ComplexityClass.dominant_of(_term(text), separators)
        time = ComplexityClass.dominant_of(_term(cardinality), result)
        return StringMethodCost(time, auxiliary, result,
                                "join scans k items and copies t characters plus separators (k*s)")

    pattern = bound.get("sub", bound.get("sep", bound.get("old")))
    whitespace = method in {"split", "rsplit"} and (
        pattern is None or isinstance(pattern, ast.Constant) and pattern.value is None
    )
    if not whitespace and (pattern is None or builtin_type(pattern) != "str"):
        return None
    # A fixed separator reduces to a source scan. For a variable substring use
    # a safe comparison bound rather than asserting a tight interpreter bound.
    pattern_size = "1" if whitespace else _size(pattern, "p")
    search = _term(source, pattern_size)
    # CPython may widen the separator/needle to the source's Unicode width.
    search_auxiliary = _term(pattern_size)

    if method in {"find", "rfind"}:
        return StringMethodCost(search, search_auxiliary, constant,
                                "substring search is bounded by s*p and returns a scalar")
    if method == "replace":
        replacement = bound["new"]
        if builtin_type(replacement) != "str":
            return None
        # At most s+1 matches, including the empty old string case. The
        # coarse upper bound intentionally does not specialize literal count.
        result = ComplexityClass.dominant_of(
            _term(source), _term(source, _size(replacement, "r"))
        )
        # Width normalization can keep widened inputs or an intermediate
        # output buffer alive. The output bound dominates source/replacement.
        auxiliary = ComplexityClass.dominant_of(search_auxiliary, result)
        return StringMethodCost(ComplexityClass.dominant_of(search, result), auxiliary, result,
                                "replacement scans s*p and may copy s*r characters across up to s+1 matches")
    # Partition and split copy at most the source length (and split may
    # return a linear number of strings). They do not copy the input pattern.
    result = _term(source)
    return StringMethodCost(ComplexityClass.dominant_of(search, result), search_auxiliary, result,
                            "split/partition scans the source and returns at most O(s) string/container storage")


def scale_string_call(
    multiplier: ComplexityClass, bound: ComplexityClass
) -> ComplexityClass:
    """Distribute loop work across independent terms (e.g. s*p + s*r)."""
    if multiplier.category in {"unknown", "unsupported"}:
        return multiplier
    if bound.category in {"unknown", "unsupported"}:
        return bound

    def terms(cost: ComplexityClass):
        return [ComplexityClass.from_big_o(f"O({term.strip()})")
                for term in cost.big_o[2:-1].split("+")]

    composed = ComplexityClass.dominant_of(*(
        ComplexityClass.multiply(outer, inner)
        for outer in terms(multiplier)
        for inner in terms(bound)
    ))
    # The generic symbolic product can construct a tight monomial even if
    # its operands are only upper bounds. String models never assert theta.
    return ComplexityClass.from_big_o(composed.big_o, is_tight=False)
