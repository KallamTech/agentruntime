"""Safe arithmetic evaluator — the ``calc`` tool.

Whitelisted Python-``ast`` walker: BinOp / UnaryOp / Constant / Call
with a fixed math namespace. No name lookups outside the whitelist,
no attribute access, no strings, no comparisons.
"""

from __future__ import annotations

import ast
import logging
import math
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

_MAX_BATCH = 50

log = logging.getLogger(__name__)


def _round(value: Any, digits: Any = None) -> Any:
    if isinstance(value, int) and isinstance(digits, int) and value.bit_length() < -digits * 3:
        return 0
    return round(value, digits)


_ALLOWED_FUNCS: Dict[str, Any] = {
    "abs": abs,
    "round": _round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "pow": math.pow,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "floor": math.floor,
    "ceil": math.ceil,
    "trunc": math.trunc,
    "hypot": math.hypot,
    "gcd": math.gcd,
    "fabs": math.fabs,
    "copysign": math.copysign,
    "degrees": math.degrees,
    "radians": math.radians,
}

_ALLOWED_CONSTS: Dict[str, Any] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
}

_ALLOWED_BINOPS: tuple = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
)
_ALLOWED_UNARYOPS: tuple = (ast.UAdd, ast.USub)


class _CalcError(ValueError):
    pass


# Bounds the work one expression can cause: a power whose result would have
# more digits than this is refused instead of computed.
_MAX_RESULT_DIGITS = 4000


def _number(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _CalcError("arithmetic needs numbers (lists are only allowed as function arguments)")
    return value


def _eval_node(node: ast.AST, *, as_argument: bool = False) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise _CalcError(f"unsupported constant type: {type(node.value).__name__}")
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise _CalcError(f"operator not allowed: {type(node.op).__name__}")
        return _apply_binop(
            node.op, _number(_eval_node(node.left)), _number(_eval_node(node.right))
        )
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARYOPS):
            raise _CalcError(f"unary operator not allowed: {type(node.op).__name__}")
        val = _number(_eval_node(node.operand))
        return +val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_CONSTS:
            return _ALLOWED_CONSTS[node.id]
        raise _CalcError(f"name not allowed: {node.id!r}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise _CalcError("only bare function calls are allowed (no attribute access)")
        fname = node.func.id
        fn = _ALLOWED_FUNCS.get(fname)
        if fn is None:
            raise _CalcError(f"function not allowed: {fname!r}")
        args = [_eval_node(a, as_argument=True) for a in node.args]
        if node.keywords:
            raise _CalcError("keyword arguments are not allowed")
        return fn(*args)
    if isinstance(node, (ast.Tuple, ast.List)) and as_argument:
        return [_number(_eval_node(e)) for e in node.elts]
    raise _CalcError(f"expression node not allowed: {type(node).__name__}")


def _apply_binop(op: ast.operator, left: Any, right: Any) -> Any:
    if isinstance(op, ast.Add):
        return left + right
    if isinstance(op, ast.Sub):
        return left - right
    if isinstance(op, ast.Mult):
        return left * right
    if isinstance(op, ast.Div):
        return left / right
    if isinstance(op, ast.FloorDiv):
        return left // right
    if isinstance(op, ast.Mod):
        return left % right
    if isinstance(op, ast.Pow):
        if (
            isinstance(left, int)
            and isinstance(right, int)
            and right > 0
            and abs(left) > 1
            and right * math.log10(abs(left)) > _MAX_RESULT_DIGITS
        ):
            raise _CalcError(f"result too large (over {_MAX_RESULT_DIGITS} digits)")
        power = left**right
        if isinstance(power, complex):
            raise ValueError("math domain error")
        return power
    raise _CalcError(f"unsupported binop: {type(op).__name__}")


def _format_result(value: Any) -> str:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, float):
        if value == int(value) and abs(value) < 1e16:
            return f"{int(value)}"
        return f"{value:.12g}"
    return str(value)


def evaluate_expression(expression: str) -> Dict[str, Any]:
    """Parse + evaluate a math expression. Raises ``_CalcError`` on
    any disallowed node."""
    if not expression or not expression.strip():
        raise _CalcError("empty expression")
    if len(expression) > 500:
        raise _CalcError("expression too long (max 500 chars)")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise _CalcError(f"syntax error: {exc.msg}") from exc
    result = _eval_node(tree)
    return {"result": result, "formatted": _format_result(result)}


def _eval_one(expression: str) -> Dict[str, Any]:
    try:
        out = evaluate_expression(expression)
    except _CalcError as exc:
        return {"expression": expression, "error": str(exc)}
    except Exception as exc:
        log.exception("calc: evaluation crashed on %r", expression)
        return {"expression": expression, "error": f"evaluation failed: {exc}"}
    return {"expression": expression, **out}


def create_calc_tool():
    @tool
    def calc(
        expression: Optional[str] = None,
        expressions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate one or MANY math expressions exactly. USE THIS for
        any arithmetic the answer relies on; LLM prose arithmetic
        flips digits, miscarries, loses cents.

        BATCH your expressions in a single call. Whenever you have
        more than one calculation to do, pass ``expressions`` (a
        list). Calling ``calc`` many times in a row for one
        expression each is a bad pattern that wastes turns.

        Examples:
        - Single:  ``calc(expression="2450 * 0.19")``
        - Batch:   ``calc(expressions=["a-b", "c*d", "e/f"])``

        Args:
            expression: A single Python-syntax math expression. Use
                for a one-off calculation.
            expressions: A list of expressions (max 50). Preferred
                when you have several: one round-trip instead of many.
            (Pass exactly one of ``expression`` or ``expressions``.)

            Supported: operators ``+ - * / // % **``; functions ``abs
            round min max sum sqrt pow exp log log10 log2 sin cos
            tan asin acos atan atan2 floor ceil trunc hypot gcd
            fabs copysign degrees radians``; constants ``pi e tau
            inf``. No variables / attributes / strings.

        Returns:
            Single: ``{"expression": <input>, "result": <number>,
            "formatted": <string>}``, or ``{"expression": <input>,
            "error": <message>}`` on invalid input.

            Batch: ``{"results": [ <same shape per expression> ]}``,
            each entry independent so one bad expression doesn't fail
            the batch.
        """
        # Reject the shape errors before running anything.
        if expression is None and not expressions:
            return {"error": "pass either 'expression' or 'expressions'"}
        if expression is not None and expressions:
            return {
                "error": ("pass exactly one of 'expression' or 'expressions', not both"),
            }
        if expressions is not None:
            if not isinstance(expressions, list):
                return {"error": "'expressions' must be a list of strings"}
            if len(expressions) > _MAX_BATCH:
                return {
                    "error": (
                        f"batch too large: {len(expressions)} > {_MAX_BATCH}. "
                        "Split into smaller batches."
                    ),
                }
            return {"results": [_eval_one(str(e)) for e in expressions]}
        return _eval_one(expression or "")

    return calc
