"""Calculator: evaluates arithmetic by walking an allowlisted syntax tree (never eval/exec)."""
from __future__ import annotations

import ast
import math
import operator
import re

from pydantic import Field

from tools.base import StrictArgs, ToolContext, ToolError, ToolSpec

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil,
          "log": math.log10, "ln": math.log, "min": min, "max": max}
_CONSTS = {"pi": math.pi, "e": math.e}


class CalculatorArgs(StrictArgs):
    expression: str = Field(min_length=1, max_length=300,
                            description="Arithmetic such as '(1200*12)/7', '18% of 2500', 'sqrt(2)', 'max(3,9)'.")


def _normalise(expr: str) -> str:
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**").replace("−", "-")
    expr = re.sub(r"(?<=\d),(?=\d{3}(\D|$))", "", expr)
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(.])", r"(\1/100)", expr)
    return re.sub(r"\bof\b", "*", expr, flags=re.IGNORECASE)


def _eval(node: ast.AST, depth: int = 0):
    if depth > 50:
        raise ToolError("Expression is nested too deeply.")
    if isinstance(node, ast.Expression):
        return _eval(node.body, depth + 1)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval(node.left, depth + 1), _eval(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or (abs(left) > 1e6 and right > 10)):
            raise ToolError("That power is too large.")
        try:
            value = _BINOPS[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise ToolError("Division by zero.") from exc
        if isinstance(value, complex) or abs(value) > 1e100:
            raise ToolError("The result is not a usable real number.")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand, depth + 1))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
            and not node.keywords and 1 <= len(node.args) <= 10):
        args = [_eval(a, depth + 1) for a in node.args]
        try:
            if node.func.id == "round" and len(args) == 2:
                return round(args[0], int(args[1]))
            if node.func.id not in ("min", "max") and len(args) != 1:
                raise ToolError(f"{node.func.id}() takes one number.")
            return _FUNCS[node.func.id](*args)
        except (ValueError, OverflowError) as exc:
            raise ToolError(f"{node.func.id}() is not defined for that value.") from exc
    raise ToolError("Only numbers, + - * / // % ** ( ), percentages and sqrt/abs/round/floor/ceil/log/ln/min/max "
                    "are allowed.")


def calculate(ctx: ToolContext, args: CalculatorArgs) -> dict:
    try:
        tree = ast.parse(_normalise(args.expression), mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"'{args.expression}' is not a valid expression.") from exc
    value = _eval(tree)
    if isinstance(value, float):
        value = int(value) if value.is_integer() and abs(value) < 1e15 else round(value, 10)
    return {"expression": args.expression, "result": value}


TOOLS = [ToolSpec("calculator", "Evaluate a mathematical expression exactly. Use it for every calculation.",
                  CalculatorArgs, calculate, "math")]
