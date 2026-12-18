"""Step 4: Restricted Python AST Decimal math evaluator with unit compatibility checks."""

from __future__ import annotations

import ast
import re
from decimal import Decimal, DivisionByZero, InvalidOperation, ROUND_HALF_UP
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class CalculationError(ValueError):
    """Base error for AST calculation failures."""


class UnsafeCalculationError(CalculationError):
    """Raised when an expression contains disallowed AST syntax or operations."""


class UnitMismatchError(CalculationError):
    """Raised when incompatible physical or currency units are combined."""


_DIMENSIONLESS_UNITS = {"", "none", "count", "qty", "unit", "units", "pcs", "ea", "each", "item", "items"}
_CURRENCY_ALIASES = {
    "$": "USD",
    "usd": "USD",
    "us$": "USD",
    "eur": "EUR",
    "€": "EUR",
    "gbp": "GBP",
    "£": "GBP",
    "cad": "CAD",
    "aud": "AUD",
}
_MASS_ALIASES = {"kg": "kg", "kilogram": "kg", "kilograms": "kg", "lb": "lbs", "lbs": "lbs", "ton": "tons", "tons": "tons"}
_TIME_ALIASES = {"hr": "hrs", "hrs": "hrs", "hour": "hrs", "hours": "hrs", "day": "days", "days": "days", "mo": "months", "month": "months", "months": "months"}
_RATE_ALIASES = {"%": "%", "pct": "%", "percent": "%", "percentage": "%"}


def normalize_unit(unit: str | None) -> str | None:
    """Normalize currency/quantity unit aliases into canonical forms (None = dimensionless)."""
    if unit is None:
        return None
    cleaned = unit.strip()
    low = cleaned.lower()
    if low in _DIMENSIONLESS_UNITS:
        return None
    for table in (_CURRENCY_ALIASES, _MASS_ALIASES, _TIME_ALIASES, _RATE_ALIASES):
        if low in table:
            return table[low]
    return low


class CalculationOperand(BaseModel):
    """Single reported operand extracted verbatim from evidence."""

    name: str
    reported_value: Decimal
    raw_text: str
    unit: str | None = None
    source_chunk_id: UUID | None = None

    @field_validator("reported_value", mode="before")
    @classmethod
    def _coerce_decimal(cls, v: object) -> Decimal:
        if isinstance(v, Decimal):
            return v
        if isinstance(v, (int, float)):
            return Decimal(str(v))
        if isinstance(v, str):
            # a percentage operand stays in points: '15.1%' -> 15.1
            cleaned = v.strip().replace(",", "").replace("\u2212", "-").lstrip("$€£").removesuffix("%").strip()
            negative = cleaned.startswith("(") and cleaned.endswith(")")  # accounting negative: (354)
            try:
                num = Decimal(cleaned[1:-1].lstrip("$€£") if negative else cleaned)
            except InvalidOperation:  # not a ValueError: pydantic would let it escape as a crash
                raise ValueError(f"Cannot convert {v!r} to Decimal") from None
            return -num if negative else num
        raise ValueError(f"Cannot convert {v!r} to Decimal")


class CalculationPlan(BaseModel):
    """Structured arithmetic plan separated cleanly from final computed values."""

    expression: str
    operands: list[CalculationOperand] = Field(default_factory=list)
    expected_unit: str | None = None
    operation_kind: Literal["arithmetic", "percentage", "ratio", "custom"] = "arithmetic"
    precision: int | None = Field(default=None, ge=0, le=12)


class CalculationResult(BaseModel):
    """Deterministic AST evaluation result keeping reported operands separate from calculated output."""

    expression: str
    reported_operands: dict[str, str]
    calculated_value: str
    calculated_decimal: Decimal
    unit: str | None = None
    unit_compatible: bool = True
    error: str | None = None


_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.UAdd,
    ast.USub,
)

_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_UNIT_SUFFIX_RE = re.compile(r"(?<=[\d)])\s*(?:£m|\$m|€m|m\b|%)", re.IGNORECASE)


def _sanitize_expression(
    expression: str,
    operands: list[CalculationOperand],
) -> tuple[str, dict[str, tuple[Decimal, str | None]], dict[str, str]]:
    """Sanitize equations, thousands separators, inline currency/units, and operand names for AST eval."""
    expr = expression.strip()
    if "=" in expr and not any(op in expr for op in ("==", "!=", "<=", ">=")):
        expr = expr.split("=", 1)[0].strip()

    env: dict[str, tuple[Decimal, str | None]] = {}
    reported_operands: dict[str, str] = {}
    non_ident_renames: list[tuple[str, str]] = []

    for op in operands:
        norm_u = normalize_unit(op.unit)
        reported_operands[op.name] = op.raw_text
        if op.name.isidentifier():
            safe_name = op.name
        else:
            safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", op.name.strip()).strip("_")
            if not safe_name or not safe_name.isidentifier():
                raise UnsafeCalculationError(f"Invalid operand identifier: {op.name!r}")
            non_ident_renames.append((op.name, safe_name))
        env[safe_name] = (op.reported_value, norm_u)

    if non_ident_renames:
        for orig_name, safe_name in sorted(non_ident_renames, key=lambda p: len(p[0]), reverse=True):
            expr = re.sub(rf"(?<!\w){re.escape(orig_name)}(?!\w)", safe_name, expr)

    expr = re.sub(r"[£$€]", "", expr)
    expr = _UNIT_SUFFIX_RE.sub("", expr)
    expr = _THOUSANDS_COMMA_RE.sub("", expr).strip()
    return expr, env, reported_operands


def _eval_ast_node(
    node: ast.AST,
    env: dict[str, tuple[Decimal, str | None]],
) -> tuple[Decimal, str | None]:
    if not isinstance(node, _ALLOWED_NODES):
        raise UnsafeCalculationError(f"Disallowed AST node: {type(node).__name__}")

    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeCalculationError(f"Disallowed constant type: {type(node.value).__name__}")
        return Decimal(str(node.value)), None

    if isinstance(node, ast.Name):
        if node.id not in env:
            raise CalculationError(f"Unknown operand in expression: {node.id!r}")
        return env[node.id]

    if isinstance(node, ast.UnaryOp):
        val, unit = _eval_ast_node(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +val, unit
        if isinstance(node.op, ast.USub):
            return -val, unit
        raise UnsafeCalculationError(f"Disallowed unary operator: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left_val, left_unit = _eval_ast_node(node.left, env)
        right_val, right_unit = _eval_ast_node(node.right, env)

        if isinstance(node.op, (ast.Add, ast.Sub)):
            if left_unit is not None and right_unit is not None and left_unit != right_unit:
                raise UnitMismatchError(
                    f"Cannot add/subtract incompatible units {left_unit!r} and {right_unit!r}"
                )
            out_unit = left_unit or right_unit
            out_val = (left_val + right_val) if isinstance(node.op, ast.Add) else (left_val - right_val)
            return out_val, out_unit

        if isinstance(node.op, ast.Mult):
            if left_unit is not None and right_unit is not None:
                if left_unit == "%" and right_unit != "%":
                    return (left_val * right_val) / Decimal("100"), right_unit
                if right_unit == "%" and left_unit != "%":
                    return (left_val * right_val) / Decimal("100"), left_unit
                raise UnitMismatchError(
                    f"Cannot multiply two dimensional units {left_unit!r} and {right_unit!r}"
                )
            return left_val * right_val, left_unit or right_unit

        if isinstance(node.op, ast.Div):
            if right_val == 0:
                raise CalculationError("Division by zero in calculation plan")
            if left_unit is not None and right_unit is not None:
                if left_unit == right_unit:
                    return left_val / right_val, None
                raise UnitMismatchError(
                    f"Cannot divide incompatible units {left_unit!r} by {right_unit!r}"
                )
            return left_val / right_val, left_unit

        raise UnsafeCalculationError(f"Disallowed binary operator: {type(node.op).__name__}")

    raise UnsafeCalculationError(f"Unsupported AST construct: {type(node).__name__}")


def execute_calculation_plan(plan: CalculationPlan) -> CalculationResult:
    """Execute a CalculationPlan deterministically via restricted Python AST Decimal evaluation."""
    if not plan.expression.strip():
        raise CalculationError("Calculation expression cannot be empty")

    sanitized_expr, env, reported_operands = _sanitize_expression(plan.expression, plan.operands)
    if not sanitized_expr:
        raise CalculationError("Calculation expression cannot be empty")

    try:
        tree = ast.parse(sanitized_expr, mode="eval")
    except SyntaxError as exc:
        raise UnsafeCalculationError(f"Invalid arithmetic syntax: {exc}") from exc

    # Verify every node in the tree is strictly whitelisted before evaluating
    for subnode in ast.walk(tree):
        if not isinstance(subnode, _ALLOWED_NODES):
            raise UnsafeCalculationError(
                f"Disallowed expression construct: {type(subnode).__name__}"
            )

    try:
        result_dec, result_unit = _eval_ast_node(tree, env)
    except (InvalidOperation, DivisionByZero) as exc:
        raise CalculationError(f"Decimal arithmetic error: {exc}") from exc

    expected_norm = normalize_unit(plan.expected_unit)
    if expected_norm is not None and result_unit is not None and expected_norm != result_unit:
        raise UnitMismatchError(
            f"Computed unit {result_unit!r} does not match expected unit {expected_norm!r}"
        )
    final_unit = result_unit or expected_norm

    if plan.precision is not None:
        quant = Decimal("1") if plan.precision == 0 else Decimal("1." + "0" * plan.precision)
        result_dec = result_dec.quantize(quant, rounding=ROUND_HALF_UP)
    else:
        # Normalize trailing insignificant zeros cleanly while preserving integer precision
        result_dec = result_dec.normalize() if result_dec != 0 else Decimal("0")
        if result_dec == result_dec.to_integral_value():
            result_dec = result_dec.quantize(Decimal("1"))

    return CalculationResult(
        expression=plan.expression,
        reported_operands=reported_operands,
        calculated_value=str(result_dec),
        calculated_decimal=result_dec,
        unit=final_unit,
        unit_compatible=True,
    )
