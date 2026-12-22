"""Unit tests for the calc tool's safe evaluator."""

from __future__ import annotations

import math

import pytest

from agentruntime.tools.calc import _CalcError, evaluate_expression


class TestBasicArithmetic:
    def test_multiplication(self):
        assert evaluate_expression("769.1469 * 3500.5")["result"] == pytest.approx(
            769.1469 * 3500.5
        )

    def test_division(self):
        r = evaluate_expression("(2391291.20 * 1.19) / 3500.5")
        assert r["result"] == pytest.approx((2391291.20 * 1.19) / 3500.5)

    def test_percent_variance(self):
        r = evaluate_expression("100 * (2535826.53 - 2391291.20) / 2391291.20")
        assert r["result"] == pytest.approx(100 * (2535826.53 - 2391291.20) / 2391291.20)

    def test_parentheses_and_precedence(self):
        assert evaluate_expression("2 + 3 * 4")["result"] == 14
        assert evaluate_expression("(2 + 3) * 4")["result"] == 20

    def test_power(self):
        assert evaluate_expression("2 ** 10")["result"] == 1024

    def test_negative_and_unary(self):
        assert evaluate_expression("-5 + 3")["result"] == -2
        assert evaluate_expression("+7")["result"] == 7


class TestWhitelistedFunctions:
    def test_sqrt(self):
        assert evaluate_expression("sqrt(2500)")["result"] == 50.0

    def test_round(self):
        assert evaluate_expression("round(1156.1776, 2)")["result"] == 1156.18

    def test_abs(self):
        assert evaluate_expression("abs(-8076.26)")["result"] == 8076.26

    def test_min_max(self):
        assert evaluate_expression("min(1, 2, 3)")["result"] == 1
        assert evaluate_expression("max(1, 2, 3)")["result"] == 3

    def test_constants(self):
        assert evaluate_expression("pi")["result"] == pytest.approx(math.pi)
        assert evaluate_expression("e")["result"] == pytest.approx(math.e)


class TestFormattedOutput:
    def test_integer_floats_render_as_int(self):
        assert evaluate_expression("100 * 1.19")["formatted"] == "119"

    def test_non_integer_floats_keep_precision(self):
        r = evaluate_expression("2391291.20 * 1.19")
        assert "." in r["formatted"] or "," in r["formatted"]
        assert float(r["formatted"]) == pytest.approx(2391291.20 * 1.19)


class TestRejects:
    def test_rejects_string_literal(self):
        with pytest.raises(_CalcError):
            evaluate_expression("'select 1'")

    def test_rejects_variable_names(self):
        with pytest.raises(_CalcError, match="name not allowed"):
            evaluate_expression("x + 1")

    def test_rejects_attribute_access(self):
        with pytest.raises(_CalcError):
            evaluate_expression("math.pi")

    def test_rejects_unknown_function(self):
        with pytest.raises(_CalcError, match="function not allowed"):
            evaluate_expression("eval('1+1')")

    def test_rejects_comparison(self):
        with pytest.raises(_CalcError):
            evaluate_expression("1 < 2")

    def test_rejects_boolean_ops(self):
        with pytest.raises(_CalcError):
            evaluate_expression("True and False")

    def test_rejects_empty(self):
        with pytest.raises(_CalcError):
            evaluate_expression("")
        with pytest.raises(_CalcError):
            evaluate_expression("   ")

    def test_rejects_oversized(self):
        with pytest.raises(_CalcError, match="too long"):
            evaluate_expression("1 + " * 200 + "1")

    def test_rejects_syntax_error(self):
        with pytest.raises(_CalcError, match="syntax error"):
            evaluate_expression("1 +")

    def test_rejects_call_with_kwargs(self):
        with pytest.raises(_CalcError, match="keyword arguments"):
            evaluate_expression("round(1.5, ndigits=0)")


class TestBatchTool:
    def _tool(self):
        from agentruntime.tools.calc import create_calc_tool

        return create_calc_tool()

    def test_single_expression_shape_unchanged(self):
        r = self._tool().invoke({"expression": "2 + 3"})
        assert r["result"] == 5
        assert r["formatted"] == "5"
        assert r["expression"] == "2 + 3"

    def test_batch_expressions_returns_results_list(self):
        r = self._tool().invoke({"expressions": ["2 + 3", "10 * 4", "sqrt(9)"]})
        assert "results" in r
        assert len(r["results"]) == 3
        assert r["results"][0]["result"] == 5
        assert r["results"][1]["result"] == 40
        assert r["results"][2]["result"] == 3.0

    def test_batch_one_bad_expression_does_not_kill_the_batch(self):
        r = self._tool().invoke({"expressions": ["2 + 3", "1 +", "10 * 4"]})
        assert r["results"][0]["result"] == 5
        assert "error" in r["results"][1]
        assert r["results"][2]["result"] == 40

    def test_rejects_both_forms(self):
        r = self._tool().invoke({"expression": "1", "expressions": ["2"]})
        assert "error" in r and "exactly one" in r["error"]

    def test_rejects_neither_form(self):
        r = self._tool().invoke({})
        assert "error" in r and "either" in r["error"]

    def test_rejects_oversized_batch(self):
        r = self._tool().invoke({"expressions": ["1"] * 51})
        assert "error" in r and "batch too large" in r["error"]


class TestBounds:
    def test_rounding_past_every_digit_of_an_integer_is_zero(self):
        assert evaluate_expression("round(5, -10000000)")["result"] == 0
        assert evaluate_expression("round(-5, -100000000000)")["result"] == 0
        assert evaluate_expression("round(5.5, -10000000)")["result"] == 0

    def test_integers_round_to_tens_half_to_even(self):
        cases = {
            "round(123456789, -3)": 123457000,
            "round(25, -1)": 20,
            "round(35, -1)": 40,
            "round(-25, -1)": -20,
            "round(-26, -1)": -30,
            "round(50, -2)": 0,
            "round(51, -2)": 100,
            "round(7, 2)": 7,
        }
        for expression, expected in cases.items():
            assert evaluate_expression(expression)["result"] == expected, expression

    def test_a_fractional_power_of_a_negative_number_is_a_domain_error(self):
        with pytest.raises(ValueError, match="math domain error"):
            evaluate_expression("(-8) ** (1/3)")

    def test_names_every_object_has_are_not_functions_or_constants(self):
        for name in ("constructor", "toString", "__proto__"):
            with pytest.raises(_CalcError, match="name not allowed"):
                evaluate_expression(name)
            with pytest.raises(_CalcError, match="function not allowed"):
                evaluate_expression(f"{name}(1)")

    def test_deeply_nested_arguments(self):
        nested = "1"
        for _ in range(40):
            nested = f"abs(({nested}) + 1)"
        assert evaluate_expression(nested)["result"] == 41

    def test_a_list_is_only_a_whole_argument(self):
        assert evaluate_expression("sum([1, 2], (3))")["result"] == 6
        assert evaluate_expression("max((1, 2))")["result"] == 2
        with pytest.raises(_CalcError, match="expression node not allowed: List"):
            evaluate_expression("sum([1, 2] * 2)")
        with pytest.raises(_CalcError, match="expression node not allowed: Tuple"):
            evaluate_expression("sum((1, 2) + 2)")
