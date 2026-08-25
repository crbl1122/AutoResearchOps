"""
Tests for the deterministic AST safety validator.

This is the hard security boundary: no LLM output should be able to talk
its way past it, regardless of phrasing or framing in the pandas_code.
"""
import pytest

from autoresearchops.tools.ast_validator import assert_safe


class TestBlockedPatterns:
    """Every one of these must raise ValueError — no exceptions."""

    def test_blocks_open(self):
        with pytest.raises(ValueError):
            assert_safe("open('/etc/passwd').read()")

    def test_blocks_exec(self):
        with pytest.raises(ValueError):
            assert_safe("exec('import os')")

    def test_blocks_eval_style_dunder_import(self):
        with pytest.raises(ValueError):
            assert_safe("__import__('os').system('ls')")

    def test_blocks_dunder_attribute_access(self):
        with pytest.raises(ValueError):
            assert_safe("df.__class__.__bases__[0]")

    def test_blocks_negative_shift(self):
        """shift(-N) reaches into future rows — always temporal leakage."""
        with pytest.raises(ValueError):
            assert_safe("df['qty'].shift(-1)")

    def test_blocks_negative_shift_with_expression(self):
        with pytest.raises(ValueError):
            assert_safe("df['qty'].shift(-1 * 3)")


class TestAllowedPatterns:
    """Ordinary, safe pandas expressions must pass unchanged."""

    def test_allows_arithmetic(self):
        assert_safe("df['qty'] * df['price']")

    def test_allows_positive_shift(self):
        """A positive shift only looks backward — never leakage."""
        assert_safe("df['qty'].shift(3)")

    def test_allows_groupby_transform(self):
        assert_safe("df.groupby('region')['qty'].transform('mean')")

    def test_allows_numpy_functions(self):
        assert_safe("np.sqrt(df['qty'] ** 2 + df['price'] ** 2)")

    def test_allows_string_methods(self):
        assert_safe("df['code'].str.contains('item', na=False)")
