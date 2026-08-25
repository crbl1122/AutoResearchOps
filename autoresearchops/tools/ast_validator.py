"""
AST-based security validator for LLM-generated pandas expressions.
No external dependencies — pure Python ast module.
"""
import ast

_BLOCKED_CALLS = frozenset({
    "exec", "eval", "compile", "open", "__import__",
    "breakpoint", "input", "print", "vars", "dir",
})


def _fold_constant(node: ast.AST) -> float | int | None:
    """Evaluate simple constant-only arithmetic without calling eval().

    Handles +, -, *, /, // on nested Constant/UnaryOp/BinOp nodes so a
    shift() argument like `-1 * 3` or `0 - 5` can be recognised as negative.
    Returns None if the expression isn't purely constant arithmetic — the
    caller treats that as "not confidently negative", not as an error.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.UnaryOp):
        operand = _fold_constant(node.operand)
        if operand is None:
            return None
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
        return None

    if isinstance(node, ast.BinOp):
        left = _fold_constant(node.left)
        right = _fold_constant(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div) and right != 0:
            return left / right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
        return None

    return None


def _is_definitely_negative(node: ast.AST) -> bool:
    """Best-effort check that a shift() argument is a negative number.

    Handles the direct cases (`-1`, `-1.0`) and constant-only arithmetic an
    LLM might use to obscure a negative literal, e.g. `shift(-1 * 3)` or
    `shift(0 - 5)`. Anything not confidently resolvable to a plain number
    (e.g. `shift(some_variable)`) is treated as non-negative here — the
    post-execution null/variance checks remain a second line of defence
    for anything this misses.
    """
    value = _fold_constant(node)
    return value is not None and value < 0


def assert_safe(code: str) -> None:
    """
    Parse the expression as an AST and reject:
    - dunder attribute access  (__class__, __subclasses__, ...)
    - import statements
    - calls to known dangerous builtins
    - shift(-N) — deterministic temporal leakage

    Raises ValueError with a human-readable message on violation.
    """
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Syntax error in generated code: {e}") from e

    for node in ast.walk(tree):
        # block __dunder__ attribute access
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(
                f"Unsafe attribute access '{node.attr}' blocked by AST validator."
            )

        # block import statements
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Import statements are not allowed in pandas expressions.")

        if isinstance(node, ast.Call):
            # block dangerous builtin calls
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_CALLS:
                raise ValueError(
                    f"Call to '{node.func.id}' is not allowed in pandas expressions."
                )

            # block shift(-N) — always temporal leakage
            if isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
                if node.args:
                    arg = node.args[0]
                    is_negative = _is_definitely_negative(arg)
                    if is_negative:
                        raise ValueError(
                            "Temporal leakage: shift(-N) uses future rows — "
                            "blocked by AST validator."
                        )
