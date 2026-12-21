"""Regression tests: the Master Theorem equality case keeps its log factor (issue #183).

``RecurrenceSolver._solve_divide_and_conquer()`` resolved the equality case
``p == d`` to ``Θ(n log n)`` only when ``p == 1``, and to a bare ``Θ(n^p)``
otherwise. ``T(n) = 4T(n/2) + Θ(n²)`` was therefore reported as ``Θ(n²)`` with
HIGH confidence, dropping the logarithmic factor case 2 requires.

Case 2 is stated for ``f(n) = Θ(n^d log^k n)`` with ``k >= 0`` and yields
``Θ(n^d log^(k+1) n)``, so the correction adds one logarithmic factor at every
degree rather than special-casing ``p == 1``.

The solver tests drive ``RecurrenceRelation`` directly so that each case is
exercised at a known ``(a, c, f)`` without depending on what the detector
extracts, and separate tests drive the issue's snippet end to end to confirm
the detector does reach this branch.

No test here executes, imports or instantiates the analysed source.
"""

import ast
import math
import textwrap

import pytest

from app.analyzers.ast_parser import SafeASTParser
from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.complexity_classes import ComplexityClass
from app.analyzers.recurrence_solver import RecurrenceRelation, RecurrenceSolver


@pytest.fixture
def analyzer():
    return ComplexityAnalyzer()


@pytest.fixture
def parser():
    return SafeASTParser()


def _solve(a, c, local_work, var="n") -> RecurrenceRelation:
    """Solve T(var) = a T(var / c) + local_work without going through the detector."""
    return RecurrenceSolver.solve(
        RecurrenceRelation(
            func_name="recurse",
            branching_factor=a,
            total_call_sites=a,
            reduction_type="divide_and_conquer",
            step_size=float(c),
            local_work=local_work,
            parameter_names=[var],
        )
    )


def _poly_log(degree, log_degree=0.0, var="n") -> ComplexityClass:
    """``n^degree log^log_degree n`` as local work.

    Built from constructors that exist both here and on the unmodified
    upstream baseline, so this module stays collectable against ``main`` and
    the behavioural tests below report real assertion failures there rather
    than a collection error. The normalization mirrors the factory's: the
    categories are the ones each combination already had.
    """
    if log_degree <= 0:
        return ComplexityClass.polynomial(degree, var)
    if degree == 0:
        return ComplexityClass.logarithmic(log_degree)
    if degree == 1 and log_degree == 1:
        return ComplexityClass.linearithmic(var)
    return ComplexityClass(
        "polynomial", poly_degree=degree, log_degree=log_degree, variables=(var,)
    )


def _analyze(analyzer, parser, source):
    tree, err = parser.parse_code(textwrap.dedent(source))
    assert err is None, err
    return analyzer.analyze(tree)


# ------------------------------------------------------------------------------
# Case 2: p == d, at every supported degree
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("a, c, degree, expected", [
    (2, 2, 1.0, "Θ(n log n)"),      # the behaviour that already worked
    (4, 2, 2.0, "Θ(n² log n)"),     # the issue's recurrence
    (8, 2, 3.0, "Θ(n³ log n)"),
    (16, 2, 4.0, "Θ(n^4 log n)"),   # a degree beyond the issue's example
    (9, 3, 2.0, "Θ(n² log n)"),     # a reduction factor other than two
    (27, 3, 3.0, "Θ(n³ log n)"),
    (3, 3, 1.0, "Θ(n log n)"),
])
def test_equality_case_gains_one_logarithmic_factor(a, c, degree, expected):
    """p == d yields Θ(n^d log n) at every degree, not only at d = 1."""
    rel = _solve(a, c, _poly_log(degree))
    assert rel.solved_complexity.tight_bound == expected
    assert rel.solved_complexity.poly_degree == degree
    assert rel.solved_complexity.log_degree == 1.0
    assert rel.is_solved is True


@pytest.mark.parametrize("a, c, degree", [(2, 2, 1.0), (4, 2, 2.0), (8, 2, 3.0)])
def test_equality_case_result_is_strictly_above_the_plain_polynomial(a, c, degree):
    """The added factor is a real increase in the model, not a display string."""
    solved = _solve(a, c, _poly_log(degree)).solved_complexity
    assert solved.rank_score() > ComplexityClass.polynomial(degree).rank_score()
    assert solved > ComplexityClass.polynomial(degree)


@pytest.mark.parametrize("a, c, degree", [(4, 2, 2.0), (9, 3, 2.0), (8, 2, 3.0)])
def test_equality_case_traversal_matches_solved(a, c, degree):
    rel = _solve(a, c, _poly_log(degree))
    assert rel.traversal_complexity.tight_bound == rel.solved_complexity.tight_bound


def test_equality_case_big_o_and_tight_bound_agree(analyzer):
    """Both serialized forms carry the factor."""
    solved = _solve(4, 2, _poly_log(2.0)).solved_complexity
    assert solved.big_o == "O(n² log n)"
    assert solved.tight_bound == "Θ(n² log n)"


def test_equality_case_derivation_states_the_reasoning():
    rel = _solve(4, 2, _poly_log(2.0))
    derivation = " ".join(rel.derivation_steps)
    assert "Case 2" in derivation
    assert "logarithmic factor" in derivation
    assert "T(n) = 4T(n / 2) + Θ(n²)" in derivation
    assert "Θ(n² log n)" in derivation
    assert rel.confidence == "HIGH"
    assert rel.confidence_reasons


def test_equality_case_preserves_a_non_default_variable():
    rel = _solve(4, 2, _poly_log(2.0, var="m"), var="m")
    assert rel.solved_complexity.tight_bound == "Θ(m² log m)"
    assert rel.solved_complexity.variables == ("m",)


# ------------------------------------------------------------------------------
# Local work that already carries a logarithmic factor
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("a, c, degree, log_degree, expected", [
    (2, 2, 1.0, 1.0, "Θ(n log^2 n)"),    # 2T(n/2) + n log n
    (4, 2, 2.0, 1.0, "Θ(n² log^2 n)"),   # 4T(n/2) + n² log n
    (1, 2, 0.0, 1.0, "Θ(log^2 n)"),      # T(n/2) + log n
])
def test_equality_case_increments_an_existing_log_factor(a, c, degree, log_degree, expected):
    """f(n) = Θ(n^d log^k n) gives Θ(n^d log^(k+1) n); the k is not discarded."""
    solved = _solve(a, c, _poly_log(degree, log_degree)).solved_complexity
    assert solved.tight_bound == expected
    assert solved.log_degree == log_degree + 1.0


def test_constant_work_equality_boundary_is_logarithmic():
    """p = d = 0 with Θ(1) work is the binary-search boundary: Θ(log n)."""
    solved = _solve(1, 2, ComplexityClass.constant()).solved_complexity
    assert solved.tight_bound == "Θ(log n)"
    assert solved.category == "logarithmic"


# ------------------------------------------------------------------------------
# Case 1 (p > d) and case 3 (p < d)
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("a, c, work, expected", [
    (4, 2, ComplexityClass.linear(), "Θ(n²)"),   # p = 2 > d = 1
    (8, 2, _poly_log(2.0), "Θ(n³)"),             # p = 3 > d = 2
    (2, 2, ComplexityClass.constant(), "Θ(n)"),  # p = 1 > d = 0
    (9, 3, ComplexityClass.linear(), "Θ(n²)"),
])
def test_greater_than_case_adds_no_logarithmic_factor(a, c, work, expected):
    """Case 1 is Θ(n^p); a log factor here would be wrong."""
    solved = _solve(a, c, work).solved_complexity
    assert solved.tight_bound == expected
    assert solved.log_degree == 0.0


@pytest.mark.parametrize("a, c, degree, log_degree, expected", [
    (2, 2, 2.0, 0.0, "Θ(n²)"),           # p = 1 < d = 2
    (2, 2, 3.0, 0.0, "Θ(n³)"),           # p = 1 < d = 3
    (3, 2, 3.0, 0.0, "Θ(n³)"),           # p = 1.58 < d = 3
    (2, 4, 2.0, 1.0, "Θ(n² log n)"),     # f's own log factor survives
])
def test_less_than_case_returns_the_local_work(a, c, degree, log_degree, expected):
    solved = _solve(a, c, _poly_log(degree, log_degree)).solved_complexity
    assert solved.tight_bound == expected
    assert solved.log_degree == log_degree


def test_case_derivations_name_their_case():
    assert "Case 1" in " ".join(_solve(8, 2, _poly_log(2.0)).derivation_steps)
    assert "Case 3" in " ".join(_solve(2, 2, _poly_log(2.0)).derivation_steps)
    # Case 3 needs the regularity condition, so the derivation says why it holds.
    assert "Regularity" in " ".join(_solve(2, 2, _poly_log(2.0)).derivation_steps)


# ------------------------------------------------------------------------------
# Exponent comparison: exact where it can be, never merging unequal exponents
# ------------------------------------------------------------------------------

def test_equality_is_detected_where_the_float_logarithm_is_inexact():
    """``math.log(243, 3)`` is 4.999999999999999; the comparison must still be exact."""
    import math

    assert math.log(243, 3) != 5.0
    solved = _solve(243, 3, _poly_log(5.0)).solved_complexity
    assert solved.tight_bound == "Θ(n^5 log n)"
    assert solved.log_degree == 1.0


@pytest.mark.parametrize("a, c, degree, expected", [
    # log_2(3) = 1.585 is close to, but not, 1 or 2.
    (3, 2, 1.0, "greater"),
    (3, 2, 2.0, "less"),
    # log_2(5) = 2.32
    (5, 2, 2.0, "greater"),
])
def test_near_but_unequal_exponents_are_not_treated_as_equal(a, c, degree, expected):
    """A tolerance must not merge genuinely different exponents."""
    assert RecurrenceSolver._compare_master_exponent(a, float(c), degree) == expected
    solved = _solve(a, c, _poly_log(degree)).solved_complexity
    assert solved.log_degree == 0.0, "no equality-case factor for unequal exponents"


@pytest.mark.parametrize("a, c, degree, expected", [
    (4, 2, 2.0, "equal"),
    (8, 2, 3.0, "equal"),
    (9, 3, 2.0, "equal"),
    (1024, 2, 10.0, "equal"),
    (4, 2, 1.0, "greater"),
    (4, 2, 3.0, "less"),
])
def test_exponent_comparison_is_exact_for_integer_degrees(a, c, degree, expected):
    assert RecurrenceSolver._compare_master_exponent(a, float(c), degree) == expected


# ------------------------------------------------------------------------------
# Applicability: the theorem is stated for f(n) = n^d log^k n
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("work", [
    ComplexityClass.exponential(2.0),
    ComplexityClass.factorial(),
    ComplexityClass.unknown("unresolved local work"),
    ComplexityClass.from_big_o("O(n^2 + m)"),
])
def test_local_work_outside_the_model_is_reported_unsolved(work):
    """No (d, k) means no case comparison, so no confident tight bound."""
    rel = _solve(3, 2, work)
    assert rel.is_solved is False
    assert rel.confidence == "LOW"
    assert rel.solved_complexity.category == "unknown"
    assert "does not determine this recurrence" in " ".join(rel.derivation_steps)


def test_local_work_inside_the_model_is_still_solved():
    for work in (
        ComplexityClass.constant(),
        ComplexityClass.logarithmic(),
        ComplexityClass.linear(),
        ComplexityClass.linearithmic(),
        _poly_log(2.0),
    ):
        assert _solve(3, 2, work).is_solved is True


def _upper_bound(degree):
    """Local work known only as an upper bound O(n^degree)."""
    return ComplexityClass(
        "linear" if degree == 1 else "polynomial",
        poly_degree=degree,
        variables=("n",),
        is_tight=False,
    )


def test_upper_bound_local_work_does_not_claim_a_tight_equality_result():
    """Case 2 reads f's own growth, so a Θ cannot come from an O(n^d)."""
    solved = _solve(4, 2, _upper_bound(2.0)).solved_complexity
    assert solved.big_o == "O(n² log n)"
    assert solved.is_tight is False
    assert solved.tight_bound == "Unknown"


def test_upper_bound_local_work_does_not_claim_a_tight_case_three_result():
    """Case 3 concludes Θ(f(n)) directly, so it inherits f's tightness."""
    solved = _solve(2, 2, _upper_bound(2.0)).solved_complexity
    assert solved.big_o == "O(n²)"
    assert solved.is_tight is False


def test_case_one_stays_tight_with_upper_bound_local_work():
    """Case 1's bound is the leaf count, which a and c fix exactly.

    T(n) = Θ(n^p) follows from f(n) = O(n^(p-ε)); downgrading it would lose
    precision the analyzer legitimately has.
    """
    solved = _solve(4, 2, _upper_bound(1.0)).solved_complexity
    assert solved.tight_bound == "Θ(n²)"
    assert solved.is_tight is True


def test_tight_local_work_still_yields_a_tight_equality_result():
    solved = _solve(4, 2, _poly_log(2.0)).solved_complexity
    assert solved.is_tight is True
    assert solved.tight_bound == "Θ(n² log n)"


@pytest.mark.parametrize("a, c", [
    (4, 1.0),              # a reduction factor of one never shrinks the input
    (4, 0.5),              # a reduction factor below one grows it
    (0, 2.0),              # no recursive branch
    (-1, 2.0),             # negative branching
    (4, float("nan")),     # non-finite reduction factor
    (4, float("inf")),
])
def test_invalid_recurrence_parameters_are_reported_unsolved(a, c):
    """Degenerate parameters must not be fed to the theorem as if they were valid.

    Without this the comparison falls through to case 3 and states a tight
    Θ(n^d) with HIGH confidence for a recurrence that is not divide and
    conquer at all.
    """
    rel = _solve(a, c, _poly_log(2.0))
    assert rel.is_solved is False
    assert rel.confidence == "LOW"
    assert rel.solved_complexity.category == "unknown"
    assert rel.solved_complexity.tight_bound != "Θ(n²)"
    assert "does not" in " ".join(rel.derivation_steps)


@pytest.mark.parametrize("a, c", [(1, 2.0), (2, 2.0), (4, 2.0), (9, 3.0)])
def test_valid_recurrence_parameters_are_still_solved(a, c):
    """The guard must not reject the recurrences the analyzer supports."""
    assert _solve(a, c, _poly_log(2.0)).is_solved is True


@pytest.mark.parametrize(
    "a, c, work, exponent, log_degree, case, expected",
    [
        (2, 3, ComplexityClass.constant(), 0.6309297535714574, 0, 1, f"n^{math.log(2, 3)}"),
        (4, 3, ComplexityClass.constant(), 1.2618595071429148, 0, 1, f"n^{math.log(4, 3)}"),
        (2, 3, ComplexityClass.linear(), 1, 0, 3, "n"),
        (4, 3, ComplexityClass.linear(), 1.2618595071429148, 0, 1, f"n^{math.log(4, 3)}"),
        (1, 3, ComplexityClass.constant(), 0, 1, 2, "log n"),
        (1, 2.5, ComplexityClass.logarithmic(), 0, 2, 2, "log^2 n"),
    ],
)
def test_non_two_divisors_use_the_general_master_theorem(
    a, c, work, exponent, log_degree, case, expected
):
    rel = _solve(a, c, work)
    result = rel.to_dict()
    derivation = " ".join(result["derivation_steps"])
    branches = "" if a == 1 else str(a)
    assert result["recurrence_expression"] == f"T(n) = {branches}T(n / {c}) + {work.tight_bound}"
    assert result["solved_time"] == f"O({expected})"
    assert result["tight_bound"] == f"Θ({expected})"
    assert rel.solved_complexity.poly_degree == pytest.approx(exponent)
    assert rel.solved_complexity.log_degree == log_degree
    assert result["is_solved"] is True
    assert result["confidence"] == "HIGH"
    assert result["stack_depth"] == result["auxiliary_space"] == "O(log n)"
    assert result["active_frames"] == result["total_retained_space"] == "O(log n)"
    assert f"Case {case}" in derivation
    assert f"log_{c}({a})" in derivation
    assert f"log_{c}(n)" in derivation
    assert "halved" not in derivation


@pytest.mark.parametrize(
    "a, c, work",
    [
        (2, 1.0, ComplexityClass.constant()),
        (2, 0.0, ComplexityClass.constant()),
        (2, -3.0, ComplexityClass.constant()),
        (2, 0.5, ComplexityClass.linear()),
        (4, float("nan"), ComplexityClass.constant()),
        (4, float("inf"), ComplexityClass.linear()),
        (1, 1.0, ComplexityClass.constant()),
        (1, -0.0, ComplexityClass.constant()),
        (1, float("-inf"), ComplexityClass.constant()),
        (-2, 2.0, ComplexityClass.constant()),
        (float("nan"), 2.0, ComplexityClass.constant()),
        (float("inf"), 2.0, ComplexityClass.constant()),
    ],
)
def test_invalid_parameters_cannot_claim_a_solved_bound_or_logarithmic_stack(a, c, work):
    rel = RecurrenceSolver.solve(
        RecurrenceRelation("recurse", a, 1, "divide_and_conquer", c, work)
    )
    result = rel.to_dict()
    divisor = int(c) if c.is_integer() else c
    assert result["is_solved"] is False
    assert result["confidence"] == "LOW"
    assert result["tight_bound"] == "Unknown"
    assert rel.solved_complexity.category == rel.traversal_complexity.category == "unknown"
    for field in ("stack_depth", "auxiliary_space", "active_frames", "total_retained_space"):
        assert result[field].startswith("Unknown")
    assert f"/ {divisor})" in result["recurrence_expression"]
    assert f"a={a}, c={divisor}" in " ".join(result["confidence_reasons"])
    assert "Case " not in " ".join(result["derivation_steps"])


def test_large_finite_divisor_does_not_overflow_the_master_comparison():
    rel = _solve(2, 1e200, _poly_log(2.0))
    assert rel.is_solved is True
    assert rel.solved_complexity.tight_bound == "Θ(n²)"
    assert "Case 3" in " ".join(rel.derivation_steps)


@pytest.mark.parametrize(
    "a, c, degree, expected",
    [
        (1, 2, 0.0, "O(log n)"),
        (2, 2, 1.0, "O(n log n)"),
        (2, 3, 1.0, "O(n)"),
    ],
)
def test_specialized_shapes_preserve_upper_bound_local_work(a, c, degree, expected):
    work = ComplexityClass(
        "constant" if degree == 0 else "linear", poly_degree=degree, is_tight=False
    )
    rel = _solve(a, c, work)
    assert rel.is_solved is True
    assert rel.confidence == "HIGH"
    assert rel.solved_complexity.big_o == expected
    assert rel.solved_complexity.tight_bound == "Unknown"
    assert f"T(n) is {expected}" in " ".join(rel.derivation_steps)
    assert rel.recurrence_str.endswith(f"+ {work.big_o}")
    assert rel.auxiliary_space_class.big_o == ("O(n)" if (a, c) == (2, 2) else "O(log n)")


# ------------------------------------------------------------------------------
# Common divisor-two recurrences retain their published bounds
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("a, c, work, expected", [
    (1, 2, ComplexityClass.constant(), "Θ(log n)"),   # binary search
    (2, 2, ComplexityClass.constant(), "Θ(n)"),       # halving traversal
    (2, 2, ComplexityClass.linear(), "Θ(n log n)"),   # merge sort
    (4, 2, ComplexityClass.constant(), "Θ(n²)"),
    (4, 2, ComplexityClass.linear(), "Θ(n²)"),
])
def test_specialised_recurrence_forms_are_unchanged(a, c, work, expected):
    rel = _solve(a, c, work)
    assert rel.solved_complexity.tight_bound == expected
    assert rel.confidence == "HIGH"
    assert rel.stack_depth_class.big_o == rel.active_frames_class.big_o == "O(log n)"
    auxiliary = "O(n)" if a == 2 and work.category == "linear" else "O(log n)"
    assert rel.auxiliary_space_class.big_o == rel.total_retained_space_class.big_o == auxiliary


# ------------------------------------------------------------------------------
# Complexity representation: the factor is in the model, not only the label
# ------------------------------------------------------------------------------

def test_polynomial_factory_normalizes_a_logarithmic_factor():
    """Existing bounds keep their exact category; only new combinations are new."""
    assert ComplexityClass.polynomial(1.0, log_degree=1.0).category == "linearithmic"
    assert ComplexityClass.polynomial(0.0, log_degree=1.0).category == "logarithmic"
    assert ComplexityClass.polynomial(0.0, log_degree=0.0).category == "constant"
    assert ComplexityClass.polynomial(1.0).category == "linear"
    assert ComplexityClass.polynomial(2.0).category == "polynomial"
    assert ComplexityClass.polynomial(2.0, log_degree=1.0).category == "polynomial"


@pytest.mark.parametrize("degree, log_degree, expected", [
    (2.0, 1.0, "Θ(n² log n)"),
    (3.0, 1.0, "Θ(n³ log n)"),
    (1.0, 2.0, "Θ(n log^2 n)"),
    (0.0, 2.0, "Θ(log^2 n)"),
    (4.0, 1.0, "Θ(n^4 log n)"),
])
def test_polynomial_logarithmic_formatting(degree, log_degree, expected):
    """A degree-one or degree-zero term must not render as n^1 or n^0."""
    assert ComplexityClass.polynomial(degree, log_degree=log_degree).tight_bound == expected


def test_polynomial_logarithmic_dominance():
    n2l = ComplexityClass.polynomial(2.0, log_degree=1.0)
    assert n2l > ComplexityClass.polynomial(2.0)
    assert ComplexityClass.polynomial(3.0) > n2l
    assert ComplexityClass.polynomial(2.0, log_degree=2.0) > n2l
    assert ComplexityClass.linearithmic() > ComplexityClass.linear()
    assert ComplexityClass.polynomial(2.0) > ComplexityClass.linearithmic()


def test_polynomial_logarithmic_sequential_composition():
    n2l = ComplexityClass.polynomial(2.0, log_degree=1.0)
    assert ComplexityClass.dominant_of(n2l, ComplexityClass.polynomial(2.0)).tight_bound == "Θ(n² log n)"
    assert ComplexityClass.dominant_of(n2l, ComplexityClass.polynomial(3.0)).tight_bound == "Θ(n³)"


# Operands are described as (poly_degree, log_degree) and built inside the
# test, so this module stays collectable against the upstream baseline.
#
# These cover the products an equality-case result actually meets downstream:
# the loop and call multipliers the cost composer applies are polynomial, so a
# Θ(n^d log n) recurrence result is multiplied by a polynomial term. Products
# where one operand is wholly logarithmic are a separate, pre-existing defect
# in `multiply()` and are deliberately not changed by this PR; see the PR
# description.
@pytest.mark.parametrize("left, right, expected", [
    ((1.0, 0.0), (2.0, 1.0), "Θ(n³ log n)"),      # n × n² log n
    ((2.0, 0.0), (2.0, 1.0), "Θ(n^4 log n)"),     # n² × n² log n
    ((0.0, 0.0), (2.0, 1.0), "Θ(n² log n)"),      # 1 × n² log n
    ((2.0, 1.0), (2.0, 0.0), "Θ(n^4 log n)"),     # n² log n × n²
    ((1.0, 0.0), (1.0, 1.0), "Θ(n² log n)"),      # n × n log n
])
def test_polynomial_logarithmic_multiplication(left, right, expected):
    """A polynomial multiplier preserves the equality-case logarithmic factor."""
    product = ComplexityClass.multiply(_poly_log(*left), _poly_log(*right))
    assert product.tight_bound == expected


@pytest.mark.parametrize("left, right", [
    ((1.0, 0.0), (2.0, 1.0)),
    ((2.0, 0.0), (2.0, 1.0)),
    ((1.0, 0.0), (1.0, 1.0)),
    ((2.0, 1.0), (2.0, 0.0)),
])
def test_multiplication_is_commutative(left, right):
    """Operand order must not change the product."""
    a, b = _poly_log(*left), _poly_log(*right)
    assert ComplexityClass.multiply(a, b).tight_bound == ComplexityClass.multiply(b, a).tight_bound


@pytest.mark.parametrize("operand", [(2.0, 1.0), (0.0, 1.0), (1.0, 0.0), (3.0, 2.0)])
def test_constant_is_the_multiplicative_identity(operand):
    """O(1) × X == X, in both orders."""
    x = _poly_log(*operand)
    one = ComplexityClass.constant()
    assert ComplexityClass.multiply(one, x).tight_bound == x.tight_bound
    assert ComplexityClass.multiply(x, one).tight_bound == x.tight_bound


@pytest.mark.parametrize("other", [(2.0, 1.0), (0.0, 1.0), (1.0, 0.0)])
def test_multiplication_preserves_conservative_uncertainty(other):
    """An unknown or unsupported operand must not become a confident product."""
    for opaque in (ComplexityClass.unknown("unresolved"), ComplexityClass.unsupported("x")):
        x = _poly_log(*other)
        assert ComplexityClass.multiply(opaque, x).category in ("unknown", "unsupported")
        assert ComplexityClass.multiply(x, opaque).category in ("unknown", "unsupported")


def test_multiplication_keeps_exponential_and_factorial_dominant():
    """A polynomial-logarithmic operand must not flatten a faster category."""
    exp = ComplexityClass.multiply(ComplexityClass.exponential(2.0), _poly_log(2.0, 1.0))
    assert exp.category == "exponential"
    fact = ComplexityClass.multiply(ComplexityClass.factorial(), _poly_log(2.0, 1.0))
    assert fact.category in ("factorial", "custom", "multi_variable")


def test_multiplication_of_distinct_variables_stays_multivariate():
    """Independent variables must not be collapsed into one."""
    n2 = _poly_log(2.0, 1.0, var="n")
    m = ComplexityClass.linear("m")
    product = ComplexityClass.multiply(n2, m)
    raw = product.big_o
    assert "m" in raw and "n" in raw


@pytest.mark.parametrize("notation", ["O(n^2 log n)", "O(n² log n)", "O(n log n)", "O(n^3 log n)"])
def test_polynomial_logarithmic_round_trips_through_notation(notation):
    parsed = ComplexityClass.from_big_o(notation)
    assert parsed.log_degree >= 1.0
    assert ComplexityClass.from_big_o(parsed.big_o).log_degree == parsed.log_degree


def test_multiplication_preserves_a_non_default_variable():
    m2 = ComplexityClass.polynomial(2.0, "m", log_degree=1.0)
    assert ComplexityClass.multiply(ComplexityClass.constant(), m2).tight_bound == "Θ(m² log m)"


# ------------------------------------------------------------------------------
# Integration: the issue's snippet, end to end
# ------------------------------------------------------------------------------

ISSUE_SNIPPET = """
def recurse(n):
    if n <= 1:
        return 1
    total = 0
    for i in range(n):
        for j in range(n):
            total += i + j
    return (
        recurse(n // 2)
        + recurse(n // 2)
        + recurse(n // 2)
        + recurse(n // 2)
        + total
    )
"""


def test_issue_snippet_extracts_the_expected_recurrence(analyzer, parser):
    """The detector must recognise four calls at n // 2 with quadratic local work."""
    recurrence = _analyze(analyzer, parser, ISSUE_SNIPPET).recurrence
    assert recurrence.present is True
    assert recurrence.branching_factor == 4
    assert recurrence.total_call_sites == 4
    assert recurrence.expression == "T(n) = 4T(n / 2) + Θ(n²)"
    assert recurrence.is_solved is True


def test_issue_snippet_reports_the_logarithmic_factor(analyzer, parser):
    result = _analyze(analyzer, parser, ISSUE_SNIPPET)
    assert result.time_complexity == "O(n² log n)"
    assert result.tight_bound == "Θ(n² log n)"
    assert result.analysis_status == "COMPLETE"
    assert result.confidence == "HIGH"
    scope = next(fa for fa in result.function_analyses if fa["name"] == "recurse")
    assert scope["time_complexity"] == "O(n² log n)"


def test_issue_snippet_derivation_reaches_the_caller(analyzer, parser):
    derivation = " ".join(_analyze(analyzer, parser, ISSUE_SNIPPET).recurrence.derivation_steps)
    assert "Case 2" in derivation
    assert "Θ(n² log n)" in derivation


def test_caller_of_the_corrected_helper_keeps_the_factor(analyzer, parser):
    """Interprocedural composition must not drop the logarithmic factor."""
    result = _analyze(analyzer, parser, """
        def helper(n):
            if n <= 1:
                return 1
            total = 0
            for i in range(n):
                for j in range(n):
                    total += i + j
            return (helper(n // 2) + helper(n // 2) + helper(n // 2) + helper(n // 2) + total)

        def caller(n):
            return helper(n)
    """)
    caller = next(fa for fa in result.function_analyses if fa["name"] == "caller")
    assert caller["time_complexity"] == "O(n² log n)"


# These controls call ``len()``, so each receiver carries a built-in container
# annotation. Issue #125 (PR #153) made ``len()`` receiver-aware: without proven
# evidence of a built-in receiver the constant-time model is not applied, because
# ``len()`` dispatches through ``type(obj).__len__``, which a custom class may
# implement in input-proportional time. A bare ``list`` annotation is the
# evidence form that resolution accepts, so these snippets exercise the cost
# model rather than its conservative fallback. The unannotated forms are asserted
# to stay conservative in the test below, which is what keeps that guarantee
# covered here.
@pytest.mark.parametrize("source, expected", [
    # A degree-one control: merge sort must stay exactly as it was.
    ("""
     def merge_sort(arr: list):
         if len(arr) <= 1:
             return arr
         mid = len(arr) // 2
         left = merge_sort(arr[:mid])
         right = merge_sort(arr[mid:])
         out = []
         for item in left:
             out.append(item)
         return out
     """, "O(n log n)"),
    # Unrelated analyzer behaviour.
    ("""
     def pairs(arr: list):
         total = 0
         for i in range(len(arr)):
             for j in range(len(arr)):
                 total += 1
         return total
     """, "O(n²)"),
    ("""
     def fact(n):
         if n <= 1:
             return 1
         return n * fact(n - 1)
     """, "O(n)"),
])
def test_unrelated_analyzer_behaviour_is_preserved(analyzer, parser, source, expected):
    assert _analyze(analyzer, parser, source).time_complexity == expected


@pytest.mark.parametrize("source", [
    """
    def merge_sort(arr):
        if len(arr) <= 1:
            return arr
        mid = len(arr) // 2
        left = merge_sort(arr[:mid])
        right = merge_sort(arr[mid:])
        out = []
        for item in left:
            out.append(item)
        return out
    """,
    """
    def pairs(arr):
        total = 0
        for i in range(len(arr)):
            for j in range(len(arr)):
                total += 1
        return total
    """,
])
def test_unproven_len_receiver_stays_conservative(analyzer, parser, source):
    """Dropping the annotation must still refuse to state a bound (PR #153).

    The counterpart to the controls above: these are the same two functions with
    the receiver evidence removed. ``len()`` on an unannotated parameter is not a
    guaranteed constant-time built-in, so the analyzer reports the operation as
    unresolved instead of assuming ``O(1)``. This PR must not relax that, and the
    annotations above must not be read as a way of silencing it.
    """
    result = _analyze(analyzer, parser, source)
    assert result.time_complexity == "Unknown (contains unresolved operations)"
    assert result.cost_model_complete is False
    reasons = " ".join(str(u) for u in result.unresolved_costs)
    assert "unproven receiver type" in reasons
    assert "carries no type annotation" in reasons


def test_analyze_endpoint_returns_the_corrected_bound():
    """The corrected result survives serialization through the API."""
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        response = client.post(
            "/api/analyze",
            json={"title": "Issue 183 Master Theorem equality", "code": ISSUE_SNIPPET},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["time_complexity"] == "O(n² log n)"
    assert payload["tight_bound"] == "Θ(n² log n)"
    assert payload["confidence"] == "HIGH"
    assert payload["recurrence"]["expression"] == "T(n) = 4T(n / 2) + Θ(n²)"
    scope = next(fa for fa in payload["function_analyses"] if fa["name"] == "recurse")
    assert scope["time_complexity"] == "O(n² log n)"


# ------------------------------------------------------------------------------
# Static-analysis boundary
# ------------------------------------------------------------------------------

def test_analysis_is_deterministic_across_repeated_runs(analyzer, parser):
    results = {_analyze(analyzer, parser, ISSUE_SNIPPET).time_complexity for _ in range(5)}
    assert results == {"O(n² log n)"}


def test_analysis_does_not_mutate_the_ast(analyzer, parser):
    tree, err = parser.parse_code(textwrap.dedent(ISSUE_SNIPPET))
    assert err is None
    before = ast.dump(tree, include_attributes=True)
    analyzer.analyze(tree)
    assert ast.dump(tree, include_attributes=True) == before


def test_analysis_never_executes_the_recursive_source(analyzer, parser, tmp_path):
    """A recursive body with side effects must leave no trace."""
    marker = tmp_path / "executed.txt"
    source = f"""
        import os

        def recurse(n):
            open({str(marker)!r}, 'w').write('executed')
            os.environ['ISSUE_183_EXECUTED'] = '1'
            if n <= 1:
                return 1
            total = 0
            for i in range(n):
                for j in range(n):
                    total += i + j
            return (recurse(n // 2) + recurse(n // 2) + recurse(n // 2) + recurse(n // 2) + total)
    """
    import os as _os

    _os.environ.pop("ISSUE_183_EXECUTED", None)
    result = _analyze(analyzer, parser, source)
    assert marker.exists() is False
    assert "ISSUE_183_EXECUTED" not in _os.environ
    # The recurrence is still derived from the structure. The scope's total is
    # not asserted here: the injected I/O calls are unresolved operations in
    # their own right, which is a separate part of the model.
    assert result.recurrence.present is True
    assert result.recurrence.branching_factor == 4
    assert "Case 2" in " ".join(result.recurrence.derivation_steps)
