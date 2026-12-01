"""Regression tests for exact grid fitting and its resource objective."""

from __future__ import annotations

import warnings
from fractions import Fraction
from itertools import combinations, pairwise
from unittest.mock import patch

import numpy as np
import pytest
from sympy import I, Poly, Rational, Symbol, interpolate

from piecewise_prep.grid_fitting import (
    _UNKNOWN,
    _Search,
    _exact_simplex,
    _fit_with_tolerance,
    fit_grid_values,
)
from piecewise_prep.polynomials import (
    build_local_problem,
    build_problem,
    local_shared_leaf_gate_bound,
)
from tests.cases import (
    ALL_ZERO_POSITIVE_TOL_CASE,
    COMPACT_BREAKPOINT_CASE,
    COMPACT_FITTING_CASES,
    COMPLEX_TANGENT_AT_LIMIT_CASE,
    CROSSING_PADDING_CASE,
    GRID_FITTING_CASES,
    GRID_FITTING_PROFILE_CASES,
    GRID_SIX_POINT_CASES,
    GREEDY_TAIL_CASE,
    MOCK_UNKNOWN_OPTIMAL_CASE,
    MORE_SEGMENTS_THAN_GREEDY_CASE,
    REAL_AT_LIMIT_CASE,
    RESCALED_SIX_CASE,
    SIX_PAIR_CASE,
    SHORT_PADDING_CASE,
    STRICT_PADDING_CASE,
    THRESHOLD_BREAKPOINT_CASE,
)


def _fit_case(case, *, coordinate_encoding="threshold"):
    """Fit one fixture, silencing the intentional legacy-encoding warning.

    Args:
        case: Input samples and expected result for one grid-fitting case.
        coordinate_encoding: Coordinate cost model used by the fixture.

    Returns:
        GridFitResult: The certified fit returned by the public core API.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return fit_grid_values(
            case.values,
            case.x_range,
            case.epsilon,
            min_segment_samples=case.min_segment_samples or 2,
            coordinate_encoding=coordinate_encoding,
        )


def _assert_fit_matches_case(case, result, *, circuit_atol=1e-12):
    """Check a fit against its exact polynomial, gate, residual, and padding fixture.

    Args:
        case: Fixture containing source samples and the expected fitted pieces.
        result: Grid-fit result produced by :func:`fit_grid_values`.
        circuit_atol: Numerical allowance for the circuit-reconstructed samples.
    """
    expected = case.expected
    assert result.leaf_gate_bound == expected.gates
    assert result.padding_indices == expected.padding
    if expected.status is not None:
        assert result.optimality_status == expected.status
    if expected.lower_bound is not None:
        assert result.gate_lower_bound == expected.lower_bound
    elif expected.status == "optimal":
        assert result.gate_lower_bound == expected.gates
    assert result.gate_lower_bound <= result.leaf_gate_bound
    assert result.max_grid_error <= case.epsilon
    assert result.circuit_max_grid_error <= case.epsilon + circuit_atol
    assert result.circuit_padding_error <= 1e-12
    assert np.any(result.fitted_values)

    sample_count = len(case.values)
    left, right = (Rational(str(bound)) for bound in case.x_range)
    step = (right - left) / (sample_count - 1)
    grid = tuple(left + index * step for index in range(sample_count + len(expected.padding)))
    targets = tuple(
        Rational(str(value.real)) + I * Rational(str(value.imag)) for value in case.values
    ) + (0,) * len(expected.padding)
    limit_squared = Rational(str(case.epsilon)) ** 2
    np.testing.assert_array_equal(result.x_grid, np.array(grid[:sample_count], dtype=float))
    assert len(result.segments) == len(expected.segments)

    x = Symbol("x")
    start = 0
    for segment, (stop, expression) in zip(result.segments, expected.segments, strict=True):
        target = Poly(expression, x)
        actual = Poly(segment.expression, x)
        assert (segment.start, segment.stop) == (start, stop)
        original_count = min(stop, sample_count) - start
        if original_count > 0:
            assert original_count >= (case.min_segment_samples or 2)
        assert segment.degree == max(0, target.degree())
        assert max(0, actual.degree()) == segment.degree
        if expected.match_expression:
            assert (actual - target).is_zero, f"{actual.as_expr()} != {expression}"
        for index in range(start, stop):
            limit = limit_squared if index < sample_count else 0
            for polynomial in (target, actual):
                real, imag = (polynomial.eval(grid[index]) - targets[index]).as_real_imag()
                assert real**2 + imag**2 <= limit
        start = stop
    assert start == len(grid)


def _interpolation_text(values, start):
    """Create an exact Newton interpolation expression on integer coordinates.

    Args:
        values: Real rational samples on consecutive grid indices.
        start: First grid index represented by ``values``.

    Returns:
        str: Exact polynomial expression accepted by :func:`build_problem`.
    """
    differences = list(map(Fraction, values))
    terms = []
    for order in range(len(values)):
        coefficient = differences[0]
        if coefficient:
            factors = [f"(x-{start + index + 1})" for index in range(order)]
            terms.append("*".join([f"({coefficient})", *factors]))
        differences = [
            (right - left) / (order + 1) for left, right in pairwise(differences)
        ]
    return " + ".join(terms) or "0"


def _exhaustive_gate_count(values, minimum, *, coordinate_encoding="compact"):
    """Find the minimum gate bound by scoring every legal partition.

    Args:
        values: Real sample vector to pad to a power-of-two grid.
        minimum: Minimum original-sample count per non-padding segment.
        coordinate_encoding: Cost model used for each candidate partition.

    Returns:
        int: Smallest local shared gate bound among all legal partitions.
    """
    logical_count = len(values)
    width = (logical_count - 1).bit_length()
    size = 1 << width
    padded = [*values, *([0] * (size - logical_count))]
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for cut_count in range(size):
            for cuts in combinations(range(1, size), cut_count):
                boundaries = (0, *cuts, size)
                edges = tuple(pairwise(boundaries))
                if any(
                    0 < min(stop, logical_count) - start < minimum
                    for start, stop in edges
                ):
                    continue
                segments = [
                    (
                        start + 0.5 if start else 1,
                        stop + 0.5 if stop < size else size,
                        _interpolation_text(padded[start:stop], start),
                    )
                    for start, stop in edges
                ]
                problem = build_local_problem(
                    build_problem(width, segments),
                    use_sample_endpoints=True,
                    coordinate_encoding=coordinate_encoding,
                )
                score = local_shared_leaf_gate_bound(problem)
                best = score if best is None else min(best, score)
    assert best is not None
    return best


@pytest.mark.parametrize("case", GRID_FITTING_CASES, ids=lambda case: case.name)
def test_grid_fitting_reference_cases(case):
    """Preserve the original exact expressions, resource bounds, and padding cases."""
    _assert_fit_matches_case(case, _fit_case(case))


@pytest.mark.parametrize("case", GRID_FITTING_PROFILE_CASES, ids=lambda case: case.name)
def test_grid_fitting_profile_fixtures(case):
    """Keep the fixed larger vectors and their independent witnesses regression-tested."""
    circuit_atol = max(1e-12, 4 * float(np.spacing(float(max(map(abs, case.values))))) )
    _assert_fit_matches_case(case, _fit_case(case), circuit_atol=circuit_atol)


def test_exact_difference_stops_match_symbolic_interpolation():
    """Compare degree-based endpoint bounds with independent exact interpolation."""
    targets = tuple(
        (Fraction(real), Fraction(imag))
        for real, imag in ((0, 1), (1, 0), (2, -1), (4, -2), (8, -3), (0, 0), (0, 0), (0, 0))
    )
    search = _Search(targets, logical_count=5, minimum=2, epsilon=Fraction(0))
    x = Symbol("x")
    degrees = {
        (start, stop): Poly(
            interpolate(
                [
                    (index, real + I * imag)
                    for index, (real, imag) in enumerate(targets[start:stop], start=start)
                ],
                x,
            ),
            x,
        ).degree()
        for start in range(len(targets))
        for stop in range(start + 1, len(targets) + 1)
    }
    for degree in range(len(targets)):
        expected = tuple(
            max(
                stop
                for stop in range(start + 1, len(targets) + 1)
                if degrees[start, stop] <= degree
            )
            for start in range(len(targets))
        )
        assert search.endpoints(degree) == expected
    assert not search.interpolants


def test_difference_screen_uses_complex_norm_and_exact_padding():
    """Check tolerance equality, complex residuals, and exact padded-tail behavior."""
    targets = ((Fraction(0), Fraction(0)), (Fraction(3), Fraction(4)))
    tangent = _Search(targets, 2, 2, Fraction(5, 2))
    below = _Search(targets, 2, 2, Fraction(24999, 10000))
    assert tangent.difference_stops(0) == (2, 2)
    assert below.difference_stops(0) == (1, 2)

    padded = (
        (Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(0)),
    )
    exact_padding = _Search(padded, 1, 1, Fraction(3, 4))
    tolerant_tail = _Search(padded, 4, 1, Fraction(3, 4))
    assert exact_padding.difference_stops(1) == (2, 4, 4, 4)
    assert tolerant_tail.difference_stops(1) == (4, 4, 4, 4)
    assert exact_padding.fit(0, 3, 1) is None
    assert exact_padding.fits[0, 3, False].rejected_through == 1


def test_exact_simplex_handles_phase_one_and_tied_ratios():
    """Retain exact feasibility and deterministic tie handling in the simplex solver."""
    rows = ((-1, -1), (1, 0), (0, 1), (1, 1), (1, 1))
    limits = (-1, 2, 2, 3, 3)
    assert _exact_simplex(rows, limits, (2, 1)) == [Fraction(2), Fraction(1)]
    assert _exact_simplex(((-1,), (1,)), (-2, 1), (1,)) is None


def test_legacy_fit_optima_match_exhaustive_search():
    """Independently certify legacy exact-fit gate optima for small grids."""
    cases = (*GRID_SIX_POINT_CASES, SHORT_PADDING_CASE, CROSSING_PADDING_CASE,
             STRICT_PADDING_CASE, GREEDY_TAIL_CASE)
    for case in cases:
        minimum = case.min_segment_samples or 2
        assert case.expected.gates == _exhaustive_gate_count(
            case.values, minimum, coordinate_encoding="threshold"
        )


def test_compact_fit_optima_match_exhaustive_search():
    """Check the compact objective against every legal partition of small vectors."""
    for case in COMPACT_FITTING_CASES[:2]:
        minimum = case.min_segment_samples or 2
        result = _fit_case(case, coordinate_encoding="compact")
        _assert_fit_matches_case(case, result)
        assert result.leaf_gate_bound == _exhaustive_gate_count(
            case.values, minimum, coordinate_encoding="compact"
        )


def test_coordinate_encoding_can_change_optimal_breakpoints():
    """Compare compact and threshold optima on the same sample vector."""
    compact = _fit_case(COMPACT_BREAKPOINT_CASE, coordinate_encoding="compact")
    threshold = _fit_case(THRESHOLD_BREAKPOINT_CASE, coordinate_encoding="threshold")
    _assert_fit_matches_case(COMPACT_BREAKPOINT_CASE, compact)
    _assert_fit_matches_case(THRESHOLD_BREAKPOINT_CASE, threshold)
    for case, result, mode in (
        (COMPACT_BREAKPOINT_CASE, compact, "compact"),
        (THRESHOLD_BREAKPOINT_CASE, threshold, "threshold"),
    ):
        assert result.leaf_gate_bound == _exhaustive_gate_count(
            case.values, 2, coordinate_encoding=mode
        )
    _assert_fit_matches_case(
        COMPACT_FITTING_CASES[2], _fit_case(COMPACT_FITTING_CASES[2], coordinate_encoding="compact")
    )


def test_more_segments_can_beat_the_greedy_partition():
    """Verify a three-segment fit beats a manually constructed two-segment fit."""
    case = MORE_SEGMENTS_THAN_GREEDY_CASE
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        greedy = build_local_problem(
            build_problem(4, [(0, 3.5, "x"), (3.5, 15, "2*x-3")]),
            use_sample_endpoints=True,
            coordinate_encoding="threshold",
        )
    assert local_shared_leaf_gate_bound(greedy) > case.expected.gates


def test_affine_grid_rescaling_preserves_fit_and_gate_cost():
    """Ensure rescaling the physical grid leaves index segments and coefficients intact."""
    original = _fit_case(SIX_PAIR_CASE)
    rescaled = _fit_case(RESCALED_SIX_CASE)
    assert original.leaf_gate_bound == rescaled.leaf_gate_bound
    assert [
        (segment.start, segment.stop, segment.chebyshev_real) for segment in original.segments
    ] == [
        (segment.start, segment.stop, segment.chebyshev_real) for segment in rescaled.segments
    ]
    assert original.segments[0].expression != rescaled.segments[0].expression


def test_active_tolerance_boundaries_are_attainable():
    """Check real and complex tangent fits can attain epsilon exactly."""
    for case in (REAL_AT_LIMIT_CASE, COMPLEX_TANGENT_AT_LIMIT_CASE):
        assert _fit_case(case).max_grid_error == case.epsilon


def test_invalid_coordinate_encoding_is_rejected_everywhere():
    """Reject unknown coordinate encoding names at both public core entry points."""
    with pytest.raises(ValueError, match="coordinate_encoding"):
        fit_grid_values([1, 2], (0, 1), 0, coordinate_encoding="unknown")
    with pytest.raises(ValueError, match="coordinate_encoding"):
        build_local_problem(
            build_problem(1, [(0, 1, "x")]), coordinate_encoding="unknown"
        )


def test_unknown_edges_above_the_incumbent_preserve_optimality():
    """Keep an unresolved edge from lowering a certified incumbent."""
    unresolved = []

    def fit_or_unknown(values, *args):
        """Return unknown for two-sample intervals and delegate larger fits.

        Args:
            values: Samples for one candidate interval.
            *args: Arguments forwarded to the tolerance fitter.

        Returns:
            object: Unknown sentinel or a certified fit result.
        """
        if len(values) == 2:
            unresolved.append(values)
            return _UNKNOWN
        return _fit_with_tolerance(values, *args)

    with warnings.catch_warnings(), patch(
        "piecewise_prep.grid_fitting._fit_with_tolerance", side_effect=fit_or_unknown
    ):
        warnings.simplefilter("ignore", DeprecationWarning)
        result = _fit_case(MOCK_UNKNOWN_OPTIMAL_CASE)
    assert unresolved
    _assert_fit_matches_case(MOCK_UNKNOWN_OPTIMAL_CASE, result)


def test_all_zero_positive_tolerance_case_keeps_nonzero_witness():
    """Keep a nonzero circuit witness when every sample lies within tolerance of zero."""
    result = _fit_case(ALL_ZERO_POSITIVE_TOL_CASE, coordinate_encoding="compact")
    _assert_fit_matches_case(ALL_ZERO_POSITIVE_TOL_CASE, result)
