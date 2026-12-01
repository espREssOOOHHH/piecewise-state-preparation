"""Classical polynomial parsing, local coordinates, and grid fitting."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from numpy.polynomial import Chebyshev

from piecewise_prep.grid_fitting import _UNKNOWN, fit_grid_values
from piecewise_prep.polynomials import (
    build_local_problem,
    build_problem,
    local_shared_ancilla_bound,
    local_shared_ancilla_count,
    local_shared_leaf_gate_bound,
    parse_polynomial,
)
from piecewise_prep.qsvt_phases import synthesize_qsvt_phases
from tests.cases import (
    CONSTANT,
    EXTRAPOLATION,
    COMPACT_PREPARATION_CASES,
    INVALID_GRID_CASES,
    INVALID_MIN_SAMPLES_CASES,
    INVALID_PROBLEM_CASES,
    MOCK_UNKNOWN_BOUNDED_CASE,
    NOTEBOOK,
    SIX_QUADRATIC_CASE,
    THREE,
)


def test_invalid_problem_inputs():
    """Reject non-polynomial expressions, interval gaps/overlaps, and zero states."""
    for case in INVALID_PROBLEM_CASES:
        with pytest.raises(ValueError, match=case.error_pattern):
            build_problem(*case.args)


def test_notebook_component_coefficients():
    """Verify the four-component parity coefficients for the default Notebook case."""
    problem = build_problem(NOTEBOOK.n_main, NOTEBOOK.segments)
    local = build_local_problem(problem)
    expected = (
        ((11,), (0, 1), (0.25, 0, 0.25), (0, 0.5)),
        ((20,), (0, 2), (-1,), (0, -1)),
    )
    for segment, coeffs in zip(local.segments, expected, strict=True):
        for component, values in zip(segment.components, coeffs, strict=True):
            np.testing.assert_allclose(component.coef, values, atol=1e-10, rtol=0)


def test_complex_constant_has_no_odd_parts():
    """Verify degree-0 complex constants produce zero odd-parity components."""
    problem = build_problem(CONSTANT.n_main, CONSTANT.segments)
    local = build_local_problem(problem)
    segment = local.segments[0]
    assert segment.components[1].degree() == 0 and np.allclose(segment.components[1].coef, 0)
    assert segment.components[3].degree() == 0 and np.allclose(segment.components[3].coef, 0)
    np.testing.assert_allclose(problem.samples, 3 - 2j)


def test_mixed_degree_unaligned_segments():
    """Verify mixed-parity degrees and unaligned segment boundaries."""
    problem = build_problem(THREE.n_main, THREE.segments)
    local = build_local_problem(problem)
    degrees = [local.segments[i].polynomial.degree() for i in local.active_indices]
    kinds = [local.segments[i].oracle_kind.value for i in local.active_indices]
    assert max(degrees) >= 3
    assert "recoded" in kinds or "aligned" in kinds
    assert local.segments[0].start == 0


def test_six_point_min3_fit_padding_and_status():
    """Verify six-point fitting with min_segment_samples=3 pads indices 6 and 7 to zero."""
    case = SIX_QUADRATIC_CASE
    result = fit_grid_values(
        case.values,
        case.x_range,
        case.epsilon,
        min_segment_samples=case.min_segment_samples,
    )
    assert result.padding_indices == case.expected.padding
    assert result.optimality_status == "optimal"
    assert result.leaf_gate_bound == 192  # compact default
    assert result.max_grid_error <= case.epsilon
    np.testing.assert_allclose(result.fitted_values, case.values, atol=1e-12)
    padded = list(result.padding_indices)
    np.testing.assert_allclose(result.local_problem.samples[padded], 0, atol=1e-12)


@pytest.mark.parametrize("case", INVALID_GRID_CASES, ids=lambda c: c.name)
def test_invalid_grid_inputs(case):
    """Reject invalid sample vectors, domains, and negative/NaN tolerances."""
    if case.error_pattern is None:
        with pytest.raises(ValueError):
            fit_grid_values(*case.args)
    else:
        with pytest.raises(ValueError, match=case.error_pattern):
            fit_grid_values(*case.args)


@pytest.mark.parametrize("case", INVALID_MIN_SAMPLES_CASES, ids=lambda c: c.name)
def test_invalid_min_segment_samples(case):
    """Reject invalid min_segment_samples values."""
    values, x_range, epsilon, minimum = case.args
    with pytest.raises(ValueError, match=case.error_pattern):
        fit_grid_values(values, x_range, epsilon, min_segment_samples=minimum)


def test_nonzero_tolerance_fit_error_is_certified():
    """Verify nonzero-epsilon fitting certifies optimality within the error bound."""
    result = fit_grid_values([1, 3], (0, 1), 1)
    original = np.array([1, 3], dtype=complex)
    fit_error = float(np.max(np.abs(result.fitted_values - original)))
    assert fit_error <= 1 + 1e-12
    assert result.max_grid_error <= 1
    assert result.optimality_status == "optimal"


def test_unknown_edge_reports_bounded_status():
    """Verify an unknown edge solver outcome degrades cleanly to 'bounded' status."""
    case = MOCK_UNKNOWN_BOUNDED_CASE
    with patch("piecewise_prep.grid_fitting._fit_with_tolerance", return_value=_UNKNOWN):
        result = fit_grid_values(
            case.values,
            case.x_range,
            case.epsilon,
            min_segment_samples=case.min_segment_samples or 2,
        )
    assert result.optimality_status == "bounded"
    assert result.gate_lower_bound == 22
    assert result.leaf_gate_bound == 37


def test_parse_polynomial_rejects_non_polynomial():
    """Reject transcendental functions such as sin(x)."""
    with pytest.raises(ValueError):
        parse_polynomial("sin(x)")


def test_threshold_coordinate_mode_warns_at_public_entry_points():
    """Keep legacy threshold encoding explicit and deprecation-visible."""
    problem = build_problem(3, [(0, 2.5, "1 + x"), (2.5, 7, "2")])
    with pytest.warns(DeprecationWarning, match="threshold.*deprecated"):
        local = build_local_problem(problem, coordinate_encoding="threshold")
    assert local.coordinate_encoding == "threshold"

    with pytest.warns(DeprecationWarning, match="threshold.*deprecated"):
        local_shared_ancilla_bound(8, 2, coordinate_encoding="threshold")


def test_qsvt_alpha_range_depends_on_polynomial_degree():
    """Allow alpha=1 for linear components and require a strict margin for higher degree."""
    linear = build_local_problem(build_problem(2, [(-1, 1, "x")]))
    synthesize_qsvt_phases(linear, alpha=1.0)
    for alpha in (2.0, True):
        with pytest.raises(ValueError, match=r"\(0, 1\]"):
            synthesize_qsvt_phases(linear, alpha=alpha)

    quadratic = build_local_problem(build_problem(2, [(-1, 1, "x**2")]))
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        synthesize_qsvt_phases(quadratic, alpha=1.0)


def test_ancilla_boundaries_cover_endpoint_policies_and_singletons():
    """Preserve the ancilla upper bound for ordinary, singleton, and invalid layouts."""
    assert local_shared_ancilla_bound(8, 2, use_sample_endpoints=True) == 7
    assert local_shared_ancilla_bound(8, 2) == 7
    assert local_shared_ancilla_bound(8, 3) == 9
    with pytest.warns(DeprecationWarning, match="threshold.*deprecated"):
        assert local_shared_ancilla_bound(
            8, 2, coordinate_encoding="threshold", use_sample_endpoints=True
        ) == 8
    assert local_shared_ancilla_bound(8, 8) == 7
    assert local_shared_ancilla_bound(8, 1, use_sample_endpoints=True) == 6
    with pytest.warns(DeprecationWarning, match="threshold.*deprecated"):
        assert local_shared_ancilla_bound(8, 1, coordinate_encoding="threshold") == 6

    for point_count, segment_count in ((6, 2), (8, 0), (8, 9)):
        with pytest.raises(ValueError):
            local_shared_ancilla_bound(point_count, segment_count)


def test_local_qsvt_scale_avoids_global_extrapolation_growth():
    """Confirm per-segment local coordinates reduce extrapolation-driven QSVT scale."""
    problem = build_problem(EXTRAPOLATION.n_main, EXTRAPOLATION.segments)
    local = build_local_problem(problem)
    local_scale = float(np.sum(synthesize_qsvt_phases(local).scales))

    expansions = [
        tuple(component.convert(kind=Chebyshev) for component in segment.components)
        for segment in problem.segments
    ]
    degrees = [max(row[index].degree() for row in expansions) for index in range(4)]
    margins = np.array([1.0 if degree <= 1 else 0.8 for degree in degrees])
    global_scales = np.max(
        [[np.sum(np.abs(component.coef)) for component in row] for row in expansions],
        axis=0,
    ) / margins

    assert np.isclose(np.sum(global_scales), 101.25)
    assert local_scale < np.sum(global_scales)


def test_compact_coordinate_cost_improves_or_matches_legacy_cost():
    """Compare compact and deprecated threshold resource estimates on shared fixtures."""
    expected_workspace = {
        "compact-6+2": (7, 8),
        "compact-3+5": (7, 7),
        "compact-4+4": (6, 6),
        "compact-5+11": (7, 9),
    }
    for case in COMPACT_PREPARATION_CASES:
        problem = build_problem(case.n_main, case.segments)
        compact = build_local_problem(
            problem, use_sample_endpoints=case.sample_endpoints
        )
        with pytest.warns(DeprecationWarning, match="threshold.*deprecated"):
            threshold = build_local_problem(
                problem,
                use_sample_endpoints=case.sample_endpoints,
                coordinate_encoding="threshold",
            )

        np.testing.assert_allclose(compact.samples, threshold.samples, atol=1e-10, rtol=0)
        compact_ancillas = local_shared_ancilla_count(compact)
        threshold_ancillas = local_shared_ancilla_count(threshold)
        assert compact_ancillas <= threshold_ancillas
        assert local_shared_leaf_gate_bound(compact) <= local_shared_leaf_gate_bound(threshold)
        if case.name in expected_workspace:
            assert (compact_ancillas, threshold_ancillas) == expected_workspace[case.name]
