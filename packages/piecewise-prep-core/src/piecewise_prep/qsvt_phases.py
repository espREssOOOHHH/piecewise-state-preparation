"""Synthesize QSVT reflection phases from scaled Chebyshev components.

Phase conversion is copied from the original ``qsvt.py`` (pyqsp ``sym_qsp`` plus
the Wx = L R L lift). Circuits are built separately in the native backends.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
from numbers import Real

import numpy as np
from numpy.polynomial import Chebyshev
from pyqsp.angle_sequence import QuantumSignalProcessingPhases

from piecewise_prep.polynomials import COMPONENTS, LocalProblem


@dataclass(frozen=True)
class ComponentPhases:
    """Lifted reflection phases for one real even/odd polynomial component."""

    normalized: Chebyshev
    pyqsp_phases: np.ndarray
    phases: np.ndarray
    phase_error: float


@dataclass(frozen=True)
class QSVTPhases:
    """Common LCU scales and per-segment phase rows."""

    scales: np.ndarray
    segments: tuple[tuple[ComponentPhases, ...] | None, ...]


def real_response(points, angles):
    """Evaluate the real top-left entry of the lifted reflection sequence.

    Args:
        points: Real signal values in the normalized interval [-1, 1].
        angles: Reflection phase sequence.

    Returns:
        np.ndarray: Real projected response at each input point.

    Copied from the original ``qsvt._real_response``.
    """
    points = np.asarray(points)
    other = np.sqrt(np.maximum(0, 1 - points**2))
    reflection = np.empty((points.size, 2, 2))
    reflection[:, 0, 0] = points
    reflection[:, 0, 1] = reflection[:, 1, 0] = other
    reflection[:, 1, 1] = -points

    phase = np.exp(1j * angles[0])
    result = np.broadcast_to(np.diag([phase, phase.conjugate()]), reflection.shape)
    for angle in angles[1:]:
        phase = np.exp(1j * angle)
        result = (result @ reflection) * np.array([phase, phase.conjugate()])
    return np.real(result[:, 0, 0])


def lift_phases(polynomial):
    """Convert pyqsp phases to the reflection convention used by the circuit.

    Copied from the original ``qsvt._lift_phases``. For a constant, the raw array
    is empty and the lifted array contains one analytic angle.

    Args:
        polynomial: Real Chebyshev polynomial to synthesize.

    Returns:
        tuple[np.ndarray, np.ndarray]: Raw pyqsp phases and lifted circuit phases.

    Raises:
        ValueError: pyqsp returns an invalid phase sequence.
    """
    if polynomial.degree() == 0:
        return np.array([]), np.array([np.arccos(np.clip(polynomial.coef[0], -1.0, 1.0))])
    if polynomial.degree() == 1:
        angle = 0.5 * np.arcsin(np.clip(polynomial.coef[1], -1.0, 1.0)) - np.pi / 4
        return np.array([]), np.array([angle, angle])

    with redirect_stdout(StringIO()):
        raw, _, _ = QuantumSignalProcessingPhases(
            polynomial.coef, method="sym_qsp", chebyshev_basis=True
        )
    raw = np.asarray(raw, dtype=float)
    degree = polynomial.degree()
    if raw.shape != (degree + 1,) or not np.all(np.isfinite(raw)):
        raise ValueError("pyqsp returned an invalid phase sequence.")

    # Wx = L R L and L = exp(i*pi/4) exp(-i*pi*Z/4).
    # Absorb the endpoint correction and -i into the projected entry so that
    # Re(lifted[0,0]) = Im(pyqsp[0,0]).
    lifted = raw.copy()
    lifted[1:-1] -= np.pi / 2
    lifted[[0, -1]] -= np.pi / 4
    lifted[0] += (degree - 1) * np.pi / 2
    return raw, lifted


def _component_phases(polynomial, label, grid):
    """Scale-checked lifted phases for one real Chebyshev component."""
    if not np.any(polynomial.coef):
        return ComponentPhases(polynomial, np.array([]), np.array([]), 0.0)
    raw, phases = lift_phases(polynomial)
    nodes = np.unique(np.r_[np.linspace(-1, 1, 1001),
                            np.cos(np.linspace(0, np.pi, 4 * len(phases) + 1)), grid])
    residue = real_response(nodes, phases) - polynomial(nodes)
    phase_error = float(np.max(np.abs(residue)))
    if not np.isfinite(phase_error) or phase_error > 1e-8:
        raise ValueError(
            f"{label}: the two-dimensional phase response error {phase_error:.3e} exceeds 1e-8."
        )
    return ComponentPhases(polynomial, raw, phases, phase_error)


def synthesize_qsvt_phases(problem: LocalProblem, *, alpha=None) -> QSVTPhases:
    """Scale active components uniformly and synthesize QSVT phases.

    Scaling rules are copied from the original ``qsvt._build_qsvt_for_problem``.

    Args:
        problem: Local-coordinate piecewise polynomial specification.
        alpha: Optional common scaling margin for all parity components.

    Returns:
        QSVTPhases: Common component scales and per-segment phase sequences.

    Raises:
        ValueError: There are no active segments, the margin is invalid, the
            coefficient scale is nonfinite, or phase synthesis fails.
    """
    if not problem.active_indices:
        raise ValueError("Provide at least one active segment with grid points.")

    expansions = {}
    for index in problem.active_indices:
        segment = problem.segments[index]
        assert segment is not None
        expansions[index] = tuple(poly.convert(kind=Chebyshev) for poly in segment.components)

    component_degrees = [
        max(comps[component].degree() for comps in expansions.values())
        for component in range(len(COMPONENTS))
    ]
    if alpha is None:
        alphas = np.array([1.0 if deg <= 1 else 0.8 for deg in component_degrees], dtype=float)
    else:
        allows_unit_alpha = max(component_degrees) <= 1
        interval = "(0, 1]" if allows_unit_alpha else "(0, 1)"
        message = f"alpha must be a real number in {interval}."
        if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real):
            raise ValueError(message)
        value = float(alpha)
        valid = 0 < value <= 1 if allows_unit_alpha else 0 < value < 1
        if not valid:
            raise ValueError(message)
        alphas = np.full(len(COMPONENTS), value, dtype=float)

    scales = np.max([[np.sum(np.abs(poly.coef)) for poly in comps]
                     for comps in expansions.values()], axis=0) / alphas
    if not np.all(np.isfinite(scales)) or not np.isfinite(np.sum(scales)):
        raise ValueError("Chebyshev coefficient scaling exceeds the floating-point range.")

    synthesized = {}
    for index in problem.active_indices:
        segment = problem.segments[index]
        assert segment is not None
        row = []
        for name, polynomial, scale in zip(COMPONENTS, expansions[index], scales, strict=True):
            label = f"Segment {index + 1}, {name}"
            normalized = (polynomial / scale).trim() if scale else Chebyshev([0.0])
            try:
                row.append(_component_phases(normalized, label, segment.t_grid))
            except Exception as error:
                raise ValueError(f"{label}: phase synthesis failed. {error}") from error
        synthesized[index] = tuple(row)

    blocks = tuple(synthesized.get(index) for index in range(len(problem.segments)))
    return QSVTPhases(scales, blocks)
