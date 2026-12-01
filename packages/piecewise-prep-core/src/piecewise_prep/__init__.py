"""Shared classical computation for piecewise-polynomial state preparation."""

from piecewise_prep.grid_fitting import FittedSegment, GridFitResult, fit_grid_values
from piecewise_prep.polynomials import (
    COMPONENTS,
    LocalProblem,
    LocalSegment,
    Problem,
    Segment,
    build_local_problem,
    build_problem,
    local_shared_ancilla_bound,
    local_shared_ancilla_count,
    local_shared_leaf_gate_bound,
    parse_polynomial,
)
from piecewise_prep.qsvt_phases import ComponentPhases, QSVTPhases, synthesize_qsvt_phases
from piecewise_prep.results import Preparation, RegisterLayout, Simulation

__all__ = [
    "COMPONENTS",
    "ComponentPhases",
    "FittedSegment",
    "GridFitResult",
    "LocalProblem",
    "LocalSegment",
    "Preparation",
    "Problem",
    "QSVTPhases",
    "RegisterLayout",
    "Segment",
    "Simulation",
    "build_local_problem",
    "build_problem",
    "fit_grid_values",
    "local_shared_ancilla_bound",
    "local_shared_ancilla_count",
    "local_shared_leaf_gate_bound",
    "parse_polynomial",
    "synthesize_qsvt_phases",
]
