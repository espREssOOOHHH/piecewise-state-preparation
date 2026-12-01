"""End-to-end verification of native PennyLane and Qiskit state-preparation backends."""

from __future__ import annotations

import warnings

import numpy as np
import pennylane as qml
import pytest

import piecewise_prep_pennylane
import piecewise_prep_qiskit
from piecewise_prep import build_local_problem, build_problem, fit_grid_values
from piecewise_prep.circuit_ir import (
    CRZOp,
    CXOp,
    HOp,
    MCXOp,
    MCZOp,
    POp,
    RYOp,
    RZOp,
    StatePrepOp,
    XOp,
    ZOp,
)
from piecewise_prep.polynomials import (
    local_shared_ancilla_bound,
    local_shared_ancilla_count,
    local_shared_leaf_gate_bound,
)
from tests.cases import (
    COMPACT_PREPARATION_CASES,
    COMPLEX_CROSSING_PADDING_CASE,
    COMPLEX_TANGENT_BELOW_LIMIT_CASE,
    GRID_EXPRESSION_CASES,
    IMAGINARY_POSTSELECTED_CASE,
    NOTEBOOK,
    PREPARATION_CASES,
    REAL_AT_LIMIT_CASE,
    SHORT_PADDING_CASE,
    SIX_QUADRATIC_CASE,
)

TOL = 1e-8

BACKENDS = (
    pytest.param(piecewise_prep_pennylane, id="pennylane"),
    pytest.param(piecewise_prep_qiskit, id="qiskit"),
)

EXPRESSION_REGRESSION_CASES = (
    *PREPARATION_CASES,
    *(c for c in COMPACT_PREPARATION_CASES if c.n_main <= 3),
)

ZERO_TOL_GRID_CASES = (
    SIX_QUADRATIC_CASE,
    SHORT_PADDING_CASE,
    IMAGINARY_POSTSELECTED_CASE,
)

NONZERO_TOL_GRID_CASES = (
    REAL_AT_LIMIT_CASE,
    COMPLEX_TANGENT_BELOW_LIMIT_CASE,
    COMPLEX_CROSSING_PADDING_CASE,
)


def _assert_preparation_matches_theory(backend, local_problem, *, check_block: bool = True):
    """Build, simulate, and assert theoretical accuracy for one backend and problem.

    Args:
        backend: Quantum backend module (``piecewise_prep_pennylane`` or ``piecewise_prep_qiskit``).
        local_problem: Local-coordinate piecewise polynomial problem.
        check_block: Whether to also extract and verify the full encoded block.

    Returns:
        tuple[Preparation, Simulation]: Built preparation and simulation results.
    """
    prep = backend.build_circuit(local_problem)
    sim = backend.simulate(prep)

    branch_err = float(np.max(np.abs(sim.branch - prep.target_branch)))
    prob_err = abs(sim.success_probability - prep.success_probability)
    fidelity = float(np.abs(np.vdot(prep.target_state, sim.state)) ** 2)

    assert branch_err <= TOL, f"max |branch - target| = {branch_err}"
    assert prob_err <= TOL, f"|p_sim - p_theory| = {prob_err}"
    assert fidelity >= 1.0 - TOL, f"fidelity = {fidelity}"

    if check_block:
        block = backend.extract_encoded_block(prep)
        block_err = float(np.max(np.abs(block - np.diag(prep.encoded_diagonal))))
        assert block_err <= TOL, f"max |block - diag| = {block_err}"

    return prep, sim


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", EXPRESSION_REGRESSION_CASES, ids=lambda c: c.name)
def test_expression_cases(backend, case):
    """Verify hand-written expression cases against theory on both backends."""
    problem = build_problem(case.n_main, case.segments)
    local_problem = build_local_problem(problem, use_sample_endpoints=case.sample_endpoints)
    _assert_preparation_matches_theory(backend, local_problem, check_block=case.n_main <= 3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", ZERO_TOL_GRID_CASES, ids=lambda c: c.name)
def test_grid_fitting_non_power_of_two_cases(backend, case):
    """Verify exact grid-fitting and zero-padding on non-power-of-two vectors."""
    kwargs = (
        {"min_segment_samples": case.min_segment_samples}
        if case.min_segment_samples is not None
        else {}
    )
    fit = fit_grid_values(case.values, case.x_range, case.epsilon, **kwargs)
    assert fit.padding_indices == case.expected.padding
    assert fit.max_grid_error <= float(case.epsilon) + 1e-12

    prep, sim = _assert_preparation_matches_theory(backend, fit.local_problem, check_block=True)
    if fit.padding_indices:
        padding = list(fit.padding_indices)
        np.testing.assert_allclose(prep.target_branch[padding], 0.0, atol=1e-12)
        np.testing.assert_allclose(sim.branch[padding], 0.0, atol=TOL)
        np.testing.assert_allclose(sim.state[padding], 0.0, atol=TOL)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", NONZERO_TOL_GRID_CASES, ids=lambda c: c.name)
def test_nonzero_tolerance_fitting_and_circuit_errors(backend, case):
    """Verify both sample-to-fit and circuit-to-fit errors for nonzero tolerance."""
    kwargs = (
        {"min_segment_samples": case.min_segment_samples}
        if case.min_segment_samples is not None
        else {}
    )
    fit = fit_grid_values(case.values, case.x_range, case.epsilon, **kwargs)
    original = np.asarray(case.values, dtype=complex)
    sample_to_fit_error = float(np.max(np.abs(fit.fitted_values - original)))
    assert sample_to_fit_error <= float(case.epsilon) + 1e-12

    prep, sim = _assert_preparation_matches_theory(backend, fit.local_problem, check_block=True)
    n_orig = len(original)
    circuit_fitted_values = sim.branch[:n_orig] * prep.beta * np.sqrt(fit.local_problem.size)
    circuit_to_fit_error = float(np.max(np.abs(circuit_fitted_values - fit.fitted_values)))
    assert circuit_to_fit_error <= TOL


def test_backends_agree_on_notebook_case():
    """Verify PennyLane and Qiskit produce identical branches, states, and probabilities."""
    problem = build_problem(NOTEBOOK.n_main, NOTEBOOK.segments)
    local_problem = build_local_problem(problem)

    pl_prep = piecewise_prep_pennylane.build_circuit(local_problem)
    qk_prep = piecewise_prep_qiskit.build_circuit(local_problem)
    assert np.isclose(pl_prep.beta, qk_prep.beta, atol=1e-12, rtol=0)

    pl_sim = piecewise_prep_pennylane.simulate(pl_prep)
    qk_sim = piecewise_prep_qiskit.simulate(qk_prep)
    np.testing.assert_allclose(pl_sim.branch, qk_sim.branch, atol=TOL, rtol=0)
    np.testing.assert_allclose(pl_sim.state, qk_sim.state, atol=TOL, rtol=0)
    assert abs(pl_sim.success_probability - qk_sim.success_probability) <= TOL


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", GRID_EXPRESSION_CASES, ids=lambda case: case.name)
def test_grid_fit_reference_expressions_prepare_on_each_backend(backend, case):
    """Run fitted reference polynomials through each native state-preparation adapter."""
    expression_case = case.as_expression_case()
    problem = build_problem(expression_case.n_main, expression_case.segments)
    local_problem = build_local_problem(
        problem, use_sample_endpoints=expression_case.sample_endpoints
    )
    _assert_preparation_matches_theory(backend, local_problem)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", COMPACT_PREPARATION_CASES, ids=lambda case: case.name)
def test_compact_encoding_preserves_backend_results_and_resource_bounds(backend, case):
    """Check compact-encoding results and ancilla bounds in each native backend."""
    problem = build_problem(case.n_main, case.segments)
    compact = build_local_problem(problem, use_sample_endpoints=case.sample_endpoints)
    compact_prep = backend.build_circuit(compact)
    compact_sim = backend.simulate(compact_prep)
    ancillas = local_shared_ancilla_count(compact)
    assert compact_prep.layout.width - compact.n_main == ancillas
    bound = local_shared_ancilla_bound(
        compact.size,
        len(compact.active_indices),
        use_sample_endpoints=case.sample_endpoints,
    )
    assert ancillas <= bound
    assert local_shared_leaf_gate_bound(compact) >= 0
    assert compact_sim.success_probability == pytest.approx(
        compact_prep.success_probability, abs=TOL
    )


def test_native_modular_views_are_available_without_running_a_simulator():
    """Check optional module diagrams are built by Qiskit and PennyLane APIs."""
    problem = build_problem(NOTEBOOK.n_main, NOTEBOOK.segments)
    local_problem = build_local_problem(problem)

    qiskit_modular = piecewise_prep_qiskit.build_modular_circuit(local_problem)
    labels = {
        item.operation.label
        for item in qiskit_modular.data
        if item.operation.label is not None
    }
    assert {"Compute", "Transform", "Shared_LCU"}.issubset(labels)
    assert len(qiskit_modular.decompose().data) > len(qiskit_modular.data)

    pennylane_modular = piecewise_prep_pennylane.build_modular_draw_function(local_problem)
    width = local_problem.n_main + local_shared_ancilla_count(local_problem)
    text_diagram = qml.draw(
        pennylane_modular,
        wire_order=range(width),
        show_all_wires=True,
        level=0,
    )()
    assert "Compute" in text_diagram
    assert "Transform" in text_diagram
    assert "Shared_LCU" in text_diagram

    modular_qnode = piecewise_prep_pennylane.build_modular_qnode(local_problem)
    expanded_diagram = qml.draw(
        modular_qnode,
        wire_order=range(width),
        show_all_wires=True,
        level="device",
        max_length=40,
    )()
    assert "Compute" not in expanded_diagram
    assert len(expanded_diagram) > len(text_diagram)


def test_native_lowerers_cover_supported_ir_instructions():
    """Queue every supported IR gate through the native Qiskit and PennyLane APIs."""
    amplitudes = (1 / np.sqrt(2), 1 / np.sqrt(2))
    ops = [
        XOp(0),
        HOp(1),
        ZOp(2),
        RYOp(0.25, 0),
        RZOp(-0.5, 1),
        POp(0.75, 2),
        CXOp(0, 1),
        CRZOp(0.125, 1, 2),
        MCXOp((0, 1), 2, (1, 0)),
        MCZOp((0,), 2, (0,)),
        MCZOp((), 1, ()),
        StatePrepOp(amplitudes, (2,)),
        StatePrepOp(amplitudes, (2,), adjoint=True),
        StatePrepOp(amplitudes, (2,), controls=(0,), control_state=(1,)),
    ]

    qiskit_circuit = piecewise_prep_qiskit.compile_ops(3, ops, name="all_ir_gates")
    assert qiskit_circuit.name == "all_ir_gates"
    assert qiskit_circuit.num_qubits == 3
    assert len(qiskit_circuit.data) >= len(ops)

    pennylane_circuit = piecewise_prep_pennylane.compile_ops(3, ops)
    diagram = qml.draw(pennylane_circuit, wire_order=range(3), show_all_wires=True)()
    assert "RZ(0.12)" in diagram
    assert "|Ψ⟩" in diagram


def test_pennylane_module_builder_handles_named_and_empty_modules():
    """Render PennyLane module and empty-tape paths without executing their QNodes."""
    ops = [HOp(0), CXOp(0, 1)]
    module = piecewise_prep_pennylane.compile_module(2, ops, name="SmallBlock")
    diagram = qml.draw(module, wire_order=range(2), level=0)()
    assert "SmallBlock" in diagram

    empty_module = piecewise_prep_pennylane.compile_module(2, [], name="EmptyBlock")
    empty_diagram = qml.draw(empty_module, wire_order=range(2), level=0)()
    assert "EmptyBlock" not in empty_diagram
