"""Compile the shared circuit IR to native PennyLane operations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pennylane as qml

from piecewise_prep.circuit_ir import (
    CRZOp,
    CXOp,
    CircuitProgram,
    HOp,
    MCXOp,
    MCZOp,
    Op,
    POp,
    RYOp,
    RZOp,
    StatePrepOp,
    XOp,
    ZOp,
    build_modular_stages,
    build_program,
    postselect_little_endian,
    preparation_from_program,
    touched_wires,
)
from piecewise_prep_pennylane.endian import (
    little_endian_to_pennylane,
    pennylane_to_little_endian,
)
from piecewise_prep.polynomials import LocalProblem
from piecewise_prep.qsvt_phases import QSVTPhases
from piecewise_prep.results import Preparation, Simulation

_SINGLE_QUBIT_NO_PARAM = {
    XOp: qml.PauliX,
    HOp: qml.Hadamard,
    ZOp: qml.PauliZ,
}

_SINGLE_QUBIT_ANGLE = {
    RYOp: qml.RY,
    RZOp: qml.RZ,
    POp: qml.PhaseShift,
}


def _apply_multi_controlled(op: MCXOp | MCZOp | StatePrepOp) -> None:
    """Emit multi-controlled X, Z, or StatePrep operations in PennyLane.

    Args:
        op: Multi-controlled IR instruction to lower.
    """
    if isinstance(op, MCXOp):
        qml.MultiControlledX(
            wires=[*op.controls, op.target],
            control_values=[bool(bit) for bit in op.control_state],
        )
        return
    if isinstance(op, MCZOp):
        if op.controls:
            qml.ctrl(
                qml.PauliZ(wires=op.target),
                control=list(op.controls),
                control_values=[bool(bit) for bit in op.control_state],
            )
        else:
            qml.PauliZ(wires=op.target)
        return
    n_wires = len(op.wires)
    amps = little_endian_to_pennylane(np.asarray(op.amplitudes, dtype=complex), n_wires)
    # Stop recording so StatePrep is not queued twice when wrapping adjoint/ctrl.
    with qml.QueuingManager.stop_recording():
        prep = qml.StatePrep(amps, wires=list(op.wires))
        if op.adjoint:
            prep = qml.adjoint(prep)
    if op.controls:
        qml.ctrl(
            prep,
            control=list(op.controls),
            control_values=[bool(bit) for bit in op.control_state],
        )
    else:
        qml.apply(prep)


def _apply_op(op: Op) -> None:
    """Emit a single native PennyLane gate for an IR instruction.

    Args:
        op: Circuit IR instruction (``wire=0`` is the data LSB).

    Raises:
        TypeError: If ``op`` is not a supported IR instruction.
    """
    op_type = type(op)
    if op_type in _SINGLE_QUBIT_NO_PARAM:
        _SINGLE_QUBIT_NO_PARAM[op_type](wires=op.wire)
    elif op_type in _SINGLE_QUBIT_ANGLE:
        _SINGLE_QUBIT_ANGLE[op_type](op.phi, wires=op.wire)
    elif isinstance(op, CXOp):
        qml.CNOT(wires=[op.control, op.target])
    elif isinstance(op, CRZOp):
        qml.CRZ(op.phi, wires=[op.control, op.target])
    elif isinstance(op, (MCXOp, MCZOp, StatePrepOp)):
        _apply_multi_controlled(op)
    else:
        raise TypeError(f"Unsupported IR op {type(op)!r}")


def _apply_ops(ops: list[Op]) -> None:
    """Emit PennyLane gates for an IR sequence.

    Args:
        ops: Sequence of IR instructions with ``wires[0]`` as the data LSB.
    """
    for op in ops:
        _apply_op(op)


def _make_qnode(width: int, ops: list[Op]):
    """Build a ``default.qubit`` QNode that returns ``qml.state()``.

    Args:
        width: Total number of qubits in the circuit.
        ops: Sequence of IR instructions to execute.

    Returns:
        qml.QNode: Executable PennyLane QNode returning the full statevector.
    """
    # qml.state: wires[0] is the most significant bit of the returned index.
    # https://docs.pennylane.ai/en/stable/code/api/pennylane.state.html
    device = qml.device("default.qubit", wires=width)

    @qml.qnode(device)
    def circuit():
        """Queue the requested operations and return the full statevector.

        Returns:
            np.ndarray: Statevector in PennyLane wire order.
        """
        _apply_ops(ops)
        return qml.state()

    return circuit


@dataclass(frozen=True)
class PennyLaneNative:
    """QNodes used for drawing, statevector simulation, and block extraction.

    Attributes:
        program: Compiled backend-neutral IR program.
        qnode: Full state-preparation QNode (including data Hadamards).
        block_qnode: Block-encoding QNode without initial data Hadamards.
        basis_block: QNode parameterized by data-register basis bits.
    """

    program: CircuitProgram
    qnode: qml.QNode
    block_qnode: qml.QNode
    basis_block: qml.QNode

    @classmethod
    def from_program(cls, program: CircuitProgram) -> PennyLaneNative:
        """Compile a ``CircuitProgram`` into native PennyLane QNodes.

        Args:
            program: Shared circuit IR program.

        Returns:
            PennyLaneNative: Container holding the compiled QNodes.
        """
        width = program.layout.width
        n_main = program.layout.n_main
        device = qml.device("default.qubit", wires=width)

        @qml.qnode(device)
        def basis_block(bits):
            """Prepare a basis input and return the block-encoding statevector.

            Args:
                bits: Computational basis values for the data wires.

            Returns:
                np.ndarray: Statevector in PennyLane wire order.
            """
            # BasisState's first entry is the first wire (data LSB in this layout).
            qml.BasisState(bits, wires=list(range(n_main)))
            _apply_ops(program.block_ops)
            return qml.state()

        return cls(
            program=program,
            qnode=_make_qnode(width, program.prep_ops),
            block_qnode=_make_qnode(width, program.block_ops),
            basis_block=basis_block,
        )


class _StageBlockOp(qml.operation.Operation):
    """Named hierarchical module wrapping a sequence of IR operations."""

    def __init__(self, ops: list[Op], wires: tuple[int, ...], label: str) -> None:
        self._ops = tuple(ops)
        self._label = label
        super().__init__(wires=wires)

    def label(self, decimals=None, base_label=None, cache=None) -> str:
        """Return the module name shown inside circuit diagrams.

        Args:
            decimals: PennyLane display precision (unused for a named module).
            base_label: PennyLane fallback label (unused for a named module).
            cache: PennyLane label cache (unused for a named module).

        Returns:
            str: The module label.
        """
        del decimals, base_label, cache
        return self._label

    def decomposition(self) -> list[qml.operation.Operator]:
        """Expand this module into native PennyLane gates.

        Returns:
            list[qml.operation.Operator]: Queued operations in the module body.
        """
        with qml.queuing.AnnotatedQueue() as queue:
            _apply_ops(list(self._ops))
        return queue.queue


def compile_module(width: int, ops: list[Op], name: str = "Module"):
    """Compile an IR sequence as one named PennyLane operation.

    Use ``qml.draw_mpl(qnode, level=0)`` to show the operation as a module box,
    or ``qml.draw(qnode, level="device", max_length=100)`` to show its gates.

    Args:
        width: Total number of qubits in the circuit.
        ops: Sequence of backend-neutral IR instructions.
        name: Label displayed for the module operation.

    Returns:
        qml.QNode: Executable QNode containing one named module operation.
    """
    device = qml.device("default.qubit", wires=width)
    active_wires = touched_wires(ops)

    @qml.qnode(device)
    def module_circuit():
        """Queue the optional module and return the full statevector.

        Returns:
            np.ndarray: Statevector in PennyLane wire order.
        """
        if active_wires:
            _StageBlockOp(ops, wires=active_wires, label=name)
        return qml.state()

    return module_circuit


def compile_draw_function(width: int, ops: list[Op], *, module_name: str | None = None):
    """Create a PennyLane quantum function for drawing without a device.

    The returned function only queues operations. Pass it to ``qml.draw`` or
    ``qml.draw_mpl`` with ``wire_order=range(width)``; no QNode is executed and
    no statevector is simulated. ``module_name`` keeps the sequence as one
    named operation at drawing level 0.

    Args:
        width: Total number of circuit wires to show.
        ops: Sequence of backend-neutral IR instructions.
        module_name: Optional label for a high-level module box.

    Returns:
        Callable: PennyLane quantum function that queues the requested circuit.
    """
    active_wires = touched_wires(ops)

    def circuit():
        if module_name is None:
            _apply_ops(ops)
        elif active_wires:
            _StageBlockOp(ops, wires=active_wires, label=module_name)

    circuit.__name__ = module_name or "draw_circuit"
    return circuit


def _queue_modular_stages(stages: list[tuple[str, list[Op]]]) -> None:
    """Queue primitive preparation gates and named modules in stage order."""
    for stage_label, stage_ops in stages:
        if stage_label == "H_data":
            _apply_ops(stage_ops)
            continue
        active_wires = touched_wires(stage_ops)
        if active_wires:
            _StageBlockOp(stage_ops, wires=active_wires, label=stage_label)


def build_modular_draw_function(
    local_problem: LocalProblem,
    *,
    alpha: float | None = None,
    qsvt: QSVTPhases | None = None,
):
    """Create a device-free PennyLane quantum function for the module overview.

    Draw this function with ``qml.draw_mpl(..., level=0)`` to see the named
    stages. The function only queues operations and does not run a simulator.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        alpha: Optional QSVT scaling margin.
        qsvt: Optional precomputed QSVT phase sequence.

    Returns:
        Callable: PennyLane quantum function containing named circuit modules.
    """
    _, stages = build_modular_stages(local_problem, alpha=alpha, qsvt=qsvt)

    def circuit():
        _queue_modular_stages(stages)

    circuit.__name__ = "modular_state_preparation"
    return circuit


def compile_ops(width: int, ops: list[Op]):
    """Compile an arbitrary IR sequence into a drawable PennyLane QNode.

    Args:
        width: Total number of qubits in the circuit.
        ops: Sequence of backend-neutral IR instructions.
    Returns:
        qml.QNode: Drawable and executable PennyLane QNode.
    """
    return _make_qnode(width, ops)


def build_modular_qnode(
    local_problem: LocalProblem,
    *,
    alpha: float | None = None,
    qsvt: QSVTPhases | None = None,
):
    """Build a hierarchical PennyLane QNode with named module blocks.

    Drawing with ``level=0`` shows each high-level stage as a single block;
    simulating or drawing with ``level="device"`` expands all gates.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        alpha: Optional QSVT scaling margin.
        qsvt: Optional precomputed QSVT phase sequence.

    Returns:
        qml.QNode: Hierarchical PennyLane QNode.
    """
    width, stages = build_modular_stages(local_problem, alpha=alpha, qsvt=qsvt)
    device = qml.device("default.qubit", wires=width)

    @qml.qnode(device)
    def modular_circuit():
        """Queue named circuit stages and return the full statevector.

        Returns:
            np.ndarray: Statevector in PennyLane wire order.
        """
        _queue_modular_stages(stages)
        return qml.state()

    return modular_circuit


def build_circuit(local_problem: LocalProblem, *, alpha: float | None = None) -> Preparation:
    """Build the default flat local circuit in native PennyLane.

    The returned QNode queues primitive PennyLane operations directly. Use
    :func:`build_modular_qnode` when a hierarchical operation tree is useful
    for inspection or when a target device should control decomposition via
    PennyLane's normal preprocessing pipeline.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        alpha: Optional QSVT scaling margin in ``(0, 1]`` (or ``(0, 1)`` for degree >= 2).

    Returns:
        Preparation: Flat drawable QNode, register layout, common scale
            ``beta``, and theoretical post-selection targets.
    """
    program = build_program(local_problem, alpha=alpha)
    native = PennyLaneNative.from_program(program)
    return preparation_from_program(program, native.qnode, native=native)


def simulate(preparation: Preparation) -> Simulation:
    """Simulate with ``default.qubit`` and post-select the all-zero ancilla branch.

    Args:
        preparation: Result returned by :func:`build_circuit`.

    Returns:
        Simulation: Unnormalized branch amplitudes, normalized quantum state, and
            post-selection success probability in little-endian sample order.
    """
    native: PennyLaneNative = preparation.native
    raw = np.asarray(native.qnode(), dtype=complex)
    little = pennylane_to_little_endian(raw, preparation.layout.width)
    branch, state, probability = postselect_little_endian(little, preparation.layout.n_main)
    return Simulation(branch, state, probability, encoded_block=None)


def extract_encoded_block(preparation: Preparation) -> np.ndarray:
    """Extract the data-register block on the all-zero ancilla subspace.

    Args:
        preparation: Result returned by :func:`build_circuit`.

    Returns:
        np.ndarray: ``2**n_main x 2**n_main`` complex matrix representing the
            post-selected block-encoding operator on the data register.
    """
    native: PennyLaneNative = preparation.native
    n_main = preparation.layout.n_main
    width = preparation.layout.width
    size = 1 << n_main
    block = np.empty((size, size), dtype=complex)
    for index in range(size):
        bits = np.array([(index >> bit) & 1 for bit in range(n_main)], dtype=int)
        raw = np.asarray(native.basis_block(bits), dtype=complex)
        little = pennylane_to_little_endian(raw, width)
        block[:, index] = little[:size]
    return block
