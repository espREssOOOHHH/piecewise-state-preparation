"""Compile the shared circuit IR to native Qiskit operations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import MCXGate, StatePreparation
from qiskit.quantum_info import Statevector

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
from piecewise_prep.polynomials import LocalProblem
from piecewise_prep.qsvt_phases import QSVTPhases
from piecewise_prep.results import Preparation, Simulation

_SINGLE_QUBIT_NO_PARAM = {
    XOp: QuantumCircuit.x,
    HOp: QuantumCircuit.h,
    ZOp: QuantumCircuit.z,
}

_SINGLE_QUBIT_ANGLE = {
    RYOp: QuantumCircuit.ry,
    RZOp: QuantumCircuit.rz,
    POp: QuantumCircuit.p,
}


def _ctrl_state(bits: tuple[int, ...]) -> str:
    """Format a Qiskit ``ctrl_state`` bitstring (last char = first control qubit).

    Args:
        bits: Control bit values ordered to match ``controls``.

    Returns:
        str: Reversed bitstring matching Qiskit's little-endian ``ctrl_state`` order.
    """
    return "".join(str(int(bit)) for bit in reversed(bits))


def _append_multi_controlled(circuit: QuantumCircuit, op: MCXOp | MCZOp | StatePrepOp) -> None:
    """Append multi-controlled X, Z, or StatePreparation gates to ``circuit``.

    Args:
        circuit: Target Qiskit circuit.
        op: Multi-controlled IR instruction to emit.
    """
    if isinstance(op, MCXOp):
        circuit.append(
            MCXGate(len(op.controls), ctrl_state=_ctrl_state(op.control_state)),
            [*op.controls, op.target],
        )
        return
    if isinstance(op, MCZOp):
        if op.controls:
            circuit.h(op.target)
            circuit.append(
                MCXGate(len(op.controls), ctrl_state=_ctrl_state(op.control_state)),
                [*op.controls, op.target],
            )
            circuit.h(op.target)
        else:
            circuit.z(op.target)
        return
    # StatePreparation amplitudes are little-endian, qubit 0 = LSB.
    # https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.quantum_info.Statevector
    gate = StatePreparation(np.asarray(op.amplitudes, dtype=complex))
    if op.adjoint:
        gate = gate.inverse()
    wires = list(op.wires)
    if op.controls:
        gate = gate.control(len(op.controls), ctrl_state=_ctrl_state(op.control_state))
        circuit.append(gate, [*op.controls, *wires])
    else:
        circuit.append(gate, wires)


def _append_op(circuit: QuantumCircuit, op: Op) -> None:
    """Emit a single native Qiskit gate for an IR instruction.

    Args:
        circuit: Target Qiskit circuit.
        op: Circuit IR instruction (``qubit 0`` = data LSB).

    Raises:
        TypeError: If ``op`` is not a supported IR instruction.
    """
    op_type = type(op)
    if op_type in _SINGLE_QUBIT_NO_PARAM:
        _SINGLE_QUBIT_NO_PARAM[op_type](circuit, op.wire)
    elif op_type in _SINGLE_QUBIT_ANGLE:
        _SINGLE_QUBIT_ANGLE[op_type](circuit, op.phi, op.wire)
    elif isinstance(op, CXOp):
        circuit.cx(op.control, op.target)
    elif isinstance(op, CRZOp):
        circuit.crz(op.phi, op.control, op.target)
    elif isinstance(op, (MCXOp, MCZOp, StatePrepOp)):
        _append_multi_controlled(circuit, op)
    else:
        raise TypeError(f"Unsupported IR op {type(op)!r}")


def _circuit_from_ops(width: int, ops: list[Op], name: str) -> QuantumCircuit:
    """Construct a named ``QuantumCircuit`` from a sequence of IR instructions.

    Args:
        width: Total number of qubits in the circuit.
        ops: Sequence of IR instructions with ``qubit 0`` as the data LSB.
        name: Circuit name shown in diagrams.

    Returns:
        QuantumCircuit: Native Qiskit circuit.
    """
    circuit = QuantumCircuit(width, name=name)
    for op in ops:
        _append_op(circuit, op)
    return circuit


@dataclass(frozen=True)
class QiskitNative:
    """Native circuits for drawing and ``Statevector`` simulation.

    Attributes:
        program: Compiled backend-neutral IR program.
        prep_circuit: Full state-preparation circuit (including data Hadamards).
        block_circuit: Block-encoding circuit without initial data Hadamards.
    """

    program: CircuitProgram
    prep_circuit: QuantumCircuit
    block_circuit: QuantumCircuit

    @classmethod
    def from_program(cls, program: CircuitProgram) -> QiskitNative:
        """Compile a ``CircuitProgram`` into native Qiskit circuits.

        Args:
            program: Shared circuit IR program.

        Returns:
            QiskitNative: Container holding the compiled circuits.
        """
        width = program.layout.width
        return cls(
            program=program,
            prep_circuit=_circuit_from_ops(width, program.prep_ops, "state_preparation"),
            block_circuit=_circuit_from_ops(width, program.block_ops, "block_encoding"),
        )


def compile_ops(width: int, ops: list[Op], name: str = "subcircuit") -> QuantumCircuit:
    """Compile an arbitrary IR sequence into a drawable Qiskit ``QuantumCircuit``.

    Args:
        width: Total number of qubits in the circuit.
        ops: Sequence of backend-neutral IR instructions.
        name: Circuit name displayed in diagrams.

    Returns:
        QuantumCircuit: Native Qiskit circuit.
    """
    return _circuit_from_ops(width, ops, name)


def build_modular_circuit(
    local_problem: LocalProblem,
    *,
    alpha: float | None = None,
    qsvt: QSVTPhases | None = None,
) -> QuantumCircuit:
    """Build a hierarchical Qiskit ``QuantumCircuit`` with named module gates.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        alpha: Optional QSVT scaling margin.
        qsvt: Optional precomputed QSVT phase sequence.

    Returns:
        QuantumCircuit: Qiskit circuit composed of named module subcircuits.
    """
    width, stages = build_modular_stages(local_problem, alpha=alpha, qsvt=qsvt)
    circuit = QuantumCircuit(width, name="state_preparation_modular")
    for stage_label, stage_ops in stages:
        if stage_label == "H_data":
            for op in stage_ops:
                _append_op(circuit, op)
            continue
        active_wires = touched_wires(stage_ops)
        if not active_wires:
            continue
        wire_map = {wire: idx for idx, wire in enumerate(active_wires)}
        sub = QuantumCircuit(len(active_wires), name=stage_label)
        for op in stage_ops:
            _append_op(sub, _remap_op(op, wire_map))
        circuit.append(sub.to_gate(label=stage_label), list(active_wires))
    return circuit


def _remap_op(op: Op, wire_map: dict[int, int]) -> Op:
    """Remap wire indices of an IR instruction into a compact subcircuit."""
    if isinstance(op, (XOp, HOp, ZOp)):
        return type(op)(wire_map[op.wire])
    if isinstance(op, (RYOp, RZOp, POp)):
        return type(op)(op.phi, wire_map[op.wire])
    if isinstance(op, (CXOp, CRZOp)):
        if isinstance(op, CXOp):
            return CXOp(wire_map[op.control], wire_map[op.target])
        return CRZOp(op.phi, wire_map[op.control], wire_map[op.target])
    if isinstance(op, (MCXOp, MCZOp)):
        return type(op)(
            tuple(wire_map[w] for w in op.controls),
            wire_map[op.target],
            op.control_state,
        )
    if isinstance(op, StatePrepOp):
        return StatePrepOp(
            op.amplitudes,
            tuple(wire_map[w] for w in op.wires),
            op.adjoint,
            tuple(wire_map[w] for w in op.controls),
            op.control_state,
        )
    raise TypeError(f"Unsupported IR op {type(op)!r}")


def build_circuit(local_problem: LocalProblem, *, alpha: float | None = None) -> Preparation:
    """Build the default shared local circuit in native Qiskit.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        alpha: Optional QSVT scaling margin in ``(0, 1]`` (or ``(0, 1)`` for degree >= 2).

    Returns:
        Preparation: Drawable ``QuantumCircuit``, register layout, common scale ``beta``,
            and theoretical post-selection targets.
    """
    program = build_program(local_problem, alpha=alpha)
    native = QiskitNative.from_program(program)
    return preparation_from_program(program, native.prep_circuit, native=native)


def simulate(preparation: Preparation) -> Simulation:
    """Simulate with Qiskit ``Statevector`` and post-select all-zero ancillas.

    Qubit 0 is the least significant bit of the statevector index, matching the
    original sample index on the data register.
    https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.quantum_info.Statevector

    Args:
        preparation: Result returned by :func:`build_circuit`.

    Returns:
        Simulation: Unnormalized branch amplitudes, normalized quantum state, and
            post-selection success probability in little-endian sample order.
    """
    native: QiskitNative = preparation.native
    raw = np.asarray(Statevector(native.prep_circuit).data, dtype=complex)
    branch, state, probability = postselect_little_endian(raw, preparation.layout.n_main)
    return Simulation(branch, state, probability, encoded_block=None)


def extract_encoded_block(preparation: Preparation) -> np.ndarray:
    """Extract the data-register block on the all-zero ancilla subspace.

    Args:
        preparation: Result returned by :func:`build_circuit`.

    Returns:
        np.ndarray: ``2**n_main x 2**n_main`` complex matrix representing the
            post-selected block-encoding operator on the data register.
    """
    native: QiskitNative = preparation.native
    n_main = preparation.layout.n_main
    width = preparation.layout.width
    size = 1 << n_main
    operator = native.block_circuit
    block = np.empty((size, size), dtype=complex)
    for index in range(size):
        # from_int uses little-endian: integer bit k is qubit k.
        state = Statevector.from_int(index, dims=2**width).evolve(operator)
        block[:, index] = np.asarray(state.data, dtype=complex)[:size]
    return block
