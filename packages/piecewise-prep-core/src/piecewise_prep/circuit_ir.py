"""Backend-neutral IR for the default shared local compact preparation circuit.

Gate structure is copied from the original UnitaryLab builders:
``coordinate.py``, ``lcu.py``, ``piecewise.py``, and ``postselection.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from piecewise_prep.polynomials import LocalProblem, _segment_coordinate_spec
from piecewise_prep.qsvt_phases import QSVTPhases, synthesize_qsvt_phases
from piecewise_prep.results import Preparation, RegisterLayout


@dataclass(frozen=True)
class XOp:
    """Pauli-X gate on ``wire``."""

    wire: int


@dataclass(frozen=True)
class HOp:
    """Hadamard gate on ``wire``."""

    wire: int


@dataclass(frozen=True)
class ZOp:
    """Pauli-Z gate on ``wire``."""

    wire: int


@dataclass(frozen=True)
class RYOp:
    """Y-rotation ``RY(phi)`` on ``wire``."""

    phi: float
    wire: int


@dataclass(frozen=True)
class RZOp:
    """Z-rotation ``RZ(phi)`` on ``wire``."""

    phi: float
    wire: int


@dataclass(frozen=True)
class POp:
    """Phase shift ``diag(1, exp(i * phi))`` on ``wire``."""

    phi: float
    wire: int


@dataclass(frozen=True)
class CXOp:
    """Controlled-X gate from ``control`` to ``target``."""

    control: int
    target: int


@dataclass(frozen=True)
class CRZOp:
    """Controlled-RZ rotation ``CRZ(phi)`` from ``control`` to ``target``."""

    phi: float
    control: int
    target: int


@dataclass(frozen=True)
class MCXOp:
    """Multi-controlled X gate with explicit control bitstring."""

    controls: tuple[int, ...]
    target: int
    control_state: tuple[int, ...]


@dataclass(frozen=True)
class MCZOp:
    """Multi-controlled Z gate with explicit control bitstring."""

    controls: tuple[int, ...]
    target: int
    control_state: tuple[int, ...]


@dataclass(frozen=True)
class StatePrepOp:
    """Unitary preparation of little-endian amplitudes on ``wires``."""

    amplitudes: tuple[float, ...]
    wires: tuple[int, ...]
    adjoint: bool = False
    controls: tuple[int, ...] = ()
    control_state: tuple[int, ...] = ()


Op = XOp | HOp | ZOp | RYOp | RZOp | POp | CXOp | CRZOp | MCXOp | MCZOp | StatePrepOp


def invert_op(op: Op) -> Op:
    """Return the inverse of one IR instruction.

    Args:
        op: IR instruction to invert.

    Returns:
        Op: Adjoint IR instruction.

    Raises:
        TypeError: If ``op`` is not a supported IR instruction.
    """
    if isinstance(op, (XOp, HOp, ZOp, CXOp, MCXOp, MCZOp)):
        return op
    if isinstance(op, RYOp):
        return RYOp(-op.phi, op.wire)
    if isinstance(op, RZOp):
        return RZOp(-op.phi, op.wire)
    if isinstance(op, POp):
        return POp(-op.phi, op.wire)
    if isinstance(op, CRZOp):
        return CRZOp(-op.phi, op.control, op.target)
    if isinstance(op, StatePrepOp):
        return StatePrepOp(
            op.amplitudes, op.wires, not op.adjoint, op.controls, op.control_state
        )
    raise TypeError(f"Unsupported op {type(op)!r}")


def invert_ops(ops: list[Op]) -> list[Op]:
    """Invert a gate sequence by reversing and inverting each instruction.

    Args:
        ops: Sequence of IR instructions.

    Returns:
        list[Op]: Reversed sequence of adjoint instructions.
    """
    return [invert_op(op) for op in reversed(ops)]


def index_bits(index: int, width: int) -> tuple[int, ...]:
    """Encode an integer as control bits in little-endian order.

    Args:
        index: Non-negative integer to encode.
        width: Number of bits in the output tuple.

    Returns:
        tuple[int, ...]: Bit tuple ordered from least to most significant bit.
    """
    return tuple((index >> bit) & 1 for bit in range(width))


def theoretical_branch(
    samples: np.ndarray, beta: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute the theoretical all-zero-ancilla branch ``f_j / (beta * sqrt(N))``.

    Args:
        samples: Target sample vector of length ``N = 2**n_main``.
        beta: Common LCU normalization factor.

    Returns:
        tuple[np.ndarray, np.ndarray, float]: Unnormalized branch, normalized target
            statevector, and theoretical post-selection success probability.

    Raises:
        ValueError: If the branch norm is zero or non-finite.
    """
    branch = (samples / beta) / np.sqrt(samples.size)
    norm = float(np.hypot.reduce(np.abs(branch)))
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("The all-zero branch cannot be normalized.")
    return branch, branch / norm, float(norm**2)


@dataclass
class CircuitProgram:
    """Full default circuit (with data Hadamards) and the block-encoding body.

    Attributes:
        layout: Allocated qubit register indices.
        beta: Common LCU normalization factor.
        prep_ops: Full state-preparation IR sequence.
        block_ops: Block-encoding IR sequence without initial data Hadamards.
        qsvt: Synthesized QSVT phases and component scales.
        local_problem: Local-coordinate piecewise polynomial specification.
        encoded_diagonal: Target block-encoding diagonal ``samples / beta``.
    """

    layout: RegisterLayout
    beta: float
    prep_ops: list[Op]
    block_ops: list[Op]
    qsvt: QSVTPhases
    local_problem: LocalProblem
    encoded_diagonal: np.ndarray = field(repr=False)


def _mcx(ops: list[Op], controls, target: int, control_state=None) -> None:
    """Append X, CX, or multi-controlled X with an optional control bitstring.

    Args:
        ops: Target IR instruction list mutated in place.
        controls: Control wire indices.
        target: Target wire index.
        control_state: Expected bit values on ``controls`` (defaults to all 1s).

    Raises:
        ValueError: If ``control_state`` length does not match ``controls``.
    """
    controls = tuple(controls)
    if control_state is None:
        control_state = (1,) * len(controls)
    else:
        control_state = tuple(int(bit) for bit in control_state)
    if len(controls) != len(control_state):
        raise ValueError("control_state length must match the control wires.")
    if not controls:
        ops.append(XOp(target))
        return
    if len(controls) == 1:
        if control_state[0] == 0:
            ops.append(XOp(controls[0]))
        ops.append(CXOp(controls[0], target))
        if control_state[0] == 0:
            ops.append(XOp(controls[0]))
        return
    ops.append(MCXOp(controls, target, control_state))


def _mcz(ops: list[Op], controls, target: int, control_state=None) -> None:
    """Append Z or multi-controlled Z with an optional control bitstring.

    Args:
        ops: Target IR instruction list mutated in place.
        controls: Control wire indices.
        target: Target wire index.
        control_state: Expected bit values on ``controls`` (defaults to all 1s).
    """
    controls = tuple(controls)
    if control_state is None:
        control_state = (1,) * len(controls)
    else:
        control_state = tuple(int(bit) for bit in control_state)
    if not controls:
        ops.append(ZOp(target))
        return
    ops.append(MCZOp(controls, target, control_state))


def _xor_at_least(ops: list[Op], n_main: int, threshold: int, flag: int) -> None:
    """Toggle ``flag`` when the data index meets or exceeds ``threshold``.

    Args:
        ops: Target IR instruction list mutated in place.
        n_main: Number of data qubits.
        threshold: Integer comparison threshold in ``[0, 2**n_main]``.
        flag: Target flag wire index.
    """
    if threshold == 0:
        ops.append(XOp(flag))
        return
    if threshold == 1 << n_main:
        return

    controls = []
    prefix = []
    for bit in reversed(range(n_main)):
        controls.append(bit)
        digit = (threshold >> bit) & 1
        if digit == 0:
            _mcx(ops, controls.copy(), flag, tuple([*prefix, 1]))
        prefix.append(digit)
    _mcx(ops, controls, flag, tuple(prefix))


def comparator_ops(n_main: int, start: int, stop: int, flag: int) -> list[Op]:
    """Build a reversible membership test for grid-index interval ``[start, stop)``.

    Args:
        n_main: Number of data qubits.
        start: Inclusive lower index bound.
        stop: Exclusive upper index bound.
        flag: Target flag wire index.

    Returns:
        list[Op]: Reversible comparator IR sequence.
    """
    ops: list[Op] = []
    if start < stop:
        _xor_at_least(ops, n_main, start, flag)
        _xor_at_least(ops, n_main, stop, flag)
    return ops


def _append_index_operations(
    ops: list[Op], operations, controls: tuple[int, ...] = (), state: tuple[int, ...] = ()
) -> None:
    """Apply signed modular increments for compact local index recoding.

    Args:
        ops: Target IR instruction list mutated in place.
        operations: Sequence of ``(width, delta, high)`` recoding tuples.
        controls: Segment-label control wires.
        state: Control bitstring selecting the active segment.
    """
    for width, delta, high in operations:
        base_controls = list(controls) if high is None else [*controls, high]
        base_state = tuple(state) if high is None else (*state, 1)
        steps = [
            (bit, target)
            for bit in range(width)
            if (abs(delta) >> bit) & 1
            for target in reversed(range(bit, width))
        ]
        for bit, target in reversed(steps) if delta < 0 else steps:
            lower = list(range(bit, target))
            wires = [*base_controls, *lower]
            if wires:
                _mcx(ops, wires, target, (*base_state, *([1] * len(lower))))
            else:
                ops.append(XOp(target))


def _append_select_term(
    ops: list[Op],
    controls: tuple[int, ...],
    control_state: tuple[int, ...],
    kind: str,
    param,
) -> None:
    """Append a conditional reflection to SELECT.

    Args:
        ops: Target IR instruction list mutated in place.
        controls: Combined segment and coordinate-workspace control wires.
        control_state: Control bitstring activating this reflection term.
        kind: Reflection type (``"plus_one"``, ``"minus_one"``, or ``"pauli_z"``).
        param: Target data bit index when ``kind == "pauli_z"``.

    Raises:
        ValueError: If ``kind`` is unsupported.
    """
    if kind == "plus_one":
        return
    if kind == "minus_one":
        if not controls:
            ops.extend([XOp(0), ZOp(0), XOp(0), ZOp(0)])
            return
        target = controls[-1]
        rest_controls = list(controls[:-1])
        rest_state = tuple(control_state[:-1])
        if control_state[-1] == 0:
            ops.append(XOp(target))
        _mcz(ops, rest_controls, target, rest_state)
        if control_state[-1] == 0:
            ops.append(XOp(target))
        return
    if kind == "pauli_z":
        bit = int(param)
        ops.append(XOp(bit))
        _mcz(ops, list(controls), bit, tuple(control_state))
        ops.append(XOp(bit))
        return
    raise ValueError(f"Unsupported coordinate reflection kind: {kind!r}.")


def _prepare_amplitudes(count: int, weights) -> tuple[float, ...]:
    """Return little-endian square-root LCU weights padded to ``2**count``.

    Args:
        count: Number of selector qubits.
        weights: Non-negative LCU weights.

    Returns:
        tuple[float, ...]: Normalized amplitude tuple of length ``2**count``.
    """
    amplitudes = np.zeros(1 << count, dtype=float)
    amplitudes[: len(weights)] = np.sqrt(np.asarray(weights, dtype=float))
    return tuple(float(x) for x in amplitudes)


def _append_prepare(
    ops: list[Op],
    count: int,
    weights,
    wires: tuple[int, ...],
    *,
    controls: tuple[int, ...] = (),
    control_state: tuple[int, ...] = (),
    adjoint: bool = False,
) -> None:
    """Append PREPARE (or its adjoint) for coordinate or component selectors.

    Args:
        ops: Target IR instruction list mutated in place.
        count: Number of selector wires.
        weights: Non-negative LCU probability weights.
        wires: Target selector wire indices.
        controls: Optional control wire indices.
        control_state: Expected bit values on ``controls``.
        adjoint: Whether to emit the inverse preparation.
    """
    if count == 0:
        return
    wires = tuple(wires)
    if count == 1 and not controls:
        w0 = float(weights[0])
        w1 = float(weights[1]) if len(weights) > 1 else 0.0
        phi = 2 * np.arctan2(np.sqrt(w1), np.sqrt(w0))
        if adjoint:
            phi = -phi
        ops.append(RYOp(phi, wires[0]))
        return
    amps = _prepare_amplitudes(count, weights)
    ops.append(StatePrepOp(amps, wires, adjoint, tuple(controls), tuple(control_state)))


def _active_coordinate_rows(local_problem: LocalProblem):
    """Return per-active-segment reflection specs in segment-label order."""
    rows = []
    for index in local_problem.active_indices:
        segment = local_problem.segments[index]
        assert segment is not None
        spec = _segment_coordinate_spec(segment)
        rows.append((index, segment, spec))
    return rows


def _layout_for(local_problem: LocalProblem) -> RegisterLayout:
    """Allocate the original shared-LCU wire order.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.

    Returns:
        RegisterLayout: Wire assignments for data, workspace, and LCU/QSVT ancillas.
    """
    n_main = int(local_problem.n_main)
    active = _active_coordinate_rows(local_problem)
    count = max(spec.workspace for _, _, spec in active)
    segment_width = (len(active) - 1).bit_length()
    workspace = tuple(range(n_main, n_main + count))
    coord_width = n_main + count
    flag = coord_width
    readout = flag + 1
    selectors = (flag + 2, flag + 3)
    first_segment = selectors[-1] + 1
    width = first_segment + segment_width
    segment_wires = tuple(range(first_segment, width))
    success_wires = tuple(range(n_main, width))
    return RegisterLayout(
        n_main=n_main,
        width=width,
        data=tuple(range(n_main)),
        workspace=workspace,
        flag=flag,
        readout=readout,
        selectors=selectors,
        segment_wires=segment_wires,
        success_wires=success_wires,
    )


def _coordinate_core_ops(local_problem: LocalProblem, layout: RegisterLayout) -> list[Op]:
    """Build the shared coordinate core without index recoding.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        layout: Circuit register layout.

    Returns:
        list[Op]: IR instructions implementing ``PREPARE - SELECT - PREPARE^\\dagger``.
    """
    count = len(layout.workspace)
    segment_width = len(layout.segment_wires)
    active = _active_coordinate_rows(local_problem)
    ops: list[Op] = []

    prepare_ops: list[Op] = []
    if count:
        seg_controls = layout.segment_wires if segment_width else ()
        for seg_label, (_, _, spec) in enumerate(active):
            if len(spec.weights) <= 1:
                continue
            seg_ctrl_state = index_bits(seg_label, segment_width) if segment_width else ()
            _append_prepare(
                prepare_ops,
                count,
                spec.weights,
                layout.workspace,
                controls=seg_controls,
                control_state=seg_ctrl_state,
            )
    ops.extend(prepare_ops)

    for seg_label, (_, _, spec) in enumerate(active):
        seg_state = index_bits(seg_label, segment_width)
        for term_index, (kind, param) in enumerate(spec.terms):
            controls = (*layout.segment_wires, *layout.workspace)
            control_state = (*seg_state, *index_bits(term_index, count))
            _append_select_term(ops, controls, control_state, kind, param)

    if prepare_ops:
        ops.extend(invert_ops(prepare_ops))
    return ops


def _index_transform_ops(local_problem: LocalProblem, layout: RegisterLayout) -> list[Op]:
    """Build segment-controlled local index recoding instructions.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        layout: Circuit register layout.

    Returns:
        list[Op]: Segment-controlled modular increment sequence.
    """
    ops: list[Op] = []
    for label, index in enumerate(local_problem.active_indices):
        segment = local_problem.segments[index]
        assert segment is not None
        spec = _segment_coordinate_spec(segment)
        _append_index_operations(
            ops,
            spec.operations,
            layout.segment_wires,
            index_bits(label, len(layout.segment_wires)),
        )
    return ops


def _compute_segment_ops(local_problem: LocalProblem, layout: RegisterLayout) -> list[Op]:
    """Write the reversible segment label from the data index.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        layout: Circuit register layout.

    Returns:
        list[Op]: Comparator sequence computing segment labels onto ``segment_wires``.
    """
    ops: list[Op] = []
    if not layout.segment_wires:
        return ops
    for label, index in enumerate(local_problem.active_indices):
        segment = local_problem.segments[index]
        assert segment is not None
        for bit, wire in enumerate(layout.segment_wires):
            if (label >> bit) & 1:
                ops.extend(comparator_ops(layout.n_main, segment.start, segment.stop, wire))
    return ops


def _walsh_hadamard_angles(angles: np.ndarray) -> np.ndarray:
    """Transform multiplexed rotation angles into Gray-code Walsh-Hadamard order."""
    rotations = 2 * np.asarray(angles, dtype=float).copy()
    stride = 1
    while stride < rotations.size:
        pairs = rotations.reshape(-1, 2, stride)
        lower, upper = pairs[:, 0].copy(), pairs[:, 1].copy()
        pairs[:, 0] = (lower + upper) / 2
        pairs[:, 1] = (lower - upper) / 2
        stride *= 2
    return rotations


def _append_phase_layer(
    ops: list[Op], layout: RegisterLayout, controls: list[int], angles: np.ndarray
) -> None:
    """Append a Gray-code multiplexer for QSVT projector phases.

    Args:
        ops: Target IR instruction list mutated in place.
        layout: Circuit register layout.
        controls: Multiplexer control wires (component selectors + segment wires).
        angles: Phase angles indexed by control bitstring.
    """
    if layout.workspace:
        _mcx(ops, list(layout.workspace), layout.flag, (0,) * len(layout.workspace))
    else:
        ops.append(XOp(layout.flag))

    rotations = _walsh_hadamard_angles(angles)
    ops.append(CXOp(layout.readout, layout.flag))
    for step in range(rotations.size):
        mask = step ^ (step >> 1)
        if rotations[mask] != 0:
            ops.append(RZOp(float(rotations[mask]), layout.flag))
        next_mask = ((step + 1) % rotations.size) ^ (((step + 1) % rotations.size) >> 1)
        changed = (mask ^ next_mask).bit_length() - 1
        ops.append(CXOp(controls[changed], layout.flag))
    ops.append(CXOp(layout.readout, layout.flag))

    if layout.workspace:
        _mcx(ops, list(layout.workspace), layout.flag, (0,) * len(layout.workspace))
    else:
        ops.append(XOp(layout.flag))


def _phase_angle_table(
    local_problem: LocalProblem, qsvt: QSVTPhases, n_controls: int
) -> tuple[np.ndarray, int, bool]:
    """Assemble the per-layer QSVT phase angle matrix across active segments."""
    rows = [qsvt.segments[index] for index in local_problem.active_indices]
    degrees = {
        len(block.phases) - 1
        for row in rows
        if row is not None
        for block in row
        if block.phases.size
    }
    maximum = max(degrees, default=0)
    mixed_parity = len({degree % 2 for degree in degrees}) == 2
    angles = np.zeros((maximum + 1, 1 << n_controls))
    for segment, row in enumerate(rows):
        assert row is not None
        for label, (block, scale) in enumerate(zip(row, qsvt.scales, strict=True)):
            if not scale:
                continue
            calls = maximum - int(mixed_parity and label % 2 != maximum % 2)
            phases = block.phases if block.phases.size else (np.pi / 2,)
            angles[calls + 1 - len(phases) : calls + 1, 4 * segment + label] = phases[::-1]
    return angles, maximum, mixed_parity


def _shared_lcu_ops(
    local_problem: LocalProblem, qsvt: QSVTPhases, layout: RegisterLayout
) -> list[Op]:
    """Build the shared QSVT and four-component LCU sequence.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        qsvt: Synthesized QSVT phases and shared component scales.
        layout: Circuit register layout.

    Returns:
        list[Op]: IR instructions for LCU PREPARE, interleaved QSVT layers, and uncompute.
    """
    beta = float(np.sum(qsvt.scales))
    controls = [*layout.selectors, *layout.segment_wires]
    core = _coordinate_core_ops(local_problem, layout)
    angles, maximum, mixed_parity = _phase_angle_table(local_problem, qsvt, len(controls))

    ops: list[Op] = []
    _append_prepare(ops, 2, qsvt.scales / beta, layout.selectors)
    ops.append(HOp(layout.readout))
    for layer, layer_angles in enumerate(angles):
        if mixed_parity and layer == maximum:
            want_zero = (maximum % 2) == 0
            if want_zero:
                ops.append(XOp(layout.selectors[0]))
            ops.extend(_control_ops(core, (layout.selectors[0],), (1,)))
            if want_zero:
                ops.append(XOp(layout.selectors[0]))
        elif layer:
            ops.extend(core)
        if np.any(layer_angles):
            _append_phase_layer(ops, layout, controls, layer_angles)
    ops.append(HOp(layout.readout))
    ops.append(POp(np.pi / 2, layout.selectors[1]))
    _append_prepare(ops, 2, qsvt.scales / beta, layout.selectors, adjoint=True)
    return ops


def _control_ops(
    body: list[Op], extra_controls: tuple[int, ...], extra_state: tuple[int, ...]
) -> list[Op]:
    """Add extra controls to every instruction in a coordinate-query body.

    Args:
        body: Sequence of coordinate-core IR instructions.
        extra_controls: Additional control wire indices.
        extra_state: Expected bit values on ``extra_controls``.

    Returns:
        list[Op]: Controlled version of ``body``.

    Raises:
        TypeError: If an instruction in ``body`` cannot be controlled.
    """
    out: list[Op] = []
    for op in body:
        if isinstance(op, XOp):
            _mcx(out, extra_controls, op.wire, extra_state)
        elif isinstance(op, ZOp):
            _mcz(out, extra_controls, op.wire, extra_state)
        elif isinstance(op, CXOp):
            _mcx(out, (*extra_controls, op.control), op.target, (*extra_state, 1))
        elif isinstance(op, MCXOp):
            _mcx(
                out,
                (*extra_controls, *op.controls),
                op.target,
                (*extra_state, *op.control_state),
            )
        elif isinstance(op, MCZOp):
            _mcz(
                out,
                (*extra_controls, *op.controls),
                op.target,
                (*extra_state, *op.control_state),
            )
        elif isinstance(op, RYOp):
            half = abs(op.phi) / 2
            out.append(
                StatePrepOp(
                    (float(np.cos(half)), float(np.sin(half))),
                    (op.wire,),
                    op.phi < 0,
                    extra_controls,
                    extra_state,
                )
            )
        elif isinstance(op, StatePrepOp):
            out.append(
                StatePrepOp(
                    op.amplitudes,
                    op.wires,
                    op.adjoint,
                    (*extra_controls, *op.controls),
                    (*extra_state, *op.control_state),
                )
            )
        else:
            raise TypeError(f"Cannot add controls to {type(op)!r}")
    return out


def build_program(
    local_problem: LocalProblem,
    *,
    alpha: float | None = None,
    qsvt: QSVTPhases | None = None,
) -> CircuitProgram:
    """Build the default shared local compact circuit as an IR program.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        alpha: Optional QSVT scaling margin.
        qsvt: Optional precomputed QSVT phases.

    Returns:
        CircuitProgram: Compiled IR program with layout, scale, and diagonal target.

    Raises:
        ValueError: If the common LCU scale ``beta`` is not finite and positive.
    """
    if qsvt is None:
        qsvt = synthesize_qsvt_phases(local_problem, alpha=alpha)
    beta = float(np.sum(qsvt.scales))
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("The common LCU scale must be finite and positive.")
    layout = _layout_for(local_problem)
    compute = _compute_segment_ops(local_problem, layout)
    transform = _index_transform_ops(local_problem, layout)
    active_rows = [qsvt.segments[index] for index in local_problem.active_indices]
    query_needed = any(block.phases.size > 1 for row in active_rows for block in row if row)
    shared = _shared_lcu_ops(local_problem, qsvt, layout)

    block: list[Op] = []
    block.extend(compute)
    if transform and query_needed:
        block.extend(transform)
    block.extend(shared)
    if transform and query_needed:
        block.extend(invert_ops(transform))
    block.extend(invert_ops(compute))

    prep = [HOp(wire) for wire in layout.data]
    prep.extend(block)
    diagonal = local_problem.samples / beta
    return CircuitProgram(layout, beta, prep, block, qsvt, local_problem, diagonal)


def touched_wires(ops: list[Op]) -> tuple[int, ...]:
    """Return sorted unique wire indices referenced by ``ops``.

    Args:
        ops: Sequence of backend-neutral IR instructions.

    Returns:
        tuple[int, ...]: Sorted tuple of active wire indices.
    """
    wires: set[int] = set()
    for op in ops:
        if isinstance(op, (XOp, HOp, ZOp, RYOp, RZOp, POp)):
            wires.add(op.wire)
        elif isinstance(op, (CXOp, CRZOp)):
            wires.add(op.control)
            wires.add(op.target)
        elif isinstance(op, (MCXOp, MCZOp)):
            wires.update(op.controls)
            wires.add(op.target)
        elif isinstance(op, StatePrepOp):
            wires.update(op.controls)
            wires.update(op.wires)
    return tuple(sorted(wires))


def build_modular_stages(
    local_problem: LocalProblem,
    *,
    alpha: float | None = None,
    qsvt: QSVTPhases | None = None,
) -> tuple[int, list[tuple[str, list[Op]]]]:
    """Return the sequential named blocks composing the full state-preparation circuit.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        alpha: Optional QSVT scaling margin.
        qsvt: Optional precomputed QSVT phases.

    Returns:
        tuple[int, list[tuple[str, list[Op]]]]: Total circuit width and an ordered
            list of ``(block_label, ops)`` pairs.
    """
    program = build_program(local_problem, alpha=alpha, qsvt=qsvt)
    layout = program.layout
    compute = _compute_segment_ops(local_problem, layout)
    transform = _index_transform_ops(local_problem, layout)
    active_rows = [program.qsvt.segments[i] for i in local_problem.active_indices]
    query_needed = any(
        block.phases.size > 1 for row in active_rows if row is not None for block in row
    )
    shared = _shared_lcu_ops(local_problem, program.qsvt, layout)

    blocks: list[tuple[str, list[Op]]] = [
        ("H_data", [HOp(wire) for wire in layout.data])
    ]
    if compute:
        blocks.append(("Compute", compute))
    if transform and query_needed:
        blocks.append(("Transform", transform))
    blocks.append(("Shared_LCU", shared))
    if transform and query_needed:
        blocks.append(("Transform†", invert_ops(transform)))
    if compute:
        blocks.append(("Compute†", invert_ops(compute)))
    return layout.width, blocks


def build_stage_ops(
    local_problem: LocalProblem,
    *,
    alpha: float | None = None,
    qsvt: QSVTPhases | None = None,
) -> dict[str, tuple[int, list[Op]]]:
    """Return the modular circuit IR stages ordered from low-level blocks to full prep.

    Args:
        local_problem: Local-coordinate piecewise polynomial problem.
        alpha: Optional QSVT scaling margin.
        qsvt: Optional precomputed QSVT phases.

    Returns:
        dict[str, tuple[int, list[Op]]]: Ordered mapping from stage title to
            ``(circuit_width, ops)``.
    """
    program = build_program(local_problem, alpha=alpha, qsvt=qsvt)
    layout = program.layout
    compute = _compute_segment_ops(local_problem, layout)
    transform = _index_transform_ops(local_problem, layout)
    core = _coordinate_core_ops(local_problem, layout)
    shared = _shared_lcu_ops(local_problem, program.qsvt, layout)
    return {
        "1. Segment Comparators (compute)": (layout.width, compute),
        "2. Compact Index Recoding (transform)": (layout.width, transform),
        "3. Local Coordinate Core (PREPARE-SELECT-PREPARE†)": (layout.width, core),
        "4. Shared QSVT + 4-Component LCU": (layout.width, shared),
        "5. Full State-Preparation Circuit": (layout.width, program.prep_ops),
    }


def preparation_from_program(
    program: CircuitProgram, circuit, native=None
) -> Preparation:
    """Attach theoretical postselection vectors to a drawable native circuit.

    Args:
        program: Compiled IR program.
        circuit: Backend-native drawable circuit or QNode.
        native: Optional backend-native wrapper for simulation and block extraction.

    Returns:
        Preparation: Unified preparation result object.
    """
    branch, state, probability = theoretical_branch(
        program.local_problem.samples, program.beta
    )
    return Preparation(
        circuit=circuit,
        layout=program.layout,
        beta=program.beta,
        target_branch=branch,
        target_state=state,
        success_probability=probability,
        encoded_diagonal=program.encoded_diagonal,
        qsvt=program.qsvt,
        local_problem=program.local_problem,
        native=native,
    )


def postselect_little_endian(
    state: np.ndarray, n_main: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract the all-zero ancilla branch from a little-endian statevector.

    Ancillas occupy the high-order bits of the integer index, so the success
    subspace is ``state[: 2**n_main]``.

    Args:
        state: Full little-endian statevector of length ``2**width``.
        n_main: Number of data qubits.

    Returns:
        tuple[np.ndarray, np.ndarray, float]: Unnormalized branch amplitudes,
            normalized statevector, and post-selection success probability.

    Raises:
        ValueError: If the all-zero ancilla branch has zero or non-finite norm.
    """
    size = 1 << n_main
    branch = np.array(state[:size], dtype=complex, copy=True)
    norm = float(np.hypot.reduce(np.abs(branch)))
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("The simulator's all-zero auxiliary branch cannot be normalized.")
    return branch, branch / norm, float(norm**2)
