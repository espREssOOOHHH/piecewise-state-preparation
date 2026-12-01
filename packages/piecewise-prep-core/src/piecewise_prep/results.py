"""Shared result types for native PennyLane and Qiskit backends."""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)  # pylint: disable=too-many-instance-attributes
class RegisterLayout:
    """Wire indices for the default shared local preparation circuit.

    Qubit 0 is the least-significant data bit, matching the original UnitaryLab
    little-endian indexing used by the copied classical algorithms.

    Attributes:
        n_main: Number of data qubits.
        width: Total number of qubits in the circuit.
        data: Wire indices for the data register.
        workspace: Ancilla wire indices for local coordinate block encoding.
        flag: Wire index for the QSVT projector predicate flag.
        readout: Wire index for the QSVT real-part readout ancilla.
        selectors: Two LCU component-selector wire indices.
        segment_wires: Wire indices encoding active segment labels.
        success_wires: All ancilla wires post-selected to ``|0...0>``.
    """

    n_main: int
    width: int
    data: tuple[int, ...]
    workspace: tuple[int, ...]
    flag: int
    readout: int
    selectors: tuple[int, int]
    segment_wires: tuple[int, ...]
    success_wires: tuple[int, ...]


@dataclass(frozen=True)  # pylint: disable=too-many-instance-attributes
class Preparation:
    """Drawable native circuit plus public scale and theoretical postselection.

    Attributes:
        circuit: Backend-native drawable circuit or QNode.
        layout: Register wire allocation.
        beta: Common LCU normalization factor ``sum(qsvt.scales)``.
        target_branch: Theoretical unnormalized all-zero-ancilla branch ``f_j / (beta * sqrt(N))``.
        target_state: Normalized theoretical target statevector.
        success_probability: Theoretical post-selection success probability.
        encoded_diagonal: Target diagonal ``f_j / beta`` of the block encoding.
        qsvt: Synthesized QSVT phase data.
        local_problem: Local-coordinate piecewise polynomial specification.
        native: Backend-specific wrapper holding simulation/extraction circuits.
    """

    circuit: Any
    layout: RegisterLayout
    beta: float
    target_branch: np.ndarray
    target_state: np.ndarray
    success_probability: float
    encoded_diagonal: np.ndarray
    qsvt: Any
    local_problem: Any
    native: Any = None


@dataclass(frozen=True)
class Simulation:
    """Post-selected all-zero-ancilla branch in original sample-index order.

    Attributes:
        branch: Unnormalized complex amplitudes on the all-zero-ancilla subspace.
        state: Normalized conditional quantum statevector.
        success_probability: Post-selection probability ``||branch||^2``.
        encoded_block: Optional extracted data-register block-encoding matrix.
    """

    branch: np.ndarray
    state: np.ndarray
    success_probability: float
    encoded_block: np.ndarray | None = None
