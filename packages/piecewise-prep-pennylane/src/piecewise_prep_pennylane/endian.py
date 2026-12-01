"""Convert between little-endian (Qiskit / original demo) and PennyLane MSB order.

PennyLane ``qml.state`` indexes the computational basis with ``wires[0]`` as the
most significant bit:
https://docs.pennylane.ai/en/stable/code/api/pennylane.state.html

Qiskit ``Statevector`` uses little-endian indexing with qubit 0 as the least
significant bit:
https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.quantum_info.Statevector
"""

from __future__ import annotations

import numpy as np


def reverse_qubit_order(state: np.ndarray, n_wires: int) -> np.ndarray:
    """Swap MSB-first and LSB-first integer indexing of a statevector.

    Args:
        state: 1-D complex amplitude vector of length ``2**n_wires``.
        n_wires: Number of qubits represented by ``state``.

    Returns:
        np.ndarray: Copy of ``state`` with reversed qubit bit ordering.

    Raises:
        ValueError: If ``state.size`` does not equal ``2**n_wires``.
    """
    vector = np.asarray(state, dtype=complex).reshape(-1)
    if n_wires <= 1:
        return vector.copy()
    expected = 1 << n_wires
    if vector.size != expected:
        raise ValueError(f"State length {vector.size} does not match 2**{n_wires}.")
    return vector.reshape((2,) * n_wires).transpose(*reversed(range(n_wires))).reshape(-1)


def little_endian_to_pennylane(amplitudes: np.ndarray, n_wires: int) -> np.ndarray:
    """Map little-endian amplitudes onto PennyLane's ``wires[0]``-MSB convention.

    Args:
        amplitudes: Little-endian amplitude array of length ``2**n_wires``.
        n_wires: Number of target qubits.

    Returns:
        np.ndarray: Amplitude array ordered for ``qml.StatePrep``.
    """
    return reverse_qubit_order(amplitudes, n_wires)


def pennylane_to_little_endian(state: np.ndarray, n_wires: int) -> np.ndarray:
    """Map a PennyLane statevector onto little-endian sample-index order.

    Args:
        state: Statevector returned by ``qml.state()`` (``wires[0]`` = MSB).
        n_wires: Total number of circuit wires.

    Returns:
        np.ndarray: Statevector ordered with wire 0 as the least significant bit.
    """
    return reverse_qubit_order(state, n_wires)
