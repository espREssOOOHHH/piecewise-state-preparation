# Piecewise State Preparation

This repository implements the explicit quantum state-preparation method for
piecewise-polynomial functions described by Guseynov and Liu in
[*Efficient explicit circuit for quantum state preparation of piecewise
continuous functions*](https://doi.org/10.1103/plc3-2jyx), *Physical Review A*
113, 012604 (2026). The implementation follows the paper's four parity-separated
real-polynomial components and QSVT/LCU construction, and provides native
Qiskit and PennyLane circuit backends.

The sampled-grid fitting utility, shared circuit IR, package boundaries, and
backend-specific builders are this repository's implementation and engineering
choices around the paper's method; they are not a claim that every emitted gate
sequence reproduces a figure in the paper verbatim.

## Workspace setup

```bash
uv sync --all-packages
uv run jupyter lab piecewise_state_preparation.ipynb
```

The notebook uses real framework diagrams: `QuantumCircuit.draw()` for Qiskit
and `qml.draw` / `qml.draw_mpl` for PennyLane. PennyLane's full gate diagrams
are split into separate views because its native Matplotlib drawer does not
provide Qiskit's column-folding behavior.

## Public packages

```python
from piecewise_prep import build_local_problem, build_problem
from piecewise_prep_qiskit import build_circuit as build_qiskit_circuit
from piecewise_prep_qiskit import build_modular_circuit
from piecewise_prep_pennylane import build_circuit as build_pennylane_circuit
from piecewise_prep_pennylane import build_modular_qnode
```

The two backend packages intentionally expose framework-appropriate APIs.
Qiskit returns `QuantumCircuit` objects and offers an optional hierarchical
circuit whose stage subcircuits are represented as labeled gates. PennyLane
returns a flat QNode by default; `build_modular_qnode` and
`build_modular_draw_function` opt into named `Operation` modules. This keeps
hierarchical decomposition optional because it can affect device compilation
and execution.

See [ARCHITECTURE.md](ARCHITECTURE.md) for package boundaries and the framework
extension conventions used here.

## Development checks

```bash
uv run --group dev coverage run -m pytest -q
uv run --group dev coverage report
uv run --group dev pylint --errors-only packages/piecewise-prep-core/src/piecewise_prep packages/piecewise-prep-qiskit/src/piecewise_prep_qiskit packages/piecewise-prep-pennylane/src/piecewise_prep_pennylane tests
uv run --group dev pylint --disable=all --enable=E,missing-param-doc,missing-return-doc,missing-raises-doc packages/piecewise-prep-core/src/piecewise_prep packages/piecewise-prep-qiskit/src/piecewise_prep_qiskit packages/piecewise-prep-pennylane/src/piecewise_prep_pennylane tests
```

Coverage is measured with branch tracking and must remain at or above 90%.
The GitHub Actions workflow runs both Pylint checks first and the pytest unit
suite afterward on pushes and pull requests to `main`.
