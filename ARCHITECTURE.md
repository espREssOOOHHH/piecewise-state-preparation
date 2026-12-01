# Package and plugin architecture

## Scientific basis

The algorithm implemented here is based on N. Guseynov and N. Liu,
“Efficient explicit circuit for quantum state preparation of piecewise
continuous functions,” *Physical Review A* **113**, 012604 (2026),
[doi:10.1103/plc3-2jyx](https://doi.org/10.1103/plc3-2jyx). In particular, the
shared preparation plan uses the paper's piecewise-polynomial construction,
four parity-separated real components, and QSVT/LCU recombination.

The repository also contains surrounding software that is not itself a paper
claim: classical fitting from samples, a backend-neutral circuit IR, and
framework-native Qiskit/PennyLane lowering. Those layers express this
implementation's choices and may group or decompose gates differently from the
paper's circuit presentation.

## Repository decision

Keep one repository for now and publish three independently installable
distributions from it:

| Distribution | Import namespace | Responsibility |
| --- | --- | --- |
| `piecewise-prep-core` | `piecewise_prep` | Classical problem construction/fitting, QSVT phase synthesis, result models, and backend-neutral circuit IR |
| `piecewise-prep-qiskit` | `piecewise_prep_qiskit` | Qiskit circuit construction, drawing, simulation, and block extraction |
| `piecewise-prep-pennylane` | `piecewise_prep_pennylane` | PennyLane operation queuing, QNodes, drawing, simulation, and block extraction |

The core is free of Qiskit and PennyLane dependencies. Its IR captures gate
intent and register layout once; each adapter lowers that plan to its own
framework-native circuit representation. Keeping the packages as separate
distributions allows users to install only the backend they use. A physical
repository split should wait until release schedules, ownership, or
contribution workflows actually diverge; splitting now would add version
coordination without reducing coupling in the shared IR.

## Framework-native extension points

### Qiskit

`build_circuit()` returns an ordinary `QuantumCircuit` with primitive gates.
`build_modular_circuit()` is opt-in and wraps stage subcircuits with
`QuantumCircuit.to_gate(label=...)`. That leaves the circuit in Qiskit's
standard circuit model: a gate carries its definition, callers can inspect or
expand it with `decompose()`, and normal transpilation can lower it. We do not
register a transpiler plugin because this package does not add a transpiler
stage, unitary-synthesis method, or high-level-synthesis method. Those plugin
hooks are for integrating such compiler extensions, rather than for exposing a
reusable circuit builder.

### PennyLane

`build_circuit()` returns a flat QNode whose tape directly contains PennyLane
operations. Optional named modules are provided separately by
`build_modular_qnode()` and `build_modular_draw_function()`. The module is a
PennyLane `Operation` with a `decomposition()` method, so users can draw the
module boundary at `level=0` or let PennyLane expand it during device
preprocessing. The draw-function form queues operations without creating a
device or running a simulator.

We do not register a PennyLane device plugin: this package creates circuits
for existing devices and does not implement a device. PennyLane's device
plugin entry point is appropriate if a future package adds a new device.

## Backend API policy

The adapters share problem and IR types, not an artificial common builder
signature. Qiskit's opt-in hierarchical API returns a `QuantumCircuit`; the
PennyLane equivalent is an explicit QNode/draw-function API. Keep decomposition
optional and controlled through these native objects. Add a framework plugin
entry point only when the package actually extends that framework's compiler
or device discovery mechanism.

## References

- [Guseynov and Liu, *Efficient explicit circuit for quantum state preparation of piecewise continuous functions*, Phys. Rev. A 113, 012604 (2026)](https://doi.org/10.1103/plc3-2jyx)
- [Qiskit circuits](https://qiskit.qotlabs.org/docs/api/qiskit/circuit)
- [Developing Qiskit transpiler plugins](https://quantum.cloud.ibm.com/docs/en/qiskit/create-transpiler-plugin)
- [Adding PennyLane operators](https://docs.pennylane.ai/en/stable/development/adding_operators.html)
- [PennyLane device plugins](https://docs.pennylane.ai/en/stable/development/plugins.html)
