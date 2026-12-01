"""Validate the input and express each piece in the normalized coordinate."""

import ast
import warnings
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from numbers import Integral

import numpy as np
from numpy.polynomial import Polynomial
from typing_extensions import deprecated

COMPONENTS = ("real even", "real odd", "imaginary even", "imaginary odd")
_THRESHOLD_DEPRECATION = 'coordinate_encoding="threshold" is deprecated. Use "compact" for new circuits.'


class LocalCoordinateKind(StrEnum):
    """Geometry-based classification of a segment's local coordinate extension."""

    SINGLETON = "singleton"
    ALIGNED = "aligned"
    CLAMPED = "clamped"
    RECODED = "recoded"


@dataclass(frozen=True)
class _CoordinateSpec:
    """Reflection expansion and signed modular arithmetic for one segment."""

    terms: tuple[tuple[str, int | None], ...]
    weights: np.ndarray
    operations: tuple[tuple[int, int, int | None], ...]

    @property
    def workspace(self):
        """Count the selector qubits needed to address the segment's reflection terms.

        Returns:
            int: Selector register width in qubits. A single term needs no selector.
        """
        return (len(self.terms) - 1).bit_length()

    @property
    def arithmetic_leaves(self):
        """Count the leaf instructions in the segment's modular arithmetic.

        Returns:
            int: Gates for one forward index transform, including controlled additions.
        """
        return sum(width - bit for width, delta, _ in self.operations
                   for bit in range(width) if (abs(delta) >> bit) & 1)


def _validate_coordinate_encoding(mode):
    """Validate the coordinate encoding strategy and warn on the legacy mode.

    Args:
        mode: Encoding name, either ``"compact"`` or ``"threshold"``.

    Returns:
        None: Validation succeeds without returning a value.

    Raises:
        ValueError: The encoding name is unsupported.
    """
    if mode not in ("compact", "threshold"):
        raise ValueError("coordinate_encoding must be 'compact' or 'threshold'.")
    if mode == "threshold":
        # Warn once at the public entry point, even when many legacy helpers run.
        warnings.warn(_THRESHOLD_DEPRECATION, DeprecationWarning, stacklevel=3)


@dataclass(frozen=True)
class Segment:
    expression: str
    left: float
    right: float
    start: int
    stop: int
    mask: np.ndarray
    polynomial: Polynomial
    components: tuple[Polynomial, ...]
    diagonals: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class Problem:
    n_main: int
    x_grid: np.ndarray
    t_grid: np.ndarray
    segments: tuple[Segment, ...]
    active_indices: tuple[int, ...]
    samples: np.ndarray

    @property
    def size(self):
        """Count the samples in this problem's original grid.

        Returns:
            int: Number of grid points.
        """
        return self.x_grid.size


@dataclass(frozen=True)
class LocalSegment:
    index: int
    expression: str
    left: float
    right: float
    start: int
    stop: int
    mask: np.ndarray
    oracle_kind: LocalCoordinateKind
    t_grid: np.ndarray
    polynomial: Polynomial
    components: tuple[Polynomial, ...]
    diagonals: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class LocalProblem:
    n_main: int
    x_grid: np.ndarray
    segments: tuple[LocalSegment | None, ...]
    active_indices: tuple[int, ...]
    samples: np.ndarray

    coordinate_encoding: str = "compact"

    @property
    def size(self):
        """Count the samples in this problem's original grid.

        Returns:
            int: Number of grid points.
        """
        return self.x_grid.size


def normalized_grid(n_main):
    """Build a uniform grid on [-1, 1].

    Args:
        n_main: Positive number of data qubits.

    Returns:
        np.ndarray: The 2**n_main grid points, including both endpoints.

    Raises:
        ValueError: ``n_main`` is not a positive integer.
    """
    if isinstance(n_main, bool) or not isinstance(n_main, Integral) or n_main < 1:
        raise ValueError("n_main must be a positive integer.")
    size = 1 << int(n_main)
    return -1.0 + 2.0 * np.arange(size) / (size - 1)


def parse_polynomial(expression):
    """Parse polynomial syntax from an AST without executing Python code.

    Args:
        expression: Polynomial expression string in x.

    Returns:
        Polynomial: Polynomial with finite coefficients.

    Raises:
        ValueError: The expression is invalid or a coefficient is nonfinite.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Enter a nonempty polynomial expression.")

    def interpret(node):
        """Recursively interpret an allowed expression node.

        Args:
            node: AST node to convert.

        Returns:
            Polynomial: Polynomial represented by the node.

        Raises:
            ValueError: The AST node uses unsupported syntax or a nonfinite value.
        """
        match node:
            case ast.Constant(value=value) if isinstance(value, (int, float, complex)) and not isinstance(value, bool):
                return Polynomial([complex(value)])
            case ast.Name(id="x"):
                return Polynomial([0, 1])
            case ast.UnaryOp(op=ast.UAdd(), operand=right):
                return interpret(right)
            case ast.UnaryOp(op=ast.USub(), operand=right):
                return -interpret(right)
            case ast.BinOp(left=left, op=ast.Pow(), right=ast.Constant(value=power)):
                if type(power) is not int or power < 0:
                    raise ValueError("The exponent must be a nonnegative integer.")
                return interpret(left) ** power
            case ast.BinOp(left=left, op=operator, right=right):
                a, b = interpret(left), interpret(right)
                match operator:
                    case ast.Add():
                        return a + b
                    case ast.Sub():
                        return a - b
                    case ast.Mult():
                        return a * b
                    case ast.Div():
                        if b.trim().degree() == 0 and b.coef[0] != 0:
                            return a / b.coef[0]
                        raise ValueError("The denominator must be a nonzero constant.")
        raise ValueError("Use x, numbers, parentheses, addition, subtraction, multiplication, constant division, and nonnegative integer powers.")

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            polynomial = interpret(ast.parse(expression.strip(), mode="eval").body).trim()
    except (SyntaxError, OverflowError, FloatingPointError) as error:
        raise ValueError("Invalid polynomial syntax or coefficients outside the floating-point range.") from error
    if not np.all(np.isfinite(polynomial.coef)):
        raise ValueError("Polynomial coefficients must be finite.")
    return polynomial


def _endpoint(value):
    """Validate an interval endpoint for exact grid comparisons.

    Args:
        value: Finite real endpoint value.

    Returns:
        Fraction: Exact rational representation of the endpoint.
    """
    if isinstance(value, (bool, str)):
        raise ValueError("Interval endpoints must be finite real numbers.")
    try:
        result = float(value)
        exact = Fraction(str(value))
    except (TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
        raise ValueError("Interval endpoints must be finite real numbers.") from error
    if not np.isfinite(result):
        raise ValueError("Interval endpoints must be finite real numbers.")
    return exact


def _split(polynomial):
    """Split a complex polynomial by real or imaginary part and parity.

    Args:
        polynomial: Polynomial to decompose.

    Returns:
        tuple[Polynomial, ...]: Real-even, real-odd, imaginary-even, and imaginary-odd
            polynomials in that order.
    """
    coefficients = polynomial.coef
    degree = np.arange(coefficients.size)
    return tuple(
        Polynomial(np.where(degree % 2 == parity, values, 0.0)).trim()
        for values in (coefficients.real, coefficients.imag)
        for parity in (0, 1)
    )


def build_problem(n_main, segments):
    """Validate contiguous intervals and sample their polynomials on a common grid.

    Args:
        n_main: Number of data qubits that determines the grid size.
        segments: Ordered sequence of (left, right, expression) triples.

    Returns:
        Problem: Original and normalized grids, segment masks and decompositions, and piecewise
            samples.

    Raises:
        ValueError: The inputs are invalid or all grid samples are zero.
    """
    t_grid = normalized_grid(n_main)
    if not segments:
        raise ValueError("Provide at least one interval.")

    definitions = []
    for index, segment in enumerate(segments, 1):
        try:
            left, right, expression = segment
            left, right = _endpoint(left), _endpoint(right)
            if left >= right or float(left) >= float(right):
                raise ValueError("The left endpoint must be smaller than the right endpoint.")
            if definitions and definitions[-1][1] != left:
                raise ValueError("The interval has a gap or overlap with the previous segment, or is out of order.")
            definitions.append((left, right, expression, parse_polynomial(expression)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Segment {index}: {error}") from error

    low, high = definitions[0][0], definitions[-1][1]
    size = t_grid.size
    # Decimal endpoints and rational grid indices keep grid-aligned breaks exact.
    spacing = (high - low) / (size - 1)
    x_grid = np.array([float(low + index * spacing) for index in range(size)])
    if np.any(x_grid[1:] <= x_grid[:-1]):
        raise ValueError("Adjacent original coordinates are indistinguishable at floating-point precision.")
    mapping = Polynomial([float((low + high) / 2), float((high - low) / 2)])
    samples = np.zeros(size, dtype=complex)
    compiled = []
    start = 0
    for index, (left, right, expression, original) in enumerate(definitions, 1):
        stop = int((right - low) // spacing) + 1
        mask = (np.arange(size) >= start) & (np.arange(size) < stop)
        try:
            with np.errstate(over="raise", invalid="raise"):
                polynomial = original(mapping).trim()
                components = _split(polynomial)
                diagonals = tuple(component(t_grid) for component in components)
                samples[mask] = original(x_grid[mask])
        except FloatingPointError as error:
            raise ValueError(f"Segment {index}: The coordinate transformation or grid evaluation exceeds the floating-point range.") from error
        compiled.append(Segment(expression, float(left), float(right), start, stop,
                                mask, polynomial, components, diagonals))
        start = stop

    if not np.any(samples):
        raise ValueError("All grid samples are zero, so the target state cannot be normalized.")
    active_indices = tuple(idx for idx, segment in enumerate(compiled) if segment.start < segment.stop)
    return Problem(int(n_main), x_grid, t_grid, tuple(compiled), active_indices, samples)


def infer_oracle_kind(start, stop, *, coordinate_encoding="compact"):
    """Classify an active segment's local coordinate extension from its grid bounds.

    Args:
        start: First included grid index.
        stop: First excluded grid index.
        coordinate_encoding: Strategy for nonaligned segments.

    Returns:
        LocalCoordinateKind: Segment geometry and chosen encoding.
    """
    span = stop - start
    if span == 1:
        return LocalCoordinateKind.SINGLETON
    if span >= 2 and (span & (span - 1)) == 0 and start % span == 0:
        return LocalCoordinateKind.ALIGNED
    return (LocalCoordinateKind.RECODED if coordinate_encoding == "compact"
            else LocalCoordinateKind.CLAMPED)


def build_local_problem(problem, *, use_sample_endpoints=False, coordinate_encoding="compact"):
    """Transform each active segment into its own local coordinate in [-1, 1].

    Args:
        problem: Global piecewise problem with original grid, samples, and active indices.
        use_sample_endpoints: Map the first and last in-segment samples to -1
            and 1. By default, use the original interval endpoints.
        coordinate_encoding: Compact Pauli encoding or deprecated threshold comparisons.

    Returns:
        LocalProblem: Per-segment local coordinate grids, polynomials, and components.

    Raises:
        ValueError: The coordinate encoding is invalid or local coordinates cannot
            be represented.
    """
    _validate_coordinate_encoding(coordinate_encoding)
    local_segments: list[LocalSegment | None] = [None] * len(problem.segments)
    for index in problem.active_indices:
        segment = problem.segments[index]
        oracle_kind = infer_oracle_kind(segment.start, segment.stop, coordinate_encoding=coordinate_encoding)
        if oracle_kind == LocalCoordinateKind.SINGLETON:
            t_grid = np.ones(problem.size, dtype=float)
            polynomial = Polynomial([complex(problem.samples[segment.start])]).trim()
        else:
            x_in_segment = problem.x_grid[segment.start:segment.stop]
            left, right = (x_in_segment[0], x_in_segment[-1]) if use_sample_endpoints else (segment.left, segment.right)
            half_width = right / 2.0 - left / 2.0
            midpoint = right / 2.0 + left / 2.0
            t_in_segment = 2.0 * ((x_in_segment / 2.0 - left / 2.0) / half_width) - 1.0
            if (not np.all(np.isfinite(t_in_segment))
                    or np.min(t_in_segment) < -1.0 - 1e-12
                    or np.max(t_in_segment) > 1.0 + 1e-12):
                raise ValueError(f"Segment {index + 1}: local coordinates fall outside [-1, 1].")
            t_in_segment = np.clip(t_in_segment, -1.0, 1.0)
            t_grid = _extend_local_grid(segment.start, oracle_kind, t_in_segment, problem.size)
            local_mapping = Polynomial([midpoint, half_width])
            try:
                with np.errstate(over="raise", invalid="raise"):
                    polynomial = parse_polynomial(segment.expression)(local_mapping).trim()
            except FloatingPointError as error:
                raise ValueError(
                    f"Segment {index + 1}: The local coordinate transformation exceeds the floating-point range."
                ) from error

        components = _split(polynomial)
        diagonals = tuple(component(t_grid) for component in components)
        local_segments[index] = LocalSegment(
            index=index,
            expression=segment.expression,
            left=segment.left,
            right=segment.right,
            start=segment.start,
            stop=segment.stop,
            mask=segment.mask,
            oracle_kind=oracle_kind,
            t_grid=t_grid,
            polynomial=polynomial,
            components=components,
            diagonals=diagonals,
        )
    return LocalProblem(problem.n_main, problem.x_grid, tuple(local_segments),
                        problem.active_indices, problem.samples, coordinate_encoding)


def _segment_coordinate_spec(local_segment):
    """Expand a local coordinate into weighted reflections.

    Args:
        local_segment: Segment with a bounded local coordinate grid.

    Returns:
        _CoordinateSpec: Reflection terms, normalized weights, and index operations.
    """
    grid = local_segment.t_grid[local_segment.start:local_segment.stop]
    return _coordinate_spec(local_segment.start, local_segment.oracle_kind, grid)


@deprecated(_THRESHOLD_DEPRECATION, category=None)
def _extend_clamped_grid(start, grid, size):
    """Extend a threshold segment by its endpoint values.

    Note:
        Deprecated. Use compact coordinate encoding for new circuits.

    Args:
        start: First included data index.
        grid: Local coordinates of the included samples.
        size: Number of data basis states.

    Returns:
        np.ndarray: Coordinates with constant extensions on both sides.
    """
    return np.pad(grid, (start, size - start - grid.size), mode="edge")


@deprecated(_THRESHOLD_DEPRECATION, category=None)
def _threshold_reflections(start, grid):
    """Generate weighted sign reflections for a threshold segment.

    Note:
        Deprecated. Use compact Pauli reflections for new circuits.

    Args:
        start: First included data index.
        grid: Local coordinates of the included samples.

    Yields:
        tuple: Reflection label and threshold index, paired with an unnormalized weight.
    """
    for offset, delta in enumerate(np.diff(grid), start=1):
        weight = float(delta) / 2.0
        if weight > 0:
            yield ("threshold", start + offset), weight


@deprecated(_THRESHOLD_DEPRECATION, category=None)
def _threshold_term_bound(span):
    """Bound the number of threshold reflections by the sample gaps.

    Note:
        Deprecated. Use the compact selector bound for new circuits.

    Args:
        span: Number of in-segment samples.

    Returns:
        int: Maximum number of threshold reflections.
    """
    return span - 1


@deprecated(_THRESHOLD_DEPRECATION, category=None)
def _threshold_select_leaves(threshold):
    """Count the leaf instructions needed by a threshold reflection.

    Note:
        Deprecated. Use compact Pauli reflections for new circuits.

    Args:
        threshold: First data index on the positive side of the reflection.

    Returns:
        int: Three leaf instructions per triggered binary prefix.
    """
    return 3 * threshold.bit_count()


def _index_operations(start, span, kind):
    """Describe the modular additions that recode a segment's data indices.

    Args:
        start: First included data index.
        span: Number of included samples.
        kind: Local coordinate kind.

    Returns:
        tuple[tuple[int, int, int | None], ...]: Operations in execution order.
            Each entry gives the low-bit register width, signed offset, and optional
            control bit. The tuple is empty when the segment needs no recoding.
    """
    if kind != LocalCoordinateKind.RECODED:
        return ()
    width = (span - 1).bit_length()
    power = 1 << (span.bit_length() - 1)
    extra = span - power
    shift = start % (1 << width)
    operations = [(width, -shift, None)] if shift else []
    if extra:
        operations.append((width - 1, power - extra, width - 1))
    return tuple(operations)


def _extend_local_grid(start, kind, grid, size):
    """Build the reference diagonal for the coordinate oracle across all data indices.

    Out-of-segment coordinates provide reference values for full block-encoding
    checks. Polynomial fitting uses only the samples inside the segment.

    Args:
        start: First included data index.
        kind: Local coordinate kind used to extend the grid.
        grid: Local coordinates of the included samples.
        size: Total number of data basis states.

    Returns:
        np.ndarray: Coordinate values in data basis order, including the extension.
    """
    if kind == LocalCoordinateKind.SINGLETON:
        return np.ones(size)
    if kind == LocalCoordinateKind.ALIGNED:
        return np.tile(grid, size // grid.size)
    if kind == LocalCoordinateKind.CLAMPED:
        return _extend_clamped_grid(start, grid, size)

    span = grid.size
    spec = _coordinate_spec(start, kind, grid)
    indices = np.arange(size)
    for width, delta, control in spec.operations:
        mask = (1 << width) - 1
        enabled = 1 if control is None else (indices >> control) & 1
        indices = (indices & ~mask) | ((indices + delta * enabled) & mask)
    result = np.zeros(size)
    for (term, bit), weight in zip(spec.terms, spec.weights, strict=True):
        if term == "pauli_z":
            assert bit is not None
            result += weight * (2 * ((indices >> bit) & 1) - 1)
        else:
            result += weight if term == "plus_one" else -weight
    # Preserve the original affine samples so that bitwise evaluation does not replace
    # them with rounded values. The full oracle block is checked against this grid.
    result[start:start + span] = grid
    return result


def _coordinate_spec(start, kind, grid):
    """Create the coordinate description shared by circuit construction and gate counting.

    Args:
        start: First included data index.
        kind: Local coordinate kind.
        grid: Local coordinates of the included samples.

    Returns:
        _CoordinateSpec: Reflection terms, normalized weights, and index operations.
    """
    terms, weights = _local_lcu_terms(start, kind, grid)
    return _CoordinateSpec(terms, weights, _index_operations(start, grid.size, kind))


def _local_lcu_terms(start, oracle_kind, grid):
    """Expand the included samples of a local grid into weighted reflections.

    Args:
        start: First included data index.
        oracle_kind: Singleton, aligned, recoded, or clamped local coordinate kind.
        grid: Local coordinates of the included samples.

    Returns:
        tuple: Reflection labels and weights.
    """
    if np.min(grid) < -1.0 - 1e-12 or np.max(grid) > 1.0 + 1e-12:
        raise ValueError("Local coordinates must lie in [-1, 1].")
    if oracle_kind == LocalCoordinateKind.SINGLETON:
        return (("plus_one", None),), np.array([1.0], dtype=float)

    t_left = float(grid[0])
    t_right = float(grid[-1])
    terms = []
    weights = []

    w_plus = max(0.0, (1.0 + t_left) / 2.0)
    w_minus = max(0.0, (1.0 - t_right) / 2.0)
    if w_plus > 0:
        terms.append(("plus_one", None))
        weights.append(w_plus)
    if w_minus > 0:
        terms.append(("minus_one", None))
        weights.append(w_minus)

    if oracle_kind in (LocalCoordinateKind.ALIGNED, LocalCoordinateKind.RECODED):
        span = int(grid.size)
        low_bits = span.bit_length() - 1
        step = (t_right - t_left) / (span - 1)
        coefficients = [1 << bit for bit in range(low_bits)]
        extra = span - (1 << low_bits)
        if extra:
            coefficients.append(extra)
        for bit, coefficient in enumerate(coefficients):
            weight = coefficient * step / 2.0
            if weight > 0:
                terms.append(("pauli_z", bit))
                weights.append(weight)
    elif oracle_kind == LocalCoordinateKind.CLAMPED:
        for term, weight in _threshold_reflections(start, grid):
            terms.append(term)
            weights.append(weight)
    else:
        raise ValueError(f"Unsupported local oracle kind: {oracle_kind!r}.")

    weights_array = np.asarray(weights, dtype=float)
    total = float(np.sum(weights_array))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Coordinate LCU weights must sum to a positive number.")
    weights_array /= total
    return tuple(terms), weights_array


def _local_shared_bound_inputs(local_problem):
    """Read the circuit structure parameters directly from the local input.

    Args:
        local_problem: Local polynomials and active segment indices.

    Returns:
        tuple[int, int, int, int]: Data width, maximum active degree, Gray-code table
            length, and total population count of the active segment labels.
    """
    n_main = local_problem.n_main
    n_segments = len(local_problem.active_indices)
    segment_bits = (n_segments - 1).bit_length()
    max_degree = max(local_problem.segments[index].polynomial.degree()
                     for index in local_problem.active_indices)
    table_size = 1 << (2 + segment_bits)
    label_weight = 0
    for bit in range(segment_bits):
        half_period = 1 << bit
        full_periods, remainder = divmod(n_segments, 2 * half_period)
        label_weight += full_periods * half_period + max(0, remainder - half_period)
    return n_main, max_degree, table_size, label_weight


def _coordinate_prepare_leaves(amplitudes):
    """Count the rotations in UnitaryLab's preparation of nonnegative amplitudes.

    Args:
        amplitudes: Normalized, padded state or normalized state of a recursive branch.

    Returns:
        int: Number of rotations selected by the state preparation recursion.
    """
    # Follow initialize's pruning rules, including leaves near zero rotation.
    tolerance = 1e-12
    if amplitudes.size == 2:
        angle = np.arccos(np.clip(np.abs(amplitudes[0]), 0.0, 1.0))
        return int(angle > tolerance)

    rotations = 1
    for child in (amplitudes[::2], amplitudes[1::2]):
        norm = float(np.linalg.norm(child))
        if norm > tolerance:
            rotations += _coordinate_prepare_leaves(child / norm)
    return rotations


def _local_coordinate_oracle_leaves(local_problem):
    """Compute the leaf count of one shared coordinate query from its LCU terms.

    Args:
        local_problem: Local grids and active segment indices.

    Returns:
        tuple: Query core leaves and one index transform’s leaves.
    """
    specs = [_segment_coordinate_spec(local_problem.segments[index])
             for index in local_problem.active_indices]
    workspace = max(spec.workspace for spec in specs)
    label_width = (len(specs) - 1).bit_length()
    core = sum(_local_coordinate_edge_leaves(spec.terms, spec.weights, workspace, label, label_width)
               for label, spec in enumerate(specs))
    return core, sum(spec.arithmetic_leaves for spec in specs)


def _local_coordinate_edge_leaves(terms, weights, workspace, label=0, label_width=0):
    """Count one segment's contribution to a shared coordinate query.

    Args:
        terms: Reflection specifications for the segment.
        weights: Normalized reflection weights.
        workspace: Shared coordinate workspace width.
        label: Segment label used by a signed identity with no coordinate workspace.
        label_width: Width of the segment register.

    Returns:
        int: PREPARE, inverse PREPARE, and SELECT leaves.
    """
    prepare = select = 0
    if len(terms) > 1:
        if workspace == 1:
            prepare = 1
        else:
            amplitudes = np.zeros(1 << workspace, dtype=complex)
            amplitudes[:len(weights)] = np.sqrt(weights)
            prepare = _coordinate_prepare_leaves(amplitudes)

    for term_index, (kind, parameter) in enumerate(terms):
        if kind == "pauli_z":
            select += 3
        elif kind == "threshold":
            assert parameter is not None
            select += _threshold_select_leaves(parameter)
        elif kind == "minus_one":
            if workspace or label_width:
                last_bit = (term_index >> (workspace - 1) if workspace
                            else label >> (label_width - 1))
                select += 1 + 2 * (last_bit == 0)
            else:
                select += 4
    return 2 * prepare + select


def local_shared_leaf_gate_bound(local_problem):
    """Bound terminal instructions in the complete local shared preparation.

    Args:
        local_problem: Local polynomials and active segment indices.

    Returns:
        int: Leaf-gate upper bound, including the initial data Hadamards.
            A multi-controlled instruction counts as one leaf.
    """
    n_main, max_degree, table_size, label_weight = _local_shared_bound_inputs(local_problem)
    core, arithmetic = _local_coordinate_oracle_leaves(local_problem) if max_degree else (0, 0)
    return (n_main + 9 + max_degree * core + 2 * arithmetic
            + (max_degree + 1) * (2 * table_size + 4) + 4 * n_main * label_weight)


def local_shared_ancilla_count(local_problem):
    """Count the physical auxiliary qubits in the local shared preparation.

    Args:
        local_problem: Local polynomials and coordinates for the chosen encoding.

    Returns:
        int: Selector width, segment-label width, and four QSVT/LCU qubits.
    """
    active = local_problem.active_indices
    selector_width = max(_segment_coordinate_spec(local_problem.segments[index]).workspace
                         for index in active)
    return 4 + (len(active) - 1).bit_length() + selector_width


def local_shared_ancilla_bound(n_points, n_segments, *, coordinate_encoding="compact",
                              use_sample_endpoints=False):
    """Bound the auxiliary qubits using just the circuit grid and segment count.

    Args:
        n_points: Power-of-two circuit grid size, including any padded samples.
        n_segments: Number of nonempty segments covering that grid.
        coordinate_encoding: Compact Pauli encoding or deprecated threshold comparisons.
        use_sample_endpoints: Whether the first and last samples map to -1 and 1.
            Set this to True for the automatic fitter.

    Returns:
        int: An upper bound for any partition with the specified counts.

    Raises:
        ValueError: The grid size, segment count, or mode is invalid.
    """
    _validate_coordinate_encoding(coordinate_encoding)
    if isinstance(n_points, bool) or not isinstance(n_points, Integral):
        raise ValueError("n_points must be a power of two and at least 2.")
    points = int(n_points)
    if points < 2 or points & (points - 1):
        raise ValueError("n_points must be a power of two and at least 2.")
    if isinstance(n_segments, bool) or not isinstance(n_segments, Integral):
        raise ValueError("n_segments must be an integer between 1 and n_points.")
    segments = int(n_segments)
    if not 1 <= segments <= points:
        raise ValueError("n_segments must be an integer between 1 and n_points.")
    max_span = points - segments + 1
    if max_span == 1:
        max_terms = 1
    else:
        if coordinate_encoding == "threshold" and segments > 1:
            max_terms = _threshold_term_bound(max_span)
        else:
            max_terms = (max_span - 1).bit_length()
        if not use_sample_endpoints:
            # Outer segment endpoints coincide with the ends of the full grid.
            max_terms += min(2, segments - 1)
    return 4 + (segments - 1).bit_length() + (max_terms - 1).bit_length()
