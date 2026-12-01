"""Fit a raw vector by minimizing the local shared circuit's leaf-gate bound."""

import os
import warnings
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import isqrt
from numbers import Integral, Number, Real
from time import perf_counter

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
from piecewise_prep.polynomials import (
    LocalCoordinateKind,
    LocalProblem,
    LocalSegment,
    _coordinate_spec,
    _extend_local_grid,
    _local_coordinate_edge_leaves,
    _split,
    _validate_coordinate_encoding,
    infer_oracle_kind,
    local_shared_leaf_gate_bound,
)
from sympy import Matrix


@dataclass(frozen=True)
class FittedSegment:
    """An index interval, its physical boundaries, and exact local coefficients."""

    start: int
    stop: int
    left: float
    right: float
    chebyshev_real: tuple[Fraction, ...]
    chebyshev_imag: tuple[Fraction, ...]
    expression: str

    @property
    def degree(self):
        """Return the exact degree of this segment.

        Returns:
            int: Polynomial degree.
        """
        return len(self.chebyshev_real) - 1


@dataclass(frozen=True)
class GridFitResult:
    """A certified fit, its circuit input, and the remaining optimality gap."""

    x_grid: np.ndarray
    fitted_values: np.ndarray
    padding_indices: tuple[int, ...]
    segments: tuple[FittedSegment, ...]
    local_problem: LocalProblem
    max_grid_error: float
    circuit_max_grid_error: float
    circuit_padding_error: float
    leaf_gate_bound: int
    gate_lower_bound: int
    optimality_status: str


@dataclass(frozen=True)
class _Fit:
    real: tuple[Fraction, ...]
    imag: tuple[Fraction, ...]

    @property
    def degree(self):
        """Return the exact degree after removing trailing zeros.

        Returns:
            int: Polynomial degree.
        """
        return len(self.real) - 1

    @property
    def nonzero(self):
        """Return whether at least one coefficient is nonzero.

        Returns:
            bool: True if any real or imaginary coefficient is nonzero.
        """
        return any(self.real) or any(self.imag)


_ZERO = _Fit((Fraction(0),), (Fraction(0),))
_UNKNOWN = object()
_DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _trim_fit(real, imag):
    """Return paired exact coefficients with common trailing zeros removed.

    Args:
        real: Sequence of real Chebyshev coefficients.
        imag: Sequence of imaginary Chebyshev coefficients.

    Returns:
        _Fit: Trimmed exact real and imaginary coefficient tuples.
    """
    end = len(real)
    while end > 1 and real[end - 1] == imag[end - 1] == 0:
        end -= 1
    return _Fit(tuple(real[:end]), tuple(imag[:end]))


def _chebyshev_row(t, degree):
    """Evaluate T_0 through T_degree at a rational local coordinate.

    Args:
        t: Rational local coordinate.
        degree: Maximum Chebyshev degree to evaluate.

    Returns:
        tuple[Fraction, ...]: Values of T_0(t) through T_degree(t).
    """
    row = [Fraction(1)]
    if degree:
        row.append(t)
    for _ in range(2, degree + 1):
        row.append(2 * t * row[-1] - row[-2])
    return tuple(row)


def _coordinates(span):
    """Return the exact, equally spaced local sample coordinates.

    Args:
        span: Number of samples in the interval.

    Returns:
        tuple[Fraction, ...]: Local coordinates in [-1, 1] (or ``(1,)`` for a singleton).
    """
    if span == 1:
        return (Fraction(1),)
    return tuple(Fraction(2 * k, span - 1) - 1 for k in range(span))


def _interpolate(values):
    """Interpolate rational sample pairs at their lowest possible degree.

    Args:
        values: Sequence of rational ``(real, imag)`` sample pairs.

    Returns:
        _Fit: Exact Chebyshev coefficients of the minimal-degree interpolant.
    """
    differences = list(values)
    newton = [differences[0]]
    factorial = 1
    for order in range(1, len(values)):
        differences = [(r2 - r1, i2 - i1)
                       for (r1, i1), (r2, i2) in pairwise(differences)]
        if not any(r or i for r, i in differences):
            break
        factorial *= order
        newton.append(tuple(value / factorial for value in differences[0]))

    # Nested Newton form uses the sample index z = (span-1)(t+1)/2.
    half_span = Fraction(len(values) - 1, 2)

    def convert(part):
        """Convert one Newton coefficient column into the local Chebyshev basis.

        Args:
            part: Component index (0 for real, 1 for imaginary).

        Returns:
            list[Fraction]: Chebyshev coefficients for the selected component.
        """
        coeff = [newton[-1][part]]
        for k in range(len(newton) - 2, -1, -1):
            product = [(half_span - k) * c for c in coeff] + [Fraction(0)]
            product[1] += half_span * coeff[0]
            for order, value in enumerate(coeff[1:], start=1):
                contribution = half_span * value / 2
                product[order - 1] += contribution
                product[order + 1] += contribution
            product[0] += newton[k][part]
            coeff = product
        return coeff

    return _trim_fit(convert(0), convert(1))


def _dot(row, x):
    """Evaluate a dot product without converting exact inputs to floats.

    Args:
        row: First vector of exact numbers.
        x: Second vector of exact numbers.

    Returns:
        Fraction: Exact inner product.
    """
    return sum(a * b for a, b in zip(row, x, strict=True))


def _exact_simplex(rows, limits, objective):
    """Maximize a rational linear objective with nonnegative variables.

    Args:
        rows: Rows of the inequality matrix.
        limits: Right-hand sides of the inequalities.
        objective: Coefficients of the objective to maximize.

    Returns:
        tuple or None: Optimal primal variables, or None if phase one proves infeasibility.
    """
    variables = len(objective)
    slack_end = variables + len(rows)
    artificial_rows = {i: slack_end + j for j, i in enumerate(
        i for i, limit in enumerate(limits) if limit < 0)}
    columns = slack_end + len(artificial_rows)
    tableau, basis = [], []
    for i, (row, limit) in enumerate(zip(rows, limits, strict=True)):
        sign = 1 if limit >= 0 else -1
        equation = [Fraction(sign * value) for value in row]
        equation.extend([Fraction(0)] * (columns - variables))
        equation[variables + i] = Fraction(sign)
        basic = artificial_rows.get(i, variables + i)
        equation[basic] = Fraction(1)
        tableau.append([*equation, Fraction(abs(limit))])
        basis.append(basic)

    def pivot(leaving, entering):
        """Perform an exact basis pivot and restore the tableau's unit columns."""
        old = tableau[leaving]
        new = [value / old[entering] for value in old]
        for i, row in enumerate(tableau):
            if i != leaving and row[entering]:
                multiplier = row[entering]
                tableau[i] = [a - multiplier * b for a, b in zip(row, new, strict=True)]
        tableau[leaving] = new
        basis[leaving] = entering

    def maximize(cost, allowed):
        """Optimize on the current feasible basis using Bland's pivot rule.

        Raises:
            ArithmeticError: The linear program has an unbounded objective.
        """
        active_costs = [(cost[b], row) for b, row in zip(basis, tableau, strict=True) if cost[b]]
        reduced = [cost[j] - sum(value * row[j] for value, row in active_costs)
                   for j in range(allowed)]
        while True:
            entering = next((j for j, value in enumerate(reduced) if value > 0), None)
            if entering is None:
                return
            choices = [(row[-1] / row[entering], basis[i], i)
                       for i, row in enumerate(tableau) if row[entering] > 0]
            if not choices:
                raise ArithmeticError("An interval fit has an unbounded exact LP objective.")
            leaving = min(choices)[2]
            gain = reduced[entering]
            pivot(leaving, entering)
            # Eliminate the entering column from the objective with the normalized pivot row.
            reduced = [value - gain * coefficient if coefficient else value
                       for value, coefficient in zip(reduced, tableau[leaving][:allowed], strict=True)]

    if artificial_rows:
        # Phase one is feasible by construction. A positive remaining artificial
        # value at the maximum proves the original inequalities are infeasible.
        phase_one = [0] * slack_end + [-1] * len(artificial_rows)
        maximize(phase_one, columns)
        if any(row[-1] for b, row in zip(basis, tableau, strict=True) if b >= slack_end):
            return None
        for i in reversed(range(len(basis))):
            if basis[i] >= slack_end:
                entering = next((j for j in range(slack_end) if tableau[i][j]), None)
                if entering is None:
                    del tableau[i]
                    del basis[i]
                else:
                    pivot(i, entering)

    maximize([*objective, *([0] * (columns - variables))], slack_end)
    point = [Fraction(0)] * variables
    for b, row in zip(basis, tableau, strict=True):
        if b < variables:
            point[b] = row[-1]
    return point


def _linear_candidate(rows, limits, direction=None):
    """Return an exact LP witness or prove that the requested witness cannot exist.

    Args:
        rows: Inequality matrix rows.
        limits: Right-hand side bounds.
        direction: Optional linear objective direction to strictly improve above zero.

    Returns:
        tuple[Fraction, ...] | None: Feasible point, or None if infeasible or non-positive.
    """
    dim = len(rows[0])
    target = direction if direction is not None else (0,) * dim
    # Represent unrestricted variables as differences of nonnegative variables.
    split = [(*row, *(-c for c in row)) for row in rows]
    result = _exact_simplex(split, limits, (*target, *(-c for c in target)))
    if result is None:
        return None
    point = tuple(result[i] - result[i + dim] for i in range(dim))
    if not all(_dot(row, point) <= b for row, b in zip(rows, limits, strict=True)):
        raise ArithmeticError("The exact LP returned an invalid interval witness.")
    return None if direction is not None and _dot(direction, point) <= 0 else point


def _unit_direction(x, y, epsilon):
    """Find a rational unit normal separating an exterior point from the disk.

    Args:
        x: Real residual coordinate.
        y: Imaginary residual coordinate.
        epsilon: Disk radius.

    Returns:
        tuple[Fraction, Fraction]: Rational unit vector separating ``(x, y)`` from the disk.
    """
    if not y:
        return (1 if x > 0 else -1, 0)
    square = x * x + y * y
    sign = -1 if x < 0 else 1
    # Rational parametrization of the unit circle, refined until separation is exact.
    scale = 10**8
    while True:
        norm = Fraction(isqrt(square.numerator * scale**2 // square.denominator), scale)
        if norm:
            t = Fraction(int(scale * y / (norm + abs(x))), scale)
            u = (sign * (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t))
            if _dot(u, (x, y)) > epsilon:
                return u
        scale *= scale


def _conic_proposal(rows, values, epsilon, direction):
    """Propose a rationalized free-variable vector with CLARABEL.

    Args:
        rows: Design matrix rows for original samples.
        values: Rational ``(real, imag)`` targets.
        epsilon: Tolerance radius.
        direction: Optional linear objective direction.

    Returns:
        tuple[Fraction, ...] | None: Rationalized candidate vector, or None on solver failure.
    """
    import cvxpy as cp

    dim = len(rows[0])
    try:
        x = cp.Variable(2 * dim)
        matrix = np.array(rows, dtype=float)
        targets = np.array(values, dtype=float)
        residual = cp.vstack((matrix @ x[:dim] - targets[:, 0],
                              matrix @ x[dim:] - targets[:, 1]))
        error = cp.norm(residual, axis=0)
        objective = cp.Minimize(cp.max(error)) if direction is None else cp.Maximize(
            np.array(direction, dtype=float) @ x)
        problem = cp.Problem(objective, [error <= float(epsilon)])
        with warnings.catch_warnings():
            # Solver output is only a proposal; exact verification decides its validity.
            warnings.filterwarnings("ignore", message=r"Solution may be inaccurate\.", category=UserWarning)
            problem.solve(solver=cp.CLARABEL)
        if x.value is not None and np.all(np.isfinite(x.value)):
            return tuple(Fraction(str(v)) for v in x.value)
    except (cp.SolverError, ArithmeticError, ValueError):
        pass
    return None


def _fit_with_tolerance(values, logical_count, degree, epsilon, complex_input, nonzero):
    """Fit one interval with exact certificates and optional complex proposals.

    Args:
        values: Rational real/imaginary pairs, including the zero padding.
        logical_count: Number of original samples at the start of the interval.
        degree: Polynomial degree cap, less than the number of samples.
        epsilon: Absolute residual limit for original samples.
        complex_input: Whether the target contains an imaginary component.
        nonzero: Whether zero coefficients should be excluded.

    Returns:
        _Fit, None or object: Certified coefficients, impossibility, or unknown.
    """
    evaluation = tuple(_chebyshev_row(t, degree) for t in _coordinates(len(values)))
    if not logical_count:
        return None if nonzero else _ZERO
    if complex_input and degree == 0 and logical_count == len(values):
        # The exact mean can certify a constant directly, including the unique
        # solution for two tangent tolerance disks.
        real, imag = (sum(column) / logical_count for column in zip(*values, strict=True))
        if ((not nonzero or real or imag)
                and all((real - r)**2 + (imag - i)**2 <= epsilon**2 for r, i in values)):
            return _Fit((real,), (imag,))
    if logical_count < len(values):
        # A rational basis eliminates padded equalities before solving or rounding.
        nullspace = Matrix(evaluation[logical_count:]).nullspace()
        if not nullspace:
            zero_ok = all(r * r + i * i <= epsilon**2 for r, i in values)
            return _ZERO if zero_ok and not nonzero else None
        basis = Matrix.hstack(*nullspace)
        evaluated = Matrix(evaluation[:logical_count]) * basis
        rows = [tuple(map(Fraction, row)) for row in evaluated.tolist()]
    else:
        basis = None
        rows = evaluation
    targets = values[:logical_count]
    dim = len(rows[0])
    total_dim = 2 * dim if complex_input else dim
    inequalities, limits = [], []

    def add_cut(row, target, u):
        """Add a rational supporting half-plane to the outer approximation."""
        a, b = u
        normal = tuple(a * c for c in row)
        if complex_input:
            normal += tuple(b * c for c in row)
        inequalities.append(normal)
        limits.append(epsilon + _dot(u, target))

    def residuals(point):
        """Evaluate exact two-dimensional residuals on the original samples.

        Args:
            point: Candidate coefficient vector in the reduced basis.

        Returns:
            list[tuple[Fraction, Fraction]]: Real and imaginary residuals.
        """
        return [(_dot(row, point[:dim]) - real,
                 (_dot(row, point[dim:]) if complex_input else 0) - imag)
                for row, (real, imag) in zip(rows, targets, strict=True)]

    def coefficients(point):
        """Expand free variables back into the original Chebyshev basis.

        Args:
            point: Candidate coefficient vector in the reduced basis.

        Returns:
            _Fit: Exact real and imaginary Chebyshev coefficients.
        """
        real = point[:dim]
        imag = point[dim:] if complex_input else (Fraction(0),) * dim
        if basis is not None:
            real = tuple(map(Fraction, basis * Matrix(real)))
            imag = tuple(map(Fraction, basis * Matrix(imag)))
        return _trim_fit(real, imag)

    for row, target in zip(rows, targets, strict=True):
        for u in _DIRECTIONS if complex_input else _DIRECTIONS[:2]:
            add_cut(row, target, u)

    directions: list[tuple[int, ...] | None] = [None]
    if nonzero:
        directions.extend(tuple(sign if j == k else 0 for j in range(total_dim))
                          for k in range(total_dim) for sign in (1, -1))
    unresolved = False
    cuts_remaining = 32
    for direction in directions:
        if complex_input:
            candidate = _conic_proposal(rows, targets, epsilon, direction)
            if (candidate is not None and (not nonzero or any(candidate))
                    and all(r*r + i*i <= epsilon**2 for r, i in residuals(candidate))):
                return coefficients(candidate)
        while True:
            candidate = _linear_candidate(inequalities, limits, direction)
            if candidate is None:
                if direction is None:
                    return None
                break
            errors = residuals(candidate)
            violated = [k for k, (r, i) in enumerate(errors) if r*r + i*i > epsilon**2]
            if not violated:
                if not nonzero or any(candidate):
                    return coefficients(candidate)
                break
            if cuts_remaining == 0:
                unresolved = True
                break
            k = max(violated, key=lambda k: _dot(errors[k], errors[k]))
            add_cut(rows[k], targets[k], _unit_direction(*errors[k], epsilon))
            cuts_remaining -= 1
    return _UNKNOWN if unresolved else None


@dataclass
class _DegreeCache:
    """Monotone degree bounds and unresolved queries for one interval."""

    rejected_through: int = -1
    witness: _Fit | None = None
    unknown: set[int] | None = None


class _Search:
    """Cache the interval models and search the local shared circuit bound."""

    def __init__(self, targets, logical_count, minimum, epsilon, coordinate_encoding="compact"):
        """Initialize caches for a padded vector and its fitting constraints.

        Args:
            targets: Padded rational ``(real, imag)`` target pairs.
            logical_count: Number of original (unpadded) samples.
            minimum: Minimum original samples per non-padding segment.
            epsilon: Rational error tolerance on original samples.
            coordinate_encoding: Strategy used to cost each candidate interval.
        """
        self.targets = targets
        self.size = len(targets)
        self.n_main = (self.size - 1).bit_length()
        self.logical_count = logical_count
        self.minimum = minimum
        self.epsilon = epsilon
        self.coordinate_encoding = coordinate_encoding
        self.complex_input = any(i for _, i in targets)
        self.require_flag = all(r*r + i*i <= epsilon**2 for r, i in targets)
        self.fits = {}
        self.geometry = {}
        self.edge_costs = {}
        self.interpolants = {}
        self._difference_row = targets
        self._difference_weights = tuple(int(k < logical_count) for k in range(self.size))
        self._difference_stops = []
        self.judgments = self.hits = self.pruned = 0
        self.label_weights = [0]
        for g in range(self.size):
            self.label_weights.append(self.label_weights[-1] + g.bit_count())

    def legal(self, start, stop):
        """Check the minimum original sample count, exempting pure padding.

        Args:
            start: Inclusive start index.
            stop: Exclusive stop index.

        Returns:
            bool: Whether the interval satisfies the sample-count floor.
        """
        return (start >= self.logical_count
                or min(stop, self.logical_count) - start >= self.minimum)

    def interpolate(self, start, stop):
        """Cache the exact interpolant for an interval.

        Args:
            start: Inclusive start index.
            stop: Exclusive stop index.

        Returns:
            _Fit: Exact minimal-degree interpolant on ``targets[start:stop]``.
        """
        key = start, stop
        if key not in self.interpolants:
            self.interpolants[key] = _interpolate(self.targets[start:stop])
        return self.interpolants[key]

    def difference_stops(self, q):
        """Bound each start's feasible stop using all contained difference windows.

        Args:
            q: Maximum polynomial degree.

        Returns:
            tuple[int, ...]: Inclusive upper limits on the exclusive stop indices.
                These limits are exact when epsilon is zero.
        """
        while len(self._difference_stops) <= q:
            order = len(self._difference_stops) + 1
            row = self._difference_row
            row = tuple((next_real - real, next_imag - imag)
                        for (real, imag), (next_real, next_imag) in pairwise(row))
            self._difference_row = row
            if self.epsilon:
                # Pascal addition gives the sum of absolute binomial weights on
                # original samples. The padded samples have exact zero residual.
                weights = self._difference_weights
                weights = tuple(left + right for left, right in pairwise(weights))
                self._difference_weights = weights
                epsilon_squared = self.epsilon**2
                violations = tuple(real*real + imag*imag > epsilon_squared * weight**2
                                   for (real, imag), weight in zip(row, weights, strict=True))
            else:
                violations = tuple(bool(real or imag) for real, imag in row)

            stops = [self.size] * self.size
            stop = self.size
            for start in range(len(violations) - 1, -1, -1):
                if violations[start]:
                    # The first violating window ends at start + order, which
                    # must stay outside a feasible interval.
                    stop = start + order
                stops[start] = stop
            self._difference_stops.append(tuple(stops))
        return self._difference_stops[q]

    def fit(self, start, stop, q, nonzero=False):
        """Use monotone degree bounds to reuse a certified interval judgment.

        Args:
            start: Inclusive start index.
            stop: Exclusive stop index.
            q: Maximum polynomial degree.
            nonzero: Whether to require at least one nonzero coefficient.

        Returns:
            _Fit, None, or object: Certified fit, impossibility, or ``_UNKNOWN``.
        """
        entry = self.fits.setdefault((start, stop, nonzero), _DegreeCache())
        if q <= entry.rejected_through:
            self.hits += 1
            return None
        if entry.witness is not None and q >= entry.witness.degree:
            self.hits += 1
            return entry.witness
        if entry.unknown is not None and q in entry.unknown:
            self.hits += 1
            return _UNKNOWN

        self.judgments += 1
        degree = min(q, stop - start - 1)
        logical = max(0, min(stop, self.logical_count) - start)
        if q < stop - start - 1 and stop > self.difference_stops(q)[start]:
            candidate = None
        elif not self.epsilon or q >= stop - start - 1:
            candidate = self.interpolate(start, stop)
            if nonzero and not candidate.nonzero and logical and self.epsilon:
                altered = ((self.epsilon / 2, Fraction(0)), *self.targets[start + 1:stop])
                candidate = _interpolate(altered)
            if candidate.degree > q or (nonzero and not candidate.nonzero):
                candidate = None
        else:
            candidate = _fit_with_tolerance(self.targets[start:stop], logical, degree,
                                            self.epsilon, self.complex_input, nonzero)
        if candidate is None:
            entry.rejected_through = q
        elif candidate is _UNKNOWN:
            if entry.unknown is None:
                entry.unknown = set()
            entry.unknown.add(q)
        else:
            entry.witness = candidate
        return candidate

    def coordinate(self, start, stop):
        """Cache the local grid, reflection expansion, and required width.

        Args:
            start: Inclusive start index.
            stop: Exclusive stop index.

        Returns:
            tuple: ``(kind, grid, coordinate_spec)``.
        """
        key = start, stop
        if key not in self.geometry:
            span = stop - start
            kind = infer_oracle_kind(start, stop, coordinate_encoding=self.coordinate_encoding)
            grid = np.ones(1) if kind == LocalCoordinateKind.SINGLETON else -1.0 + 2.0 * np.arange(span) / (span - 1)
            self.geometry[key] = kind, grid, _coordinate_spec(start, kind, grid)
        return self.geometry[key]

    def edge_cost(self, start, stop, workspace, degree):
        """Count the coordinate query leaves in a fixed shared workspace.

        Args:
            start: Inclusive start index.
            stop: Exclusive stop index.
            workspace: Shared coordinate workspace width.
            degree: Query count for the search layer.

        Returns:
            int: Charged query and index-transform leaves for the edge.
        """
        _, _, spec = self.coordinate(start, stop)
        key = start, stop, workspace
        if key not in self.edge_costs:
            self.edge_costs[key] = _local_coordinate_edge_leaves(spec.terms, spec.weights, workspace)
        return degree * self.edge_costs[key] + 2 * spec.arithmetic_leaves

    def overhead(self, q, count):
        """Compute the gate bound with the coordinate queries omitted.

        Args:
            q: Maximum polynomial degree.
            count: Number of segments.

        Returns:
            int: Non-oracle leaf-gate count.
        """
        return (self.n_main + 9 + (q + 1) * (8 * (1 << (count - 1).bit_length()) + 4)
                + 4 * self.n_main * self.label_weights[count])

    def gate_count(self, path):
        """Score a complete certified path at its actual maximum degree.

        Args:
            path: Sequence of ``(start, stop, fit)`` segment tuples.

        Returns:
            int: Total local shared leaf-gate bound.
        """
        q = max(fit.degree for _, _, fit in path)
        overhead = self.overhead(q, len(path))
        if not q:
            return overhead
        workspace = max(self.coordinate(i, j)[2].workspace for i, j, _ in path)
        return overhead + sum(self.edge_cost(i, j, workspace, q) for i, j, _ in path)

    def endpoints(self, q):
        """Find the optimistic right endpoints of unconstrained feasible prefixes.

        Args:
            q: Maximum polynomial degree.

        Returns:
            Sequence[int]: Exclusive right endpoint upper bounds per start index.
        """
        limits = self.difference_stops(q)
        if not self.epsilon:
            return limits

        farthest = []
        for start, limit in enumerate(limits):
            low, high = start, limit + 1
            step = 1
            while start + step < high:
                stop = start + step
                if self.fit(start, stop, q) is None:
                    high = stop
                    break
                low = stop
                step *= 2
            while high - low > 1:
                stop = (high + low) // 2
                if self.fit(start, stop, q) is None:
                    high = stop
                else:
                    low = stop
            farthest.append(low)
        return farthest

    def greedy(self, q, farthest):
        """Construct a certified longest-prefix candidate when it covers the grid.

        Args:
            q: Maximum polynomial degree.
            farthest: Optimistic exclusive stop limits per start index.

        Returns:
            list[tuple[int, int, _Fit]] | None: Certified greedy path or None.
        """
        path = []
        i = 0
        while i < self.size:
            for j in range(farthest[i], i, -1):
                if self.legal(i, j) and isinstance(fit := self.fit(i, j, q), _Fit):
                    if self.require_flag and not fit.nonzero:
                        nonzero = self.fit(i, j, q, nonzero=True)
                        if isinstance(nonzero, _Fit):
                            fit = nonzero
                    path.append((i, j, fit))
                    i = j
                    break
            else:
                return None
        return path if any(fit.nonzero for _, _, fit in path) else None

    def layer(self, q, workspace, farthest, remaining, limit, optimistic):
        """Find a cheaper complete path for one degree and workspace.

        Args:
            q: Degree cap used for this layer's gate accounting.
            workspace: Exact maximum coordinate workspace to search.
            farthest: Optimistic interval endpoints before the segment-length filter.
            remaining: Lower bound on each suffix's minimum number of segments.
            limit: Incumbent gate count.
            optimistic: Whether to allow unresolved feasibility evidence.

        Returns:
            tuple: Lowest charged cost below the limit and the corresponding path.
        """
        states = [{} for _ in range(self.size + 1)]
        states[0][(0, False, not self.require_flag)] = (0, None)
        for i in range(self.size):
            active = [(key, cost) for key, (cost, _) in states[i].items()
                      if self.can_improve(q, key[0] + remaining[i], cost, limit)]
            if not active:
                continue
            edges = []
            for j in range(i + 1, farthest[i] + 1):
                if not self.legal(i, j):
                    continue
                width = self.coordinate(i, j)[2].workspace if q else 0
                if width > workspace:
                    continue
                fit = self.fit(i, j, q)
                if fit is None or (fit is _UNKNOWN and not optimistic):
                    continue
                options = [(fit, isinstance(fit, _Fit) and fit.nonzero)]
                if self.require_flag and not options[0][1] and i < self.logical_count:
                    witness = self.fit(i, j, q, nonzero=True)
                    if isinstance(witness, _Fit) or (optimistic and witness is _UNKNOWN):
                        options.append((witness, True))
                edge_cost = self.edge_cost(i, j, workspace, q) if q else 0
                edges.append((j, width, edge_cost, options))

            for state, cost in active:
                count, wide, nonzero = state
                for j, width, edge_cost, options in edges:
                    new_cost = cost + edge_cost
                    if not self.can_improve(q, count + 1 + remaining[j], new_cost, limit):
                        continue
                    for fit, flag in options:
                        key = count + 1, wide or not q or width == workspace, nonzero or flag
                        old = states[j].get(key)
                        if old is None or new_cost < old[0]:
                            states[j][key] = new_cost, (i, state, fit)
        best_state = None
        for key, (cost, _) in states[-1].items():
            count, wide, nonzero = key
            score = self.overhead(q, count) + cost
            if wide and nonzero and score < limit:
                limit, best_state = score, key
        if best_state is None:
            return limit, None
        path = []
        stop = self.size
        while stop:
            start, previous_state, fit = states[stop][best_state][1]
            path.append((start, stop, fit))
            stop, best_state = start, previous_state
        return limit, path[::-1]

    def can_improve(self, q, count, cost, limit):
        """Compare a monotone partial gate lower bound to the incumbent.

        Args:
            q: Degree cap.
            count: Lower bound on total segment count.
            cost: Accumulated query and arithmetic leaves already charged.
            limit: Incumbent gate count.

        Returns:
            bool: True if the partial state can still beat ``limit``.
        """
        if self.overhead(q, max(1, count)) + cost < limit:
            return True
        self.pruned += 1
        return False

    def run(self):
        """Return the best certified path, its gate count, and an admissible floor.

        Returns:
            tuple[list[tuple[int, int, _Fit]], int, int]: Optimal or best certified path,
                achieved gate bound, and certified lower bound.

        Raises:
            ValueError: All admissible grid samples are zero.
        """
        seed = self.fit(0, self.size, self.size - 1, nonzero=self.require_flag)
        if seed is None:
            raise ValueError("All admissible grid samples are zero; the target cannot be normalized.")
        best = [(0, self.size, seed)]
        upper = lower = self.gate_count(best)
        for q in range(self.size):
            if self.overhead(q, 1) >= upper:
                break
            farthest = self.endpoints(q)
            greedy = self.greedy(q, farthest)
            if greedy is not None and (cost := self.gate_count(greedy)) < upper:
                best, upper = greedy, cost
            # The relaxed interval graph drops the minimum segment length and the
            # nonzero constraint. Greedy gives an admissible suffix count there.
            remaining = [0] * (self.size + 1)
            for i in range(self.size - 1, -1, -1):
                remaining[i] = 1 + remaining[farthest[i]]
            for m in range(self.n_main + 1) if q else (0,):
                _, path = self.layer(q, m, farthest, remaining, upper, optimistic=False)
                if path is not None:
                    best, upper = path, self.gate_count(path)
                # A known path gives the same lower bound unless an unresolved
                # edge can improve it. Skip the second pass on fully decided layers.
                if any(entry.unknown for entry in self.fits.values()):
                    score, _ = self.layer(q, m, farthest, remaining, min(lower, upper),
                                          optimistic=True)
                    lower = min(lower, score)
        return best, upper, min(lower, upper)


def _finite_fraction(value):
    """Convert a finite real input through its decimal representation.

    Args:
        value: Real or rational scalar.

    Returns:
        Fraction: Exact rational value.

    Raises:
        ValueError: The input is not a finite real number.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, Fraction)):
        raise ValueError("Expected a finite real number.")
    try:
        result = Fraction(str(value))
        if np.isfinite(float(result)):
            return result
    except (ValueError, OverflowError):
        pass
    raise ValueError("Expected a finite real number.")


def _physical_polynomial(fit, coordinates):
    """Return a human-readable exact polynomial in the original coordinate x.

    Args:
        fit: Exact Chebyshev coefficients.
        coordinates: Physical grid coordinates covered by the segment.

    Returns:
        str: Expanded SymPy expression string in ``x``.
    """
    from sympy import I, Symbol, chebyshevt, expand

    x = Symbol("x")
    if len(coordinates) == 1:
        t = 1
    else:
        t = (2*x - coordinates[0] - coordinates[-1]) / (coordinates[-1] - coordinates[0])
    return str(expand(sum((r + I*i) * chebyshevt(k, t)
                          for k, (r, i) in enumerate(zip(fit.real, fit.imag, strict=True)))))


def _materialize(search, path, grid):
    """Create the fitted LocalProblem and retain exact display coefficients.

    Args:
        search: Completed ``_Search`` instance.
        path: Selected sequence of ``(start, stop, _Fit)`` segments.
        grid: Extended physical coordinate grid of ``Fraction`` values.

    Returns:
        tuple: ``(local_problem, fitted_segments, exact_samples, max_exact_error)``.

    Raises:
        ArithmeticError: Exact residual verification or polynomial conversion fails.
    """
    size = search.size
    x_grid = np.array(grid, dtype=float)
    indices = np.arange(size)
    local_segments, fitted_segments = [], []
    samples = np.empty(size, dtype=complex)
    exact_samples = np.empty(size, dtype=complex)
    exact_errors = []
    for label, (start, stop, fit) in enumerate(path):
        left = grid[0] if start == 0 else (grid[start - 1] + grid[start]) / 2
        right = grid[-1] if stop == size else (grid[stop - 1] + grid[stop]) / 2
        text = _physical_polynomial(fit, grid[start:stop])
        fitted_segments.append(FittedSegment(start, stop, float(left), float(right),
                                             fit.real, fit.imag, text))
        kind, included, _ = search.coordinate(start, stop)
        t_grid = _extend_local_grid(start, kind, included, size)
        coefficient = np.array([complex(float(r), float(i))
                                for r, i in zip(fit.real, fit.imag, strict=True)])
        polynomial = Chebyshev(coefficient).convert(kind=Polynomial).trim()
        if polynomial.degree() != fit.degree or not np.isfinite(polynomial.coef).all():
            raise ArithmeticError("The certified polynomial degree cannot be represented for the circuit.")
        components = _split(polynomial)
        mask = (indices >= start) & (indices < stop)
        samples[mask] = polynomial(included)
        diagonals = tuple(component(t_grid) for component in components)
        local_segments.append(LocalSegment(label, text, float(left), float(right),
                                           start, stop, mask, kind, t_grid,
                                           polynomial, components, diagonals))
        for k, t in enumerate(_coordinates(stop - start), start=start):
            row = _chebyshev_row(t, fit.degree)
            target_real, target_imag = search.targets[k]
            fitted_real, fitted_imag = _dot(row, fit.real), _dot(row, fit.imag)
            exact_samples[k] = complex(float(fitted_real), float(fitted_imag))
            real, imag = fitted_real - target_real, fitted_imag - target_imag
            error = real*real + imag*imag
            if error > (search.epsilon**2 if k < search.logical_count else 0):
                raise ArithmeticError("The fitted coefficients failed exact residual verification.")
            if k < search.logical_count:
                exact_errors.append(abs(complex(float(real), float(imag))))
    if not np.all(np.isfinite(samples)) or not np.any(samples):
        raise ArithmeticError("The fitted samples cannot be represented as a nonzero circuit input.")
    local_problem = LocalProblem(search.n_main, x_grid, tuple(local_segments),
                                 tuple(range(len(local_segments))), samples, search.coordinate_encoding)
    return local_problem, tuple(fitted_segments), exact_samples, max(exact_errors)


def fit_grid_values(values, x_range, epsilon, *, min_segment_samples=2, coordinate_encoding="compact"):
    """Fit a sampled vector and minimize the local shared leaf-gate bound.

    Args:
        values: One-dimensional sequence of at least two finite real or complex samples.
        x_range: Increasing finite pair of physical endpoints.
        epsilon: Maximum absolute error on the original samples.
        min_segment_samples: Minimum original samples in any segment containing original
            data. Pure zero-padding segments are exempt.
        coordinate_encoding: Coordinate strategy used in the gate objective.

    Returns:
        GridFitResult: Certified piecewise fit, circuit input and optimality bounds.

    Raises:
        ValueError: The input is invalid or only the zero state is admissible.
        ArithmeticError: A certified solution cannot be represented by the circuit or
            fails validation.
    """
    started = perf_counter()
    _validate_coordinate_encoding(coordinate_encoding)
    data = np.asarray(values, dtype=object)
    if data.ndim != 1 or len(data) < 2:
        raise ValueError("Provide a one-dimensional vector of at least two samples.")
    count = len(data)
    if (isinstance(min_segment_samples, (bool, np.bool_))
            or not isinstance(min_segment_samples, Integral) or not 1 <= min_segment_samples <= count):
        raise ValueError("min_segment_samples must be an integer between 1 and the vector length.")
    try:
        left, right = map(_finite_fraction, x_range)
    except (TypeError, ValueError) as error:
        raise ValueError("x_range must contain two finite real endpoints.") from error
    limit = _finite_fraction(epsilon)
    if left >= right or limit < 0:
        raise ValueError("Require an increasing x_range and nonnegative epsilon.")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Number) for v in data):
        raise ValueError("Samples must be finite real or complex numbers.")
    targets = tuple((_finite_fraction(v.real), _finite_fraction(v.imag)) for v in data)
    size = 1 << (count - 1).bit_length()
    targets += ((Fraction(0), Fraction(0)),) * (size - count)
    step = (right - left) / (count - 1)
    grid = tuple(left + k * step for k in range(size))
    try:
        grid_float = np.array(grid, dtype=float)
    except OverflowError as error:
        raise ValueError("The extended grid must have finite coordinates.") from error
    if not np.isfinite(grid_float).all() or np.any(grid_float[1:] <= grid_float[:-1]):
        raise ValueError("The extended grid requires distinct finite coordinates.")
    search = _Search(targets, count, min_segment_samples, limit, coordinate_encoding)
    path, upper, lower = search.run()
    local_problem, segments, fitted, exact_error = _materialize(search, path, grid)
    if local_shared_leaf_gate_bound(local_problem) != upper:
        raise ArithmeticError("The search and the circuit leaf-gate bound disagree.")
    original = np.array([complex(float(r), float(i)) for r, i in targets[:count]])
    padding = tuple(range(count, size))
    if os.getenv("QSVT_PROFILE") == "1":
        elapsed = perf_counter() - started
        print(f"grid fitting {elapsed:.3f}s | interval judgments {search.judgments} | "
              f"cache hits {search.hits} | pruned states or transitions {search.pruned}")
    return GridFitResult(grid_float[:count].copy(), fitted[:count].copy(), padding, segments, local_problem,
                         exact_error, float(np.max(np.abs(local_problem.samples[:count] - original))),
                         float(np.max(np.abs(local_problem.samples[count:]), initial=0)),
                         upper, lower, "optimal" if lower == upper else "bounded")
