"""Centralized, typed test fixtures for state preparation and grid fitting."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Literal

# Fixture dataclasses.

@dataclass(frozen=True)
class Case:
    """Input fixture for one manual-expression state-preparation case.

    Attributes:
        name: Identifier shown in test and profiling output.
        n_main: Number of data qubits.
        segments: Physical intervals and their polynomial expressions.
        sample_endpoints: Use sampled endpoints to build local coordinates.
    """

    name: str
    n_main: int
    segments: tuple[tuple[float, float, str], ...]
    sample_endpoints: bool = False


@dataclass(frozen=True)
class GridFittingExpected:
    """Expected fitted pieces, leaf-gate count, and padding.

    Attributes:
        segments: Ordered (stop, expression) pairs. The first piece starts at
            zero, and subsequent pieces start at the preceding stop.
        gates: Expected upper bound on the local shared circuit's leaf gates.
        padding: Zero-based indices added to pad the input vector.
        match_expression: Require polynomial equivalence. Set to false when the
            expression is one of several valid witnesses of the same degree.
        status: Expected certification status, or None when it can vary.
        lower_bound: Expected lower bound, defaulting to gates for an optimum.
    """

    segments: tuple[tuple[int, str], ...]
    gates: int
    padding: tuple[int, ...] = ()
    match_expression: bool = True
    status: Literal["optimal", "bounded"] | None = "optimal"
    lower_bound: int | None = None


@dataclass(frozen=True)
class GridFittingCase:
    """Input vector, fitting constraints, and expected result for one test.

    Attributes:
        name: Identifier used in subtest output.
        values: Original real or complex grid samples, without padding.
        epsilon: Maximum absolute residual at an original sample.
        expected: Fitted piece expressions, gate bound, and padding.
        min_segment_samples: Minimum original samples per segment, or None to
            exercise the fitter's default.
        x_range: Physical range of the original samples.
    """

    name: str
    values: tuple[complex | Fraction, ...]
    epsilon: float | Fraction
    expected: GridFittingExpected
    min_segment_samples: int | None = None
    x_range: tuple[float, float] = (0, 1)

    def as_expression_case(self) -> Case:
        """Convert the stored reference pieces to a manual-expression fixture.

        Returns:
            Case: Reference expressions on the padded physical grid, with
                breakpoints halfway between adjacent samples.
        """
        sample_count = len(self.values)
        size = sample_count + len(self.expected.padding)
        left, right = (Fraction(str(bound)) for bound in self.x_range)
        step = (right - left) / (sample_count - 1)
        boundaries = [float(left)]
        for stop, _ in self.expected.segments:
            index = Fraction(2 * stop - 1, 2) if stop < size else size - 1
            boundaries.append(float(left + index * step))
        segments = tuple(
            (boundaries[index], boundaries[index + 1], expression.replace("I", "1j"))
            for index, (_, expression) in enumerate(self.expected.segments)
        )
        return Case(f"{self.name}-expressions", (size - 1).bit_length(), segments, sample_endpoints=True)


@dataclass(frozen=True)
class InvalidInputCase:
    """Fixture for an input that raises ValueError.

    Attributes:
        name: Identifier shown in subtest output.
        target: Entry point or argument being validated.
        args: Arguments used to reproduce the error.
        error_pattern: Optional regular expression for the error message.
    """

    name: str
    target: Literal["problem", "grid_fitting", "min_segment_samples"]
    args: tuple[Any, ...]
    error_pattern: str | None = None


# State preparation cases.

# Minimal 1-qubit identity function for quick smoke testing.
SMOKE = Case(
    "smoke", 1,
    ((-1, 1, "x"),),
)

# Degree-0 complex constant without coordinate oracle queries.
CONSTANT = Case(
    "complex-constant", 1,
    ((0, 1, "3-2j"),),
)

# Default two-segment Notebook example using unaligned clamped coordinates.
NOTEBOOK = Case(
    "notebook", 3,
    ((2, 3, "2*x + 6 + 1j*(x - 2)**2"), (3, 5, "2*x + 12 - 1j*(x - 3)")),
)

# Power-of-two aligned segments showing local coordinates avoid extrapolation blowup.
EXTRAPOLATION = Case(
    "bounded-local-coordinate", 3,
    ((-1, 0, "1"), (0, 1, "(2*x - 1)**4")),
)

# Includes an empty middle interval (1e20) that must be skipped without overflow.
EMPTY = Case(
    "empty-segment", 2,
    ((0, 0.1, "1+x"), (0.1, 0.2, "1e20"), (0.2, 1, "1+x")),
)

# Mixed aligned and clamped segments with odd/even degree parity.
THREE = Case(
    "three-segments", 3,
    ((0, 1, "x-1"), (1, 4, "2+1j*(x-2)**2"), (4, 7, "(x-5)**3-1j*x")),
)

# Four singleton segments exercise zero-reflection local oracles.
FOUR = Case(
    "four-singletons", 2,
    ((0, 0.5, "x+1"), (0.5, 1.5, "1j*x"), (1.5, 2.5, "2-x"), (2.5, 3, "-1j*(x-1)")),
)

# Five aligned segments leaving three unused 3-bit segment-label states.
FIVE = Case(
    "five-segments", 4,
    ((0, 3, "1"), (3, 7, "(x-5)**5/32"), (7, 11, "1j*(x-9)**4/16"),
     (11, 13, "x-12"), (13, 15, "2-1j*x")),
)

SAMPLE_ENDPOINTS = replace(EXTRAPOLATION, name="sample-endpoints", sample_endpoints=True)

PREPARATION_CASES = (
    SMOKE, CONSTANT, NOTEBOOK, EXTRAPOLATION, SAMPLE_ENDPOINTS, EMPTY, THREE, FOUR, FIVE,
)


# Grid fitting cases.

# Six-point cases exercise both the default and a stricter segment floor.
SIX_PAIR_CASE = GridFittingCase(
    "six-samples-pairs", (1, 2, 3, 1, 4, 9), 0,
    GridFittingExpected(((2, "x"), (4, "9 - 2*x"), (6, "5*x - 21"), (8, "0")), 144, (6, 7)),
    x_range=(1, 6),
)

SIX_QUADRATIC_CASE = GridFittingCase(
    "six-samples-min3", (1, 2, 3, 1, 4, 9), 0,
    GridFittingExpected(((3, "x"), (6, "(x - 3)**2"), (8, "0")), 188, (6, 7)),
    min_segment_samples=3, x_range=(1, 6),
)

GRID_SIX_POINT_CASES = (SIX_PAIR_CASE, SIX_QUADRATIC_CASE)

SHORT_PADDING_CASE = GridFittingCase(
    "short-pure-padding", (1, 2, 3), 0,
    GridFittingExpected(((3, "x"), (4, "0")), 67, (3,)),
    min_segment_samples=3, x_range=(1, 3),
)

CROSSING_PADDING_CASE = GridFittingCase(
    "crossing-padding-min3", (1, 2, 3, 4, 5, 6, 0), 0,
    GridFittingExpected((
        (4, "x"),
        (8, "x - 7*(x-5)*(x-6)/2 + 13*(x-5)*(x-6)*(x-7)/6"),
    ), 152, (7,)),
    min_segment_samples=3, x_range=(1, 7),
)

STRICT_PADDING_CASE = GridFittingCase(
    "strict-padding-min4", (1, 2, 3, 4, 5, 6, 0), 0,
    GridFittingExpected((
        (8, "x + (x-1)*(x-2)*(x-3)*(x-4)*(x-5)*(x-6)*(-7/720 + 41*(x-7)/5040)"),
    ), 199, (7,)),
    min_segment_samples=4, x_range=(1, 7),
)

GREEDY_TAIL_CASE = GridFittingCase(
    "greedy-short-tail", (1, 2, 3, 4, 5, 9), 0,
    GridFittingExpected(((4, "x"), (6, "4*x - 15"), (8, "0")), 122, (6, 7)),
    x_range=(1, 6),
)

MORE_SEGMENTS_THAN_GREEDY_CASE = GridFittingCase(
    "three-aligned-beats-greedy", tuple(k if k <= 3 else 2*k - 3 for k in range(16)), 0,
    GridFittingExpected(((4, "x"), (8, "2*x - 3"), (16, "2*x - 3")), 150),
    x_range=(0, 15),
)

RESCALED_SIX_CASE = GridFittingCase(
    "six-samples-rescaled-domain", SIX_PAIR_CASE.values, 0,
    GridFittingExpected(((2, "4*x + 3"), (4, "3 - 8*x"), (6, "20*x - 6"), (8, "0")), 144, (6, 7)),
    x_range=(-0.5, 0.75),
)

GRID_TOLERANCE_CASES = (
    GridFittingCase("real-deg0-tol", (1, 3), 1, GridFittingExpected(((2, "2"),), 22)),
    GridFittingCase("complex-deg0-tol", (1 + 1j, 2 + 2j), 0.75,
                    GridFittingExpected(((2, "3*(1 + I)/2"),), 22, match_expression=False)),
    GridFittingCase("complex-deg1-tol", (1 + 1j, 2 + 2j), 0.6,
                    GridFittingExpected(((2, "(x + 1)*(1 + I)"),), 37, match_expression=False)),
)

REAL_AT_LIMIT_CASE = GridFittingCase(
    "real-decimal-at-limit", (0.1, 0.3), 0.1, GridFittingExpected(((2, "1/5"),), 22),
)

REAL_BELOW_LIMIT_CASE = GridFittingCase(
    "real-decimal-below-limit", (0.1, 0.3), Fraction(1, 10) - Fraction(1, 10**13),
    GridFittingExpected(((2, "x/5 + 1/10"),), 37, match_expression=False),
)

COMPLEX_TANGENT_AT_LIMIT_CASE = GridFittingCase(
    "complex-tangent-at-limit", (0, 3 + 4j), 2.5, GridFittingExpected(((2, "3/2 + 2*I"),), 22),
)

COMPLEX_TANGENT_BELOW_LIMIT_CASE = GridFittingCase(
    "complex-tangent-below-limit", (0, 3 + 4j), Fraction(24999, 10000),
    GridFittingExpected(((2, "(3 + 4*I)*x"),), 37, match_expression=False),
)

COMPLEX_CROSSING_PADDING_CASE = GridFittingCase(
    "complex-crossing-padding", (3 + 0.1j, 2 + 0.1j, 1 + 0.1j), 0.11,
    GridFittingExpected(((4, "3 - 2*x"),), 43, (3,), match_expression=False),
    min_segment_samples=3,
)

ALL_ZERO_POSITIVE_TOL_CASE = GridFittingCase(
    "all-zero-odd-positive-tol", (0, 0, 0), 0.25,
    GridFittingExpected(((3, "1/4"), (4, "0")), 39, (3,), match_expression=False),
    min_segment_samples=3,
)

GRID_NONZERO_WITNESS_CASES = (
    GridFittingCase("nonzero-witness-real-deg0", (1, 2), 2,
                    GridFittingExpected(((2, "1"),), 22, match_expression=False)),
    GridFittingCase("nonzero-witness-real-deg1", (1, -1), 1,
                    GridFittingExpected(((2, "1 - 2*x"),), 37, match_expression=False)),
    GridFittingCase("nonzero-witness-zero-vec", (0, 0), 1,
                    GridFittingExpected(((2, "1/2"),), 22, match_expression=False)),
    GridFittingCase("nonzero-witness-imag-deg1", (1j, -1j), 1,
                    GridFittingExpected(((2, "I*(1 - 2*x)"),), 37,
                                        match_expression=False, status=None)),
)

MOCK_UNKNOWN_BOUNDED_CASE = GridFittingCase(
    "mock-unknown-bounded", (1 + 1j, 2 + 2j), 0.75,
    GridFittingExpected(((2, "(x + 1)*(1 + I)"),), 37, status="bounded", lower_bound=22),
)

MOCK_UNKNOWN_OPTIMAL_CASE = GridFittingCase(
    "mock-unknown-above-incumbent", (1, 1.1, 1, 1.1), 0.1,
    GridFittingExpected(((4, "1"),), 23, match_expression=False),
)

IMAGINARY_POSTSELECTED_CASE = GridFittingCase(
    "postselected-imaginary-vector", (1j, -2j, 3j), 0,
    GridFittingExpected(((4, "I*(-64*x**3/3 + 48*x**2 - 74*x/3 + 1)"),), 83, (3,)),
    min_segment_samples=3,
)

GRID_SIMULATION_CASES = (IMAGINARY_POSTSELECTED_CASE, SIX_QUADRATIC_CASE)

# New gate objectives under the default compact encoding.
COMPACT_FITTING_CASES = (
    replace(SIX_QUADRATIC_CASE, name="compact-six-samples-min3",
            expected=replace(SIX_QUADRATIC_CASE.expected, gates=192)),
    replace(SHORT_PADDING_CASE, name="compact-short-padding",
            expected=replace(SHORT_PADDING_CASE.expected, gates=69)),
    replace(MORE_SEGMENTS_THAN_GREEDY_CASE, name="compact-long-piece",
            expected=GridFittingExpected(((4, "x"), (16, "2*x - 3")), 103)),
)

COMPACT_BREAKPOINT_CASE = GridFittingCase(
    "compact-breakpoint-change", (1, 7, 3, 5, 6, 6, 5, 3), 0,
    GridFittingExpected(((2, "6*x - 5"), (8, "-x**2/2 + 11*x/2 - 9")), 122),
    x_range=(1, 8),
)
THRESHOLD_BREAKPOINT_CASE = replace(
    COMPACT_BREAKPOINT_CASE, name="threshold-breakpoint-reference",
    expected=GridFittingExpected(((2, "6*x - 5"), (4, "2*x - 3"), (6, "6"), (8, "19 - 2*x")), 144),
)

# Paired compact and threshold resource checks on the same polynomials.
COMPACT_PREPARATION_CASES = (
    Case("compact-6+2", 3, ((0, 5.5, "x*x+1j*x"), (5.5, 7, "2-x+2j")), True),
    Case("compact-3+5", 3, ((0, 2.5, "x*x+1j*x"), (2.5, 7, "2-x+2j")), True),
    Case("compact-4+4", 3, ((0, 3.5, "x*x+1j*x"), (3.5, 7, "2-x+2j")), True),
    Case("compact-5+11", 4, ((0, 4.5, "x*x+1j*x"), (4.5, 15, "2-x+2j")), True),
    Case("compact-declared-endpoints", 3, (
        (0, 1.1, "x"), (1.1, 1.5, "100"), (1.5, 4.5, "x*x+1j*x"), (4.5, 7, "2-x"),
    )),
    Case("compact-unaligned-power-of-two", 3,
         ((0, 1.5, "x"), (1.5, 5.5, "x*x"), (5.5, 7, "1j*x")), True),
    Case("compact-constant", 3, ((0, 2.5, "1"), (2.5, 7, "2j")), True),
    Case("compact-singleton", 3, ((0, 0.5, "x+1"), (0.5, 7, "1j*x")), True),
)

GRID_FITTING_CASES = (
    *GRID_SIX_POINT_CASES,
    SHORT_PADDING_CASE,
    CROSSING_PADDING_CASE,
    STRICT_PADDING_CASE,
    GREEDY_TAIL_CASE,
    MORE_SEGMENTS_THAN_GREEDY_CASE,
    RESCALED_SIX_CASE,
    *GRID_TOLERANCE_CASES,
    REAL_AT_LIMIT_CASE,
    REAL_BELOW_LIMIT_CASE,
    COMPLEX_TANGENT_AT_LIMIT_CASE,
    COMPLEX_TANGENT_BELOW_LIMIT_CASE,
    COMPLEX_CROSSING_PADDING_CASE,
    ALL_ZERO_POSITIVE_TOL_CASE,
    *GRID_NONZERO_WITNESS_CASES,
    IMAGINARY_POSTSELECTED_CASE,
)


# Fixed profiling inputs and reference polynomials. The irregular complex
# samples use Random seeds 114 through 118, with all real draws before imaginary
# draws. Each reference polynomial is an independent witness within tolerance.
IRREGULAR_COMPLEX_PROFILE_CASES = (
    GridFittingCase(
        "profile-irregular-complex-114", (
            -2-4j, 4+3j, -4+0j, 0j, 5-4j, -2-4j, 5+2j, 4+1j,
            -5-4j, -3+4j, 3+3j, 3-1j, 5+0j, 3+3j, -1+5j, 4+1j,
        ), 0.75, GridFittingExpected((
            (4, "13*x**3/3 + 13*I*x**3/6 - 20*x**2 - 23*I*x**2/2 + 65*x/3 + 49*I*x/3 - 2 - 4*I"),
            (8, "-11*(x - 4)**3/3 - 13*I*(x - 4)**3/6 + 18*(x - 4)**2 + 19*I*(x - 4)**2/2 - 64*(x - 4)/3 - 22*I*(x - 4)/3 + 5 - 4*I"),
            (12, "-5*(x - 8)**3/3 + I*(x - 8)**3 + 7*(x - 8)**2 - 15*I*(x - 8)**2/2 - 10*(x - 8)/3 + 29*I*(x - 8)/2 - 5 - 4*I"),
            (16, "11*(x - 12)**3/6 - 5*I*(x - 12)**3/6 - 13*(x - 12)**2/2 + 2*I*(x - 12)**2 + 8*(x - 12)/3 + 11*I*(x - 12)/6 + 5"),
        ), 317, match_expression=False), x_range=(0, 15),
    ),
    GridFittingCase(
        "profile-irregular-complex-115", (
            -1+3j, -2-3j, -4-3j, 3-5j, -4-1j, -3j, 3+2j, -1+4j,
            5-2j, 5-3j, -1-3j, 5-3j, 3j, 2-2j, -5-3j, 3+5j,
        ), 0.75, GridFittingExpected((
            (4, "5*x**3/3 - 4*I*x**3/3 - 11*x**2/2 + 7*I*x**2 + 17*x/6 - 35*I*x/3 - 1 + 3*I"),
            (8, "-(x - 4)**3 - 5*I*(x - 4)**3/3 + 5*(x - 4)**2/2 + 17*I*(x - 4)**2/2 + 5*(x - 4)/2 - 53*I*(x - 4)/6 - 4 - I"),
            (12, "3*(x - 8)**3 - I*(x - 8)**3/6 - 12*(x - 8)**2 + I*(x - 8)**2 + 9*(x - 8) - 11*I*(x - 8)/6 + 5 - 2*I"),
            (16, "4*(x - 12)**3 + 5*I*(x - 12)**3/6 - 33*(x - 12)**2/2 - I*(x - 12)**2/2 + 29*(x - 12)/2 - 16*I*(x - 12)/3 + 3*I"),
        ), 317, match_expression=False), x_range=(0, 15),
    ),
    GridFittingCase(
        "profile-irregular-complex-116", (
            4+2j, 3-4j, -1+0j, -5+3j, 5+0j, -4+2j, -3-5j, 2+3j,
            2+3j, -2-4j, -1+1j, 1+2j, 4-3j, 1+5j, 4+3j, -4+0j,
        ), 0.75, GridFittingExpected((
            (4, "x**3/2 - 11*I*x**3/6 - 3*x**2 + 21*I*x**2/2 + 3*x/2 - 44*I*x/3 + 4 + 2*I"),
            (8, "-(x - 4)**3 + 4*I*(x - 4)**3 + 8*(x - 4)**2 - 33*I*(x - 4)**2/2 - 16*(x - 4) + 29*I*(x - 4)/2 + 5"),
            (12, "-2*(x - 8)**3/3 - 8*I*(x - 8)**3/3 + 9*(x - 8)**2/2 + 14*I*(x - 8)**2 - 47*(x - 8)/6 - 55*I*(x - 8)/3 + 2 + 3*I"),
            (16, "-17*(x - 12)**3/6 + 3*I*(x - 12)**3/2 + 23*(x - 12)**2/2 - 19*I*(x - 12)**2/2 - 35*(x - 12)/3 + 16*I*(x - 12) + 4 - 3*I"),
        ), 317, match_expression=False), x_range=(0, 15),
    ),
    GridFittingCase(
        "profile-irregular-complex-117", (
            -2-3j, -3+0j, -3+1j, -2-4j, 1-3j, -3+1j, 3+1j, 1+5j,
            -4+1j, 3+1j, 4-5j, -3j, 1j, 2+5j, 5-3j, -5+4j,
        ), 0.75, GridFittingExpected((
            (4, "x**2/2 - 3*x/2 - 2 + I*(-2*x**2 + 6*x - 7/2)"),
            (8, "-3*(x - 4)**3 + 4*I*(x - 4)**3/3 + 14*(x - 4)**2 - 6*I*(x - 4)**2 - 15*(x - 4) + 26*I*(x - 4)/3 + 1 - 3*I"),
            (12, "(x - 8)**3/6 + 7*I*(x - 8)**3/3 - 7*(x - 8)**2/2 - 10*I*(x - 8)**2 + 31*(x - 8)/3 + 23*I*(x - 8)/3 - 4 + I"),
            (16, "-7*(x - 12)**3/3 + 9*I*(x - 12)**3/2 + 15*(x - 12)**2/2 - 39*I*(x - 12)**2/2 - 19*(x - 12)/6 + 19*I*(x - 12) + I"),
        ), 317, match_expression=False), x_range=(0, 15),
    ),
    GridFittingCase(
        "profile-irregular-complex-118", (
            5+3j, -3-3j, -1+4j, -4+5j, 3j, -1-5j, -5-2j, -1+4j,
            -3j, -5+1j, 4-1j, 2-4j, 3+4j, 4-5j, 3j, 4+5j,
        ), 0.75, GridFittingExpected((
            (4, "-5*x**3/2 - 19*I*x**3/6 + 25*x**2/2 + 16*I*x**2 - 18*x - 113*I*x/6 + 5 + 3*I"),
            (8, "11*(x - 4)**3/6 - 4*I*(x - 4)**3/3 - 7*(x - 4)**2 + 19*I*(x - 4)**2/2 + 25*(x - 4)/6 - 97*I*(x - 4)/6 + 3*I"),
            (12, "-25*(x - 8)**3/6 + 5*I*(x - 8)**3/6 + 39*(x - 8)**2/2 - 11*I*(x - 8)**2/2 - 61*(x - 8)/3 + 26*I*(x - 8)/3 - 3*I"),
            (16, "13*(x - 12)**3/6 - 23*I*(x - 12)**3/6 - 9*(x - 12)**2 + 20*I*(x - 12)**2 + 47*(x - 12)/6 - 151*I*(x - 12)/6 + 3 + 4*I"),
        ), 317, match_expression=False), x_range=(0, 15),
    ),
)

PROFILE_IRREGULAR_REAL_CASE = GridFittingCase(
    "profile-irregular-real", (-2, 4, -4, 0, 5, -2, 5, 4, -5, -3, 3, 3, 5, 3, -1, 4), 0.5,
    GridFittingExpected((
        (4, "13*x**3/3 - 20*x**2 + 65*x/3 - 2"),
        (8, "-11*(x - 4)**3/3 + 18*(x - 4)**2 - 64*(x - 4)/3 + 5"),
        (12, "-5*(x - 8)**3/3 + 7*(x - 8)**2 - 10*(x - 8)/3 - 5"),
        (16, "11*(x - 12)**3/6 - 13*(x - 12)**2/2 + 8*(x - 12)/3 + 5"),
    ), 317, match_expression=False), x_range=(0, 15),
)

PROFILE_EXACT_CUBIC_CASE = GridFittingCase(
    "profile-exact-cubic", tuple(3*k**3 - 4*k + 2 for k in range(256)), 0,
    GridFittingExpected(((256, "3*x**3 - 4*x + 2"),), 179), x_range=(0, 255),
)

# Noise in tenths, stored independently of Python's random generator.
_PROFILE_SMOOTH_NOISE = (
    (1, 0), (-1, 0), (1, -1), (0, 1), (0, 1), (-1, -1), (-1, 1), (1, 1), (0, 0), (-1, 1), (-1, 0),
    (0, -1), (1, -1), (-1, 0), (0, -1), (-1, 0), (-1, 0), (0, -1), (-1, -1), (-1, 0), (-1, -1), (1, 0),
    (0, 0), (0, -1), (0, 0), (1, -1), (-1, -1), (0, 1), (1, -1), (1, 0), (-1, -1), (0, 0),
)
PROFILE_SMOOTH_COMPLEX_CASE = GridFittingCase(
    "profile-smooth-complex",
    tuple(complex(2*k + r/10, -k + i/10) for k, (r, i) in enumerate(_PROFILE_SMOOTH_NOISE)),
    0.2, GridFittingExpected(((32, "(2 - I)*x"),), 61, match_expression=False), x_range=(0, 31),
)

GRID_FITTING_PROFILE_CASES = (
    *IRREGULAR_COMPLEX_PROFILE_CASES, PROFILE_IRREGULAR_REAL_CASE,
    PROFILE_EXACT_CUBIC_CASE, PROFILE_SMOOTH_COMPLEX_CASE,
)

# Twenty evenly spaced lengths from 100 to 1000, each with its own fixed seed.
LARGE_COMPLEX_PROFILE_TRIALS = tuple(
    (4242 + index, 100 + round(900 * index / 19)) for index in range(20)
)

# Run these reference polynomials through the manual-expression pipeline as well.
GRID_EXPRESSION_CASES = (
    *GRID_SIX_POINT_CASES, COMPLEX_CROSSING_PADDING_CASE, IMAGINARY_POSTSELECTED_CASE,
    IRREGULAR_COMPLEX_PROFILE_CASES[0], IRREGULAR_COMPLEX_PROFILE_CASES[3],
)


# Invalid input cases.

INVALID_PROBLEM_CASES = (
    InvalidInputCase("non-polynomial", "problem", (2, [(0, 1, "sin(x)")]), r"Segment 1"),
    InvalidInputCase("interval-gap", "problem", (2, [(0, 0.4, "1"), (0.5, 1, "2")]), r"Segment 2.*gap or overlap"),
    InvalidInputCase("interval-overlap", "problem", (2, [(0, 0.6, "1"), (0.5, 1, "2")]), r"Segment 2.*gap or overlap"),
    InvalidInputCase("all-zero-samples", "problem", (2, [(0, 1, "0")]), r"All grid samples are zero"),
)

INVALID_GRID_CASES = (
    InvalidInputCase("empty-values", "grid_fitting", ([], (0, 1), 0)),
    InvalidInputCase("degenerate-range", "grid_fitting", ([1, 2], (1, 1), 0)),
    InvalidInputCase("infinite-value", "grid_fitting", ([1, float("inf")], (0, 1), 0)),
    InvalidInputCase("negative-epsilon", "grid_fitting", ([1, 2], (0, 1), -1)),
    InvalidInputCase("nested-values", "grid_fitting", ([[1, 2]], (0, 1), 0)),
    InvalidInputCase("boolean-value", "grid_fitting", ([True, 2], (0, 1), 0)),
    InvalidInputCase("nan-imag-value", "grid_fitting", ([1, complex(0, float("nan"))], (0, 1), 0)),
    InvalidInputCase("three-element-range", "grid_fitting", ([1, 2], (0, 1, 2), 0)),
    InvalidInputCase("nan-epsilon", "grid_fitting", ([1, 2], (0, 1), float("nan"))),
    InvalidInputCase("exact-zero-vector", "grid_fitting", ([0, 0], (0, 1), 0), "cannot be normalized"),
)

INVALID_MIN_SAMPLES_CASES = tuple(
    InvalidInputCase(f"invalid-min-samples-{minimum!r}", "min_segment_samples",
                     ([1, 2], (0, 1), 0, minimum), "min_segment_samples")
    for minimum in (True, 0, 3, 1.5)
)

INVALID_INPUT_CASES = (
    *INVALID_PROBLEM_CASES,
    *INVALID_GRID_CASES,
    *INVALID_MIN_SAMPLES_CASES,
)

ALL_CASES = (
    *PREPARATION_CASES, *COMPACT_PREPARATION_CASES, *GRID_FITTING_CASES,
    *GRID_FITTING_PROFILE_CASES, *COMPACT_FITTING_CASES,
    COMPACT_BREAKPOINT_CASE, THRESHOLD_BREAKPOINT_CASE,
    MOCK_UNKNOWN_BOUNDED_CASE, MOCK_UNKNOWN_OPTIMAL_CASE,
    *INVALID_INPUT_CASES,
)
