"""
Core reusable simplex / pivoting logic.

Independent of Streamlit and of specialized methods (two-phase, cutting plane).
Those modules call this engine as a black box or via the shared tableau helpers.
"""

from __future__ import annotations

import copy
from typing import List, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[Sequence[float], np.ndarray]
MatrixLike = Union[Sequence[Sequence[float]], np.ndarray]

TOL = 1e-9
MAX_ITER = 200


def _as_1d(x: ArrayLike) -> np.ndarray:
    """Convert input to a 1-D float64 NumPy array."""
    arr = np.asarray(x, dtype=float).reshape(-1)
    return arr


def _as_2d(A: MatrixLike) -> np.ndarray:
    """Convert input to a 2-D float64 NumPy array."""
    arr = np.asarray(A, dtype=float)
    if arr.ndim != 2:
        raise ValueError("Constraint matrix A must be 2-dimensional.")
    return arr


def build_standard_tableau(
    c: ArrayLike,
    A: MatrixLike,
    b: ArrayLike,
    sense: str = "max",
) -> Tuple[np.ndarray, int, int, List[int]]:
    """
    Convert Ax <= b, x >= 0 into a simplex tableau with slack variables.

    Parameters
    ----------
    c : array-like
        Objective coefficients (length n).
    A : array-like
        Constraint coefficient matrix (m x n).
    b : array-like
        Right-hand side (length m).
    sense : {"max", "min"}
        Optimization sense.

    Returns
    -------
    tableau : np.ndarray
        Shape (m + 1, n + m + 1). Last column is RHS; last row is objective.
    n : int
        Number of decision variables.
    m : int
        Number of constraints / slack variables.
    basic_vars : list of int
        Column indices of basic variables (initially the slacks).
    """
    c_arr = _as_1d(c)
    A_arr = _as_2d(A)
    b_arr = _as_1d(b)

    if A_arr.shape[0] != b_arr.size:
        raise ValueError("A rows must match length of b.")
    if A_arr.shape[1] != c_arr.size:
        raise ValueError("A columns must match length of c.")

    sense = sense.lower().strip()
    if sense not in ("max", "min"):
        raise ValueError('sense must be "max" or "min".')

    n = c_arr.size
    m = b_arr.size

    # Objective row stores reduced costs for maximization convention:
    # entering var = most negative entry. For min, store +c so we maximize -c.
    obj = -c_arr.copy() if sense == "max" else c_arr.copy()

    tableau = np.zeros((m + 1, n + m + 1), dtype=float)
    tableau[:m, :n] = A_arr
    tableau[:m, n : n + m] = np.eye(m)
    tableau[:m, -1] = b_arr
    tableau[m, :n] = obj
    # slack obj coeffs and RHS of obj row already 0

    basic_vars = list(range(n, n + m))
    return tableau, n, m, basic_vars


def select_entering(obj_row: np.ndarray, tol: float = TOL) -> int:
    """
    Select entering variable (most negative coefficient in the objective row).

    Parameters
    ----------
    obj_row : np.ndarray
        Objective row excluding the RHS entry.
    tol : float
        Numerical tolerance.

    Returns
    -------
    int
        Column index of entering variable, or -1 if optimal.
    """
    if obj_row.size == 0:
        return -1
    j = int(np.argmin(obj_row))
    if obj_row[j] >= -tol:
        return -1
    return j


def select_leaving(
    column: np.ndarray,
    rhs: np.ndarray,
    tol: float = TOL,
) -> int:
    """
    Minimum-ratio test to select the leaving basic variable.

    Parameters
    ----------
    column : np.ndarray
        Pivot column (constraint rows only).
    rhs : np.ndarray
        Current RHS (constraint rows only).
    tol : float
        Numerical tolerance.

    Returns
    -------
    int
        Row index of leaving variable, or -1 if unbounded.
    """
    ratios = []
    for i in range(column.size):
        if column[i] > tol:
            ratios.append((rhs[i] / column[i], i))
        else:
            ratios.append((np.inf, i))
    best_ratio, best_i = min(ratios, key=lambda t: (t[0], t[1]))
    if not np.isfinite(best_ratio):
        return -1
    return int(best_i)


def pivot(tableau: np.ndarray, row: int, col: int) -> np.ndarray:
    """
    Perform a Jordan pivot on tableau[row, col] in-place and return tableau.

    Parameters
    ----------
    tableau : np.ndarray
        Full simplex tableau.
    row : int
        Pivot row.
    col : int
        Pivot column.

    Returns
    -------
    np.ndarray
        The pivoted tableau (same object as input).
    """
    piv = tableau[row, col]
    if abs(piv) < TOL:
        raise ValueError("Pivot element is numerically zero.")
    tableau[row, :] = tableau[row, :] / piv
    for i in range(tableau.shape[0]):
        if i == row:
            continue
        tableau[i, :] = tableau[i, :] - tableau[i, col] * tableau[row, :]
    return tableau


def extract_solution(
    tableau: np.ndarray,
    basic_vars: Sequence[int],
    n_decision: int,
    sense: str = "max",
) -> Tuple[np.ndarray, float]:
    """
    Read decision-variable values and objective value from a final tableau.

    Parameters
    ----------
    tableau : np.ndarray
        Final simplex tableau.
    basic_vars : sequence of int
        Basic variable column indices per constraint row.
    n_decision : int
        Number of original decision variables.
    sense : {"max", "min"}
        Original optimization sense (affects sign of z for min problems
        when the objective row was set up as +c).

    Returns
    -------
    x_star : np.ndarray
        Values of the first n_decision variables.
    z_star : float
        Optimal objective value in the original sense.
    """
    x = np.zeros(n_decision, dtype=float)
    rhs = tableau[:-1, -1]
    for row_idx, var_idx in enumerate(basic_vars):
        if var_idx < n_decision:
            x[var_idx] = rhs[row_idx]

    # With obj row initialized to -c (max) or +c (min = max of -c), the RHS of
    # the objective row equals the value of the quantity being maximized.
    z_maximized = float(tableau[-1, -1])
    if sense.lower().strip() == "max":
        z_star = z_maximized
    else:
        # Maximized -c^T x, so tableau RHS = -c^T x* and true min value is -RHS.
        z_star = -z_maximized
    return x, float(z_star)


def run_primal_simplex(
    tableau: np.ndarray,
    basic_vars: List[int],
    n_decision: int,
    sense: str = "max",
    max_iter: int = MAX_ITER,
) -> Tuple[List[np.ndarray], np.ndarray | None, float | None, str, List[int]]:
    """
    Run primal simplex iterations on an existing tableau.

    Parameters
    ----------
    tableau : np.ndarray
        Initial tableau (will not be mutated; copies are pivoted).
    basic_vars : list of int
        Initial basic variable indices (mutated copy used internally).
    n_decision : int
        Number of original decision variables (for solution extraction).
    sense : {"max", "min"}
        Original sense (for extracting z_star correctly).
    max_iter : int
        Safety iteration limit.

    Returns
    -------
    steps : list of np.ndarray
        Deep copy of the tableau at each iteration, including the initial one.
    x_star : np.ndarray or None
    z_star : float or None
    status : {"optimal", "unbounded", "infeasible", "iteration_limit"}
    basic_vars : list of int
        Final basis.
    """
    tab = tableau.astype(float).copy()
    basis = list(basic_vars)
    steps: List[np.ndarray] = [copy.deepcopy(tab)]

    # Initial primal infeasibility (negative RHS)
    if np.any(tab[:-1, -1] < -TOL):
        return steps, None, None, "infeasible", basis

    for _ in range(max_iter):
        obj_row = tab[-1, :-1]
        entering = select_entering(obj_row)
        if entering < 0:
            x_star, z_star = extract_solution(tab, basis, n_decision, sense)
            return steps, x_star, z_star, "optimal", basis

        leaving = select_leaving(tab[:-1, entering], tab[:-1, -1])
        if leaving < 0:
            return steps, None, None, "unbounded", basis

        pivot(tab, leaving, entering)
        basis[leaving] = entering
        steps.append(copy.deepcopy(tab))

    return steps, None, None, "iteration_limit", basis


def select_dual_leaving(rhs: np.ndarray, tol: float = TOL) -> int:
    """
    Select leaving row for dual simplex (most negative RHS).

    Parameters
    ----------
    rhs : np.ndarray
        Current RHS of constraint rows.
    tol : float
        Numerical tolerance.

    Returns
    -------
    int
        Leaving row index, or -1 if dual-feasible (all RHS >= 0).
    """
    i = int(np.argmin(rhs))
    if rhs[i] >= -tol:
        return -1
    return i


def select_dual_entering(
    tableau: np.ndarray,
    leave_row: int,
    tol: float = TOL,
) -> int:
    """
    Dual ratio test to select entering column.

    Parameters
    ----------
    tableau : np.ndarray
        Full tableau.
    leave_row : int
        Pivot (leaving) row.
    tol : float
        Numerical tolerance.

    Returns
    -------
    int
        Entering column index, or -1 if dual-unbounded (primal infeasible).
    """
    row = tableau[leave_row, :-1]
    obj = tableau[-1, :-1]
    best_j = -1
    best_ratio = np.inf
    for j in range(row.size):
        if row[j] < -tol:
            ratio = abs(obj[j] / row[j])
            if ratio < best_ratio - tol or (
                abs(ratio - best_ratio) <= tol and (best_j < 0 or j < best_j)
            ):
                best_ratio = ratio
                best_j = j
    return best_j


def run_dual_simplex(
    tableau: np.ndarray,
    basic_vars: List[int],
    n_decision: int,
    sense: str = "max",
    max_iter: int = MAX_ITER,
) -> Tuple[List[np.ndarray], np.ndarray | None, float | None, str, List[int]]:
    """
    Run dual simplex on a tableau that may have negative RHS (primal infeasible)
    but an optimal-looking objective row (dual feasible).

    Used after adding Gomory cuts. Falls back to reporting infeasible if a
    dual pivot cannot be found.

    Parameters
    ----------
    tableau : np.ndarray
        Starting tableau.
    basic_vars : list of int
        Current basis.
    n_decision : int
        Number of decision variables.
    sense : {"max", "min"}
        Original optimization sense.
    max_iter : int
        Safety iteration limit.

    Returns
    -------
    steps, x_star, z_star, status, basic_vars
        Same convention as :func:`run_primal_simplex`.
    """
    tab = tableau.astype(float).copy()
    basis = list(basic_vars)
    steps: List[np.ndarray] = [copy.deepcopy(tab)]

    for _ in range(max_iter):
        leaving = select_dual_leaving(tab[:-1, -1])
        if leaving < 0:
            # Primal feasible: finish with primal simplex if needed
            extra, x_star, z_star, status, basis = run_primal_simplex(
                tab, basis, n_decision, sense=sense, max_iter=max_iter
            )
            # Avoid duplicating the current tableau as the first "extra" step
            steps.extend(extra[1:])
            return steps, x_star, z_star, status, basis

        entering = select_dual_entering(tab, leaving)
        if entering < 0:
            return steps, None, None, "infeasible", basis

        pivot(tab, leaving, entering)
        basis[leaving] = entering
        steps.append(copy.deepcopy(tab))

    return steps, None, None, "iteration_limit", basis


def solve_simplex(
    c: ArrayLike,
    A: MatrixLike,
    b: ArrayLike,
    sense: str = "max",
) -> Tuple[List[np.ndarray], np.ndarray | None, float | None, str]:
    """
    Solve a linear program with the (primal) simplex method.

    Form handled: optimize ``c^T x`` subject to ``A x <= b``, ``x >= 0``.
    Slack variables are added internally to reach standard form. A deep copy of
    the tableau is stored after every pivot in ``steps`` (including the initial
    tableau) so a GUI can display Iteration 1, 2, 3, ... without recomputation.

    Parameters
    ----------
    c : array-like
        Objective coefficients.
    A : array-like
        Constraint matrix (m x n).
    b : array-like
        Right-hand side vector.
    sense : {"max", "min"}
        Whether to maximize or minimize.

    Returns
    -------
    steps : list of np.ndarray
        Tableau snapshots for each iteration.
    x_star : np.ndarray or None
        Optimal decision variables, or None on failure.
    z_star : float or None
        Optimal objective value, or None on failure.
    status : str
        ``"optimal"``, ``"unbounded"``, ``"infeasible"``, or ``"iteration_limit"``.
    """
    sense = sense.lower().strip()
    tableau, n, _m, basic_vars = build_standard_tableau(c, A, b, sense=sense)
    steps, x_star, z_star, status, _basis = run_primal_simplex(
        tableau, basic_vars, n_decision=n, sense=sense
    )
    return steps, x_star, z_star, status
