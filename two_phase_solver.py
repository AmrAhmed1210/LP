"""
Two-phase simplex method for LPs with mixed constraint types.
"""

from __future__ import annotations

import copy
from typing import List, Sequence, Tuple, Union

import numpy as np

from simplex_engine import (
    TOL,
    pivot,
    run_primal_simplex,
    solve_simplex,
)

ArrayLike = Union[Sequence[float], np.ndarray]
MatrixLike = Union[Sequence[Sequence[float]], np.ndarray]


def _validate_senses(senses: Sequence[str], m: int) -> List[str]:
    """Normalize and validate constraint sense strings."""
    if len(senses) != m:
        raise ValueError("Length of senses must equal number of constraints.")
    out: List[str] = []
    for s in senses:
        t = str(s).strip()
        if t not in ("<=", ">=", "="):
            raise ValueError(f'Invalid constraint sense "{s}". Use <=, >=, or =.')
        out.append(t)
    return out


def solve_two_phase(
    c: ArrayLike,
    A: MatrixLike,
    b: ArrayLike,
    senses: Sequence[str],
) -> Tuple[
    List[np.ndarray],
    List[np.ndarray],
    np.ndarray | None,
    float | None,
    bool,
]:
    """
    Solve a linear program with the two-phase simplex method.

    Maximizes ``c^T x`` subject to mixed constraints
    ``A_i x  (<=|>=|=)  b_i``, ``x >= 0``.
    Artificial variables are introduced for ``>=`` and ``=`` rows.
    Phase 1 minimizes the sum of artificials via the shared simplex pivot
    engine; if the Phase-1 optimum is not zero the problem is infeasible.
    Phase 2 drops artificial columns and re-optimizes the original objective.

    Parameters
    ----------
    c : array-like
        Objective coefficients (maximization).
    A : array-like
        Constraint matrix (m x n).
    b : array-like
        Right-hand side.
    senses : sequence of str
        One of ``"<="``, ``">="``, ``"="`` per constraint.

    Returns
    -------
    phase1_steps : list of np.ndarray
        Tableaux from Phase 1 (including initial).
    phase2_steps : list of np.ndarray
        Tableaux from Phase 2 (empty if infeasible after Phase 1).
    x_star : np.ndarray or None
        Optimal decision variables.
    z_star : float or None
        Optimal objective value.
    feasible : bool
        False when Phase 1 proves infeasibility (or other failure).
    """
    c_arr = np.asarray(c, dtype=float).reshape(-1)
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float).reshape(-1)

    if A_arr.ndim != 2:
        raise ValueError("A must be 2-dimensional.")
    m, n = A_arr.shape
    if b_arr.size != m:
        raise ValueError("b length must match number of rows of A.")
    if c_arr.size != n:
        raise ValueError("c length must match number of columns of A.")

    senses_n = _validate_senses(senses, m)

    # Pure Ax <= b with b >= 0: delegate entirely to solve_simplex (Phase 2 only).
    if all(s == "<=" for s in senses_n) and np.all(b_arr >= -TOL):
        steps, x_star, z_star, status = solve_simplex(c_arr, A_arr, b_arr, sense="max")
        ok = status == "optimal"
        return steps[:1] if steps else [], steps, x_star, z_star, ok

    # Make RHS non-negative by multiplying rows by -1 when needed.
    A_work = A_arr.copy()
    b_work = b_arr.copy()
    sense_work = list(senses_n)
    for i in range(m):
        if b_work[i] < 0:
            A_work[i, :] *= -1
            b_work[i] *= -1
            if sense_work[i] == "<=":
                sense_work[i] = ">="
            elif sense_work[i] == ">=":
                sense_work[i] = "<="
            # "=" stays "="

    # Count structural columns: x | slacks | surplus | artificials
    n_slack = sum(1 for s in sense_work if s == "<=")
    n_surplus = sum(1 for s in sense_work if s == ">=")
    n_artificial = sum(1 for s in sense_work if s in (">=", "="))

    n_total = n + n_slack + n_surplus + n_artificial
    # Tableau: m constraint rows + 1 Phase-1 objective row; columns + RHS
    tableau = np.zeros((m + 1, n_total + 1), dtype=float)
    basic_vars: List[int] = [-1] * m

    slack_col = n
    surplus_col = n + n_slack
    art_col = n + n_slack + n_surplus
    artificial_cols: List[int] = []

    s_ptr = slack_col
    u_ptr = surplus_col
    a_ptr = art_col

    for i in range(m):
        tableau[i, :n] = A_work[i, :]
        tableau[i, -1] = b_work[i]
        if sense_work[i] == "<=":
            tableau[i, s_ptr] = 1.0
            basic_vars[i] = s_ptr
            s_ptr += 1
        elif sense_work[i] == ">=":
            tableau[i, u_ptr] = -1.0  # surplus
            tableau[i, a_ptr] = 1.0  # artificial
            basic_vars[i] = a_ptr
            artificial_cols.append(a_ptr)
            u_ptr += 1
            a_ptr += 1
        else:  # "="
            tableau[i, a_ptr] = 1.0
            basic_vars[i] = a_ptr
            artificial_cols.append(a_ptr)
            a_ptr += 1

    # Phase 1 objective: minimize sum of artificials
    # Use max convention with obj row = +sum(artificial rows) reduced:
    # w_row starts as zeros then we subtract artificial basic rows so that
    # artificial basic columns become 0 and RHS = -sum(b of art rows)...
    # We store Phase-1 as maximize -W where W = sum a_i, i.e. obj row tracks -W
    # with entering = most negative. Equivalent setup: set obj coeffs of
    # artificials to +1 for minimization of W, then convert to max of -W
    # by putting +1 on artificials in the "max-convention" obj row... 
    #
    # Standard textbook: Phase 1 min W = 1^T a.
    # In our max-convention tableau (entering = most negative), obj row for
    # maximizing -W has coefficients of artificials = +1 initially, then
    # eliminate basic artificials: obj := obj - sum(rows with basic artificial).
    # Then RHS of obj = -W, and optimal when obj row >= 0 and W=0 => RHS=0.

    if n_artificial == 0:
        # Already a BFS with only slacks — skip Phase 1 feasibility LP.
        phase1_steps: List[np.ndarray] = [copy.deepcopy(tableau)]
        # Set original objective directly for Phase 2
        phase2_steps, x_star, z_star, ok = _phase2_from_tableau(
            tableau, basic_vars, c_arr, n, artificial_cols
        )
        return phase1_steps, phase2_steps, x_star, z_star, ok

    # Initialize Phase-1 objective row (max -W convention)
    for j in artificial_cols:
        tableau[-1, j] = 1.0
    for i in range(m):
        if basic_vars[i] in artificial_cols:
            tableau[-1, :] -= tableau[i, :]

    phase1_steps, _x1, _z1, status1, basis1 = run_primal_simplex(
        tableau,
        basic_vars,
        n_decision=n,
        sense="max",  # Phase-1 tableau already in max(-W) form
    )

    if status1 != "optimal":
        return phase1_steps, [], None, None, False

    # W* = -obj_RHS in our convention; require W* ≈ 0
    final_p1 = phase1_steps[-1]
    w_star = -final_p1[-1, -1]
    if w_star > TOL * 10:
        return phase1_steps, [], None, None, False

    # Drive any remaining basic artificials out if possible (degenerate W=0)
    tab = final_p1.copy()
    basis = list(basis1)
    art_set = set(artificial_cols)
    for i, var in enumerate(basis):
        if var not in art_set:
            continue
        # Look for a non-artificial pivot in this row
        pivot_col = -1
        for j in range(n_total):
            if j in art_set:
                continue
            if abs(tab[i, j]) > TOL:
                pivot_col = j
                break
        if pivot_col >= 0:
            pivot(tab, i, pivot_col)
            basis[i] = pivot_col
            phase1_steps.append(copy.deepcopy(tab))

    # If an artificial is still basic with zero row activity on non-arts,
    # the row is redundant; we still drop artificial columns for Phase 2.
    phase2_steps, x_star, z_star, ok = _phase2_from_tableau(
        tab, basis, c_arr, n, artificial_cols
    )
    return phase1_steps, phase2_steps, x_star, z_star, ok


def _phase2_from_tableau(
    tableau: np.ndarray,
    basic_vars: List[int],
    c: np.ndarray,
    n: int,
    artificial_cols: Sequence[int],
) -> Tuple[List[np.ndarray], np.ndarray | None, float | None, bool]:
    """
    Drop artificial columns, install the original (max) objective, and optimize.

    Uses the shared primal simplex engine on the reduced tableau.
    """
    art_set = set(artificial_cols)
    keep_cols = [j for j in range(tableau.shape[1] - 1) if j not in art_set]
    keep_cols.append(tableau.shape[1] - 1)  # RHS

    # Map old column index -> new column index
    old_to_new = {old: new for new, old in enumerate(keep_cols[:-1])}

    reduced = tableau[:, keep_cols].copy()
    # Rebuild objective row for maximize c^T x (max convention => -c on x)
    reduced[-1, :] = 0.0
    for j_old in range(n):
        if j_old in old_to_new:
            reduced[-1, old_to_new[j_old]] = -c[j_old]

    # Remap basis; skip rows still basic in an artificial (should be zero rows)
    new_basis: List[int] = []
    rows_keep: List[int] = []
    for i, var in enumerate(basic_vars):
        if var in art_set:
            # Redundant constraint row — drop if RHS ~ 0
            if abs(tableau[i, -1]) > TOL * 10:
                return [], None, None, False
            continue
        rows_keep.append(i)
        new_basis.append(old_to_new[var])

    rows_keep.append(reduced.shape[0] - 1)  # objective row
    reduced = reduced[rows_keep, :]

    # Clear basic columns in the objective row (pricing)
    for i, var in enumerate(new_basis):
        coef = reduced[-1, var]
        if abs(coef) > TOL:
            reduced[-1, :] -= coef * reduced[i, :]

    steps, x_star, z_star, status, _b = run_primal_simplex(
        reduced, new_basis, n_decision=n, sense="max"
    )
    if status != "optimal":
        return steps, None, None, False
    return steps, x_star, z_star, True
