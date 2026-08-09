"""
Gomory cutting-plane method for integer linear programs.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import numpy as np

from simplex_engine import (
    TOL,
    build_standard_tableau,
    run_dual_simplex,
    run_primal_simplex,
    solve_simplex,
)

ArrayLike = Union[Sequence[float], np.ndarray]
MatrixLike = Union[Sequence[Sequence[float]], np.ndarray]

INT_TOL = 1e-6


def _fractional_part(val: float) -> float:
    """Return {val} in [0, 1), robust near integers."""
    f = val - np.floor(val)
    if f < INT_TOL:
        return 0.0
    if 1.0 - f < INT_TOL:
        return 0.0
    return float(f)


def _is_integer_vector(x: np.ndarray, tol: float = INT_TOL) -> bool:
    """True if every entry of x is within tol of an integer."""
    return bool(np.all(np.abs(x - np.round(x)) <= tol))


def _choose_source_row(
    tableau: np.ndarray,
    basic_vars: Sequence[int],
    n_decision: int,
) -> int:
    """
    Pick the basic row whose RHS has the largest fractional part among
    decision-variable basics (prefer those); otherwise any basic row.
    """
    best_row = -1
    best_frac = 0.0
    # Prefer rows where the basic variable is a decision variable
    for prefer_decision in (True, False):
        best_row = -1
        best_frac = 0.0
        for i, var in enumerate(basic_vars):
            if prefer_decision and var >= n_decision:
                continue
            frac = _fractional_part(float(tableau[i, -1]))
            if frac > best_frac + TOL:
                best_frac = frac
                best_row = i
        if best_row >= 0 and best_frac > INT_TOL:
            return best_row
    return best_row


def _gomory_cut_from_row(tableau: np.ndarray, row: int) -> np.ndarray:
    """
    Build a Gomory fractional cut coefficients for nonbasic form:

        sum_j f_j x_j - s = f_0
    stored as a new tableau row (without the new slack column yet):
        coeffs on existing columns | RHS = -f_0
    so that after adding slack s (>=0): sum f_j x_j - s = f_0,
    written as sum f_j x_j - s - f_0 = 0, with initial s basic giving
    RHS negative: -f_0 (dual-simplex ready).

    Cut: sum f_j x_j >= f_0  =>  -sum f_j x_j + s = -f_0  with s slack for >=,
    equivalently in <= form after moving: for dual simplex we add
    row: [f_j on all cols including basics which have f=0] with RHS f_0
    and a new slack with coefficient -1? Standard insertion:

    From source row: x_B + sum ā_j x_j = b̄
    Cut: sum {ā_j} x_j >= {b̄}
    Introduce slack s >= 0: sum {ā_j} x_j - s = {b̄}
    Put s as basic: -sum {ā_j} x_j + s = -{b̄}  wait:

    If we write: s = sum {ā_j} x_j - {b̄}, for s to be basic with nonbasics = 0,
    s = -{b̄} < 0, so row in tableau:
      -{ā_j} on nonbasics (and 0 on basics), +1 on s, RHS = -{b̄}

    Equivalently coefficients on existing columns = -frac(ā_j), RHS = -frac(b̄),
    then append slack column with 1.
    """
    row_data = tableau[row, :]
    n_cols = tableau.shape[1] - 1
    new_coeffs = np.zeros(n_cols, dtype=float)
    for j in range(n_cols):
        new_coeffs[j] = -_fractional_part(float(row_data[j]))
    new_rhs = -_fractional_part(float(row_data[-1]))
    return np.concatenate([new_coeffs, [new_rhs]])


def _cut_description(
    tableau: np.ndarray,
    row: int,
    n_decision: int,
) -> str:
    """Human-readable Gomory cut in terms of current nonbasic fractional coeffs."""
    parts: List[str] = []
    for j in range(tableau.shape[1] - 1):
        f = _fractional_part(float(tableau[row, j]))
        if f <= INT_TOL:
            continue
        name = f"x{j + 1}" if j < n_decision else f"v{j + 1}"
        parts.append(f"{f:.4g} {name}")
    f0 = _fractional_part(float(tableau[row, -1]))
    left = " + ".join(parts) if parts else "0"
    return f"{left} >= {f0:.4g}"


def solve_cutting_plane(
    c: ArrayLike,
    A: MatrixLike,
    b: ArrayLike,
    sense: str = "max",
    max_cuts: int = 20,
) -> Tuple[List[np.ndarray], np.ndarray | None, float | None, List[str], str]:
    """
    Solve an integer program via Gomory cutting planes.

    Step 1: solve the LP relaxation with the simplex engine.
    Step 2: if all decision variables are integer (tol 1e-6), stop.
    Step 3: otherwise derive a Gomory cut from the row with largest fractional
    part, append it to the tableau, and re-optimize (dual simplex).
    Repeat until an integer solution is found or ``max_cuts`` is reached.

    Assumes the LP relaxation form ``A x <= b``, ``x >= 0``, with integer
    requirement on the decision variables.

    Parameters
    ----------
    c, A, b :
        LP relaxation data.
    sense : {"max", "min"}
        Objective sense.
    max_cuts : int
        Maximum number of Gomory cuts to add.

    Returns
    -------
    steps : list of np.ndarray
        All tableau snapshots across LP solve and cut re-optimizations.
    x_star : np.ndarray or None
        Best integer (or final) decision vector.
    z_star : float or None
        Corresponding objective value.
    cuts_added : list of str
        Human-readable descriptions of each Gomory cut.
    status : str
        ``"optimal"``, ``"infeasible"``, ``"unbounded"``, ``"max_cuts"``, etc.
    """
    sense = sense.lower().strip()
    c_arr = np.asarray(c, dtype=float).reshape(-1)
    n = c_arr.size

    # Step 1: LP relaxation via solve_simplex (black-box).
    steps, x_star, z_star, status = solve_simplex(c, A, b, sense=sense)
    cuts_added: List[str] = []
    if status != "optimal":
        return steps, x_star, z_star, cuts_added, status

    # Rebuild matching tableau/basis so Gomory cuts can be appended.
    tableau, n_dec, _m, basic_vars = build_standard_tableau(c, A, b, sense=sense)
    _s, _x, _z, _st, basis = run_primal_simplex(
        tableau, basic_vars, n_decision=n_dec, sense=sense
    )
    tab = steps[-1].copy()
    basis = list(basis)

    for _ in range(max_cuts):
        assert x_star is not None
        if _is_integer_vector(x_star):
            # Clean tiny residuals
            x_int = np.round(x_star)
            z_int = float(c_arr @ x_int) if sense == "max" else float(c_arr @ x_int)
            # Prefer objective from tableau for consistency
            return steps, x_int, float(z_star), cuts_added, "optimal"

        row = _choose_source_row(tab, basis, n_decision=n)
        if row < 0:
            return steps, x_star, z_star, cuts_added, "max_cuts"

        desc = _cut_description(tab, row, n_decision=n)
        cuts_added.append(desc)

        cut_row = _gomory_cut_from_row(tab, row)
        # Expand tableau: new row + new slack column
        m_cur, n_cur = tab.shape
        new_tab = np.zeros((m_cur + 1, n_cur + 1), dtype=float)
        # Existing columns (except RHS) stay; insert slack before RHS
        new_tab[: m_cur - 1, : n_cur - 1] = tab[:-1, :-1]
        new_tab[: m_cur - 1, -1] = tab[:-1, -1]
        new_tab[-1, : n_cur - 1] = tab[-1, :-1]
        new_tab[-1, -1] = tab[-1, -1]
        # New cut row (constraint), slack coefficient 1, placed before obj
        new_tab[m_cur - 1, : n_cur - 1] = cut_row[:-1]
        new_tab[m_cur - 1, n_cur - 1] = 1.0  # new slack
        new_tab[m_cur - 1, -1] = cut_row[-1]
        # Obj row slack coeff = 0 already

        basis.append(n_cur - 1)  # new slack is basic in the new row
        tab = new_tab

        d_steps, x_star, z_star, status, basis = run_dual_simplex(
            tab, basis, n_decision=n, sense=sense
        )
        steps.extend(d_steps)
        if status != "optimal":
            return steps, x_star, z_star, cuts_added, status
        tab = steps[-1].copy()

    if x_star is not None and _is_integer_vector(x_star):
        return steps, np.round(x_star), float(z_star), cuts_added, "optimal"
    return steps, x_star, z_star, cuts_added, "max_cuts"
