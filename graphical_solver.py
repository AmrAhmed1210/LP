"""
Graphical method for linear programs with exactly two decision variables.
"""

from __future__ import annotations

from itertools import combinations
from typing import List, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Polygon

ArrayLike = Union[Sequence[float], np.ndarray]
MatrixLike = Union[Sequence[Sequence[float]], np.ndarray]

TOL = 1e-9


def _satisfies(
    point: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    senses: Sequence[str],
    tol: float = TOL,
) -> bool:
    """Return True if point satisfies all constraints and non-negativity."""
    if point[0] < -tol or point[1] < -tol:
        return False
    for i, sense in enumerate(senses):
        lhs = float(A[i] @ point)
        rhs = float(b[i])
        if sense == "<=" and lhs > rhs + tol:
            return False
        if sense == ">=" and lhs < rhs - tol:
            return False
        if sense == "=" and abs(lhs - rhs) > tol:
            return False
    return True


def _line_intersection(
    a1: np.ndarray,
    b1: float,
    a2: np.ndarray,
    b2: float,
) -> np.ndarray | None:
    """
    Intersection of a1·x = b1 and a2·x = b2 in R^2.

    Returns None if the lines are parallel.
    """
    M = np.vstack([a1, a2])
    if abs(np.linalg.det(M)) < TOL:
        return None
    try:
        return np.linalg.solve(M, np.array([b1, b2], dtype=float))
    except np.linalg.LinAlgError:
        return None


def _corner_points(
    A: np.ndarray,
    b: np.ndarray,
    senses: Sequence[str],
) -> List[np.ndarray]:
    """
    Enumerate feasible corner points from pairwise constraint intersections
    (including the axes x1=0 and x2=0).
    """
    # Augment with non-negativity as binding lines
    lines: List[Tuple[np.ndarray, float]] = []
    for i in range(A.shape[0]):
        lines.append((A[i].copy(), float(b[i])))
    lines.append((np.array([1.0, 0.0]), 0.0))  # x1 = 0
    lines.append((np.array([0.0, 1.0]), 0.0))  # x2 = 0

    candidates: List[np.ndarray] = []
    for (a1, b1), (a2, b2) in combinations(lines, 2):
        pt = _line_intersection(a1, b1, a2, b2)
        if pt is None:
            continue
        if _satisfies(pt, A, b, senses):
            candidates.append(pt)

    # Deduplicate
    unique: List[np.ndarray] = []
    for p in candidates:
        if any(np.linalg.norm(p - q) < 1e-6 for q in unique):
            continue
        unique.append(p)
    return unique


def _order_polygon(points: List[np.ndarray]) -> np.ndarray:
    """Order points counter-clockwise around their centroid."""
    if not points:
        return np.zeros((0, 2))
    arr = np.vstack(points)
    center = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - center[1], arr[:, 0] - center[0])
    return arr[np.argsort(angles)]


def solve_graphical(
    c: ArrayLike,
    A: MatrixLike,
    b: ArrayLike,
    senses: Sequence[str],
    sense: str = "max",
) -> Tuple[Figure, np.ndarray, float]:
    """
    Solve a 2-variable LP graphically and return a Matplotlib figure.

    Parameters
    ----------
    c : array-like
        Objective coefficients (length 2).
    A : array-like
        Constraint matrix (m x 2).
    b : array-like
        Right-hand side (length m).
    senses : sequence of str
        ``"<="``, ``">="``, or ``"="`` per constraint.
    sense : {"max", "min"}
        Optimization sense.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure with constraint lines, shaded feasible region, and optimum.
    x_star : np.ndarray
        Optimal point (length 2).
    z_star : float
        Optimal objective value.

    Raises
    ------
    ValueError
        If the number of decision variables is not exactly 2, or if the
        feasible region is empty / unbounded with no evaluable corner.
    """
    c_arr = np.asarray(c, dtype=float).reshape(-1)
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float).reshape(-1)

    if c_arr.size != 2 or A_arr.ndim != 2 or A_arr.shape[1] != 2:
        raise ValueError(
            "Graphical method only supports exactly 2 decision variables."
        )
    if A_arr.shape[0] != b_arr.size:
        raise ValueError("A rows must match length of b.")
    if len(senses) != A_arr.shape[0]:
        raise ValueError("senses length must match number of constraints.")

    sense = sense.lower().strip()
    if sense not in ("max", "min"):
        raise ValueError('sense must be "max" or "min".')

    corners = _corner_points(A_arr, b_arr, senses)
    if not corners:
        raise ValueError(
            "Infeasible (or unbounded without vertices): no feasible corner points found."
        )

    values = [float(c_arr @ p) for p in corners]
    if sense == "max":
        best_i = int(np.argmax(values))
    else:
        best_i = int(np.argmin(values))
    x_star = corners[best_i].copy()
    z_star = values[best_i]

    # Plot limits from corners and axis intercepts
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    for i in range(A_arr.shape[0]):
        a1, a2 = A_arr[i]
        if abs(a1) > TOL:
            xs.append(b_arr[i] / a1)
        if abs(a2) > TOL:
            ys.append(b_arr[i] / a2)
    x_max = max(max(xs) * 1.25, 1.0)
    y_max = max(max(ys) * 1.25, 1.0)
    x_max = max(x_max, float(x_star[0]) * 1.25 + 1)
    y_max = max(y_max, float(x_star[1]) * 1.25 + 1)

    fig, ax = plt.subplots(figsize=(7, 6))
    x_line = np.linspace(0, x_max, 400)

    colors = plt.cm.tab10(np.linspace(0, 1, max(A_arr.shape[0], 1)))
    for i in range(A_arr.shape[0]):
        a1, a2 = A_arr[i]
        label = f"c{i + 1}: {a1:g} x1 + {a2:g} x2 {senses[i]} {b_arr[i]:g}"
        if abs(a2) > TOL:
            y_line = (b_arr[i] - a1 * x_line) / a2
            ax.plot(x_line, y_line, color=colors[i], label=label)
        elif abs(a1) > TOL:
            ax.axvline(b_arr[i] / a1, color=colors[i], label=label)
        else:
            continue

    poly = _order_polygon(corners)
    if len(poly) >= 3:
        patch = Polygon(
            poly,
            closed=True,
            alpha=0.25,
            facecolor="#2a9d8f",
            edgecolor="#1d3557",
            label="Feasible region",
        )
        ax.add_patch(patch)
    elif len(poly) == 2:
        ax.plot(poly[:, 0], poly[:, 1], "g-", lw=3, label="Feasible segment")
    elif len(poly) == 1:
        ax.scatter([poly[0, 0]], [poly[0, 1]], c="green", s=40, label="Feasible point")

    for p, v in zip(corners, values):
        ax.scatter([p[0]], [p[1]], c="black", s=28, zorder=5)
        ax.annotate(
            f"({p[0]:.2f}, {p[1]:.2f})\nz={v:.2f}",
            (p[0], p[1]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )

    ax.scatter(
        [x_star[0]],
        [x_star[1]],
        c="red",
        s=120,
        marker="*",
        zorder=6,
        label=f"Optimum z*={z_star:.4g}",
    )

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Graphical Method")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig, x_star, float(z_star)
