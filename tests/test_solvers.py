"""Tests for the LP Solver project — one worked example per method plus edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from cutting_plane_solver import solve_cutting_plane
from graphical_solver import solve_graphical
from simplex_engine import solve_simplex
from two_phase_solver import solve_two_phase


TOL = 1e-5


class TestSimplex:
    """Worked examples and edge cases for the basic simplex engine."""

    def test_standard_max(self) -> None:
        """
        max 3 x1 + 5 x2
        s.t. x1      <= 4
             2 x2    <= 12
             3 x1 + 2 x2 <= 18
             x >= 0
        Optimum: (2, 6), z* = 36.
        """
        c = [3, 5]
        A = [[1, 0], [0, 2], [3, 2]]
        b = [4, 12, 18]
        steps, x_star, z_star, status = solve_simplex(c, A, b, sense="max")
        assert status == "optimal"
        assert len(steps) >= 1
        assert x_star is not None and z_star is not None
        np.testing.assert_allclose(x_star, [2, 6], atol=TOL)
        assert abs(z_star - 36) < TOL

    def test_unbounded(self) -> None:
        """max x1 + x2 s.t. x1 - x2 <= 1 — unbounded."""
        c = [1, 1]
        A = [[1, -1]]
        b = [1]
        _steps, x_star, z_star, status = solve_simplex(c, A, b, sense="max")
        assert status == "unbounded"
        assert x_star is None
        assert z_star is None

    def test_infeasible_negative_rhs(self) -> None:
        """Ax <= b with negative RHS and x >= 0 is immediately infeasible at origin BFS."""
        c = [1, 1]
        A = [[1, 1]]
        b = [-1]
        _steps, x_star, z_star, status = solve_simplex(c, A, b, sense="max")
        assert status == "infeasible"
        assert x_star is None
        assert z_star is None


class TestTwoPhase:
    """Two-phase simplex with mixed constraint senses."""

    def test_feasible_mixed(self) -> None:
        """
        max 3 x1 + 2 x2
        s.t. 2 x1 + x2 <= 2
             x1 + x2 >= 1
             x >= 0
        Optimum at (0, 1) or along edge; max is at (0.5, 1)? 
        Check: (0,1): z=2; (1,0) infeasible for >=; (0.5,1): 2*0.5+1=2 ok, 0.5+1>=1, z=3.5.
        Corner of <= and >=: solve 2x1+x2=2, x1+x2=1 => x1=1, x2=0, z=3.
        Also (0,2) violates <=. Feasible corners: (0,1), (1,0), (0.5,1)? 
        2(0.5)+1=2, 0.5+1=1.5>=1 — but is it a corner? Intersection of 2x1+x2=2 and x2=0 is (1,0).
        Intersection 2x1+x2=2 and x1=0 => (0,2) infeasible for... wait (0,2): 0+2>=1 ok, but 2<=2 ok! z=4.
        (0,2): 2*0+2=2<=2, 0+2>=1. Yes! Optimum (0,2), z*=4.
        """
        c = [3, 2]
        A = [[2, 1], [1, 1]]
        b = [2, 1]
        senses = ["<=", ">="]
        p1, p2, x_star, z_star, feasible = solve_two_phase(c, A, b, senses)
        assert feasible is True
        assert len(p1) >= 1
        assert len(p2) >= 1
        assert x_star is not None and z_star is not None
        np.testing.assert_allclose(x_star, [0, 2], atol=TOL)
        assert abs(z_star - 4) < TOL

    def test_infeasible(self) -> None:
        """x1 + x2 <= 1 and x1 + x2 >= 3 is infeasible."""
        c = [1, 1]
        A = [[1, 1], [1, 1]]
        b = [1, 3]
        senses = ["<=", ">="]
        _p1, _p2, x_star, z_star, feasible = solve_two_phase(c, A, b, senses)
        assert feasible is False
        assert x_star is None
        assert z_star is None


class TestCuttingPlane:
    """Gomory cutting plane for an integer program."""

    def test_integer_optimum(self) -> None:
        """
        max 5 x1 + 8 x2
        s.t. x1 + x2 <= 6
             5 x1 + 9 x2 <= 45
             x >= 0, x integer
        LP relaxation may be fractional; IP optimum is (0, 5), z*=40
        or (9/5?, ...). Known: (0,5) z=40; (6,0) z=30; (3,3) z=39; (0,5)=40.
        Also (9,0) not feasible. Best integer often (0,5) with z=40.
        Actually (5,0)? Check 5<=6, 25<=45, z=25. (1,4): 5<=6, 5+36=41<=45, z=5+32=37.
        (0,5): 5<=6, 45<=45, z=40. (3,3): 6<=6, 15+27=42<=45, z=15+24=39.
        So z*=40 at (0,5).
        """
        c = [5, 8]
        A = [[1, 1], [5, 9]]
        b = [6, 45]
        steps, x_star, z_star, cuts, status = solve_cutting_plane(
            c, A, b, sense="max", max_cuts=20
        )
        assert status == "optimal"
        assert len(steps) >= 1
        assert x_star is not None and z_star is not None
        assert np.allclose(x_star, np.round(x_star), atol=1e-5)
        np.testing.assert_allclose(x_star, [0, 5], atol=TOL)
        assert abs(z_star - 40) < TOL
        # Cuts may or may not be needed depending on relaxation
        assert isinstance(cuts, list)


class TestGraphical:
    """Graphical method for 2-variable LPs."""

    def test_standard_max(self) -> None:
        """Same classic example as simplex: (2, 6), z*=36."""
        c = [3, 5]
        A = [[1, 0], [0, 2], [3, 2]]
        b = [4, 12, 18]
        senses = ["<=", "<=", "<="]
        fig, x_star, z_star = solve_graphical(c, A, b, senses, sense="max")
        assert fig is not None
        np.testing.assert_allclose(x_star, [2, 6], atol=TOL)
        assert abs(z_star - 36) < TOL
        plt_close(fig)

    def test_rejects_non_two_variables(self) -> None:
        """Graphical method must reject n != 2."""
        with pytest.raises(ValueError, match="exactly 2"):
            solve_graphical([1, 1, 1], [[1, 1, 1]], [1], ["<="], sense="max")


def plt_close(fig) -> None:
    """Close a Matplotlib figure to avoid memory warnings in tests."""
    import matplotlib.pyplot as plt

    plt.close(fig)
