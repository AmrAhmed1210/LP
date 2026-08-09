# LP Solver

A Linear & Integer Programming solver with an interactive web interface, built for an Operations Research course project.

Solves optimization problems using four classical methods and shows the full step-by-step working — not just the final answer.

| Method | What it's for |
|---|---|
| **Graphical** | 2-variable problems — plots every constraint, shades the feasible region, marks the optimum |
| **Simplex** | Standard `Ax ≤ b` problems — shows every tableau, pivot by pivot |
| **Two-Phase Simplex** | Mixed constraint types (`≤`, `≥`, `=`) via an artificial-variable feasibility phase |
| **Cutting Plane** | Integer Programming — adds Gomory cuts on top of Simplex until the solution is all-integer |

---

## Features

- Interactive, editable input tables for the objective function and constraints — no code editing required to solve a new problem
- Full iteration history for every method: each tableau is shown with **named rows and columns** (e.g. `x1`, `x2`, `s1`, `u1`, `a1`, `g1`), not raw numeric indices, so the steps read like a textbook solution
- Automatic detection of unbounded and infeasible problems, with a clear explanation for each
- Support for both **maximization** and **minimization**
- Adjustable number of variables and constraints at runtime

---

## Project Structure

```
lp_project/
├── app.py                    # Streamlit GUI — ties everything together
├── simplex_engine.py         # Core reusable simplex/pivoting logic (used by all other solvers)
├── graphical_solver.py       # Graphical method (2 variables only)
├── two_phase_solver.py       # Two-Phase Simplex method
├── cutting_plane_solver.py   # Gomory Cutting Plane method
├── test_manual.py            # Correctness tests against known textbook examples
└── requirements.txt
```

`simplex_engine.py` is the shared core: it knows nothing about Two-Phase or Cutting Plane specifically. The other solvers call it as a building block, which keeps the pivoting logic in one place and consistent across every method.

---

## Installation

Requires Python 3.10+.

```bash
git clone <repository-url>
cd lp_project
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

This opens the app in your browser at `http://localhost:8501`.

**Steps:**
1. Choose a method from the sidebar (Graphical, Simplex, Two-Phase Simplex, or Cutting Plane)
2. Set the number of variables (`n`) and constraints (`m`)
3. Choose **max** or **min**
4. Fill in the objective coefficients and constraints directly in the editable tables
5. Click **Solve**

> **Note:** Simplex and Cutting Plane expect `Ax ≤ b` constraints. For mixed constraint types (`≥`, `=`), use Two-Phase Simplex. Graphical method requires exactly 2 variables.

### Example

Maximize `3x1 + 5x2` subject to:

```
x1        ≤ 4
   2x2    ≤ 12
3x1 + 2x2 ≤ 18
```

Expected result: `x1 = 2, x2 = 6, z* = 36`.

---

## How each method works

**Graphical** — enumerates the intersection points of all constraint lines (plus the axes), keeps only the ones inside the feasible region, evaluates the objective at each corner, and plots the winner.

**Simplex** — converts the problem to standard form by adding slack variables, builds the initial tableau, then repeatedly pivots: the entering variable is the most negative coefficient in the objective row, the leaving variable is chosen by the minimum-ratio test, until no negative coefficients remain.

**Two-Phase Simplex** — adds artificial variables for `≥` and `=` constraints. Phase 1 minimizes the sum of artificial variables to find a feasible starting point; if that minimum isn't zero, the problem is infeasible. Phase 2 drops the artificial variables and optimizes the real objective from there.

**Cutting Plane** — solves the LP relaxation first. If the solution isn't all-integer, it picks the tableau row with the largest fractional part, derives a Gomory cut from it, adds the cut as a new constraint, and re-solves with the dual simplex method. This repeats until an integer solution is found (or a cut limit is reached).

---

## Testing

```bash
python test_manual.py
```

Runs the solver against known textbook LP/IP examples (classic max/min problems, an unbounded case, mixed-constraint feasibility and infeasibility, and a classic integer-programming example) and checks the results match the expected optimal values.

---

## Tech Stack

- **Python** — core logic
- **NumPy** — tableau and matrix operations
- **Matplotlib** — Graphical method plotting
- **Streamlit** — web interface
- **Pandas** — tableau display

---

## Course Context

Built as a project for an Operations Research course — Faculty of Computer Science, Cairo University.
"# LP" 
