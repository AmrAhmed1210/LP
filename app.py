"""
Streamlit GUI for the LP Solver project.

Methods: Graphical, Simplex, Two-Phase Simplex, Cutting Plane.
Visual identity: technical/blueprint aesthetic (graph-paper texture,
line-art icons, ink + amber accent) — no emoji.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from cutting_plane_solver import solve_cutting_plane
from graphical_solver import solve_graphical
from simplex_engine import solve_simplex
from two_phase_solver import solve_two_phase

# ---------------------------------------------------------------------------
# Line-art icons (stroke-based SVG, no emoji). Color inherits via currentColor
# so a single CSS rule themes all of them.
# ---------------------------------------------------------------------------

ICON_LOGO = """<svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<path d="M3 20h18"/><path d="M5 20l5-11 4 5 5-9"/>
<circle cx="10" cy="9" r="1.3" fill="currentColor" stroke="none"/></svg>"""

ICON_GRAPHICAL = """<svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<path d="M3 3v18h18"/><path d="M6 16l4-6 4 3 6-9"/>
<circle cx="10" cy="10" r="1" fill="currentColor" stroke="none"/></svg>"""

ICON_SIMPLEX = """<svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<rect x="3" y="3" width="18" height="18" rx="1.5"/>
<path d="M3 9h18M3 15h18M9 3v18M15 3v18"/></svg>"""

ICON_TWO_PHASE = """<svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<path d="M4 12a8 8 0 0 1 14-5.3"/><path d="M20 12a8 8 0 0 1-14 5.3"/>
<path d="M18 3v4h-4"/><path d="M6 21v-4h4"/></svg>"""

ICON_CUTTING_PLANE = """<svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<path d="M4 17l4-12h8l4 12-8 3-8-3z"/>
<path d="M2 8l20 8" stroke-dasharray="2.2 2.2"/></svg>"""

METHOD_INFO = {
    "Graphical": {
        "icon": ICON_GRAPHICAL,
        "blurb": "Best for 2-variable problems — plots every constraint and shades the feasible region.",
    },
    "Simplex": {
        "icon": ICON_SIMPLEX,
        "blurb": "Standard method for Ax ≤ b problems. Shows every pivot, tableau by tableau.",
    },
    "Two-Phase Simplex": {
        "icon": ICON_TWO_PHASE,
        "blurb": "Handles mixed constraint types (≤, ≥, =) via an artificial-variable feasibility phase.",
    },
    "Cutting Plane": {
        "icon": ICON_CUTTING_PLANE,
        "blurb": "Adds Gomory cuts on top of Simplex until the solution is all-integer.",
    },
}

# ---------------------------------------------------------------------------
# Visual identity
# Palette: ink navy (#1B2A4A) + paper (#FAFAF7) + slate teal (#3E6E6E)
# + amber accent (#C8790A) — a drafting-table / blueprint feel that fits an
# optimization tool without leaning on the usual AI-purple or neon-dark look.
# Type: Space Grotesk (display) + IBM Plex Mono (numbers/tableaux/data).
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
    :root {
        --ink: #1B2A4A;
        --paper: #FAFAF7;
        --teal: #3E6E6E;
        --amber: #C8790A;
        --line: #D9D3C2;
    }
    .stApp {
        background-color: var(--paper);
        background-image:
            linear-gradient(rgba(27,42,74,0.045) 1px, transparent 1px),
            linear-gradient(90deg, rgba(27,42,74,0.045) 1px, transparent 1px);
        background-size: 28px 28px;
    }
    .block-container {padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1180px;}
    div[data-testid="stDecoration"] {display: none;}
    header[data-testid="stHeader"] {background: transparent;}

    h1, h2, h3, .app-title {
        font-family: 'Space Grotesk', sans-serif !important;
        color: var(--ink) !important;
        letter-spacing: -0.01em;
    }
    body, p, span, label, .stMarkdown, .stCaption {
        font-family: 'Space Grotesk', sans-serif;
    }
    div[data-testid="stDataFrame"], div[data-testid="stMetricValue"],
    code, .cut-badge {
        font-family: 'IBM Plex Mono', monospace !important;
    }

    .app-header {
        display: flex; align-items: center; gap: 14px;
        border-bottom: 1.5px solid var(--ink);
        padding-bottom: 14px; margin-bottom: 4px;
    }
    .app-header .mark {
        width: 34px; height: 34px; color: var(--amber); flex-shrink: 0;
    }
    .app-header .mark svg {width: 100%; height: 100%;}
    .app-title {font-size: 1.7rem; font-weight: 700; margin: 0; line-height: 1.1;}
    .app-subtitle {
        font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem;
        color: var(--teal); letter-spacing: 0.02em; margin-top: 2px;
    }

    .method-banner {
        display: flex; align-items: flex-start; gap: 14px;
        background: #FFFFFF;
        border: 1.5px dashed var(--line);
        border-left: 3px solid var(--amber);
        border-radius: 4px;
        padding: 14px 18px;
        margin: 1.1rem 0 1.4rem 0;
    }
    .method-banner .icon {width: 26px; height: 26px; color: var(--amber); flex-shrink: 0; margin-top: 2px;}
    .method-banner .icon svg {width: 100%; height: 100%;}
    .method-banner .name {font-weight: 700; color: var(--ink); font-size: 1rem;}
    .method-banner .blurb {font-size: 0.88rem; color: #445; margin-top: 2px;}

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-top: 2.5px solid var(--teal);
        border-radius: 6px;
        padding: 10px 14px;
    }
    div[data-testid="stMetricLabel"] {color: var(--ink) !important; font-weight: 600;}

    .cut-badge {
        display: inline-block;
        background: #FFF6E8;
        border: 1px solid rgba(200, 121, 10, 0.45);
        color: #8A5300;
        border-radius: 4px;
        padding: 3px 10px;
        margin: 2px 6px 2px 0;
        font-size: 0.82rem;
    }

    .section-rule {
        border: none; border-top: 1px dashed var(--line); margin: 1.6rem 0 1.2rem 0;
    }

    .stButton > button {
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 600; border-radius: 4px;
        background: var(--ink); color: var(--paper); border: none;
    }
    .stButton > button:hover {background: var(--teal); color: white;}

    div[data-testid="stSidebar"] {
        background: #F3F0E7; border-right: 1.5px solid var(--line);
    }
</style>
"""


def _default_objective_df(n: int) -> pd.DataFrame:
    """Build a one-row data frame for objective coefficients."""
    return pd.DataFrame(
        {f"x{i + 1}": [1.0 if i == 0 else 0.0] for i in range(n)}
    )


def _default_constraint_df(n: int, m: int) -> pd.DataFrame:
    """Build an editable constraint grid with A, relation, and b."""
    data = {f"x{j + 1}": [1.0 if j == 0 else 0.0] * m for j in range(n)}
    data["relation"] = ["<="] * m
    data["b"] = [1.0] * m
    return pd.DataFrame(data)


def _parse_inputs(
    obj_df: pd.DataFrame,
    cons_df: pd.DataFrame,
    n: int,
) -> tuple[list[float], list[list[float]], list[str], list[float]]:
    """Extract c, A, senses, b from the data editors."""
    c = [float(obj_df.iloc[0][f"x{i + 1}"]) for i in range(n)]
    A: list[list[float]] = []
    senses: list[str] = []
    b: list[float] = []
    for _, row in cons_df.iterrows():
        A.append([float(row[f"x{j + 1}"]) for j in range(n)])
        senses.append(str(row["relation"]).strip())
        b.append(float(row["b"]))
    return c, A, senses, b


def _clean(v: float, tol: float = 1e-9) -> float:
    """Snap tiny floating-point noise (e.g. -0.0) to a clean value."""
    v = float(v)
    return 0.0 if abs(v) < tol else v


def _decision_labels(n: int) -> list[str]:
    """x1, x2, ..., xn."""
    return [f"x{i + 1}" for i in range(n)]


def _simplex_labels(n: int, m: int) -> list[str]:
    """Column labels for a plain simplex tableau: x's, then slacks s1..sm, then RHS."""
    return _decision_labels(n) + [f"s{i + 1}" for i in range(m)] + ["RHS"]


def _flip_senses_for_nonneg_b(senses: list[str], b: list[float]) -> list[str]:
    """Mirror two_phase_solver's row-flip so column counts/labels match its tableau."""
    out = []
    for s, bv in zip(senses, b):
        if bv < 0:
            out.append({"<=": ">=", ">=": "<=", "=": "="}[s])
        else:
            out.append(s)
    return out


def _two_phase_labels(
    n: int, senses: list[str], b: list[float]
) -> tuple[list[str], list[str]]:
    """Column labels for Phase 1 (with surplus/artificials) and Phase 2 (without)."""
    flipped = _flip_senses_for_nonneg_b(senses, b)
    n_slack = sum(1 for s in flipped if s == "<=")
    n_surplus = sum(1 for s in flipped if s == ">=")
    n_art = sum(1 for s in flipped if s in (">=", "="))

    base = _decision_labels(n) + [f"s{i + 1}" for i in range(n_slack)]
    if n_art == 0:
        # two_phase_solver shortcuts straight to solve_simplex in this case.
        labels = base + ["RHS"]
        return labels, labels

    p1 = base + [f"u{i + 1}" for i in range(n_surplus)] + [f"a{i + 1}" for i in range(n_art)] + ["RHS"]
    p2 = base + [f"u{i + 1}" for i in range(n_surplus)] + ["RHS"]
    return p1, p2


def _cutting_plane_labels(n: int, m: int, n_cols: int) -> list[str]:
    """Column labels for a cutting-plane tableau; extra Gomory-cut slacks named g1, g2, ..."""
    base = _decision_labels(n) + [f"s{i + 1}" for i in range(m)]
    extra = max(n_cols - 1 - len(base), 0)
    return base + [f"g{i + 1}" for i in range(extra)] + ["RHS"]


def _infer_row_labels(arr: np.ndarray, col_labels: list[str], tol: float = 1e-6) -> list[str]:
    """
    Name each row after its basic variable, by finding the unit column
    (1 in that row, 0 everywhere else, including the objective row) — the
    standard way to read off the current basis directly from a tableau.
    The last row (objective row) is labeled "z".
    """
    n_rows, n_cols = arr.shape[0], arr.shape[1] - 1  # exclude RHS column
    row_labels: list[str] = []
    for i in range(n_rows - 1):  # constraint rows only; last row is objective
        found = None
        for j in range(n_cols):
            col = arr[:, j]
            rest = np.delete(col, i)
            if abs(col[i] - 1.0) < tol and np.all(np.abs(rest) < tol):
                found = col_labels[j]
                break
        row_labels.append(found if found else f"row {i}")
    row_labels.append("z")
    return row_labels


def _show_tableau_steps(
    steps: list, title: str = "Simplex iterations", label_fn=None
) -> None:
    """Render each tableau snapshot in an expander, with named variable rows/columns."""
    st.markdown(f"**{title}** &nbsp;·&nbsp; {len(steps)} iteration(s)")
    if not steps:
        st.info("No iterations to display.")
        return
    for k, tab in enumerate(steps):
        label = "Initial tableau" if k == 0 else f"Iteration {k}"
        with st.expander(label, expanded=(k == len(steps) - 1)):
            arr = np.round(np.asarray(tab, dtype=float), 6)
            arr = np.where(np.abs(arr) < 1e-9, 0.0, arr)
            columns = label_fn(arr.shape[1]) if label_fn else None
            df = pd.DataFrame(arr, columns=columns)
            df.index = (
                _infer_row_labels(arr, columns)
                if columns is not None
                else [f"row {i}" for i in range(len(df) - 1)] + ["z"]
            )
            st.dataframe(df, use_container_width=True)


def _show_solution(x_star, z_star) -> None:
    """Display optimal decision variables and objective value as stat cards."""
    if x_star is None or z_star is None:
        st.warning("No optimal solution available.")
        return
    x_vals = [_clean(v) for v in np.asarray(x_star).reshape(-1)]
    cols = st.columns(len(x_vals) + 1)
    for i, v in enumerate(x_vals):
        cols[i].metric(f"x{i + 1}", f"{v:.4g}")
    cols[-1].metric("z*", f"{_clean(z_star):.6g}")


def main() -> None:
    """Run the Streamlit LP Solver application."""
    st.set_page_config(page_title="LP Solver", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        f'<div class="app-header">'
        f'<div class="mark">{ICON_LOGO}</div>'
        f'<div><div class="app-title">LP Solver</div>'
        f'<div class="app-subtitle">GRAPHICAL &middot; SIMPLEX &middot; TWO-PHASE &middot; CUTTING PLANE</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("**Method**")
        method = st.radio(
            "Method", list(METHOD_INFO.keys()), index=1, label_visibility="collapsed"
        )
        st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
        n = st.number_input("Number of variables (n)", min_value=1, max_value=20, value=2, step=1)
        m = st.number_input("Number of constraints (m)", min_value=1, max_value=30, value=2, step=1)
        sense = st.radio("Objective", ("max", "min"), index=0, horizontal=True)

        if method == "Graphical" and n != 2:
            st.warning("Graphical method requires exactly 2 variables.")
        if method == "Cutting Plane":
            max_cuts = st.number_input("Max Gomory cuts", min_value=1, max_value=100, value=20)
        else:
            max_cuts = 20

        st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
        st.caption("Operations Research course project.")

    info = METHOD_INFO[method]
    st.markdown(
        f'<div class="method-banner"><div class="icon">{info["icon"]}</div>'
        f'<div><div class="name">{method}</div>'
        f'<div class="blurb">{info["blurb"]}</div></div></div>',
        unsafe_allow_html=True,
    )

    input_col, help_col = st.columns([3, 1])

    with input_col:
        st.subheader("Objective coefficients")
        if (
            "obj_n" not in st.session_state
            or st.session_state.obj_n != n
            or "obj_df" not in st.session_state
        ):
            st.session_state.obj_n = n
            st.session_state.obj_df = _default_objective_df(int(n))
        obj_df = st.data_editor(
            st.session_state.obj_df,
            num_rows="fixed",
            use_container_width=True,
            key=f"obj_editor_{n}",
        )
        st.session_state.obj_df = obj_df

        st.subheader("Constraints")
        need_relation = method in ("Graphical", "Two-Phase Simplex")
        if (
            "cons_key" not in st.session_state
            or st.session_state.cons_key != (n, m, need_relation)
            or "cons_df" not in st.session_state
        ):
            st.session_state.cons_key = (n, m, need_relation)
            st.session_state.cons_df = _default_constraint_df(int(n), int(m))

        column_config = {
            "relation": st.column_config.SelectboxColumn(
                "relation", options=["<=", ">=", "="], required=True,
            )
        }
        cons_df = st.data_editor(
            st.session_state.cons_df,
            num_rows="fixed",
            use_container_width=True,
            column_config=column_config,
            key=f"cons_editor_{n}_{m}",
        )
        st.session_state.cons_df = cons_df

        if method in ("Simplex", "Cutting Plane"):
            st.info(
                "Simplex / Cutting Plane use **≤** constraints (`Ax ≤ b`). "
                "Other relations are ignored here — use Two-Phase for mixed types."
            )

        solve = st.button("Solve", type="primary", use_container_width=True)

    with help_col:
        st.subheader("Notes")
        st.markdown(
            "- Edit cells directly in the tables.\n"
            "- Add rows/columns by changing **n** / **m** in the sidebar.\n"
            "- Graphical needs exactly **n = 2**.\n"
            "- Switch to **min** for minimization problems."
        )

    if not solve:
        return

    try:
        c, A, senses, b = _parse_inputs(obj_df, cons_df, int(n))
    except Exception as exc:
        st.error(f"Invalid input: {exc}")
        return

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
    st.subheader("Result")

    try:
        with st.spinner("Solving..."):
            if method == "Graphical":
                fig, x_star, z_star = solve_graphical(c, A, b, senses, sense=sense)
                res_col, plot_col = st.columns([1, 2])
                with res_col:
                    st.success("Optimal solution found.")
                    _show_solution(x_star, z_star)
                with plot_col:
                    st.pyplot(fig, use_container_width=True)

            elif method == "Simplex":
                steps, x_star, z_star, status = solve_simplex(c, A, b, sense=sense)
                if status == "optimal":
                    st.success("Optimal solution found.")
                    _show_solution(x_star, z_star)
                elif status == "unbounded":
                    st.error("Unbounded problem: objective can improve without limit.")
                elif status == "infeasible":
                    st.error("Infeasible problem (e.g. negative RHS with ≤ constraints).")
                else:
                    st.error(f"Solver status: {status}")
                _show_tableau_steps(
                    steps, label_fn=lambda ncols: _simplex_labels(int(n), int(m))
                )

            elif method == "Two-Phase Simplex":
                p1, p2, x_star, z_star, feasible = solve_two_phase(c, A, b, senses)
                p1_labels, p2_labels = _two_phase_labels(int(n), senses, b)
                if not feasible:
                    st.error("Infeasible: Phase 1 objective is not zero (or Phase 2 failed).")
                else:
                    st.success("Optimal solution found.")
                    _show_solution(x_star, z_star)
                tab1, tab2 = st.tabs(["Phase 1", "Phase 2"])
                with tab1:
                    _show_tableau_steps(
                        p1, "Phase 1 iterations", label_fn=lambda ncols: p1_labels
                    )
                with tab2:
                    if p2:
                        _show_tableau_steps(
                            p2, "Phase 2 iterations", label_fn=lambda ncols: p2_labels
                        )
                    else:
                        st.info("Phase 2 did not run.")

            else:  # Cutting Plane
                steps, x_star, z_star, cuts, status = solve_cutting_plane(
                    c, A, b, sense=sense, max_cuts=int(max_cuts)
                )
                if status == "optimal":
                    st.success("Integer optimal solution found.")
                elif status == "max_cuts":
                    st.warning("Reached max cuts without a proven integer optimum.")
                elif status == "unbounded":
                    st.error("Unbounded LP relaxation.")
                elif status == "infeasible":
                    st.error("Infeasible (LP relaxation or after cuts).")
                else:
                    st.error(f"Solver status: {status}")

                _show_solution(x_star, z_star)

                if cuts:
                    st.markdown(f"**Gomory cuts added:** {len(cuts)}")
                    st.markdown(
                        "".join(f'<span class="cut-badge">{c_}</span>' for c_ in cuts),
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption("No cuts needed — LP relaxation was already integer.")

                _show_tableau_steps(
                    steps,
                    "Tableau iterations",
                    label_fn=lambda ncols: _cutting_plane_labels(int(n), int(m), ncols),
                )

    except ValueError as exc:
        st.error(f"Invalid input / modeling error: {exc}")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")


if __name__ == "__main__":
    main()