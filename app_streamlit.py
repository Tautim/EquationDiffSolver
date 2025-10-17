"""
Streamlit app wrapper for the finite-difference BVP solver.

Usage: from the project directory run:
    streamlit run app_streamlit.py

This app integrates the solver defined in fd_bvp_corrected.py and exposes
controls for p, q, f, exact solution, domain, BCs, N for solution plot, and
Max N for convergence. It renders LaTeX definitions and shows plots and
convergence information.
"""
import streamlit as st
import numpy as np
import math
import matplotlib.pyplot as plt
from io import BytesIO

# Import solver utilities from the project
from fd_bvp_corrected import solve_and_analyze, solve_fd_bvp, compute_error_norms

st.set_page_config(page_title="FD BVP Solver", layout="wide")

st.title("Finite Difference BVP Solver — Streamlit App")

# Sidebar inputs
st.sidebar.header("Problem definition")
p_expr = st.sidebar.text_input("p(x)", "0")
q_expr = st.sidebar.text_input("q(x)", "0")
f_expr = st.sidebar.text_input("f(x)", "-(math.pi**2)*math.sin(math.pi*x)")
u_expr = st.sidebar.text_input("u_exact(x) (optional)", "math.sin(math.pi*x)")

L = st.sidebar.number_input("L", value=1.0, format="%.6g")
x0 = st.sidebar.number_input("x0", value=0.0, format="%.6g")
alpha = st.sidebar.number_input("alpha", value=0.0, format="%.6g")
beta = st.sidebar.number_input("beta", value=0.0, format="%.6g")

st.sidebar.header("Discretization & plotting")
N_sol = st.sidebar.number_input("N (for solution plot)", value=16, step=1, min_value=1)
N_max = st.sidebar.number_input("Max N (for error plot)", value=128, step=1, min_value=1)

norm_choices = st.sidebar.multiselect("Error norms (choose one or more)", ("l2_discrete", "l2_trap", "max", "euclidean", "pointwise"), default=["l2_discrete"]) 
# safe filename fragment for exports
norms_fname = "_".join(norm_choices) if norm_choices else 'l2_discrete'

# Norm definitions (LaTeX)
NORM_DEFS = {
    "l2_discrete": r"\|u - u_{num}\|_{2,disc} = \sqrt{h \sum_i e_i^2}",
    "l2_trap": r"\|u - u_{num}\|_{2,trap} = \sqrt{\sum_i h_i \frac{e_i^2 + e_{i+1}^2}{2}}",
    "max": r"\|u - u_{num}\|_{\infty} = \max_i |e_i|",
    "euclidean": r"\|u - u_{num}\|_{2} = \sqrt{\sum_i e_i^2}",
    "pointwise": r"\|u - u_{num}\|_{1} = \sum_i |e_i|",
}

st.sidebar.markdown("---")
st.sidebar.markdown("**Norm definitions:**")
for k, s in NORM_DEFS.items():
    st.sidebar.latex(s)

# Helper to build callable from expression
def make_lambda(expr: str):
    if not expr or not expr.strip():
        return None
    try:
        return eval(f"lambda x: {expr}", {"np": np, "math": math})
    except Exception as e:
        st.error(f"Invalid expression: {expr}\n{e}")
        return None

p = make_lambda(p_expr)
q = make_lambda(q_expr)
f = make_lambda(f_expr)
u_exact = make_lambda(u_expr) if u_expr.strip() else None

# Validate basic inputs
if not all([p, q, f]):
    st.warning("Please provide valid p(x), q(x) and f(x) expressions.")

# Build list of Ns for convergence analysis (doubling sequence)
def build_Ns(n0, nmax):
    Ns = []
    n = int(n0)
    nmax = int(nmax)
    while n <= nmax:
        Ns.append(n)
        n *= 2
    if Ns[-1] != nmax:
        Ns.append(nmax)
    return Ns

# Run button
if st.button("Run solver"):
    if not all([p, q, f]):
        st.stop()

    Ns = build_Ns(N_sol, N_max)
    st.write(f"Solving for N = {Ns}")

    # Run convergence analysis
    analysis = solve_and_analyze(p, q, f, L, alpha, beta, Ns, u_exact=u_exact, x0=x0)

    # Compute single solution for N_sol for plotting
    try:
        single = solve_fd_bvp(p, q, f, L, alpha, beta, int(N_sol), return_matrix=False, x0=x0)
    except Exception:
        single = solve_and_analyze(p, q, f, L, alpha, beta, [int(N_sol)], u_exact=u_exact, x0=x0)['results'][0]

    # Layout: two columns
    col1, col2 = st.columns([2, 1])

    # Left: solution plot
    with col1:
        st.subheader(f"Solution (N = {N_sol})")
        x_full = single['x_full']
        u_num = single['u']
        # evaluate exact if provided
        if u_exact:
            u_ex = np.array([u_exact(xi) for xi in x_full])
        else:
            u_ex = None

        fig, ax = plt.subplots(figsize=(7,4))
        ax.plot(x_full, u_num, 'ro--', label='Numerical')
        if u_ex is not None:
            ax.plot(x_full, u_ex, 'k-', lw=2.5, label='Exact')
        ax.set_xlabel('x')
        ax.set_ylabel('u(x)')
        ax.set_title(f"Solution Comparison (N={N_sol})")
        ax.grid(True, ls=':')
        ax.legend()
        st.pyplot(fig)

        # allow download of the figure
        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        st.download_button("Download solution PNG", data=buf, file_name=f"bvp_solution_N{N_sol}.png", mime='image/png')

    # Right: convergence and errors
    with col2:
        st.subheader("Convergence & errors")
        # table of results
        rows = []
        for r in analysis['results']:
            row = {
                'N': r['N'],
                'h': r['h'],
                'max': r['errors']['max'] if 'errors' in r else None,
                'l2_discrete': r['errors'].get('l2_discrete') if 'errors' in r else None,
                'l2_trap': r['errors'].get('l2_trap') if 'errors' in r else None,
                'euclidean': r['errors'].get('euclidean') if 'errors' in r else None,
                # For table, show the pointwise L1 (sum of abs errors) as a scalar
                'pointwise': (None if 'errors' not in r else (None if r['errors'].get('pointwise') is None else float(r['errors']['pointwise']))),
            }
            rows.append(row)
        import pandas as pd
        df = pd.DataFrame(rows)
        st.table(df.sort_values('N'))

        # plot convergence for one or more selected norms on the same axes and compute slopes
        Ns_plot = np.array([r['N'] for r in analysis['results']])
        fig2, ax2 = plt.subplots(figsize=(5,4))
        slopes = []
        # Ensure at least one norm is present
        if not norm_choices:
            norm_choices = ["l2_discrete"]

        for norm in norm_choices:
            # collect scalar error per N (solver returns scalar for our norms)
            errs = np.array([ (r.get('errors') and r['errors'].get(norm)) or np.nan for r in analysis['results'] ], dtype=float)
            # filter valid positive entries for log-log fit
            valid = np.isfinite(errs) & (errs > 0)
            if np.count_nonzero(valid) >= 2:
                logN = np.log(Ns_plot[valid])
                logE = np.log(errs[valid])
                slope, intercept = np.polyfit(logN, logE, 1)
                # compute standard error and 95% CI for slope when possible
                nobs = logN.size
                dof = nobs - 2
                # residuals and Sxx
                ypred = slope * logN + intercept
                resid = logE - ypred
                rss = float(np.sum(resid ** 2))
                Sxx = float(np.sum((logN - float(np.mean(logN))) ** 2))
                if dof > 0 and Sxx > 0:
                    se = float(np.sqrt((rss / dof) / Sxx))
                    # t critical value; try to use scipy if available for accurate small-sample t
                    try:
                        # Use scipy for precise t critical value when available
                        import importlib
                        if importlib.util.find_spec('scipy') is not None:
                            stats = __import__('importlib').import_module('scipy.stats')
                            tcrit = float(stats.t.ppf(0.975, dof))
                        else:
                            tcrit = 1.96
                    except Exception:
                        tcrit = 1.96
                    ci_low = float(slope - tcrit * se)
                    ci_high = float(slope + tcrit * se)
                else:
                    se = None
                    ci_low = None
                    ci_high = None

                slopes.append({'norm': norm, 'slope': float(slope), 'se': se, 'ci_low': ci_low, 'ci_high': ci_high})
                if se is not None:
                    label = f"{norm} (s={slope:.2f} ± {se:.2f})"
                else:
                    label = f"{norm} (s={slope:.2f})"
            else:
                slopes.append({'norm': norm, 'slope': None, 'se': None, 'ci_low': None, 'ci_high': None})
                label = f"{norm} (s=–)"

            # plot all points (matplotlib will handle NaNs by breaking the line)
            ax2.loglog(Ns_plot, errs, 'o-', label=label)

        ax2.set_xlabel('N')
        ax2.set_ylabel('Error')
        ax2.set_title('Convergence')
        ax2.grid(True, which='both', ls=':')
        ax2.legend()
        st.pyplot(fig2)

        # Show slopes as a small table and provide CSV export
        try:
            import pandas as _pd
            slopes_df = _pd.DataFrame(slopes)
            st.subheader('Observed slopes (log-log)')
            st.table(slopes_df)
            # CSV export
            csv_buf = slopes_df.to_csv(index=False).encode('utf-8')
            st.download_button('Download slopes CSV', data=csv_buf, file_name=f'slopes_{norms_fname}.csv', mime='text/csv')
        except Exception:
            # fallback: print simple text
            for s in slopes:
                st.write(f"{s['norm']}: slope = {s['slope']}, se={s.get('se')}, ci=({s.get('ci_low')},{s.get('ci_high')})")

    buf2 = BytesIO()
    fig2.savefig(buf2, format='png', bbox_inches='tight')
    buf2.seek(0)
    # create a safe filename from selected norms
    norms_fname = "_".join(norm_choices) if norm_choices else 'l2_discrete'
    st.download_button("Download convergence PNG", data=buf2, file_name=f"bvp_convergence_{norms_fname}.png", mime='image/png')

    # Show selected norm rendered with LaTeX
    st.markdown("---")
    st.subheader("Selected norm")
    # Render LaTeX for all selected norms
    if norm_choices:
        for k in norm_choices:
            st.latex(NORM_DEFS.get(k, k))
    else:
        st.latex(NORM_DEFS['l2_discrete'])

    # No per-node pointwise table: 'pointwise' is the L1 sum of abs(errors) returned by the solver

    # show convergence order estimate if available
    orders = analysis.get('orders', {})
    if 'l2_discrete' in orders and orders['l2_discrete']:
        st.write('Observed L2 orders (w.r.t next N):', orders['l2_discrete'])

    st.success('Done')
