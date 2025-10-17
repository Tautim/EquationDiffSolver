# File: /solver/fd_bvp_gui.py
"""
Tkinter-based GUI for fd_bvp_corrected solver.
Allows user input of functions p(x), q(x), f(x), u_exact(x), constants, and N values.
Displays:
  - Exact vs Numerical solution plot
  - Error vs N convergence (log-log)
Also prints estimated convergence order and saves both plots as PNG.
"""

import tkinter as tk
from tkinter import messagebox
import numpy as np
import math
from fd_bvp_corrected import solve_and_analyze
from fd_bvp_plot import plot_results, safe_savefig

# Matplotlib embedding for LaTeX rendering in Tkinter
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Safety limit: maximum number of points to plot / save to avoid excessive image sizes
MAX_POINTS = 2000000  # two million points


def make_lambda(expr: str):
    """Convert 'x' expression into callable function."""
    if not expr.strip():
        return None
    try:
        return eval(f"lambda x: {expr}", {"np": np, "math": math})
    except Exception as e:
        messagebox.showerror("Invalid Expression", f"Could not parse expression:\n{expr}\n\n{e}")
        return None

def run_solver():
    """Run the solver with user input and display/save plots."""
    try:
        p_expr = p_entry.get().strip()
        q_expr = q_entry.get().strip()
        f_expr = f_entry.get().strip()
        u_expr = u_exact_entry.get().strip()
        L = float(L_entry.get().strip())
        x0 = float(x0_entry.get().strip())
        alpha = float(alpha_entry.get().strip())
        beta = float(beta_entry.get().strip())
        N_sol = int(Nsol_entry.get().strip())
        N_max = int(Nmax_entry.get().strip())
    except ValueError:
        messagebox.showerror("Input Error", "Invalid numerical input.")
        return

    # Convert to callables
    p = make_lambda(p_expr)
    q = make_lambda(q_expr)
    f = make_lambda(f_expr)
    u_exact = make_lambda(u_expr) if u_expr else None
    if not all([p, q, f]):
        return

    # Generate list of N values (doubling sequence)
    Ns = []
    n = N_sol
    while n <= N_max:
        Ns.append(n)
        n *= 2
    if Ns[-1] != N_max:
        Ns.append(N_max)

    messagebox.showinfo("Running Solver", f"Solving for N = {Ns}")

    # Run convergence analysis (over Ns up to N_max)
    analysis = solve_and_analyze(p, q, f, L, alpha, beta, Ns, u_exact=u_exact, x0=x0)

    # Separately compute the single solution for the requested N (N_sol) so that
    # the solution plot corresponds exactly to the user's "N (for solution plot)" field.
    try:
        single_sol = None
        single_sol = __import__('fd_bvp_corrected').solve_fd_bvp(p, q, f, L, alpha, beta, N_sol, return_matrix=False, x0=x0)
    except Exception:
        # fallback: compute via solve_and_analyze with single-element list
        single_analysis = solve_and_analyze(p, q, f, L, alpha, beta, [N_sol], u_exact=u_exact, x0=x0)
        single_sol = single_analysis['results'][0]

    # Prepare equation info for plots (preserve user-typed expressions)
    equation_info = {
        'p_expr': p_expr,
        'q_expr': q_expr,
        'f_expr': f_expr,
        'L': L,
        'x0': x0,
        'alpha': alpha,
        'beta': beta,
    }

    # Norm selection and LaTeX string
    norm_key = norm_var.get()
    norm_latex = None
    for k, s in NORM_CHOICES:
        if k == norm_key:
            norm_latex = s
            break
    # update the LaTeX label in the GUI
    try:
        norm_latex_label.config(text=norm_latex)
    except Exception:
        pass

    # --- Compute convergence rate ---
    results = analysis["results"]
    if u_exact:
        Ns_list = np.array([r["N"] for r in results])
        # choose which error series to use for slope estimation
        errs = np.array([r["errors"].get(norm_key, r["errors"].get('l2_discrete')) for r in results])
        if len(errs) >= 2:
            logN = np.log(Ns_list)
            logE = np.log(errs)
            slope, intercept = np.polyfit(logN, logE, 1)
            messagebox.showinfo(
                "Convergence Rate",
                f"Estimated convergence order: {abs(slope):.2f}\n(Expected ≈ 2.0 for 2nd-order FD)"
            )
        else:
            messagebox.showinfo("Convergence Rate", "Not enough points to estimate slope.")

    # --- Plot and save ---
    if u_exact:
        # Use the single_sol (for the user's requested N) as the solution plot.
        # If the single solution has too many points, downsample only that result.
        # single_sol from solve_fd_bvp returns a dict with keys including 'x_full' and 'u'.
        sol_x = single_sol.get('x_full') if isinstance(single_sol, dict) else None
        sol_u = single_sol.get('u') if isinstance(single_sol, dict) else None
        if sol_x is None or sol_u is None:
            # If single_sol is actually in 'results' form (from solve_and_analyze), adapt
            if isinstance(single_sol, dict) and 'results' in single_sol:
                sol_x = single_sol['results'][0]['x_full']
                sol_u = single_sol['results'][0]['u']
        total_pts = sol_x.size if sol_x is not None else 0
        if total_pts > MAX_POINTS:
            factor = int(np.ceil(total_pts / MAX_POINTS))
            msg = (
                f"The requested solution (N={N_sol}) has {total_pts} points which is large for plotting.\n"
                f"Downsampling by factor {factor} to ~{int(total_pts/factor)} points for plotting and saving."
            )
            messagebox.showwarning("Large Plot", msg)
            ds_indices = np.arange(0, total_pts, factor)
            sol_result = {'N': N_sol, 'x_full': sol_x[ds_indices], 'u': sol_u[ds_indices]}
        else:
            sol_result = {'N': N_sol, 'x_full': sol_x, 'u': sol_u}

        # plot_results will use solution_result if provided and still plot convergence from analysis
        plot_results(analysis, u_exact, show=True, save_prefix="bvp_output", equation_info=equation_info, solution_result=sol_result, norm_key=norm_key, norm_latex=norm_latex)
    else:
        from matplotlib import pyplot as plt
        res = results[-1]
        x_full, u_num = res["x_full"], res["u"]
        plt.figure(figsize=(6,4))
        plt.plot(x_full, u_num, "r.-", label="Numerical")
        plt.xlabel("x"); plt.ylabel("u(x)")
        plt.title(f"Numerical Solution (N={res['N']})")
        plt.grid(True, ls=":")
        plt.legend()
    plt.tight_layout()
    fig = plt.gcf()
    safe_savefig(fig, "bvp_output_solution.png", dpi=200)
    plt.show()

    # Update domain label so endpoints are visible in the GUI
    left = x0
    right = x0 + L
    try:
        domain_label.config(text=f"Domain: [{left:.6g}, {right:.6g}]")
    except Exception:
        pass
    messagebox.showinfo("Done", "Plots saved as:\n"
                                "bvp_output_solution.png\n"
                                "bvp_output_convergence.png")

# ---------------- GUI SETUP ----------------
root = tk.Tk()
root.title("Finite Difference BVP Solver (GUI)")
root.geometry("540x500")
root.resizable(False, False)

fields = [
    ("p(x) =", "0"),
    ("q(x) =", "0"),
    ("f(x) =", "-(math.pi**2)*math.sin(math.pi*x)"),
    ("u_exact(x) =", "math.sin(math.pi*x)"),
    ("L =", "1.0"),
    ("x0 =", "0.0"),
    ("alpha =", "0.0"),
    ("beta =", "0.0"),
    ("N (for solution plot) =", "16"),
    ("Max N (for error plot) =", "128"),
]

entries = []
for i, (lbl, default) in enumerate(fields):
    tk.Label(root, text=lbl, anchor="w", font=("Segoe UI", 10)).grid(
        row=i, column=0, padx=10, pady=5, sticky="w"
    )
    ent = tk.Entry(root, width=38)
    ent.insert(0, default)
    ent.grid(row=i, column=1, padx=10, pady=5)
    entries.append(ent)

(p_entry, q_entry, f_entry, u_exact_entry,
 L_entry, x0_entry, alpha_entry, beta_entry,
 Nsol_entry, Nmax_entry) = entries

# --- Norm selection widgets (dropdown + LaTeX display) ---
# Choices: (key, LaTeX string)
NORM_CHOICES = [
    ("l2_discrete", r"\|u - u_{num}\|_{2,disc} = \sqrt{h \sum_i e_i^2}"),
    ("l2_trap", r"\|u - u_{num}\|_{2,trap} = \sqrt{\sum_i h_i \frac{e_i^2 + e_{i+1}^2}{2}}"),
    ("max", r"\|u - u_{num}\|_{\infty} = \max_i |e_i|"),
]

# Norm dropdown and LaTeX label
tk.Label(root, text="Norm:", anchor="w", font=("Segoe UI", 10)).grid(row=len(fields), column=0, padx=10, pady=5, sticky="w")
norm_var = tk.StringVar(value=NORM_CHOICES[0][0])
norm_menu = tk.OptionMenu(root, norm_var, *[c[0] for c in NORM_CHOICES])
norm_menu.config(width=28)
norm_menu.grid(row=len(fields), column=1, padx=10, pady=5, sticky="w")

# A short header label above the rendered definitions
norm_latex_label = tk.Label(root, text="Definitions:", fg="black", wraplength=380, justify="left")
norm_latex_label.grid(row=len(fields)+1, column=0, columnspan=2, padx=10, pady=(0,6))

# Update norm LaTeX label when dropdown selection changes
def _update_norm_label(*args):
    key = norm_var.get()
    for k, s in NORM_CHOICES:
        if k == key:
            # Keep the short header label unchanged; selection doesn't change the
            # rendered definitions (we render all at once below).
            try:
                norm_latex_label.config(text=f"Definitions: (selected = {k})")
            except Exception:
                pass
            break

# Trace changes (Tkinter compatibility)
try:
    norm_var.trace_add('write', _update_norm_label)
except AttributeError:
    norm_var.trace('w', _update_norm_label)

# --- Embedded Matplotlib figure to render selected norm LaTeX ---
fig_norm = plt.Figure(figsize=(4.4, 1.2), dpi=100)
ax = fig_norm.add_subplot(111)
ax.axis('off')

def render_all_norms():
    # Build a multiline LaTeX string with each definition on its own line
    lines = [s for (_k, s) in NORM_CHOICES]
    multiline = "\\\n".join([f"${line}$" for line in lines])
    ax.clear()
    # place multiline text centered
    ax.text(0.5, 0.5, multiline, ha='center', va='center', fontsize=11)
    ax.axis('off')
    canvas.draw_idle()

canvas = FigureCanvasTkAgg(fig_norm, master=root)
canvas_widget = canvas.get_tk_widget()
canvas_widget.grid(row=len(fields)+1, column=0, columnspan=2, padx=10, pady=(24,6))

# Render all norms initially
try:
    render_all_norms()
except Exception:
    pass

run_btn = tk.Button(
    root, text="Run Solver", command=run_solver,
    bg="#2b6cb0", fg="white", font=("Segoe UI", 11, "bold"), width=25
)
run_btn.grid(row=len(fields)+2, column=0, columnspan=2, pady=20)

# Small label to display solved domain endpoints
domain_label = tk.Label(root, text="Domain: [0, 1]", fg="black")
domain_label.grid(row=len(fields)+3, column=0, columnspan=2, pady=(0,6))

tk.Label(
    root,
    text="Tip: use math.* or np.* for functions (e.g. math.exp(-x), np.sin(x))",
    fg="gray"
).grid(row=len(fields)+4, column=0, columnspan=2, pady=(0,10))

root.mainloop()
