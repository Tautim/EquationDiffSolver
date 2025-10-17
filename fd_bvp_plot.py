# File: fd_bvp_plot.py
# --- Plotting utilities ---
import matplotlib.pyplot as plt
import numpy as np

def safe_savefig(fig, filename, dpi=200):
    """Save figure while ensuring pixel dimensions per axis stay below 2**23-1.
    If needed, reduce dpi to fit limits and return the used dpi.
    """
    max_px = (2 ** 23) - 1
    w_in, h_in = fig.get_size_inches()
    # compute max allowed dpi for each axis
    max_dpi_w = max_px // int(np.ceil(w_in)) if w_in > 0 else dpi
    max_dpi_h = max_px // int(np.ceil(h_in)) if h_in > 0 else dpi
    allowed_dpi = int(min(dpi, max_dpi_w, max_dpi_h)) if min(max_dpi_w, max_dpi_h) >= 1 else 1
    if allowed_dpi < dpi:
        print(f"Warning: requested dpi={dpi} too large for figure size {w_in}x{h_in}in; reducing to dpi={allowed_dpi} to avoid huge image.")
    fig.savefig(filename, dpi=allowed_dpi, bbox_inches='tight')
    return allowed_dpi

def plot_results(analysis, u_exact, show=True, save_prefix=None, equation_info=None, plot_solution: bool = True, solution_result: dict | None = None, norm_key: str = 'l2_discrete', norm_latex: str | None = None):
    """
    Plot exact vs numerical solution for finest grid,
    and log–log convergence curve ||error|| vs N.
    
    Parameters:
    -----------
    analysis : dict
        Results from solve_and_analyze
    u_exact : callable
        Exact solution function
    show : bool
        Whether to display plots
    save_prefix : str
        Prefix for saved plot filenames
    equation_info : dict, optional
        Dictionary with keys: 'p_expr', 'q_expr', 'f_expr', 'L', 'alpha', 'beta'
        to display the equation being solved
    """
    results = analysis["results"]
    # --- 1. Exact vs numerical plot ---
    # If caller provided a specific solution_result (for a particular N), use it.
    finest = solution_result if solution_result is not None else results[-1]
    x_full = finest["x_full"]
    u_num = finest["u"]
    u_ex = np.array([u_exact(xi) for xi in x_full])

    if plot_solution:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(x_full, u_num, "ro--", label="Numerical", zorder=2)
        ax.plot(x_full, u_ex, "k-", lw=2.5, label="Exact", zorder=3)
        # Add norm label (LaTeX) in the title or as a subtitle if provided
        if norm_latex:
            ax.set_title(f"Solution Comparison (N={finest['N']}) — $\mathrm{{{norm_latex}}}$")
        else:
            ax.set_title(f"Solution Comparison (N={finest['N']})")
    else:
        fig = None
        ax = None
    ax.set_title(f"Solution Comparison (N={finest['N']})")
    ax.set_xlabel("x")
    ax.set_ylabel("y(x)")
    ax.grid(True, ls=":")
    ax.legend()
    
    # Add equation text below the plot if equation_info provided
    if equation_info:
        p_str = equation_info.get('p_expr', '0')
        q_str = equation_info.get('q_expr', '0')
        f_str = equation_info.get('f_expr', '0')
        L = equation_info.get('L', 1.0)
        x0 = equation_info.get('x0', 0.0)
        alpha = equation_info.get('alpha', 0.0)
        beta = equation_info.get('beta', 0.0)

        # Build equation string using the actual domain [x0, x0+L]
        x_left = x0
        x_right = x0 + L
        eq_text = (
            f"$y''(x) + ({p_str})y'(x) + ({q_str})y(x) = {f_str}$\n"
            f"$x \in [{x_left}, {x_right}]$,  $y({x_left}) = {alpha}$,  $y({x_right}) = {beta}$"
        )

        # Reserve bottom margin for the equation text then add it inside the figure
        # Use tight_layout with rect to leave room at the bottom for the text box
        plt.tight_layout(rect=(0, 0.18, 1, 1))
        fig.text(0.5, 0.09, eq_text, ha='center', va='top',
                 fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    else:
        plt.tight_layout()
    if save_prefix and fig is not None:
        fig = plt.gcf()
        safe_savefig(fig, f"{save_prefix}_solution.png", dpi=200)

    # --- 2. Convergence plot ---
    Ns = [r["N"] for r in results]
    # extract errors according to norm_key
    if norm_key not in ('l2_discrete', 'l2_trap', 'max'):
        norm_key = 'l2_discrete'
    errs = [r["errors"].get(norm_key, r["errors"].get('l2_discrete')) for r in results]
    plt.figure(figsize=(5,4))
    plt.loglog(Ns, errs, "bo-", lw=2, label="‖error‖₂")
    plt.xlabel("N")
    # Use LaTeX label if provided
    if norm_latex:
        plt.ylabel(fr"{norm_latex}")
    else:
        plt.ylabel("‖u_exact - u_num‖₂")
    plt.title("Convergence (L₂ error vs N)")
    plt.grid(True, which="both", ls=":")
    plt.legend()

    # fit slope (place in axes coords to avoid huge data-coordinate positions)
    if len(Ns) >= 2:
        logN, logE = np.log(Ns), np.log(errs)
        slope, _ = np.polyfit(logN, logE, 1)
        ax = plt.gca()
        ax.text(0.05, 0.95, f"Slope ≈ {abs(slope):.2f}", transform=ax.transAxes,
                fontsize=10, color="black", va='top')

    plt.tight_layout()
    if save_prefix:
        fig2 = plt.gcf()
        safe_savefig(fig2, f"{save_prefix}_convergence.png", dpi=200)
    if show:
        plt.show()