# File: fd_bvp_corrected.py
"""
Finite-difference solver for
  u''(x) + p(x) u'(x) + q(x) u(x) = f(x),  x in (0,L)
  u(0)=alpha, u(L)=beta

Correct discretization of the convection term p(x)u':
  central difference => term (h/2) p_i (y_{i+1} - y_{i-1})
  leads to asymmetric off-diagonals:
    superdiag (row i): 1 + (h/2) p_i
    subdiag   (row i): 1 - (h/2) p_i

This implementation:
- Build correct tridiagonal system
- Thomas solver
- Error computation (max, discrete L2)
- Plot exact vs numeric (finest N)
- Log-log plot of L2 error vs N (expected slope ~ -2)
"""
from typing import Callable, Optional, List, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
from fd_bvp_plot import safe_savefig

# Safety limit: maximum number of points to plot / save to avoid excessive image sizes
MAX_POINTS = 2000000  # two million points

# --- Thomas algorithm (tridiagonal solver) ---
def thomas_solve(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """
    Solve tridiagonal system: a (sub, length n-1), b (diag, n), c (super, n-1), d (rhs, n).
    """
    n = b.size
    # Make floats and copies
    ac = a.astype(float).copy()
    bc = b.astype(float).copy()
    cc = c.astype(float).copy()
    dc = d.astype(float).copy()

    # Forward elimination
    for i in range(1, n):
        m = ac[i-1] / bc[i-1]
        bc[i] = bc[i] - m * cc[i-1]
        dc[i] = dc[i] - m * dc[i-1]

    # Back substitution
    x = np.empty(n, dtype=float)
    x[-1] = dc[-1] / bc[-1]
    for i in range(n-2, -1, -1):
        x[i] = (dc[i] - cc[i] * x[i+1]) / bc[i]
    return x

# --- Build tridiagonal with correct signs for convective term ---
def build_tridiagonal(
    p: Callable[[float], float],
    q: Callable[[float], float],
    f: Callable[[float], float],
    L: float,
    alpha: float,
    beta: float,
    N: int,
    x0: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (a, b, c, d, x_internal)
      a: subdiag (length N-1)
      b: diag    (length N)
      c: super   (length N-1)
      d: rhs     (length N)
      x_internal: internal grid points x_i, i=1..N
    Discrete equation (row i):
      (1 + h/2 p_i) y_{i+1} + (-2 + h^2 q_i) y_i + (1 - h/2 p_i) y_{i-1} = h^2 f_i
    """
    if N < 1:
        raise ValueError("N must be >= 1")
    h = L / (N + 1)
    # internal nodes x_1..x_N shifted by x0: x0 + (i+1)*h
    x = np.array([x0 + (i + 1) * h for i in range(N)])  # internal nodes x_1..x_N
    p_vals = np.array([p(xi) for xi in x], dtype=float)
    q_vals = np.array([q(xi) for xi in x], dtype=float)
    f_vals = np.array([f(xi) for xi in x], dtype=float)

    # diagonal
    b = -2.0 + (h ** 2) * q_vals

    # superdiag for row i (i=1..N-1 at python idx 0..N-2): 1 + h/2 * p_i
    c = (1.0 + (h / 2.0) * p_vals[:-1]).copy()   # length N-1

    # subdiag for row i+1 (i=1..N-1 at python idx 0..N-2): 1 - h/2 * p_{i+1}
    a = (1.0 - (h / 2.0) * p_vals[1:]).copy()    # length N-1

    # RHS
    d = (h ** 2) * f_vals

    # boundary adjustments:
    # For first interior equation (i=1, idx 0): coefficient multiplying y_0 (=alpha) is (1 - h/2 * p_1)
    d[0] -= (1.0 - (h / 2.0) * p_vals[0]) * alpha
    # For last interior equation (i=N, idx N-1): coefficient multiplying y_{N+1} (=beta) is (1 + h/2 * p_N)
    d[-1] -= (1.0 + (h / 2.0) * p_vals[-1]) * beta

    return a, b, c, d, x

# --- Matrix checks ---
def check_diagonal_dominance(A: np.ndarray) -> bool:
    """
    Check if A is strictly diagonally dominant and has no zero on upper diagonal.
    Conditions:
      1. |A[i,i]| > sum(|A[i,j]|) for all j != i
      2. upper diagonal entries != 0
    Returns True if dominant, else False (and prints warnings).
    """
    n = A.shape[0]
    dominant = True
    for i in range(n):
        diag = abs(A[i, i])
        off_sum = np.sum(np.abs(A[i, :])) - diag
        if diag < off_sum:
            print(f"⚠️ Row {i}: |diag|={diag:.3e} <= off-diag sum={off_sum:.3e}")
            dominant = False

    # Check upper diagonal
    for i in range(n - 1):
        if abs(A[i, i + 1]) < 1e-14:
            print(f"⚠️ Upper diagonal element A[{i},{i+1}] ≈ 0 -> may cause instability.")
            dominant = False
    if dominant:
        print("✅ Matrix is strictly diagonally dominant and upper diagonal nonzero.")
    else:
        print("⚠️ Matrix is NOT strictly diagonally dominant.")
    return dominant


# --- Solver wrapper ---
def solve_fd_bvp(
    p: Callable[[float], float],
    q: Callable[[float], float],
    f: Callable[[float], float],
    L: float,
    alpha: float,
    beta: float,
    N: int,
    return_matrix: bool = False,
    x0: float = 0.0,
) -> Dict:
    a, b, c, d, x_internal = build_tridiagonal(p, q, f, L, alpha, beta, N, x0=x0)
    y_internal = thomas_solve(a, b, c, d)
    h = L / (N + 1)
    # full grid includes boundary points at x0 and x0 + L
    x_full = np.concatenate(([x0], x_internal, [x0 + L]))
    u_full = np.concatenate(([alpha], y_internal, [beta]))
    out = {"x_full": x_full, "u": u_full, "h": h, "a": a, "b": b, "c": c, "d": d}

    # Always form A to check dominance
    A = np.zeros((N, N), dtype=float)
    idx = np.arange(N)
    A[idx, idx] = b
    if N > 1:
        A[idx[:-1], idx[1:]] = c
        A[idx[1:], idx[:-1]] = a

    # --- check diagonal dominance ---
    check_diagonal_dominance(A)

    if return_matrix:
        out["A"] = A
    return out


# --- Error computations ---
def compute_error_norms(x_full: np.ndarray, u_num: np.ndarray, u_exact: Callable[[float], float]) -> Dict[str, Any]:
    """
    Compute several discrete error norms between numerical and exact solutions evaluated at grid points.

    Returns a dict with keys:
      - 'max' : discrete max norm (infinity norm) = max_i |e_i|
      - 'l2_discrete' : Riemann-rectangle (midpoint/left) L2 approximation = sqrt(h * sum e_i^2)
      - 'l2_trap' : composite-trapezoid L2 approximation = sqrt( sum_i h_i*(e_i^2+e_{i+1}^2)/2 )
    The trapezoidal rule is more accurate and also supports non-uniform grids.
            Additional keys added:
                - 'euclidean' : Euclidean (vector) norm = sqrt(sum_i e_i^2) (no h weighting)
                - 'pointwise' : L1 (sum of absolute) error = sum_i |e_i| (scalar)
    """
    u_ex = np.array([u_exact(xi) for xi in x_full], dtype=float)
    e = u_num - u_ex
    max_err = float(np.max(np.abs(e)))

    # If uniform (or at least has >=2 points), compute spacing(s)
    if x_full.size >= 2:
        hs = np.diff(x_full)
        # use the first spacing as h for the simple discrete L2 (rectangle rule)
        h = float(hs[0])
    else:
        h = 1.0
        hs = np.array([1.0])

    # Rectangle / simple discrete L2 (uniform grid assumed)
    l2_discrete = float(np.sqrt(h * np.sum(e ** 2)))

    # Trapezoidal approximation: supports non-uniform grids
    if x_full.size >= 2:
        # integral ≈ sum_i hs[i] * (e[i]**2 + e[i+1]**2) / 2
        integral_approx = float(np.sum(hs * (e[:-1] ** 2 + e[1:] ** 2) / 2.0))
        l2_trap = float(np.sqrt(max(integral_approx, 0.0)))
    else:
        l2_trap = l2_discrete

    # Euclidean (vector) norm (no grid spacing multiplier)
    euclidean = float(np.linalg.norm(e))

    # Pointwise L1: sum of absolute errors (scalar)
    pointwise = float(np.sum(np.abs(e)))

    return {
        "max": max_err,
        "l2_discrete": l2_discrete,
        "l2_trap": l2_trap,
        "euclidean": euclidean,
        "pointwise": pointwise,
    }

# --- Run multiple N and analyze convergence ---
def solve_and_analyze(
    p: Callable[[float], float],
    q: Callable[[float], float],
    f: Callable[[float], float],
    L: float,
    alpha: float,
    beta: float,
    Ns: List[int],
    u_exact: Optional[Callable[[float], float]] = None,
    x0: float = 0.0,
) -> Dict:
    results = []
    for N in Ns:
        sol = solve_fd_bvp(p, q, f, L, alpha, beta, N, x0=x0)
        entry = {"N": N, "h": sol["h"], "x_full": sol["x_full"], "u": sol["u"]}
        if u_exact is not None:
            entry["errors"] = compute_error_norms(sol["x_full"], sol["u"], u_exact)
        results.append(entry)

    orders = {}
    if u_exact is not None and len(results) >= 2:
        l2_orders = []
        max_orders = []
        for i in range(len(results) - 1):
            e1 = results[i]["errors"]["l2_discrete"]
            e2 = results[i + 1]["errors"]["l2_discrete"]
            p_est = (np.log(e1 / e2) / np.log(2.0)) if (e1 > 0 and e2 > 0) else None
            l2_orders.append(p_est)
            m1 = results[i]["errors"]["max"]
            m2 = results[i + 1]["errors"]["max"]
            p_est_max = (np.log(m1 / m2) / np.log(2.0)) if (m1 > 0 and m2 > 0) else None
            max_orders.append(p_est_max)
        orders["l2_discrete"] = l2_orders
        orders["max"] = max_orders

    return {"results": results, "orders": orders}

# --- Plotting ---
def plot_solution_comparison(x_full: np.ndarray, u_num: np.ndarray, u_exact: Callable[[float], float], title: str = "", save_prefix: str | None = None, show: bool = True):
    u_ex = np.array([u_exact(xi) for xi in x_full])
    plt.figure(figsize=(7,4))
    plt.plot(x_full, u_num, "ro--", label="Numerical")
    plt.plot(x_full, u_ex, "k-", lw=2.5, label="Exact")  # thicker line drawn last

    plt.xlabel('x')
    plt.ylabel('u(x)')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    if save_prefix:
        fig = plt.gcf()
        safe_savefig(fig, f"{save_prefix}.png", dpi=200)
    if show:
        plt.show()

def plot_convergence(Ns: List[int], errs: List[float], xlabel='N', ylabel='L2 error', title='Convergence', save_prefix: str | None = None, show: bool = True):
    plt.figure(figsize=(6,4))
    plt.loglog(Ns, errs, 'o-', base=2)
    # fit slope in log-log (linear regression)
    logN = np.log(Ns)
    logE = np.log(errs)
    slope, intercept = np.polyfit(logN, logE, 1)
    plt.loglog(Ns, np.exp(intercept) * np.array(Ns) ** slope, '--', label=f'slope={slope:.2f}')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, which='both', ls=':')
    plt.legend()
    plt.tight_layout()
    if save_prefix:
        fig = plt.gcf()
        safe_savefig(fig, f"{save_prefix}.png", dpi=200)
    if show:
        plt.show()

# --- Demonstration example (sin(pi x), p=q=0) ---
if __name__ == "__main__":
    import math

    # Problem: u(x)=sin(pi x) on [0,1], u'' = -pi^2 sin(pi x) => f = -pi^2 sin(pi x)
    p = lambda x: 0.0
    q = lambda x: 0.0
    f = lambda x: - (math.pi ** 2) * math.sin(math.pi * x)
    u_exact = lambda x: math.sin(math.pi * x)
    L = 1.0
    alpha = 0.0
    beta = 0.0

    Ns = [16, 32, 64, 128, 256]
    analysis = solve_and_analyze(p, q, f, L, alpha, beta, Ns, u_exact=u_exact)

    print("N     h               max_err         L2_err       observed_order_L2 (w.r.t next N)")
    for i,res in enumerate(analysis["results"]):
        N = res["N"]
        h = res["h"]
        errs = res["errors"]
        order = None
        if i < len(analysis["results"]) - 1:
            order = analysis["orders"]["l2_discrete"][i]
        print(f"{N:4d}  {h:.3e}  {errs['max']:.3e}  {errs['l2_discrete']:.3e}    {order}")

    # Plot exact vs numerical for finest N
    finest = analysis["results"][-1]
    total_pts = finest["x_full"].size
    if total_pts > MAX_POINTS:
        factor = int(np.ceil(total_pts / MAX_POINTS))
        print(f"Large solution with {total_pts} points -> downsampling by factor {factor} for plotting/saving.")
        ds_idx = np.arange(0, total_pts, factor)
        x_ds = finest["x_full"][ds_idx]
        u_ds = finest["u"][ds_idx]
        plot_solution_comparison(x_ds, u_ds, u_exact, title=f"Exact vs Numerical (N={finest['N']})", save_prefix="bvp_output_solution")
    else:
        plot_solution_comparison(finest["x_full"], finest["u"], u_exact, title=f"Exact vs Numerical (N={finest['N']})", save_prefix="bvp_output_solution")

    # Plot convergence: L2 vs N (log-log)
    Ns_list = [r["N"] for r in analysis["results"]]
    errs_list = [r["errors"]["l2_discrete"] for r in analysis["results"]]
    plot_convergence(Ns_list, errs_list, xlabel='N', ylabel='L2 discrete error', title='Convergence (L2 error vs N)', save_prefix="bvp_output_convergence")
