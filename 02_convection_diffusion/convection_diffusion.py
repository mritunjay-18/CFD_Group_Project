"""Part B: 1D steady convection-diffusion finite volume solver (Versteeg & Malalasekera, Ch. 5).

Solves  d/dx(rho*u*phi) = d/dx(Gamma*dphi/dx)  on [0, L], phi(0)=phi_A, phi(L)=phi_B,
with CDS, first-order Upwind (UDS) and QUICK, and validates against the exact solution.
All schemes assume u > 0.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Paths and utils.py compatibility
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

try:
    from utils import tdma  # TODO: match P1's tdma signature once utils.py is pushed
except ImportError:
    def tdma(a, b, c, d):
        """Thomas algorithm for a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i].

        a[0] and c[-1] are ignored. Inputs are not modified.
        """
        a, b, c, d = (np.asarray(v, dtype=float) for v in (a, b, c, d))
        n = len(d)
        cp = np.zeros(n)
        dp = np.zeros(n)
        cp[0] = c[0] / b[0]
        dp[0] = d[0] / b[0]
        for i in range(1, n):
            m = b[i] - a[i] * cp[i - 1]
            cp[i] = c[i] / m if i < n - 1 else 0.0
            dp[i] = (d[i] - a[i] * dp[i - 1]) / m
        x = np.empty(n)
        x[-1] = dp[-1]
        for i in range(n - 2, -1, -1):
            x[i] = dp[i] - cp[i] * x[i + 1]
        return x

# ----------------------------------------------------------------------------
# Problem definition
# ----------------------------------------------------------------------------
L, RHO, GAMMA = 1.0, 1.0, 0.1
PHI_A, PHI_B = 1.0, 0.0


def cell_centers(N):
    dx = L / N
    return (np.arange(N) + 0.5) * dx


def velocity_from_pe_cell(pe_cell, N):
    """u such that Pe_cell = rho*u*dx/Gamma."""
    return pe_cell * GAMMA / (RHO * (L / N))


def pe_global(u):
    return RHO * u * L / GAMMA


def exact_solution(x, pe_l):
    """Exact phi(x); overflow-safe for large Pe_L."""
    s = np.asarray(x, dtype=float) / L
    if abs(pe_l) < 1e-12:
        frac = s
    elif pe_l > 0:  # (e^{Pe s}-1)/(e^{Pe}-1) with e^{Pe} factored out
        frac = (np.exp(pe_l * (s - 1.0)) - np.exp(-pe_l)) / (-np.expm1(-pe_l))
    else:
        frac = np.expm1(pe_l * s) / np.expm1(pe_l)
    return PHI_A + (PHI_B - PHI_A) * frac


# ----------------------------------------------------------------------------
# CDS and UDS (tridiagonal, Versteeg Examples 5.1 / 5.2)
# ----------------------------------------------------------------------------
def _tri_system(aW, aE, Su, Sp):
    """a_P = a_W + a_E - S_p ; returns TDMA arrays (a, b, c, d)."""
    return -aW, aW + aE - Sp, -aE, Su


def cds_system(N, u):
    dx, F, D = L / N, RHO * u, GAMMA / (L / N)
    aW, aE = np.full(N, D + F / 2), np.full(N, D - F / 2)
    Su, Sp = np.zeros(N), np.zeros(N)
    aW[0], Sp[0], Su[0] = 0.0, -(2 * D + F), (2 * D + F) * PHI_A      # west wall
    aE[-1], Sp[-1], Su[-1] = 0.0, -(2 * D - F), (2 * D - F) * PHI_B   # east wall
    return _tri_system(aW, aE, Su, Sp)


def uds_system(N, u):
    dx, F, D = L / N, RHO * u, GAMMA / (L / N)
    aW, aE = np.full(N, D + max(F, 0.0)), np.full(N, D + max(-F, 0.0))
    Su, Sp = np.zeros(N), np.zeros(N)
    aW[0], Sp[0], Su[0] = 0.0, -(2 * D + F), (2 * D + F) * PHI_A      # west wall
    aE[-1], Sp[-1], Su[-1] = 0.0, -2 * D, 2 * D * PHI_B               # east wall
    return _tri_system(aW, aE, Su, Sp)


def solve_cds(N, u):
    return tdma(*cds_system(N, u))


def solve_uds(N, u):
    return tdma(*uds_system(N, u))


# ----------------------------------------------------------------------------
# QUICK (Versteeg Example 5.3): exact dense matrix + deferred-correction TDMA
# ----------------------------------------------------------------------------
# A linear expression is a pair (vec, const) meaning vec @ phi + const.
def _node(k, N):
    """Cell k (0-based); k=-1 / k=N are mirror ghosts phi_0 = 2phi_A - phi_1 etc."""
    v = np.zeros(N)
    if k == -1:
        v[0], c = -1.0, 2 * PHI_A
    elif k == N:
        v[N - 1], c = -1.0, 2 * PHI_B
    else:
        v[k], c = 1.0, 0.0
    return v, c


def _const(c, N):
    return np.zeros(N), c


def _lin(*terms):
    v, c = 0.0, 0.0
    for w, (tv, tc) in terms:
        v = v + w * tv
        c += w * tc
    return v, c


def _quick_face_phi(j, N):
    """Convective face value at face j (0 = west wall, N = east wall), u > 0."""
    if j == 0:
        return _const(PHI_A, N)
    return _lin((6 / 8, _node(j - 1, N)), (3 / 8, _node(j, N)), (-1 / 8, _node(j - 2, N)))


def _quick_face_diff(j, N, D):
    """Diffusive flux Gamma*dphi/dx at face j (quadratic wall gradients)."""
    if j == 0:   # D[(8/3)(phi_1-phi_A) - (1/3)(phi_2-phi_1)]
        return _lin((3 * D, _node(0, N)), (-D / 3, _node(1, N)), (-8 * D / 3, _const(PHI_A, N)))
    if j == N:   # D[(8/3)(phi_B-phi_N) - (1/3)(phi_N-phi_{N-1})]
        return _lin((-3 * D, _node(N - 1, N)), (D / 3, _node(N - 2, N)), (8 * D / 3, _const(PHI_B, N)))
    return _lin((D, _node(j, N)), (-D, _node(j - 1, N)))


def quick_dense_system(N, u):
    """Dense QUICK system A phi = rhs. Each face flux is built once and shared by its two cells."""
    assert N >= 3, "QUICK needs N >= 3"
    F, D = RHO * u, GAMMA / (L / N)
    A, rhs = np.zeros((N, N)), np.zeros(N)
    for i in range(N):
        fe, fw = _quick_face_phi(i + 1, N), _quick_face_phi(i, N)
        de, dw = _quick_face_diff(i + 1, N, D), _quick_face_diff(i, N, D)
        vec, const = _lin((F, fe), (-F, fw), (-1.0, de), (1.0, dw))  # residual = 0
        A[i], rhs[i] = vec, -const
    return A, rhs


def solve_quick_direct(N, u):
    A, rhs = quick_dense_system(N, u)
    return np.linalg.solve(A, rhs)


def solve_quick(N, u, tol=1e-12, max_iter=5000, verify=True):
    """QUICK via deferred correction: upwind matrix (TDMA) on the LHS, QUICK-minus-upwind on the RHS.

    Update: A_uds * dphi = rhs_q - A_q*phi_old  (=> phi_new = phi_old + omega*dphi).
    Under-relaxation omega is reduced only if the plain iteration fails to converge.
    Returns (phi, iterations).
    """
    a, b, c, d = uds_system(N, u)
    A_q, rhs_q = quick_dense_system(N, u)
    phi0 = tdma(a, b, c, d)

    for omega in (1.0, 0.8, 0.6, 0.4, 0.25):
        phi, converged = phi0.copy(), False
        for it in range(1, max_iter + 1):
            dphi = omega * tdma(a, b, c, rhs_q - A_q @ phi)
            phi = phi + dphi
            if np.max(np.abs(dphi)) < tol:
                converged = True
                break
        if converged:
            break
    if not converged:
        raise RuntimeError(f"QUICK deferred correction did not converge (N={N}, u={u})")

    if verify:
        diff = np.max(np.abs(phi - solve_quick_direct(N, u)))
        assert diff < 1e-9, f"QUICK deferred correction vs direct solve differ by {diff:.2e}"
    return phi, it


# ----------------------------------------------------------------------------
# Error metrics
# ----------------------------------------------------------------------------
def errors(phi, N, u):
    x = cell_centers(N)
    e = phi - exact_solution(x, pe_global(u))
    return np.sqrt(np.sum(e**2) * (L / N)), np.max(np.abs(e))   # L2 (RMS-type), Linf


def solve_all(N, u):
    """Returns {scheme: phi} and QUICK iteration count."""
    phi_q, it = solve_quick(N, u)
    return {"CDS": solve_cds(N, u), "Upwind": solve_uds(N, u), "QUICK": phi_q}, it


# ----------------------------------------------------------------------------
# Console runs
# ----------------------------------------------------------------------------
def textbook_verification():
    N = 5
    for u in (0.1, 2.5):
        sols, it = solve_all(N, u)
        x = cell_centers(N)
        ex = exact_solution(x, pe_global(u))
        print(f"\n--- Textbook check: N={N}, u={u}, Pe_cell={RHO*u*L/N/GAMMA:.2f}, "
              f"QUICK iters={it} ---")
        print(f"{'x':>6} {'Exact':>10} {'CDS':>10} {'Upwind':>10} {'QUICK':>10}")
        for i in range(N):
            print(f"{x[i]:6.2f} {ex[i]:10.4f} {sols['CDS'][i]:10.4f} "
                  f"{sols['Upwind'][i]:10.4f} {sols['QUICK'][i]:10.4f}")


def project_benchmarks(N=10, pes=(0.2, 2.0, 10.0)):
    print(f"\n--- Benchmarks: N={N} ---")
    print(f"{'Pe_cell':>7} {'u':>6} {'Pe_L':>6} {'Scheme':>7} {'L2':>11} {'Linf':>11} "
          f"{'min(phi)':>10} {'max(phi)':>10} {'QUICK it':>9}")
    for pe in pes:
        u = velocity_from_pe_cell(pe, N)
        sols, it = solve_all(N, u)
        for name, phi in sols.items():
            l2, linf = errors(phi, N, u)
            its = str(it) if name == "QUICK" else "-"
            print(f"{pe:7.1f} {u:6.2f} {pe_global(u):6.1f} {name:>7} {l2:11.3e} {linf:11.3e} "
                  f"{phi.min():10.4f} {phi.max():10.4f} {its:>9}")


def grid_convergence(pe_l=20.0, Ns=(5, 10, 20, 40, 80, 160)):
    u = pe_l * GAMMA / (RHO * L)
    res = {k: [] for k in ("CDS", "Upwind", "QUICK")}
    for N in Ns:
        sols, _ = solve_all(N, u)
        for k in res:
            res[k].append(errors(sols[k], N, u)[0])
    dxs = np.array([L / N for N in Ns])
    res = {k: np.array(v) for k, v in res.items()}

    print(f"\n--- Grid convergence: Pe_L={pe_l}, u={u} (L2 error, observed order) ---")
    print(f"{'N':>5} {'dx':>9} " + " ".join(f"{k:>11} {'p':>5}" for k in res))
    for i, N in enumerate(Ns):
        row = f"{N:5d} {dxs[i]:9.5f} "
        for k in res:
            p = np.log(res[k][i - 1] / res[k][i]) / np.log(dxs[i - 1] / dxs[i]) if i else float("nan")
            row += f"{res[k][i]:11.3e} {p:5.2f} "
        print(row)
    return dxs, res


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
STYLE = {"Exact": dict(color="k", lw=2.0),
         "CDS": dict(color="tab:red", marker="s", ms=5, ls="--", lw=1.3),
         "Upwind": dict(color="tab:blue", marker="^", ms=5, ls="-.", lw=1.3),
         "QUICK": dict(color="tab:green", marker="o", ms=5, ls="-", lw=1.3)}


def _with_walls(phi):
    return np.concatenate(([PHI_A], phi, [PHI_B]))


def _x_with_walls(N):
    return np.concatenate(([0.0], cell_centers(N), [L]))


def plot_pe_comparison(N=10, pes=(0.2, 2.0, 10.0)):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    xe = np.linspace(0, L, 500)
    for ax, pe in zip(axes, pes):
        u = velocity_from_pe_cell(pe, N)
        sols, _ = solve_all(N, u)
        ax.plot(xe, exact_solution(xe, pe_global(u)), label="Exact", **STYLE["Exact"])
        for k, phi in sols.items():
            ax.plot(_x_with_walls(N), _with_walls(phi), label=k, **STYLE[k])
        ax.set(title=f"$Pe_{{cell}}$ = {pe:g}, u = {u:g} (N = {N})", xlabel="x", ylabel=r"$\phi$")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "partB_pe_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_high_pe(N=10, pe=10.0):
    u = velocity_from_pe_cell(pe, N)
    sols, _ = solve_all(N, u)
    x, xe = cell_centers(N), np.linspace(0, L, 500)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(xe, exact_solution(xe, pe_global(u)), label="Exact", **STYLE["Exact"])
    for k, phi in sols.items():
        ax.plot(_x_with_walls(N), _with_walls(phi), label=k, **STYLE[k])

    # CDS: annotate the cell with the largest departure from the exact solution
    cds = sols["CDS"]
    k = int(np.argmax(np.abs(cds - exact_solution(x, pe_global(u)))))
    ax.annotate(f"CDS oscillations (Pe > 2)\nmin = {cds.min():.2f}, max = {cds.max():.2f}",
                xy=(x[k], cds[k]), xytext=(0.42, 0.83), textcoords="axes fraction",
                color="tab:red", fontsize=10, arrowprops=dict(arrowstyle="->", color="tab:red"))
    ax.annotate("Upwind smearing\n(false diffusion)", xy=(x[-1], sols["Upwind"][-1]),
                xytext=(0.46, 0.52), textcoords="axes fraction", color="tab:blue", fontsize=10,
                arrowprops=dict(arrowstyle="->", color="tab:blue"))
    ax.set(title=f"High-Pe behaviour: $Pe_{{cell}}$ = {pe:g}, u = {u:g}, N = {N}",
           xlabel="x", ylabel=r"$\phi$")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "partB_high_pe_behavior.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_grid_convergence(dxs, res, pe_l=20.0):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k, e in res.items():
        ax.loglog(dxs, e, label=k, **{kk: v for kk, v in STYLE[k].items() if kk != "ls"})
    for p, name in ((1, "O(dx)"), (2, r"O(dx$^2$)"), (3, r"O(dx$^3$)")):
        ref = 0.3 * res["QUICK"][0] * (dxs / dxs[0]) ** p   # parallel guide lines below the data
        ax.loglog(dxs, ref, "--", color="gray", lw=1)
        ax.text(dxs[-1], ref[-1], f" {name}", color="gray", va="center", fontsize=9)
    ax.set(xlabel="dx", ylabel=r"$L_2$ error", title=f"Grid convergence, $Pe_L$ = {pe_l:g}")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "partB_grid_convergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    textbook_verification()
    project_benchmarks()
    dxs, res = grid_convergence()
    plot_pe_comparison()
    plot_high_pe()
    plot_grid_convergence(dxs, res)
    print(f"\nFigures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()