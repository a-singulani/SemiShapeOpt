import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem

from ufl import (
    TestFunction, TrialFunction,
    split, derivative, grad, inner, dx, exp, as_vector, as_ufl,
    SpatialCoordinate,
)
import basix.ufl
import ufl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── 1. Physical Parameters ────────────────────────────────────────────────────

eps_s   = 11.7 * 8.854e-12   # permittivity of Si [F/m]
q       = 1.602e-19          # elementary charge [C]
k_B     = 1.381e-23          # Boltzmann constant [J/K]
T       = 300.0              # temperature [K]
mu_n    = 0.1350             # electron mobility [m²/(V·s)]
mu_p    = 0.0480             # hole mobility [m²/(V·s)]
n_i     = 1.5e16             # intrinsic carrier density [m⁻³]
N_dop   = 1.0e24             # doping concentration magnitude [m⁻³]
L_ref   = 1.0e-6             # reference length [m]
A_cs    = 1.0e-8             # device cross-sectional area [m²]  (100 μm × 100 μm)
tau_SRH = 1.0e-3             # SRH minority-carrier lifetime [s]
Phi     = 2.5e19            # photon flux at illuminated surface [photons/(m²·s)]  (≈ AM1.5 at 500 nm)
alpha   = 1.0e6              # absorption coefficient [m⁻¹]  (Si at ~500 nm green light)
V_app   = -0.2               # applied voltage [V]

# ── 2. Dimensionless Parameters ───────────────────────────────────────────────

U_T   = k_B * T / q
lam2  = (eps_s * U_T) / (q * n_i * L_ref**2)
mu_r  = mu_p / mu_n
C_dop = N_dop / n_i
V_d   = V_app / U_T
tau_0   = tau_SRH * mu_n * U_T / L_ref**2       # dimensionless SRH lifetime
alpha_d = alpha * L_ref                          # dimensionless absorption coefficient
G_0     = Phi * alpha * L_ref**2 / (mu_n * n_i * U_T)  # dimensionless peak generation rate

print("=" * 50)
print(f"  U_T   = {U_T:.4f} V")
print(f"  λ²    = {lam2:.4e}")
print(f"  μ_r   = {mu_r:.4f}")
print(f"  C_dop = {C_dop:.4e}")
print(f"  τ₀    = {tau_0:.4e} (dimensionless)")
print(f"  α·L   = {alpha_d:.4e} (dimensionless)")
print(f"  G₀    = {G_0:.4e} (dimensionless peak generation)")
print(f"  V_app = {V_d:.4f} (dimensionless)")
print("=" * 50)

# ── 3. Mesh ───────────────────────────────────────────────────────────────────

n_cells = 500
domain  = mesh.create_interval(MPI.COMM_WORLD, n_cells, [0.0, 1.0])

# ── 4. Mixed Function Space W = CG1 × CG1 × CG1 ──────────────────────────────

P1  = basix.ufl.element("Lagrange", domain.topology.cell_name(), 1)
elem = basix.ufl.mixed_element([P1, P1, P1])
W   = fem.functionspace(domain, elem)
V_h = W.sub(0).collapse()[0]

# ── 5. Doping & Built-in Potential ───────────────────────────────────────────

sharpness = 200.0

C_func = fem.Function(V_h, name="C")
C_func.interpolate(lambda x: C_dop * np.tanh(sharpness * (x[0] - 0.5)))

psi_bi = fem.Function(V_h, name="psi_bi")
psi_bi.interpolate(
    lambda x: np.arcsinh(C_dop * np.tanh(sharpness * (x[0] - 0.5)) / 2.0)
)

# ── 6. Solution Function & Initial Guess ─────────────────────────────────────

w = fem.Function(W, name="w")   # (ψ, u_n, v_p)  — Slotboom variables

def set_initial_guess(w, psi_bi, V_step=0.0):
    """
    Slotboom initial guess:
      ψ   ← ψ_bi
      u_n ← exp(-φ_n)  with φ_n linearly interpolated V_step → 0
      v_p ← exp( φ_p)  with φ_p linearly interpolated V_step → 0
    """
    W0, W0_to_W = W.sub(0).collapse()
    W1, W1_to_W = W.sub(1).collapse()
    W2, W2_to_W = W.sub(2).collapse()

    psi_init = fem.Function(W0)
    psi_init.interpolate(psi_bi)
    w.x.array[W0_to_W] = psi_init.x.array

    un_init = fem.Function(W1)
    un_init.interpolate(lambda x: np.exp(-V_step * (1.0 - x[0])))
    w.x.array[W1_to_W] = un_init.x.array

    vp_init = fem.Function(W2)
    vp_init.interpolate(lambda x: np.exp( V_step * (1.0 - x[0])))
    w.x.array[W2_to_W] = vp_init.x.array

# ── 7. Boundary Conditions ────────────────────────────────────────────────────

def make_bcs(V_step):
    """
    Ohmic contact BCs in Slotboom variables (u_n = exp(-φ_n), v_p = exp(φ_p)):
      Left  (x=0, p-contact): ψ = ψ_bi(0)+V_step, u_n = exp(-V_step), v_p = exp(V_step)
      Right (x=1, n-contact): ψ = ψ_bi(1),         u_n = 1,            v_p = 1
    """
    psi_L = float(np.arcsinh(-C_dop / 2.0)) + V_step
    psi_R = float(np.arcsinh( C_dop / 2.0))
    un_L  = float(np.exp(-V_step))
    vp_L  = float(np.exp( V_step))

    def left(x):  return np.isclose(x[0], 0.0)
    def right(x): return np.isclose(x[0], 1.0)

    W0, _ = W.sub(0).collapse()
    W1, _ = W.sub(1).collapse()
    W2, _ = W.sub(2).collapse()

    dofs_L0 = fem.locate_dofs_geometrical((W.sub(0), W0), left)[0]
    dofs_R0 = fem.locate_dofs_geometrical((W.sub(0), W0), right)[0]
    dofs_L1 = fem.locate_dofs_geometrical((W.sub(1), W1), left)[0]
    dofs_R1 = fem.locate_dofs_geometrical((W.sub(1), W1), right)[0]
    dofs_L2 = fem.locate_dofs_geometrical((W.sub(2), W2), left)[0]
    dofs_R2 = fem.locate_dofs_geometrical((W.sub(2), W2), right)[0]

    return [
        fem.dirichletbc(fem.Constant(domain, psi_L), dofs_L0, W.sub(0)),
        fem.dirichletbc(fem.Constant(domain, psi_R), dofs_R0, W.sub(0)),
        fem.dirichletbc(fem.Constant(domain, un_L),  dofs_L1, W.sub(1)),
        fem.dirichletbc(fem.Constant(domain, 1.0),   dofs_R1, W.sub(1)),
        fem.dirichletbc(fem.Constant(domain, vp_L),  dofs_L2, W.sub(2)),
        fem.dirichletbc(fem.Constant(domain, 1.0),   dofs_R2, W.sub(2)),
    ]

# ── 8. Weak Form ──────────────────────────────────────────────────────────────

dw      = TestFunction(W)
w_trial = TrialFunction(W)

psi_w, u_n_w, v_p_w = split(w)
v_psi, v_un,  v_vp  = split(dw)

lam2_c = fem.Constant(domain, lam2)
mu_r_c = fem.Constant(domain, mu_r)

# Slotboom variables: u_n = exp(-φ_n),  v_p = exp(φ_p)
# Carrier densities:  n   = exp(ψ)·u_n, p   = exp(-ψ)·v_p
#
# The continuity equations in Slotboom form have strictly positive coefficients
# exp(±ψ) everywhere, eliminating the degenerate-coefficient problem that causes
# oscillations when n or p → 0 in the depletion region.
clamp    = 500.0
exp_psi  = exp(ufl.min_value(ufl.max_value( psi_w, as_ufl(-clamp)), as_ufl(clamp)))
exp_mpsi = exp(ufl.min_value(ufl.max_value(-psi_w, as_ufl(-clamp)), as_ufl(clamp)))

n_w = exp_psi  * u_n_w
p_w = exp_mpsi * v_p_w

# SRH recombination in Slotboom variables (midgap trap, n_t = p_t = n_i → 1 normalised):
#   R = (n·p − 1) / (τ₀·(n + p + 2))
# The product n·p = exp(ψ)·u_n·exp(−ψ)·v_p = u_n·v_p — ψ cancels exactly.
# Denominator ≥ 2 always, so no division-by-zero.
# R > 0 (forward bias / bulk), R < 0 (generation in depletion / reverse bias).
tau_0_c = fem.Constant(domain, tau_0)
R_srh   = (u_n_w * v_p_w - as_ufl(1.0)) / \
          (tau_0_c * (exp_psi * u_n_w + exp_mpsi * v_p_w + as_ufl(2.0)))

# Beer-Lambert photogeneration (front-illuminated from p-side at x=0):
#   G(x) = G₀ · exp(−α·L · x_dim)
# G > 0 acts as negative recombination; set Phi=0 for dark operation.
x_ufl = SpatialCoordinate(domain)
G_0_c = fem.Constant(domain, G_0)
alp_c = fem.Constant(domain, alpha_d)
G_ph  = G_0_c * exp(-alp_c * x_ufl[0])

# Residual F(w; dw) = 0
#   Poisson:              λ² ∫ ∇ψ·∇v_ψ dx = ∫ (p − n + C) v_ψ dx
#   Electron continuity:      ∫ exp(ψ)  ∇u_n·∇v_un dx + ∫ (R_srh − G_ph) v_un dx = 0
#   Hole continuity:      μ_r ∫ exp(−ψ) ∇v_p·∇v_vp  dx + ∫ (R_srh − G_ph) v_vp dx = 0

F  = inner(lam2_c * grad(psi_w),             grad(v_psi)) * dx \
   - inner(p_w - n_w + C_func,               v_psi)       * dx \
   + inner(exp_psi  * grad(u_n_w),           grad(v_un))  * dx \
   + inner(R_srh - G_ph,                     v_un)        * dx \
   + inner(mu_r_c * exp_mpsi * grad(v_p_w),  grad(v_vp))  * dx \
   + inner(R_srh - G_ph,                     v_vp)        * dx

# Jacobian J = dF/dw (computed automatically by UFL)
J = derivative(F, w, w_trial)

# ── 9. Newton Solver ──────────────────────────────────────────────────────────

def make_newton_solver(F, w, bcs, prefix):
    """
    DOLFINx API: NonlinearProblem wraps SNES directly.
    petsc_options_prefix must be unique per solve to avoid option conflicts.
    """
    problem = NonlinearProblem(
        F, w,
        petsc_options_prefix=prefix,
        bcs=bcs,
        J=J,
        petsc_options={
            "snes_type":               "newtonls",
            "snes_linesearch_type":    "bt",        # backtracking line search
            "snes_atol":               1e-10,
            "snes_rtol":               1e-12,
            "snes_max_it":             50,
            "snes_monitor":            None,        # prints each Newton step
            "ksp_type":                "preonly",
            "pc_type":                 "lu",
            "pc_factor_mat_solver_type": "mumps",
        }
    )
    return problem

# ── 10. Current Computation ───────────────────────────────────────────────────

def compute_current(w):
    """
    Integrate total current in Slotboom form:
        J_n = +exp(ψ) ∇u_n,  J_p = -μ_r exp(-ψ) ∇v_p
        I   = ∫ (J_n + J_p)·ê_x dx
    Derivation: u_n = exp(-φ_n) → ∇φ_n = -∇u_n/u_n, n = exp(ψ)·u_n
                J_n = -n·∇φ_n = +exp(ψ)·∇u_n  (note: + sign, not -)
    """
    from dolfinx.fem import assemble_scalar, form

    psi_h = fem.Function(V_h)
    u_n_h = fem.Function(V_h)
    v_p_h = fem.Function(V_h)

    W0, W0_map = W.sub(0).collapse()
    W1, W1_map = W.sub(1).collapse()
    W2, W2_map = W.sub(2).collapse()

    psi_h.x.array[:] = w.x.array[W0_map]
    u_n_h.x.array[:] = w.x.array[W1_map]
    v_p_h.x.array[:] = w.x.array[W2_map]

    exp_psi_h  = fem.Function(V_h)
    exp_mpsi_h = fem.Function(V_h)
    exp_psi_h.x.array[:]  = np.exp(np.clip( psi_h.x.array, -500, 500))
    exp_mpsi_h.x.array[:] = np.exp(np.clip(-psi_h.x.array, -500, 500))

    J_n = form( inner(exp_psi_h  * grad(u_n_h), as_vector([1.0])) * dx)
    J_p = form(-mu_r * inner(exp_mpsi_h * grad(v_p_h), as_vector([1.0])) * dx)

    return assemble_scalar(J_n) + assemble_scalar(J_p)

# ── 11. Branch Sweep ──────────────────────────────────────────────────────────

def sweep_branch(V_points, label):
    print(f"\n{'='*50}")
    print(f"  {label} branch")
    print(f"{'='*50}")

    # Cold start from equilibrium
    set_initial_guess(w, psi_bi, V_step=0.0)
    problem = make_newton_solver(F, w, make_bcs(0.0), prefix="eq_")
    problem.solve()
    print("  Equilibrium: ⎷")

    V_out = []
    I_out = []

    for i, V_phys in enumerate(V_points[1:]):
        V_dim   = V_phys / U_T
        bcs     = make_bcs(V_dim)
        problem = make_newton_solver(F, w, bcs, prefix=f"{label[:3]}_{i}_")

        try:
            problem.solve()
            I      = compute_current(w)
            status = "⎷"
        except Exception as e:
            I      = np.nan
            status = f"◉  {e}"

        print(f"  V = {V_phys:+.4f} V  |  I = {I:.4e}  |  {status}")
        V_out.append(V_phys)
        I_out.append(I)

    return np.array(V_out), np.array(I_out)

# ── 12. I-V Sweep ─────────────────────────────────────────────────────────────

V_max  =  0.6
V_min  = -0.5
n_fwd  =  40
n_rev  =  100

V_fwd = np.linspace(0.0, V_max, n_fwd + 1)
V_rev = np.linspace(0.0, V_min, n_rev + 1)

V_fwd_out, I_fwd = sweep_branch(V_fwd, "Forward")
V_rev_out, I_rev = sweep_branch(V_rev, "Reverse")

# Compute I at V=0 explicitly — cannot assume I=0 under illumination (I_sc ≠ 0).
set_initial_guess(w, psi_bi, V_step=0.0)
make_newton_solver(F, w, make_bcs(0.0), prefix="sc_").solve()
I_sc = compute_current(w)
print(f"\n  Short-circuit current (V=0): I_sc = {I_sc:.4e} (dimensionless)")

# Assemble full I-V curve
V_iv = np.concatenate([V_rev_out[::-1], [0.0],  V_fwd_out])
I_iv = np.concatenate([I_rev[::-1],     [I_sc], I_fwd    ])

# ── 13. Solution Profiles at Final Forward Bias ───────────────────────────────

set_initial_guess(w, psi_bi, V_step=0.0)
for i, V_step in enumerate(np.linspace(0.0, V_d, 6)):
    bcs     = make_bcs(V_step)
    problem = make_newton_solver(F, w, bcs, prefix=f"profile_{i}_")
    problem.solve()

# Extract Slotboom subfields via dof maps
W0, W0_map = W.sub(0).collapse()
W1, W1_map = W.sub(1).collapse()
W2, W2_map = W.sub(2).collapse()

psi_h = fem.Function(V_h)
u_n_h = fem.Function(V_h)
v_p_h = fem.Function(V_h)

psi_h.x.array[:] = w.x.array[W0_map]
u_n_h.x.array[:] = w.x.array[W1_map]
v_p_h.x.array[:] = w.x.array[W2_map]

# Coordinates
coords = V_h.tabulate_dof_coordinates()[:, 0]
idx    = np.argsort(coords)
x_pl   = coords[idx]

psi_pl = psi_h.x.array[idx]
un_pl  = u_n_h.x.array[idx]
vp_pl  = v_p_h.x.array[idx]

# Reconstruct quasi-Fermi levels and carrier densities
phin_pl = -np.log(np.clip(un_pl, 1e-300, None))   # φ_n = -ln(u_n)
phip_pl =  np.log(np.clip(vp_pl, 1e-300, None))   # φ_p =  ln(v_p)
n_pl    = np.exp(np.clip( psi_pl, -500, 500)) * un_pl
p_pl    = np.exp(np.clip(-psi_pl, -500, 500)) * vp_pl

# Element-midpoint current densities in Slotboom form:
#   J_n = -exp(ψ) ∇u_n,  J_p = -μ_r exp(-ψ) ∇v_p
# Gradients of CG1 Slotboom variables are piecewise-constant and exact per
# element; exp(±ψ_mid) provides a smooth, always-positive coefficient — no
# degenerate factors, no oscillations.
h_el    = np.diff(x_pl)
x_mid   = 0.5 * (x_pl[:-1]  + x_pl[1:])
psi_mid = 0.5 * (psi_pl[:-1] + psi_pl[1:])
dun     = np.diff(un_pl) / h_el
dvp     = np.diff(vp_pl) / h_el
J_n_pl  =  np.exp(np.clip( psi_mid, -500, 500)) * dun
J_p_pl  = -mu_r * np.exp(np.clip(-psi_mid, -500, 500)) * dvp

# ── 14. Dimensional conversion for plots ─────────────────────────────────────
# Reference current density: J_ref = q·μ_n·n_i·U_T / L_ref  [A/m²]
# 1 A/m² = 0.1 mA/cm²
J_ref    = q * mu_n * n_i * U_T / L_ref   # [A/m²]

x_um     = x_pl  * L_ref * 1e6            # [μm]
x_mid_um = x_mid * L_ref * 1e6            # [μm]

psi_V    = psi_pl  * U_T                  # [V]
phin_V   = phin_pl * U_T                  # [V]
phip_V   = phip_pl * U_T                  # [V]

n_cm3    = n_pl * n_i * 1e-6              # [cm⁻³]
p_cm3    = p_pl * n_i * 1e-6              # [cm⁻³]
ni_cm3   = n_i  * 1e-6                    # [cm⁻³]

J_n_mA   = J_n_pl * J_ref * 0.1             # [mA/cm²]
J_p_mA   = J_p_pl * J_ref * 0.1             # [mA/cm²]
I_mA     = I_iv   * J_ref * A_cs * 1e3      # [mA]  = J [A/m²] × A_cs [m²] × 1e3

# ── 15. Plots ─────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle(
    f"P-N Junction — Newton Solver\n"
    f"$n_i={n_i:.2e}$ m$^{{-3}}$,  $N={N_dop:.2e}$ m$^{{-3}}$,  "
    f"$\\tau_{{SRH}}={tau_SRH:.0e}$ s",
    fontsize=12
)

# Potentials
ax = axes[0, 0]
ax.plot(x_um, psi_V,  label=r"$\psi$")
ax.plot(x_um, phin_V, label=r"$\phi_n$", linestyle="--")
ax.plot(x_um, phip_V, label=r"$\phi_p$", linestyle=":")
ax.axvline(L_ref * 0.5 * 1e6, color="gray", linestyle=":", linewidth=0.8)
ax.set_xlabel(r"$x$ [μm]")
ax.set_ylabel("Potential [V]")
ax.set_title(f"Potentials at $V_{{app}}={V_app}$ V")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Carrier densities
ax = axes[0, 1]
ax.semilogy(x_um, n_cm3, label=r"$n$")
ax.semilogy(x_um, p_cm3, label=r"$p$")
ax.semilogy(x_um, np.full_like(x_um, ni_cm3), "k:", linewidth=0.8, label=r"$n_i$")
ax.axvline(L_ref * 0.5 * 1e6, color="gray", linestyle=":", linewidth=0.8)
ax.set_xlabel(r"$x$ [μm]")
ax.set_ylabel(r"Carrier density [cm$^{-3}$]")
ax.set_title("Carrier densities")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Current densities
ax = axes[1, 0]
ax.plot(x_mid_um, J_n_mA,              label=r"$J_n$")
ax.plot(x_mid_um, J_p_mA,              label=r"$J_p$")
ax.plot(x_mid_um, J_n_mA + J_p_mA,   label=r"$J_{tot}$", linestyle="--", color="black")
ax.axvline(L_ref * 0.5 * 1e6, color="gray", linestyle=":", linewidth=0.8)
ax.set_xlabel(r"$x$ [μm]")
ax.set_ylabel(r"Current density [mA/cm$^2$]")
ax.set_title("Current densities")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# I-V curve
ax = axes[1, 1]
ax.plot(V_iv, I_mA, "o-", color="steelblue", markersize=4)
ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Applied voltage [V]")
ax.set_ylabel("Current [mA]")
ax.set_title(f"I-V characteristic  ($A_{{cs}}={A_cs:.0e}$ m²)")
ax.grid(True, alpha=0.3)

# Inset: |I| on log scale — four quadrants to handle photocurrent sign flip
# With illumination the curve shifts down: forward bias can be negative below V_oc.
axins = ax.inset_axes([0.08, 0.35, 0.5, 0.55])

fin = np.isfinite(I_mA)
fwd_pos = (V_iv >= 0) & fin & (I_mA >  0)   # diode current dominates (incl. V=0 if I_sc>0)
fwd_neg = (V_iv >= 0) & fin & (I_mA <  0)   # photocurrent dominates; incl. V=0 (I_sc)
rev_neg = (V_iv <  0) & fin & (I_mA <  0)   # reverse + photocurrent
rev_pos = (V_iv <  0) & fin & (I_mA >  0)   # rare: net positive in reverse

if fwd_pos.any():
    axins.semilogy(V_iv[fwd_pos],  I_mA[fwd_pos], "o-", color="darkorange",
                   markersize=3, label=r"Fwd $I>0$")
if fwd_neg.any():
    axins.semilogy(V_iv[fwd_neg], -I_mA[fwd_neg], "o--", color="firebrick",
                   markersize=3, label=r"Fwd $|I|$ ($I<0$)")
if rev_neg.any():
    axins.semilogy(V_iv[rev_neg], -I_mA[rev_neg], "s-", color="steelblue",
                   markersize=3, label=r"Rev $|I|$")
if rev_pos.any():
    axins.semilogy(V_iv[rev_pos],  I_mA[rev_pos], "s--", color="seagreen",
                   markersize=3, label=r"Rev $I>0$")

axins.set_xlabel("V [V]", fontsize=8)
axins.set_ylabel(r"$|I|$ [mA]", fontsize=8)
axins.set_title("$|I|$ — log scale", fontsize=8)
axins.legend(fontsize=7)
axins.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("pn_junction_newton.png", dpi=150)
print("\n Saved to pn_junction_newton.png")