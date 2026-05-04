import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem

from ufl import (
    TestFunction, TrialFunction,
    split, derivative, grad, inner, dx, ds, exp, as_ufl,
    FacetNormal,
)
import basix.ufl
import ufl
from scipy.interpolate import griddata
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
N_p_dop = 1.0e24             # p-region doping concentration magnitude [m⁻³]
N_n_dop = 1.0e24             # n-region doping concentration magnitude [m⁻³]
L_ref   = 1.0e-6             # reference length [m]
A_cs    = 1.0e-8             # device cross-sectional area [m²]  (100 μm × 100 μm)
tau_SRH = 1.0e-3             # SRH minority-carrier lifetime [s]
Phi     = 2.5e19             # photon flux [photons/(m²·s)]  (≈ AM1.5 at 500 nm)
alpha   = 1.0e6              # absorption coefficient [m⁻¹]  (Si at ~500 nm green light)
V_app   = -0.2               # applied voltage [V]

# ── 2. Dimensionless Parameters ───────────────────────────────────────────────

U_T     = k_B * T / q
lam2    = (eps_s * U_T) / (q * n_i * L_ref**2)
mu_r    = mu_p / mu_n
C_p_dop = N_p_dop / n_i
C_n_dop = N_n_dop / n_i
V_d     = V_app / U_T
tau_0   = tau_SRH * mu_n * U_T / L_ref**2       # dimensionless SRH lifetime
alpha_d = alpha * L_ref                          # dimensionless absorption coefficient
G_0     = Phi * alpha * L_ref**2 / (mu_n * n_i * U_T)  # dimensionless peak generation rate

print("=" * 50)
print("  2-D Photodiode — DOLFINx Newton Solver")
print(f"  U_T     = {U_T:.4f} V")
print(f"  λ²      = {lam2:.4e}")
print(f"  μ_r     = {mu_r:.4f}")
print(f"  C_p_dop = {C_p_dop:.4e}")
print(f"  C_n_dop = {C_n_dop:.4e}")
print(f"  τ₀      = {tau_0:.4e} (dimensionless)")
print(f"  α·L     = {alpha_d:.4e} (dimensionless)")
print(f"  G₀      = {G_0:.4e} (dimensionless peak generation)")
print(f"  V_app   = {V_d:.4f} (dimensionless)")
print("=" * 50)

# ── 3. Mesh ───────────────────────────────────────────────────────────────────
# Top-view layout geometry:
#   square centered at the origin, [-L_box/2, L_box/2]² in dimensionless units.
#   p-region: four circular disks in a 2 × 2 array, each with radius p_radius.
#   n-region: remaining area.

nx, ny   = 80, 80
L_box    = 1.0
half_box = L_box / 2.0
p_radius = 0.08
p_offset = 0.15
p_centers = np.array([
    [-p_offset, -p_offset],
    [ p_offset, -p_offset],
    [-p_offset,  p_offset],
    [ p_offset,  p_offset],
])

domain = mesh.create_rectangle(
    MPI.COMM_WORLD,
    [[-half_box, -half_box], [half_box, half_box]],
    [nx, ny],
    cell_type=mesh.CellType.triangle,
)

# ── 4. Mixed Function Space W = CG1 × CG1 × CG1 ──────────────────────────────

P1  = basix.ufl.element("Lagrange", domain.topology.cell_name(), 1)
elem = basix.ufl.mixed_element([P1, P1, P1])
W   = fem.functionspace(domain, elem)
V_h = W.sub(0).collapse()[0]

# ── 5. Doping & Built-in Potential ───────────────────────────────────────────

sharpness = 120.0

def nearest_p_circle_distance(x):
    dx = x[0][None, :] - p_centers[:, 0, None]
    dy = x[1][None, :] - p_centers[:, 1, None]
    return np.min(np.sqrt(dx**2 + dy**2), axis=0)

def radial_doping(x):
    signed_distance = nearest_p_circle_distance(x) - p_radius
    s = np.tanh(sharpness * signed_distance)
    return 0.5 * (C_n_dop - C_p_dop) + 0.5 * (C_n_dop + C_p_dop) * s

C_func = fem.Function(V_h, name="C")
C_func.interpolate(radial_doping)

psi_bi = fem.Function(V_h, name="psi_bi")
psi_bi.interpolate(lambda x: np.arcsinh(radial_doping(x) / 2.0))

# ── 6. Solution Function & Initial Guess ─────────────────────────────────────

w = fem.Function(W, name="w")   # (ψ, u_n, v_p)  — Slotboom variables

def contact_shape(x):
    """
    Smooth layout ramp: 1 at the p-contact centers, 0 near the outer n-contact.
    """
    return np.maximum(0.0, 1.0 - nearest_p_circle_distance(x) / half_box)

def set_initial_guess(w, psi_bi, V_step=0.0):
    """
    Slotboom initial guess:
      ψ   ← ψ_bi
      u_n ← exp(-φ_n)  with φ_n ramped from V_step at p-contact centers to 0 at edges
      v_p ← exp( φ_p)  with φ_p ramped from V_step at p-contact centers to 0 at edges
    """
    W0, W0_to_W = W.sub(0).collapse()
    W1, W1_to_W = W.sub(1).collapse()
    W2, W2_to_W = W.sub(2).collapse()

    psi_init = fem.Function(W0)
    psi_init.interpolate(psi_bi)
    w.x.array[W0_to_W] = psi_init.x.array

    un_init = fem.Function(W1)
    un_init.interpolate(lambda x: np.exp(-V_step * contact_shape(x)))
    w.x.array[W1_to_W] = un_init.x.array

    vp_init = fem.Function(W2)
    vp_init.interpolate(lambda x: np.exp( V_step * contact_shape(x)))
    w.x.array[W2_to_W] = vp_init.x.array

# ── 7. Boundary Conditions ────────────────────────────────────────────────────

def make_bcs(V_step):
    """
    Ohmic contact BCs in Slotboom variables (u_n = exp(-φ_n), v_p = exp(φ_p)):
      Circle centers (p-contact): ψ = ψ_P+V_step, u_n = exp(-V_step), v_p = exp(V_step)
      Square edges    (n-contact): ψ = ψ_N,        u_n = 1,            v_p = 1
    """
    psi_P = float(np.arcsinh(-C_p_dop / 2.0)) + V_step
    psi_N = float(np.arcsinh( C_n_dop / 2.0))
    un_P  = float(np.exp(-V_step))
    vp_P  = float(np.exp( V_step))

    def p_contact_centers(x):
        located = np.zeros(x.shape[1], dtype=bool)
        for center in p_centers:
            located |= np.isclose(x[0], center[0]) & np.isclose(x[1], center[1])
        return located

    def edges(x):
        return (
            np.isclose(x[0], -half_box) | np.isclose(x[0], half_box) |
            np.isclose(x[1], -half_box) | np.isclose(x[1], half_box)
        )

    W0, _ = W.sub(0).collapse()
    W1, _ = W.sub(1).collapse()
    W2, _ = W.sub(2).collapse()

    dofs_P0 = fem.locate_dofs_geometrical((W.sub(0), W0), p_contact_centers)[0]
    dofs_N0 = fem.locate_dofs_geometrical((W.sub(0), W0), edges)[0]
    dofs_P1 = fem.locate_dofs_geometrical((W.sub(1), W1), p_contact_centers)[0]
    dofs_N1 = fem.locate_dofs_geometrical((W.sub(1), W1), edges)[0]
    dofs_P2 = fem.locate_dofs_geometrical((W.sub(2), W2), p_contact_centers)[0]
    dofs_N2 = fem.locate_dofs_geometrical((W.sub(2), W2), edges)[0]

    return [
        fem.dirichletbc(fem.Constant(domain, psi_P), dofs_P0, W.sub(0)),
        fem.dirichletbc(fem.Constant(domain, psi_N), dofs_N0, W.sub(0)),
        fem.dirichletbc(fem.Constant(domain, un_P),  dofs_P1, W.sub(1)),
        fem.dirichletbc(fem.Constant(domain, 1.0),   dofs_N1, W.sub(1)),
        fem.dirichletbc(fem.Constant(domain, vp_P),  dofs_P2, W.sub(2)),
        fem.dirichletbc(fem.Constant(domain, 1.0),   dofs_N2, W.sub(2)),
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
clamp    = 500.0
exp_psi  = exp(ufl.min_value(ufl.max_value( psi_w, as_ufl(-clamp)), as_ufl(clamp)))
exp_mpsi = exp(ufl.min_value(ufl.max_value(-psi_w, as_ufl(-clamp)), as_ufl(clamp)))

n_w = exp_psi  * u_n_w
p_w = exp_mpsi * v_p_w

# SRH recombination in Slotboom variables (midgap trap, n_t = p_t = n_i → 1 normalised):
#   R = (n·p − 1) / (τ₀·(n + p + 2))
tau_0_c = fem.Constant(domain, tau_0)
R_srh   = (u_n_w * v_p_w - as_ufl(1.0)) / \
          (tau_0_c * (exp_psi * u_n_w + exp_mpsi * v_p_w + as_ufl(2.0)))

# Uniform top-view photogeneration. The optical depth direction is not part of
# this 2-D layout model, so Beer-Lambert absorption is folded into G₀.
G_0_c = fem.Constant(domain, G_0)
G_ph  = G_0_c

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

def extract_fields(w):
    W0, W0_map = W.sub(0).collapse()
    W1, W1_map = W.sub(1).collapse()
    W2, W2_map = W.sub(2).collapse()

    psi_h = fem.Function(V_h)
    u_n_h = fem.Function(V_h)
    v_p_h = fem.Function(V_h)

    psi_h.x.array[:] = w.x.array[W0_map]
    u_n_h.x.array[:] = w.x.array[W1_map]
    v_p_h.x.array[:] = w.x.array[W2_map]

    return psi_h, u_n_h, v_p_h

def compute_current(w):
    """
    Integrate total current flowing out through the outer n-contact:
        J_n = +exp(ψ) ∇u_n,  J_p = -μ_r exp(-ψ) ∇v_p
        I   = ∫_{outer boundary} (J_n + J_p)·n ds
    """
    from dolfinx.fem import assemble_scalar, form

    psi_h, u_n_h, v_p_h = extract_fields(w)

    exp_psi_h  = fem.Function(V_h)
    exp_mpsi_h = fem.Function(V_h)
    exp_psi_h.x.array[:]  = np.exp(np.clip( psi_h.x.array, -500, 500))
    exp_mpsi_h.x.array[:] = np.exp(np.clip(-psi_h.x.array, -500, 500))

    n_hat = FacetNormal(domain)
    J_n = form( inner(exp_psi_h  * grad(u_n_h),          n_hat) * ds)
    J_p = form(-inner(mu_r * exp_mpsi_h * grad(v_p_h),   n_hat) * ds)

    return assemble_scalar(J_n) + assemble_scalar(J_p)

# ── 11. Branch Sweep ──────────────────────────────────────────────────────────

def sweep_branch(V_points, label):
    print(f"\n{'='*50}")
    print(f"  {label} branch")
    print(f"{'='*50}")

    # Cold start from equilibrium
    set_initial_guess(w, psi_bi, V_step=0.0)
    problem = make_newton_solver(F, w, make_bcs(0.0), prefix="eq2d_")
    problem.solve()
    print("  Equilibrium: ⎷")

    V_out = []
    I_out = []

    for i, V_phys in enumerate(V_points[1:]):
        V_dim   = V_phys / U_T
        bcs     = make_bcs(V_dim)
        problem = make_newton_solver(F, w, bcs, prefix=f"{label[:3]}2d_{i}_")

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
n_fwd  =  20
n_rev  =  40

V_fwd = np.linspace(0.0, V_max, n_fwd + 1)
V_rev = np.linspace(0.0, V_min, n_rev + 1)

V_fwd_out, I_fwd = sweep_branch(V_fwd, "Forward")
V_rev_out, I_rev = sweep_branch(V_rev, "Reverse")

# Compute I at V=0 explicitly — cannot assume I=0 under illumination (I_sc ≠ 0).
set_initial_guess(w, psi_bi, V_step=0.0)
make_newton_solver(F, w, make_bcs(0.0), prefix="sc2d_").solve()
I_sc = compute_current(w)
print(f"\n  Short-circuit current (V=0): I_sc = {I_sc:.4e} (dimensionless)")

# Assemble full I-V curve
V_iv = np.concatenate([V_rev_out[::-1], [0.0],  V_fwd_out])
I_iv = np.concatenate([I_rev[::-1],     [I_sc], I_fwd    ])

# ── 13. Solution Profiles at Final Forward Bias ───────────────────────────────

set_initial_guess(w, psi_bi, V_step=0.0)
for i, V_step in enumerate(np.linspace(0.0, V_d, 6)):
    bcs     = make_bcs(V_step)
    problem = make_newton_solver(F, w, bcs, prefix=f"profile2d_{i}_")
    problem.solve()

psi_h, u_n_h, v_p_h = extract_fields(w)

# Coordinates
coords = V_h.tabulate_dof_coordinates()
x_pl   = coords[:, 0]
y_pl   = coords[:, 1]

psi_pl = psi_h.x.array
un_pl  = u_n_h.x.array
vp_pl  = v_p_h.x.array
C_pl   = C_func.x.array

# Reconstruct quasi-Fermi levels and carrier densities
phin_pl = -np.log(np.clip(un_pl, 1e-300, None))   # φ_n = -ln(u_n)
phip_pl =  np.log(np.clip(vp_pl, 1e-300, None))   # φ_p =  ln(v_p)
n_pl    = np.exp(np.clip( psi_pl, -500, 500)) * un_pl
p_pl    = np.exp(np.clip(-psi_pl, -500, 500)) * vp_pl
rho_pl  = p_pl - n_pl + C_pl

# Interpolate onto a regular grid for plotting
Nx_pl, Ny_pl = 220, 220
xi = np.linspace(-half_box, half_box, Nx_pl)
yi = np.linspace(-half_box, half_box, Ny_pl)
Xi, Yi = np.meshgrid(xi, yi)
pts = np.column_stack([x_pl, y_pl])

def to_grid(vals):
    return griddata(pts, vals, (Xi, Yi), method="linear")

Psi_g  = to_grid(psi_pl)
Phin_g = to_grid(phin_pl)
Phip_g = to_grid(phip_pl)
N_g    = to_grid(np.log10(np.maximum(n_pl, 1e-30)))
P_g    = to_grid(np.log10(np.maximum(p_pl, 1e-30)))
Rho_g  = to_grid(rho_pl)
C_g    = to_grid(C_pl)

# Current density from Slotboom variables on the regular grid
Un_g = to_grid(un_pl)
Vp_g = to_grid(vp_pl)
dx_g = xi[1] - xi[0]
dy_g = yi[1] - yi[0]

dun_dx = np.gradient(Un_g, dx_g, axis=1)
dun_dy = np.gradient(Un_g, dy_g, axis=0)
dvp_dx = np.gradient(Vp_g, dx_g, axis=1)
dvp_dy = np.gradient(Vp_g, dy_g, axis=0)

exp_psi_g  = np.exp(np.clip( Psi_g, -500, 500))
exp_mpsi_g = np.exp(np.clip(-Psi_g, -500, 500))
Jnx =  exp_psi_g * dun_dx
Jny =  exp_psi_g * dun_dy
Jpx = -mu_r * exp_mpsi_g * dvp_dx
Jpy = -mu_r * exp_mpsi_g * dvp_dy
Jtx = Jnx + Jpx
Jty = Jny + Jpy
Jmag = np.sqrt(Jtx**2 + Jty**2)
Jmag_safe = np.where(Jmag > 0, Jmag, 1.0)
Jtx_n = Jtx / Jmag_safe
Jty_n = Jty / Jmag_safe

# ── 14. Dimensional conversion for plots ─────────────────────────────────────
# Reference current density: J_ref = q·μ_n·n_i·U_T / L_ref  [A/m²]
# 1 A/m² = 0.1 mA/cm²
J_ref    = q * mu_n * n_i * U_T / L_ref   # [A/m²]

x_um     = xi * L_ref * 1e6               # [μm]
y_um     = yi * L_ref * 1e6               # [μm]
extent_um = [x_um[0], x_um[-1], y_um[0], y_um[-1]]

I_mA     = I_iv * J_ref * A_cs * 1e3      # [mA]  = J [A/m²] × A_cs [m²] × 1e3
Jmag_mA  = Jmag * J_ref * 0.1             # [mA/cm²]

# ── 15. Plots ─────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle(
    f"2-D Photodiode — Newton Solver\n"
    f"$n_i={n_i:.2e}$ m$^{{-3}}$,  $N_p={N_p_dop:.2e}$ m$^{{-3}}$,  "
    f"$N_n={N_n_dop:.2e}$ m$^{{-3}}$,  "
    f"4 circles, $r_p={p_radius * L_ref * 1e6:.2f}$ μm",
    fontsize=12
)

def add_p_circles(ax):
    for center in p_centers:
        circ = plt.Circle(
            tuple(center * L_ref * 1e6),
            p_radius * L_ref * 1e6,
            edgecolor="white",
            facecolor="none",
            linestyle="--",
            linewidth=0.9,
        )
        ax.add_patch(circ)

def field_plot(ax, field, title, label, cmap="viridis", log_abs=False):
    data = np.log10(np.maximum(field, 1e-30)) if log_abs else field
    im = ax.imshow(data, origin="lower", extent=extent_um, cmap=cmap, interpolation="bilinear")
    add_p_circles(ax)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ [μm]")
    ax.set_ylabel(r"$y$ [μm]")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(label)

# Electrostatic potential
field_plot(axes[0, 0], Psi_g * U_T, r"Electrostatic potential $\psi$",
           "Potential [V]", cmap="RdBu_r")

# Carrier densities
field_plot(axes[0, 1], N_g, r"Electron density $\log_{10}(n/n_i)$",
           r"$\log_{10}$", cmap="Blues")
field_plot(axes[0, 2], P_g, r"Hole density $\log_{10}(p/n_i)$",
           r"$\log_{10}$", cmap="Reds")

# Doping
field_plot(axes[1, 0], C_g, r"Doping profile $C/n_i$",
           r"$C/n_i$", cmap="PiYG")

# Current density
ax = axes[1, 1]
im = ax.imshow(np.log10(np.maximum(Jmag_mA, 1e-30)), origin="lower",
               extent=extent_um, cmap="hot", interpolation="bilinear")
add_p_circles(ax)
step = 12
Xs, Ys = np.meshgrid(x_um[::step], y_um[::step])
ax.quiver(Xs, Ys, Jtx_n[::step, ::step], Jty_n[::step, ::step],
          color="black", alpha=0.75, scale=25, headwidth=3, headlength=4, width=0.003)
ax.set_aspect("equal")
ax.set_xlabel(r"$x$ [μm]")
ax.set_ylabel(r"$y$ [μm]")
ax.set_title(r"Current density $|J_{tot}|$ + direction")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label(r"$\log_{10}(|J|)$ [mA/cm$^2$]")

# I-V curve
ax = axes[1, 2]
ax.plot(V_iv, I_mA, "o-", color="steelblue", markersize=4)
ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Applied voltage [V]")
ax.set_ylabel("Current [mA]")
ax.set_title(f"I-V characteristic  ($A_{{cs}}={A_cs:.0e}$ m²)")
ax.grid(True, alpha=0.3)

axins = ax.inset_axes([0.08, 0.35, 0.5, 0.55])
fin = np.isfinite(I_mA)
fwd_pos = (V_iv >= 0) & fin & (I_mA >  0)
fwd_neg = (V_iv >= 0) & fin & (I_mA <  0)
rev_neg = (V_iv <  0) & fin & (I_mA <  0)
rev_pos = (V_iv <  0) & fin & (I_mA >  0)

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
plt.savefig("pd2D.png", dpi=150)
print("\nSaved to pd2D.png")
