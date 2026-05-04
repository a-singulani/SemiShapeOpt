Finite-element drift-diffusion simulations for silicon p-n junctions and photodiodes using
[DOLFINx](https://github.com/FEniCS/dolfinx), PETSc/SNES Newton solvers, and a Slotboom-variable
formulation.

The repository currently contains two main photodiode examples:

- `pd1D_newton.py`: a 1-D illuminated p-n junction / photodiode.
- `pd2D.py`: a 2-D top-view photodiode with four circular p-regions embedded in an n-region.

Both scripts solve the coupled nonlinear semiconductor equations, sweep applied voltage, compute
the I-V characteristic, and save summary plots.

## Model Overview

The unknowns are the dimensionless electrostatic potential and Slotboom variables

```text
w = (psi, u_n, v_p)
```

with carrier densities reconstructed as

```text
n = exp(psi)  u_n
p = exp(-psi) v_p
```

The governing system combines:

- Poisson's equation for electrostatic potential.
- Electron and hole drift-diffusion continuity equations.
- Shockley-Read-Hall recombination.
- Photogeneration from illumination.
- Ohmic boundary conditions at the p- and n-contacts.

The Slotboom formulation keeps the continuity-equation diffusion coefficients positive and helps
avoid numerical oscillations in depleted regions where carrier densities become very small.

## Examples

### 1-D Photodiode

`pd1D_newton.py` creates a 1-D interval mesh on `[0, 1]`, uses a smooth hyperbolic-tangent doping
transition at the junction, and models front-side Beer-Lambert photogeneration:

```text
G(x) = G_0 exp(-alpha L x)
```

It performs forward and reverse voltage sweeps, computes the short-circuit current, reconstructs
potentials, carrier densities, and current densities, then writes:

```text
pn_junction_newton.png
```

### 2-D Photodiode

`pd2D.py` creates a square triangular mesh representing a top-view device layout. Four circular
p-regions are placed in a 2 x 2 array inside an n-type background. The script uses a smooth radial
doping transition, solves the same coupled drift-diffusion system, integrates current through the
outer n-contact boundary, and writes:

```text
pd2D.png
```

The resulting figure includes potential, carrier densities, doping profile, current-density
direction/magnitude, and the I-V characteristic.

## Numerical Method

- Finite elements: continuous first-order Lagrange elements, `CG1 x CG1 x CG1`.
- Nonlinear solve: PETSc SNES Newton line-search method through DOLFINx `NonlinearProblem`.
- Linear solve: direct LU factorization with MUMPS.
- Jacobian: generated automatically by UFL.
- Plotting: Matplotlib using the non-interactive `Agg` backend.

## Requirements

The easiest way to run the code is with the included dev container, which uses:

```text
dolfinx/dolfinx:stable
```

Python dependencies used by the scripts include:

- `numpy`
- `mpi4py`
- `dolfinx`
- `basix`
- `ufl`
- `petsc4py` / PETSc with MUMPS support
- `scipy`
- `matplotlib`

If you are using VS Code, open the repository in the dev container. The container is configured in:

```text
.devcontainer/devcontainer.json
```

## Running

From the repository root:

```bash
python3 pd1D_newton.py
python3 pd2D.py
```

or, inside the DOLFINx container:

```bash
/dolfinx-env/bin/python3 pd1D_newton.py
/dolfinx-env/bin/python3 pd2D.py
```

The scripts use MPI-aware DOLFINx objects. For these examples, a single process is sufficient:

```bash
mpirun -n 1 python3 pd1D_newton.py
mpirun -n 1 python3 pd2D.py
```

## Main Parameters

The physical parameters are defined near the top of each script:

- `eps_s`: silicon permittivity
- `T`: temperature
- `mu_n`, `mu_p`: electron and hole mobilities
- `n_i`: intrinsic carrier density
- `N_dop`, `N_p_dop`, `N_n_dop`: doping concentrations
- `tau_SRH`: SRH carrier lifetime
- `Phi`: photon flux
- `alpha`: optical absorption coefficient
- `V_app`: applied voltage used for final profile plots

Sweep settings are defined near the bottom:

- `V_min`, `V_max`: voltage range
- `n_rev`, `n_fwd`: number of reverse and forward sweep points

## Output

Generated figures are saved directly in the repository root:

- `pn_junction_newton.png` from `pd1D_newton.py`
- `pd2D.png` from `pd2D.py`

## Notes

This code is intended as an exploratory finite-element semiconductor simulation project. The
equations are nondimensionalized internally, with dimensional conversions applied for plotting
currents, potentials, lengths, and carrier densities. Device geometry, illumination, contact
placement, and material parameters can be modified directly in the scripts.
