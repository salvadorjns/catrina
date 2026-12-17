# Independent reference integrators

Three small programs that compute QTAIM atomic populations from the same 4c (or NR)
density as `qtaim_soc.py`, without sharing any code with it.  PySCF is used only to
evaluate the density and its gradient.  They are slow; they exist to check the
populations of the production backends.

## `qtaim_reference_promega.py` — rays from every attractor (any molecule)

* Basin of a point = attractor reached by steepest ascent (Dormand–Prince RK45 on the
  normalized gradient), captured inside a sphere around each attractor
  (`--attractors critical_points.json` puts the capture centres at the NCPs and NNAs of
  a run, which can lie away from the nuclei, e.g. H in H3O+).
* Lebedev rays (`--nang`, default 974); labels on a radial ladder, every label change
  bisected to `--bis-tol` (1e-6 bohr); several crossings per ray allowed.
* Composite Gauss–Legendre radial quadrature over the owned intervals.

```
python3 qtaim_reference_promega.py rdhf.chk --dm4 dhf_dm_4c.npy --nang 974 --rcap 0.05 \
        --attractors critical_points.json --out ref.json
```

Its angular rule is a fixed Lebedev rule, so for basins that rays leave and re-enter
(NNAs) it has the same angular error as any fixed rule; use the axisymmetric tool below
for linear molecules.

## `qtaim_reference_axisym.py` — exact surfaces of linear molecules

For a linear molecule whose density is symmetric about the z axis every interatomic
surface is the surface of revolution of the steepest-descent curve that leaves an
on-axis BCP along its negative-curvature direction.  The tool

1. traces each curve in the meridian half-plane (RK45, local error 1e-10 bohr, down to
   rho = 1e-15),
2. checks that points 1e-3 bohr on either side of each curve ascend to the two
   attractors it separates,
3. integrates each basin in polar coordinates about its attractor: the polar angle is
   split at every tangency angle and integrated piecewise with tanh–sinh quadrature,
   r with Gauss–Legendre panels; the run is repeated with half the tanh–sinh step.

```
python3 qtaim_reference_axisym.py rdhf.chk --dm4 dhf_dm_4c.npy --cps critical_points.json --out ref.json
```

Li2 (DCB, NNA at the bond midpoint): N(Li) = 2.2967309, N(NNA) = 1.4065383,
sum = 6.0000001 e.  It requires every critical point on the axis (no ring of off-axis
CPs) and a density that is symmetric about the axis, which it checks first (rotations about
z, relative deviation <= `--axial-tol`, default 1e-6; an open shell in a broken-symmetry
solution is refused).  A Kramers-unrestricted open shell is axially symmetric only when its
magnetization lies along the axis: HgH with M perpendicular deviates by 5.5e-4 and is refused;
with M along the axis (to 0.3 deg) it deviates by 6.5e-6 and was run with `--axial-tol 1e-5`,
which limits the reference to about 1e-5 e.

## `qtaim_reference_wedge_oh.py` — central atom of an octahedral molecule

The central atom M of an ML6 molecule (ligands on the coordinate axes) separates every
pair of neighbouring ligand basins, so its basin reaches infinity in thin fins along the
six diagonal mirror planes: the boundary radius of a ray from M is unbounded on those
planes and rises over decades of angular distance from them.  The tool integrates N(M)
over the Oh-irreducible wedge z >= x >= y >= 0 (1/48 of the sphere) in coordinates
aligned with the one fin plane of the wedge (x = z): logarithmic grid in the angular
distance d from the plane (1e-5 ... 0.02 rad), uniform beyond (Simpson), Gauss-Legendre
in the other angle; first M -> ligand crossing of every ray by ladder and bisection with
the steepest-ascent labels of `qtaim_reference_promega.py`.  It checks the Oh symmetry of
the density about M first.

```
python3 qtaim_reference_wedge_oh.py rdhf.chk --dm4 dhf_dm_4c.npy --out wedge.json
```

SF6 (DCB, x2c-SVPall): N(S) = 11.65991 e from 68 rows of 12 rays (the last refinement of
the d grid changed it by 2.5e-5 e).  label-PROAIM with closure completion gives 11.659978,
IAS-first 11.660365; the Lebedev rules alone 11.6550-11.6589.  One row near the plane costs
a few minutes (the tracer follows paths that start far out along the fin).

## `orca_bohr_factor_check.py` (v118.2.2)

Which bohr radius did `orca_2json` use?  Compares the nuclear coordinates stored in an ORCA 5/6
`.gbw` (bohr) with those of its `orca_2json` export (angstrom) and prints the implied factor.

```
python3 orca_bohr_factor_check.py molecule.gbw molecule.json
```

Al3 (ORCA 6.0): factor 0.5291772083 (ORCA's own value), coordinates reproduced to 2e-16 bohr;
with CODATA 2018 (0.529177210903) they differ by 1.2e-8 bohr.  qtaim_soc.py v118.2.2 converts
with ORCA's factor (see the manual, "Geometry: ORCA's bohr radius").
