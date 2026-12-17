"""Factorial decomposition of relativistic (and correlation) effects on any observable of a CATRINA state.

Comparing a nonrelativistic with a four-component Dirac-Coulomb-Breit result mixes several physically distinct
contributions. With the same geometry, basis, nuclear model, convergence and reference, CATRINA computes the
observable at a ladder of Hamiltonians and separates

    scalar relativistic           SR   = P(sfX2C-1e)              - P(NR)
    one-electron spin-orbit       SO1  = P(X2C-1e)                - P(sfX2C-1e)
    two-electron spin-orbit       SO2  = P(X2C-1e + SNSO)         - P(X2C-1e)        (screened-nuclear model)
    4c remainder                  4C   = P(DC)                    - P(X2C-1e + SNSO)
                                         (exact two-electron spin-orbit and two-electron picture change, beyond
                                          the SNSO model)
    Gaunt (magnetic)              G    = P(DC + Gaunt)            - P(DC)
    gauge/retardation             B    = P(DC + Breit)            - P(DC + Gaunt)

so that P(DCB) - P(NR) = SR + SO1 + SO2 + 4C + G + B exactly. Every state is converted to the common four-
component layout with its picture change (see catrina.electronic_state), so density-based observables
(QTAIM charges, densities at critical points, Hirshfeld charges, dipoles) compare like with like.

Correlation (optional, two-component levels): with a correlated observable P_c(H) (e.g. MP2/CCSD energies or
relaxed properties), the correlation contribution at each level is C(H) = P_c(H) - P(H) and the non-additive
relativity-correlation interaction of a step H1 -> H2 is  I = [P_c(H2) - P_c(H1)] - [P(H2) - P(H1)].

``observable(state, mol)`` returns a dict of floats (or arrays); the result holds every level, every
contribution and the closure check.
"""
from __future__ import annotations

import numpy as np

LADDER = [("NR", "ghf/nr"), ("SR", "ghf/sfx2c1e"), ("SO1", "ghf/x2c1e"), ("SO2", "ghf/x2c1e-snso"),
          ("DC", "dhf"), ("DCG", "dhf/gaunt"), ("DCB", "dhf/breit")]
STEPS = [("scalar_relativistic", "NR", "SR"), ("spin_orbit_1e", "SR", "SO1"), ("spin_orbit_2e_snso", "SO1", "SO2"),
         ("four_component_remainder", "SO2", "DC"), ("gaunt", "DC", "DCG"), ("breit_retardation", "DCG", "DCB")]


def _spec(s, xc=None):
    from catrina import electronic_state as es
    p = es.parse_state_spec(s)
    if xc:
        p["method"] = {"ghf": "gks", "dhf": "dks"}[p["method"]]
        p["xc"] = xc
    return p


def factorial_decomposition(mol, observable, levels=None, xc=None, correlated=None, conv=1e-10, log=print):
    """Run the ladder (``levels``: subset of NR, SR, SO1, SO2, DC, DCG, DCB, in order) and decompose.
    ``correlated(mol, hamiltonian)`` -> dict, optional, for the two-component levels (NR, SR, SO1)."""
    from catrina import electronic_state as es
    names = [n for n, _ in LADDER] if levels is None else list(levels)
    spec = dict(LADDER)
    values = {}
    for n in names:
        st = es.run_state(mol, _spec(spec[n], xc), conv=conv)
        if not st.converged:
            raise RuntimeError(f"{n} state did not converge")
        values[n] = {k: np.asarray(v, float) for k, v in observable(st, mol).items()}
        values[n]["_energy"] = np.asarray(st.e_tot)
        log(f"[decomposition] {n:4s} ({spec[n]}): E = {st.e_tot:.10f} Eh")
    contrib = {}
    for label, a, b in STEPS:
        if a in values and b in values:
            contrib[label] = {k: values[b][k] - values[a][k] for k in values[a]}
    first, last = names[0], names[-1]
    total = {k: values[last][k] - values[first][k] for k in values[first]}
    summed = {k: sum(c[k] for c in contrib.values()) for k in total} if contrib else {}
    closure = max((float(np.max(np.abs(total[k] - summed[k]))) for k in total), default=0.0) if summed else None
    out = {"levels": {n: spec[n] for n in names}, "values": values, "contributions": contrib, "total": total,
           "closure_error": closure}
    if correlated is not None:
        ham = {"NR": "nr", "SR": "sfx2c1e", "SO1": "x2c1e"}
        corr = {n: {k: np.asarray(v, float) for k, v in correlated(mol, ham[n]).items()} for n in names if n in ham}
        out["correlated"] = corr
        inter = {}
        for label, a, b in STEPS:
            if a in corr and b in corr:
                inter[label] = {k: (corr[b][k] - corr[a][k]) - (values[b].get(k, 0) - values[a].get(k, 0))
                                for k in corr[a] if k in values[a]}
        out["relativity_correlation_interaction"] = inter
    return out


def energy_and_dipole(st, mol):
    from catrina.geometry import dipole_moment
    return {"energy": st.e_tot, "dipole": dipole_moment(mol, st)}


def hirshfeld_charges(st, mol, level=3):
    """Hirshfeld charges from the four-component density of the state (fuzzy-atom quadrature)."""
    from catrina.chemical_indices import _grid, hirshfeld_weights
    from catrina.electronic_state import density_on_points
    P, w = _grid(mol, level)
    rho = density_on_points(mol, st.dm4, P)
    W = hirshfeld_weights(mol, P)
    return {"hirshfeld": mol.atom_charges() - (W * (w * rho)[:, None]).sum(0)}
