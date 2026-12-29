"""Chemical reactivity theory (conceptual DFT): global and local descriptors, from the energies and densities of
the N-1, N and N+1 electron states computed with the same method and Hamiltonian.

Global (all in Eh; eta = d2E/dN2 ~ I - A, the second-derivative hardness used with the electrophilicity):
    I = E(N-1) - E(N),  A = E(N) - E(N+1)                                    vertical, same geometry
    mu = -(I + A)/2 = -chi                    Parr, Donnelly, Levy & Palke, J. Chem. Phys. 68, 3801 (1978)
    eta = I - A,  S = 1/eta                   Parr & Yang (1989); Parr & Pearson (1983) use (I - A)/2
    omega = mu^2/(2 eta)                      Parr, von Szentpaly & Liu, J. Am. Chem. Soc. 121, 1922 (1999)
    dN_max = -mu/eta                          (same paper) the charge a system takes from a perfect donor
    omega- = (3I + A)^2/(16 (I - A))          electrodonating power  } Gazquez, Cedillo & Vela,
    omega+ = (I + 3A)^2/(16 (I - A))          electroaccepting power } J. Phys. Chem. A 111, 1966 (2007)
    nucleofugality  dE_n = -A + omega = (I - 3A)^2/(8 (I - A))   } Ayers, Anderson, Rodriguez & Jawed,
    electrofugality dE_e =  I + omega = (3I - A)^2/(8 (I - A))   } Phys. Chem. Chem. Phys. 7, 1918 (2005)
    Koopmans (frontier-orbital) variants with I ~ -e_HOMO, A ~ -e_LUMO for comparison.

Local (condensed on atoms; f from the N+-1 densities, finite differences):
    f+ = rho(N+1) - rho(N),  f- = rho(N) - rho(N-1),  f0 = (f+ + f-)/2   Parr & Yang, JACS 106, 4049 (1984)
    dual descriptor  Df = f+ - f-                     Morell, Grand & Toro-Labbe, J. Phys. Chem. A 109, 205 (2005)
    local softness   s+- = S f+-                      Yang & Parr, PNAS 82, 6723 (1985)
    philicity        omega+-_k = omega f+-_k          Chattaraj, Maiti & Sarkar, J. Phys. Chem. A 107, 4973 (2003)
    relative electrophilicity s+/s- and nucleophilicity s-/s+   Roy et al., J. Phys. Chem. A 102, 3746 (1998)
    Parr functions   P-(r) = spin density of the radical cation, P+(r) = of the radical anion (collinear spin)
                                                     Domingo, Perez & Saez, RSC Adv. 3, 1486 (2013)
    frontier-orbital Fukui f+ ~ |phi_LUMO|^2, f- ~ |phi_HOMO|^2 (frozen orbitals), for comparison.
"""
from __future__ import annotations

import numpy as np

EV = 27.211386245988


def global_descriptors(e_n, e_cation, e_anion, e_homo=None, e_lumo=None):
    """Every global descriptor of the module docstring from E(N), E(N-1), E(N+1) (Eh); with the frontier orbital
    energies also their Koopmans versions under 'koopmans'."""
    def block(I, A):
        mu = -(I + A) / 2
        eta = I - A
        d = {"I": I, "A": A, "mu": mu, "chi": -mu, "eta": eta, "hardness_parr_pearson": eta / 2}
        if eta > 0:
            d.update(softness=1 / eta, omega=mu * mu / (2 * eta), dN_max=-mu / eta,
                     omega_minus=(3 * I + A) ** 2 / (16 * eta), omega_plus=(I + 3 * A) ** 2 / (16 * eta),
                     nucleofugality=(I - 3 * A) ** 2 / (8 * eta), electrofugality=(3 * I - A) ** 2 / (8 * eta))
        else:                                         # a non-convex E(N): the quadratic model does not apply
            d["warning"] = "I <= A: E(N) is not convex here; the quadratic-model descriptors are undefined"
        return d
    out = block(e_cation - e_n, e_n - e_anion)
    out["convention"] = "eta = I - A"
    if e_homo is not None and e_lumo is not None:
        out["koopmans"] = block(-e_homo, -e_lumo)
    return out


def local_descriptors(condensed, glob, spin_cation=None, spin_anion=None, frontier=None):
    """Condensed local descriptors from the condensed Fukui functions {'f_plus': {atom: v}, 'f_minus': ...}."""
    S, w = glob.get("softness"), glob.get("omega")
    fp, fm = condensed["f_plus"], condensed["f_minus"]
    out = {"dual": {a: fp[a] - fm[a] for a in fp}}
    if S is not None:
        out["s_plus"] = {a: S * v for a, v in fp.items()}
        out["s_minus"] = {a: S * v for a, v in fm.items()}
        out["s_zero"] = {a: S * 0.5 * (fp[a] + fm[a]) for a in fp}
    if w is not None:
        out["philicity_plus"] = {a: w * v for a, v in fp.items()}
        out["philicity_minus"] = {a: w * v for a, v in fm.items()}
    out["relative_electrophilicity"] = {a: (fp[a] / fm[a] if abs(fm[a]) > 1e-12 else None) for a in fp}
    out["relative_nucleophilicity"] = {a: (fm[a] / fp[a] if abs(fp[a]) > 1e-12 else None) for a in fp}
    if spin_cation is not None:
        out["parr_minus"] = spin_cation
    if spin_anion is not None:
        out["parr_plus"] = spin_anion
    if frontier is not None:
        out["frontier_orbital_fukui"] = frontier
    return out


def condensed_hirshfeld(mol, coords, weights, values):
    """Hirshfeld condensation of a function on a quadrature grid: {label: sum_p w_p w_A(p) f(p)}."""
    from catrina.engine.density_descriptors import hirshfeld_weights
    wa, _ = hirshfeld_weights(mol, coords, deriv=False)
    labels = [mol.atom_pure_symbol(i) + str(i + 1) for i in range(mol.natm)]
    return {labels[a]: float((weights * wa[a]) @ values) for a in range(mol.natm)}


def fukui_potential_at_nuclei(mol, coords, weights, f):
    """Fukui potential v_f(R_A) = int f(r) / |r - R_A| dr at every nucleus (Cohen, Ganduglia-Pirovano &
    Kudrnovsky, J. Chem. Phys. 101, 8988 (1994)). By the Hellmann-Feynman theorem it is minus the derivative of
    the corresponding energy difference (I or -A) with respect to that nuclear charge, d mu / d Z_A up to sign;
    the test checks it that way."""
    X = mol.atom_coords()
    labels = [mol.atom_pure_symbol(i) + str(i + 1) for i in range(mol.natm)]
    out = {}
    for a in range(mol.natm):
        r = np.linalg.norm(coords - X[a], axis=1)
        out[labels[a]] = float(weights @ (f / np.maximum(r, 1e-12)))
    return out


def condensed_linear_response(mf_factory, mol, eps=2e-3, grid_level=3):
    """Condensed linear response chi_AB = (d N_A / d v_B)_N: a constant potential eps on the Hirshfeld atom B,
    w_B(r), is added to the one-electron Hamiltonian, the SCF is redone at fixed N, and the Hirshfeld populations
    are differentiated (central differences). chi is a second derivative of E, so it is symmetric (a Maxwell
    relation), its rows sum to zero (N fixed) and it is negative semidefinite; none of these is imposed, so they
    check the result. Returns chi, the condensed softness kernel is -chi (Berkowitz & Parr, J. Chem. Phys. 88,
    2554 (1988)). mf_factory(mol) must return an unconverged PySCF mean-field object (rhf/rks/uhf/uks)."""
    from pyscf.dft import gen_grid, numint
    from catrina.engine.density_descriptors import hirshfeld_weights
    g = gen_grid.Grids(mol)
    g.level = grid_level
    g.build()
    P, W = g.coords, g.weights
    wa, _ = hirshfeld_weights(mol, P, deriv=False)
    ao = numint.eval_ao(mol, P)
    VB = [np.einsum("pi,p,pj->ij", ao, W * wa[b], ao) for b in range(mol.natm)]

    def populations(vext):
        mf = mf_factory(mol)
        h0 = mf.get_hcore()
        mf.get_hcore = lambda *a, **k: h0 + vext
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-9
        mf.verbose = 0
        mf.kernel()
        dm = mf.make_rdm1()
        if np.asarray(dm).ndim == 3:
            dm = dm[0] + dm[1]
        rho = numint.eval_rho(mol, ao, dm)
        return np.array([(W * wa[a]) @ rho for a in range(mol.natm)])
    n = mol.natm
    chi = np.zeros((n, n))
    for b in range(n):
        chi[:, b] = (populations(eps * VB[b]) - populations(-eps * VB[b])) / (2 * eps)
    ev = np.linalg.eigvalsh(0.5 * (chi + chi.T))
    return {"chi": chi.tolist(), "asymmetry": float(np.max(np.abs(chi - chi.T))),
            "row_sums": chi.sum(1).tolist(), "eigenvalues": ev.tolist(),
            "labels": [mol.atom_pure_symbol(i) + str(i + 1) for i in range(n)]}


def spin_density_on_points(mol, state, coords):
    """m_z(r) = rho_alpha - rho_beta of a collinear (unrestricted) state; None for restricted, generalized or
    four-component states (their magnetization is a vector; Parr functions are defined for collinear spin)."""
    from pyscf.dft import numint
    dm = np.asarray(state.dm_native)
    if dm.ndim != 3 or dm.shape[0] != 2 or state.method in ("dhf", "dks"):
        return None
    ao = numint.eval_ao(mol, coords)
    return numint.eval_rho(mol, ao, dm[0]) - numint.eval_rho(mol, ao, dm[1])


def frontier_fukui(mol, state, coords, weights):
    """f+ ~ |LUMO|^2 and f- ~ |HOMO|^2 (frozen-orbital approximation) condensed on Hirshfeld atoms, for closed-shell
    restricted states (rhf, rks); None otherwise."""
    from pyscf.dft import numint
    if state.method not in ("rhf", "rks") or state.mo_coeff is None:
        return None
    C, e = np.asarray(state.mo_coeff), np.asarray(state.mo_energy)
    nocc = mol.nelectron // 2
    ao = numint.eval_ao(mol, coords)
    homo, lumo = ao @ C[:, nocc - 1], ao @ C[:, nocc]
    return {"f_plus": condensed_hirshfeld(mol, coords, weights, lumo ** 2),
            "f_minus": condensed_hirshfeld(mol, coords, weights, homo ** 2),
            "e_homo": float(e[nocc - 1]), "e_lumo": float(e[nocc])}


def analyse(mol, run, grid_level=3, cubes=None, log=None):
    """The full set for a molecule: run(charge) -> ElectronicState (same method and Hamiltonian). Returns a dict
    with 'global', 'condensed' (Fukui on Hirshfeld atoms), 'local', 'integrals' and the energies."""
    from pyscf.dft import gen_grid
    from catrina import electronic_state as es

    def ion(dq):
        m = mol.copy()
        m.charge = mol.charge + dq
        m.spin = (mol.nelectron - dq) % 2                # low spin: singlet or doublet
        m.build(False, False)
        return m
    mols = {dq: (mol if dq == 0 else ion(dq)) for dq in (-1, 0, 1)}      # dq = +1: cation
    states = {dq: run(m) for dq, m in mols.items()}
    for dq, st in states.items():
        if not st.converged:
            raise RuntimeError(f"SCF for charge {mols[dq].charge} did not converge")
    g = gen_grid.Grids(mol)
    g.level = grid_level
    g.build()
    P, W = g.coords, g.weights
    rho = {dq: es.density_on_points(mols[dq], states[dq].dm4, P) for dq in (-1, 0, 1)}
    fp, fm = rho[-1] - rho[0], rho[0] - rho[1]
    funcs = {"f_plus": fp, "f_minus": fm, "f_zero": 0.5 * (fp + fm), "dual": fp - fm}
    integrals = {k: float(W @ v) for k, v in funcs.items()}
    condensed = {k: condensed_hirshfeld(mol, P, W, v) for k, v in funcs.items()}
    fr = frontier_fukui(mol, states[0], P, W)
    fpot = {k: fukui_potential_at_nuclei(mol, P, W, funcs[k]) for k in ("f_plus", "f_minus")}
    glob = global_descriptors(states[0].e_tot, states[1].e_tot, states[-1].e_tot,
                              fr["e_homo"] if fr else None, fr["e_lumo"] if fr else None)
    sc, sa = (spin_density_on_points(mols[dq], states[dq], P) for dq in (1, -1))
    loc = local_descriptors(condensed, glob,
                            condensed_hirshfeld(mol, P, W, sc) if sc is not None else None,
                            condensed_hirshfeld(mol, P, W, sa) if sa is not None else None,
                            {k: fr[k] for k in ("f_plus", "f_minus")} if fr else None)
    if sc is not None:
        integrals["parr_minus"] = float(W @ sc)
    if sa is not None:
        integrals["parr_plus"] = float(W @ sa)
    out = {"global": glob, "condensed": condensed, "local": loc, "integrals": integrals, "fukui_potential": fpot,
           "energies": {"N": states[0].e_tot, "N-1": states[1].e_tot, "N+1": states[-1].e_tot},
           "multiplicities": {k: mols[dq].spin + 1 for k, dq in (("N", 0), ("N-1", 1), ("N+1", -1))},
           "picture_change": states[0].provenance.get("picture_change")}
    if cubes:
        from pyscf.tools.cubegen import Cube
        cb = Cube(mol, 60, 60, 60, margin=4.0)
        pts = cb.get_coords()
        r = {dq: es.density_on_points(mols[dq], states[dq].dm4, pts) for dq in (-1, 0, 1)}
        out["cubes"] = {}
        for name, v in (("f_plus", r[-1] - r[0]), ("f_minus", r[0] - r[1]), ("dual", r[-1] - 2 * r[0] + r[1])):
            path = cubes / f"fukui_{name}.cube"
            cb.write(v.reshape(cb.nx, cb.ny, cb.nz), str(path), comment=f"CATRINA Fukui {name}")
            out["cubes"][name] = str(path)
    out["_states"] = states
    return out


def report_lines(res):
    """Text block for the log."""
    g = res["global"]
    L = ["Conceptual DFT, global descriptors (finite differences with the same method and Hamiltonian):"]
    L.append(f"  vertical I = {g['I'] * EV:9.4f} eV   A = {g['A'] * EV:9.4f} eV")
    if "omega" in g:
        L.append(f"  mu = -(I+A)/2 = {g['mu'] * EV:9.4f} eV   eta = I-A = {g['eta'] * EV:9.4f} eV   "
                 f"S = 1/eta = {g['softness'] / EV:9.4f} 1/eV   omega = mu^2/(2 eta) = {g['omega'] * EV:9.4f} eV")
        L.append(f"  dN_max = -mu/eta = {g['dN_max']:8.4f} e   omega- = {g['omega_minus'] * EV:8.4f} eV   "
                 f"omega+ = {g['omega_plus'] * EV:8.4f} eV")
        L.append(f"  nucleofugality = {g['nucleofugality'] * EV:8.4f} eV   electrofugality = "
                 f"{g['electrofugality'] * EV:8.4f} eV")
    else:
        L.append("  " + g.get("warning", ""))
    k = g.get("koopmans")
    if k and "omega" in k:
        L.append(f"  Koopmans (frontier orbitals): I = {k['I'] * EV:8.4f}  A = {k['A'] * EV:8.4f}  "
                 f"mu = {k['mu'] * EV:8.4f}  eta = {k['eta'] * EV:8.4f}  omega = {k['omega'] * EV:8.4f} eV")
    ch, loc = res["condensed"], res["local"]
    cols = [("f_plus", ch["f_plus"]), ("f_minus", ch["f_minus"]), ("f_zero", ch["f_zero"]), ("dual", ch["dual"])]
    if "philicity_plus" in loc:
        cols += [("w+_k eV", {a: v * EV for a, v in loc["philicity_plus"].items()}),
                 ("w-_k eV", {a: v * EV for a, v in loc["philicity_minus"].items()})]
    if "parr_plus" in loc:
        cols.append(("P+", loc["parr_plus"]))
    if "parr_minus" in loc:
        cols.append(("P-", loc["parr_minus"]))
    L.append("Fukui functions condensed on Hirshfeld atoms, with the local descriptors:")
    L.append(f"  {'atom':>6} " + " ".join(f"{n:>10}" for n, _ in cols))
    for a in ch["f_plus"]:
        L.append(f"  {a:>6} " + " ".join(f"{d[a]:10.4f}" for _, d in cols))
    fo = loc.get("frontier_orbital_fukui")
    if fo:
        L.append("  frontier-orbital Fukui (|LUMO|^2, |HOMO|^2): " +
                 "  ".join(f"{a} {fo['f_plus'][a]:.3f}/{fo['f_minus'][a]:.3f}" for a in fo["f_plus"]))
    fp = res.get("fukui_potential")
    if fp:
        L.append("  Fukui potential at the nuclei, v_f(R_A) = int f/|r-R_A| (Eh/e), f+ / f-: " +
                 "  ".join(f"{a} {fp['f_plus'][a]:.4f}/{fp['f_minus'][a]:.4f}" for a in fp["f_plus"]))
    return L
