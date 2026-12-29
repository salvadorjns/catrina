"""X-ray absorption (XAS) and emission (XES) spectra of closed-shell molecules.

XAS: core-valence-separated TDA (CVS-TDA/TDDFT; Stener, Fronzoni & de Simone, Chem. Phys. Lett. 373, 115 (2003);
Besley & Asmuruf, Phys. Chem. Chem. Phys. 12, 12024 (2010)). The singlet TDA matrix A_ia,jb of the closed-shell
reference (PySCF ``get_ab``) is restricted to excitations out of the chosen core orbitals only, which decouples
them from the valence continuum they lie in. Oscillator strengths f = 2/3 w |<0|r|n>|^2 (length gauge, the
singlet factor 2 included). Absolute TDDFT edges are known to sit ~10-15 eV below experiment for hybrids
(self-interaction of the core hole); relative peak positions are what the method gives well.

XES: the ground-state-orbital approximation on the relaxed core-hole state (Besley, Chem. Phys. Lett. 542,
42 (2012)): a MOM Delta-SCF core hole (as in catrina-methods xps), then valence -> core transitions in the
hole's spin channel with energies e_v - e_c and f = 2/3 (e_v - e_c) |<c|r|v>|^2 (one electron, one spin)."""
from __future__ import annotations

import numpy as np

EV = 27.211386245988


def core_orbitals(mf, atom, threshold=0.9, spin=None, e_max=-2.0):
    """Indices of the occupied core MOs of ``atom`` (0-based): Mulliken weight > threshold on the atom and orbital
    energy below e_max (Eh), so localized valence lone pairs are excluded; the 1s first."""
    mol = mf.mol
    S = mol.intor("int1e_ovlp")
    on = np.array([lab[0] == atom for lab in mol.ao_labels(fmt=False)])
    C = mf.mo_coeff if spin is None else mf.mo_coeff[spin]
    occ = mf.mo_occ if spin is None else mf.mo_occ[spin]
    eps = mf.mo_energy if spin is None else mf.mo_energy[spin]
    out = []
    for i in np.where(occ > 0.5)[0]:
        w = C[:, i] @ S[:, on] @ C[on, i]
        if w > threshold and eps[i] < e_max:
            out.append(int(i))
    return out


def cvs_tda(mf, core, nroots=10):
    """CVS-TDA singlet core excitations out of the occupied orbitals ``core``. Returns energies (Eh), oscillator
    strengths and the dominant core -> virtual pair of each root."""
    from pyscf import tdscf
    A, _ = tdscf.rhf.get_ab(mf)
    nocc, nvir = A.shape[0], A.shape[1]
    core = list(core)
    Ac = A[core][:, :, core].reshape(len(core) * nvir, len(core) * nvir)
    w, X = np.linalg.eigh(Ac)
    mol = mf.mol
    C = mf.mo_coeff
    with mol.with_common_orig((0, 0, 0)):
        r = mol.intor("int1e_r")
    rov = np.einsum("xpq,pi,qa->xia", r, C[:, core], C[:, nocc:])
    nr = min(nroots, len(w))
    f = []
    dom = []
    for n in range(nr):
        x = X[:, n].reshape(len(core), nvir)
        d = np.sqrt(2) * np.einsum("xia,ia->x", rov, x)        # singlet: sqrt(2) from the spin sum
        f.append(float(2.0 / 3.0 * w[n] * d @ d))
        i, a = np.unravel_index(np.argmax(np.abs(x)), x.shape)
        dom.append((core[i], nocc + a))
    return {"energies": w[:nr], "oscillator": np.array(f), "dominant": dom, "dimension": Ac.shape[0]}


def full_tda_singlets(mf):
    """All singlet TDA roots (diagonalizing the full A matrix): the reference the CVS roots are compared with."""
    from pyscf import tdscf
    A, _ = tdscf.rhf.get_ab(mf)
    nocc, nvir = A.shape[0], A.shape[1]
    w, X = np.linalg.eigh(A.reshape(nocc * nvir, nocc * nvir))
    return w, X.reshape(nocc, nvir, -1)


def xes(mf_ground, atom, xc=None):
    """Valence-to-core emission lines of the relaxed core hole on ``atom`` (0-based), ground-state-orbital model."""
    from pyscf import dft, scf
    from pyscf.scf import addons
    mol = mf_ground.mol
    g = mf_ground
    if getattr(g.mo_coeff, "ndim", 0) == 2:                         # restricted -> unrestricted orbitals
        g = (scf.addons.convert_to_uhf(g))
    core = core_orbitals(g, atom, spin=0)
    if not core:
        raise ValueError("no core orbital found on that atom")
    c = core[0]
    occ = [np.array(g.mo_occ[0], float), np.array(g.mo_occ[1], float)]
    occ[0][c] = 0.0
    m2 = mol.copy()
    m2.charge, m2.spin = mol.charge + 1, mol.spin + 1
    m2.build(False, False)
    h = scf.UHF(m2) if xc in (None, "hf") else dft.UKS(m2)
    if xc not in (None, "hf"):
        h.xc = xc
    h.verbose, h.conv_tol, h.max_cycle = 0, 1e-10, 300
    dm0 = h.make_rdm1(g.mo_coeff, occ)
    h = addons.mom_occ(h, g.mo_coeff, occ)
    h.kernel(dm0)
    if h.mo_occ[0][c] > 0.5:
        raise RuntimeError("the core hole collapsed during the Delta-SCF")
    with mol.with_common_orig((0, 0, 0)):
        r = mol.intor("int1e_r")
    Ca, ea, oa = h.mo_coeff[0], h.mo_energy[0], h.mo_occ[0]
    lines = []
    for v in np.where(oa > 0.5)[0]:
        if v == c or ea[v] < ea[c]:
            continue
        d = np.einsum("xpq,p,q->x", r, Ca[:, c], Ca[:, v])
        w = ea[v] - ea[c]
        lines.append({"orbital": int(v) + 1, "energy_ev": float(w * EV), "f": float(2 / 3 * w * d @ d)})
    return {"core_orbital": c + 1, "ie_delta_scf_ev": float((h.e_tot - mf_ground.e_tot) * EV),
            "lines": sorted(lines, key=lambda x: -x["energy_ev"]), "converged": bool(h.converged)}


def _mom_state(mol, mf_ground, occ, xc, charge=0, spin=0, x2c=False):
    from pyscf import dft, scf
    from pyscf.scf import addons
    m = mol.copy()
    m.charge, m.spin = charge, spin
    m.build(False, False)
    h = scf.UHF(m) if xc in (None, "hf") else dft.UKS(m)
    if xc not in (None, "hf"):
        h.xc = xc
        h.grids.level = 4
    if x2c:
        h = h.x2c()                            # spin-free X2C: the scalar relativistic shift of 1s levels
    h.verbose, h.conv_tol, h.max_cycle = 0, 1e-10, 400
    C = mf_ground.mo_coeff
    C = (C, C) if getattr(C, "ndim", 0) == 2 else C
    dm0 = h.make_rdm1(C, occ)
    h = addons.mom_occ(h, C, occ)
    h.kernel(dm0)
    return h


def delta_scf_core_excitation(mf_ground, atom, target=0, xc=None, x2c=False):
    """Singlet core excitation core(atom) -> the (target)-th virtual by Delta-SCF with MOM and spin purification
    (Ziegler, Rauk & Baerends, Theor. Chim. Acta 43, 261 (1977); for core states Besley, Gilbert & Gill,
    J. Chem. Phys. 130, 124308 (2009)): E_S = 2 E(mixed, M_S = 0) - E(triplet, M_S = 1) - E(ground).
    Returns the singlet and triplet excitation energies (eV) and the states' convergence."""
    mol = mf_ground.mol
    c = core_orbitals(mf_ground, atom)[0]
    nocc = mol.nelectron // 2
    v = nocc + target
    n = mf_ground.mo_coeff.shape[1]
    base = np.zeros(n)
    base[:nocc] = 1.0
    oa, ob = base.copy(), base.copy()
    oa[c], oa[v] = 0.0, 1.0                    # alpha core -> alpha virtual: mixed M_S = 0
    mixed = _mom_state(mol, mf_ground, [oa, ob], xc, x2c=x2c)
    ta, tb = base.copy(), base.copy()
    tb[c] = 0.0
    ta[v] = 1.0                                # beta core removed, alpha virtual added: M_S = 1 triplet
    trip = _mom_state(mol, mf_ground, [ta, tb], xc, spin=2, x2c=x2c)
    e0 = float(mf_ground.e_tot)
    ok = all(float(st.mo_occ[k][c]) < 0.5 for st, k in ((mixed, 0), (trip, 1)))
    return {"core_orbital": c + 1, "target_orbital": v + 1,
            "singlet_ev": float((2 * mixed.e_tot - trip.e_tot - e0) * EV),
            "triplet_ev": float((trip.e_tot - e0) * EV), "mixed_ev": float((mixed.e_tot - e0) * EV),
            "hole_kept": ok, "converged": bool(mixed.converged and trip.converged)}


def shifted_spectrum(cvs, delta):
    """CVS-TDDFT roots shifted rigidly so the first one equals the Delta-SCF singlet (eV): absolute edge from
    Delta-SCF, relative positions and intensities from linear response."""
    e = np.asarray(cvs["energies"]) * EV
    return e + (delta["singlet_ev"] - e[0])
