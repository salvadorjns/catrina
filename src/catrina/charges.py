"""Atomic charges of one electronic state by eight population schemes, for scalar, two-component and
four-component states alike (the seven of Barrera & Anderson, J. Comput. Chem. 45, 1152 (2024), and Loewdin's):

    mulliken   Mulliken (1955): q_A = Z_A - sum_{mu in A} (D S)_mu,mu, in the common 4c layout (large and small
               components; the small-component functions belong to the atom of the function they balance)
    npa        natural population analysis (Reed, Weinstock & Weinhold 1985) of the spin-summed large-component
               density (PySCF's natural atomic orbitals), plus the Mulliken population of the small component of
               each atom (zero for nonrelativistic states). Relativistic NPA is not standardized: this is a
               definition, stated in the output
    hirshfeld  Hirshfeld (1977) stockholder atoms; promolecule of spherically averaged free atoms (ROHF in the
               basis of the molecule, nonrelativistic) as in catrina's other Hirshfeld analyses
    vdd        Voronoi deformation density (Fonseca Guerra, Handgraaf, Baerends & Bickelhaupt 2004):
               q_A = -int_{Voronoi cell of A} (rho - rho_promolecule), same promolecule as Hirshfeld
    chelpg     CHELPG (Breneman & Wiberg 1990): least-squares fit of point charges to the electrostatic potential
               on a cubic grid (0.3 A) between the van der Waals surface and 2.8 A from it; total charge constrained
    msk        Merz-Singh-Kollman (Singh & Kollman 1984; Besler, Merz & Kollman 1990): the same fit on shells at
               1.4, 1.6, 1.8 and 2.0 times the van der Waals radii, 1 point per square angstrom
    aim        QTAIM (Bader): the electron population of every atomic basin. For homonuclear dimers catrina-scf
               has the exact mid-plane basins (--bond-analysis); in general the basins come from gradient paths
               of the actual density traced from every point of the molecular quadrature grid (labels fixed
               inside each atom's beta sphere), a grid analogue of AIMAll's basin integration

Every scheme takes the state as occupied orbitals in the common 4c layout (catrina.bonding.occupied_orbitals_4c),
so the same code serves rhf ... gks with any scalar or X2C Hamiltonian (picture-change transformed) and dhf/dks.
Van der Waals radii: CHELPG H 1.45, C 1.50, N 1.70, O 1.70 A (Breneman & Wiberg); MSK H 1.20, C 1.50, N 1.50,
O 1.40, P 1.80 A (Singh & Kollman); every other element x_i/2 of UFF (Rappe et al. 1992, Open Babel's UFF.prm)."""

from __future__ import annotations

import numpy as np

BOHR = 0.52917721092
SCHEMES = ("mulliken", "lowdin", "npa", "hirshfeld", "vdd", "chelpg", "msk", "aim")

# UFF van der Waals distances x_i (A), Rappe et al., JACS 114, 10024 (1992), as in Open Babel 3.1 UFF.prm
_UFF_X = {"H": 2.886, "He": 2.362, "Li": 2.451, "Be": 2.745, "B": 4.083, "C": 3.851, "N": 3.660, "O": 3.500,
          "F": 3.364, "Ne": 3.243, "Na": 2.983, "Mg": 3.021, "Al": 4.499, "Si": 4.295, "P": 4.147, "S": 4.035,
          "Cl": 3.947, "Ar": 3.868, "V": 3.144, "Cr": 3.023, "As": 4.230, "Nb": 3.165, "Mo": 3.052, "Tc": 2.998,
          "Sb": 4.420, "Ce": 3.556, "W": 3.069, "Re": 2.954, "Bi": 4.370, "Th": 3.396, "Pa": 3.424, "U": 3.395}
_CHELPG_R = {"H": 1.45, "C": 1.50, "N": 1.70, "O": 1.70}
_MK_R = {"H": 1.20, "C": 1.50, "N": 1.50, "O": 1.40, "P": 1.80}


def vdw_radius(sym, table):
    if sym in table:
        return table[sym]
    if sym in _UFF_X:
        return 0.5 * _UFF_X[sym]
    raise KeyError(f"no van der Waals radius for {sym} (CHELPG/MSK)")


class State:
    """Occupied orbitals in the common 4c layout and the density on points."""

    def __init__(self, mol, C4, occ):
        self.mol = mol
        self.C4 = np.asarray(C4, complex)
        self.occ = np.asarray(occ, float)
        n = mol.nao_nr()
        self.n = n
        self.small = bool(np.abs(self.C4[2 * n:]).max() > 0) if self.C4.shape[0] == 4 * n else False

    def dm4(self):
        return (self.C4 * self.occ) @ self.C4.conj().T

    def rho(self, P, block=4096):
        from catrina.bonding import orbital_values
        P = np.asarray(P, float).reshape(-1, 3)
        out = np.empty(len(P))
        for i0 in range(0, len(P), block):
            v = orbital_values(self.mol, self.C4, P[i0:i0 + block])[0]          # (p, 4, k)
            out[i0:i0 + len(v)] = np.einsum("pck,k->p", (v.conj() * v).real, self.occ)
        return out

    def rho_grad(self, P, block=2048):
        from catrina.bonding import orbital_values
        P = np.asarray(P, float).reshape(-1, 3)
        r = np.empty(len(P))
        g = np.empty((len(P), 3))
        for i0 in range(0, len(P), block):
            v = orbital_values(self.mol, self.C4, P[i0:i0 + block], deriv=1)    # (4, p, 4, k)
            r[i0:i0 + v.shape[1]] = np.einsum("pck,k->p", (v[0].conj() * v[0]).real, self.occ)
            for x in range(3):
                g[i0:i0 + v.shape[1], x] = 2.0 * np.einsum("pck,k->p", (v[0].conj() * v[1 + x]).real, self.occ)
        return r, g


# ----------------------------------------------------------------------------------------------- orbital-based
def _ao_atom(mol):
    lab = np.empty(mol.nao_nr(), int)
    for a, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        lab[p0:p1] = a
    return lab


def mulliken(st: State):
    from catrina.electronic_state import overlap4
    mol, n = st.mol, st.n
    pop = np.real(np.diag(st.dm4() @ overlap4(mol)))
    lab = np.tile(_ao_atom(mol), 4)
    N = np.bincount(lab, weights=pop, minlength=mol.natm)
    return mol.atom_charges() - N


def lowdin(st: State):
    """Loewdin (1950) populations: diag(S^1/2 D S^1/2) in the common 4c layout (the symmetric orthogonalization of
    the whole large + small component basis), so they hold for NR, X2C and four-component states alike. For an
    orthonormal basis they coincide with Mulliken's; their sum is the number of electrons."""
    from catrina.electronic_state import overlap4
    mol = st.mol
    S = overlap4(mol)
    w, V = np.linalg.eigh(S)
    keep = w > 1e-12 * w.max()
    Sh = (V[:, keep] * np.sqrt(w[keep])) @ V[:, keep].conj().T
    pop = np.real(np.diag(Sh @ st.dm4() @ Sh))
    lab = np.tile(_ao_atom(mol), 4)
    N = np.bincount(lab, weights=pop, minlength=mol.natm)
    return mol.atom_charges() - N


def npa(st: State):
    from pyscf import lo
    mol, n = st.mol, st.n
    D = st.dm4()
    PL = np.real(D[:n, :n] + D[n:2 * n, n:2 * n])
    PL = 0.5 * (PL + PL.T)

    class _MF:                                       # what pyscf.lo.nao reads from a mean-field object
        def __init__(self, m, P):
            self.mol, self._P = m, P

        def make_rdm1(self, *a, **k):
            return self._P

        def get_ovlp(self, *a, **k):
            return self.mol.intor_symmetric("int1e_ovlp")
    S = mol.intor_symmetric("int1e_ovlp")
    C = lo.nao.nao(mol, _MF(mol, PL))
    pop = np.einsum("pi,pq,qr,rs,si->i", C, S, PL, S, C, optimize=True)
    lab = _ao_atom(mol)                              # NAOs keep the atom (and order) of the AOs they come from
    N = np.bincount(lab, weights=pop, minlength=mol.natm)
    if st.small:
        from catrina.electronic_state import overlap4
        S4 = overlap4(mol)
        ps = np.real(np.diag(D[2 * n:, 2 * n:] @ S4[2 * n:, 2 * n:]))
        N = N + np.bincount(np.tile(lab, 2), weights=ps, minlength=mol.natm)
    return mol.atom_charges() - N


# ----------------------------------------------------------------------------------------------- grid-based
def _grid(mol, level):
    from catrina.chemical_indices import _grid as g
    return g(mol, level)


def _promolecule(mol, P):
    """Free-atom densities (natm, p) of the Hirshfeld promolecule."""
    from catrina.engine import density_descriptors as dd
    dms = dd.free_atom_density_matrices(mol)
    out = []
    for ia in range(mol.natm):
        sym = mol.atom_symbol(ia)
        d = dms.get(sym) if sym in dms else dms[mol.atom_pure_symbol(ia)]
        out.append(np.asarray(dd._atom_density(mol, ia, d, P, deriv=0), float).reshape(-1))
    return np.array(out)


def hirshfeld_vdd(st: State, P, w, rho):
    mol = st.mol
    pro = _promolecule(mol, P)
    tot = np.maximum(pro.sum(0), 1e-300)
    W = pro / tot
    q_h = mol.atom_charges() - (W * (w * rho)[None]).sum(1)
    X = mol.atom_coords()
    d = np.linalg.norm(P[:, None, :] - X[None], axis=2)
    cell = np.argmin(d, axis=1)
    dd_ = w * (rho - pro.sum(0))
    q_v = -np.bincount(cell, weights=dd_, minlength=mol.natm)
    return q_h, q_v, {"electrons_on_grid": float(w @ rho), "promolecule_electrons": float(w @ pro.sum(0))}


# ----------------------------------------------------------------------------------------------- ESP fits
def _chelpg_points(mol, spacing=0.3, extent=2.8):
    syms = [mol.atom_pure_symbol(a) for a in range(mol.natm)]
    X = mol.atom_coords() * BOHR
    R = np.array([vdw_radius(s, _CHELPG_R) for s in syms])
    lo, hi = X.min(0) - extent - R.max(), X.max(0) + extent + R.max()
    axes = [np.arange(lo[k], hi[k] + 1e-9, spacing) for k in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    d = np.linalg.norm(G[:, None] - X[None], axis=2)
    keep = np.all(d >= R[None], axis=1) & (d.min(1) <= extent + R[np.argmin(d, 1)])
    return G[keep] / BOHR


def _fibonacci_sphere(n):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def _msk_points(mol, scales=(1.4, 1.6, 1.8, 2.0), density=1.0):
    syms = [mol.atom_pure_symbol(a) for a in range(mol.natm)]
    X = mol.atom_coords() * BOHR
    R = np.array([vdw_radius(s, _MK_R) for s in syms])
    pts = []
    for f in scales:
        for a in range(mol.natm):
            r = f * R[a]
            m = max(12, int(round(4 * np.pi * r * r * density)))
            S = X[a] + r * _fibonacci_sphere(m)
            d = np.linalg.norm(S[:, None] - X[None], axis=2)
            pts.append(S[np.all(d >= f * R[None] - 1e-9, axis=1)])
    return np.vstack(pts) / BOHR


def _esp(st: State, P):
    from catrina.engine.density_descriptors import electrostatic_potential
    mol, n = st.mol, st.n
    D = st.dm4()
    if not st.small:
        return electrostatic_potential(mol, P, dm=np.real(D[:n, :n] + D[n:2 * n, n:2 * n]))
    return electrostatic_potential(mol, P, dm4=D)


def esp_fit(st: State, P):
    """Charges q minimizing sum_i (V_i - sum_A q_A / |r_i - R_A|)^2 with sum_A q_A = total charge."""
    mol = st.mol
    V = _esp(st, P)
    X = mol.atom_coords()
    A = 1.0 / np.linalg.norm(P[:, None] - X[None], axis=2)
    M = np.zeros((mol.natm + 1, mol.natm + 1))
    M[:-1, :-1] = A.T @ A
    M[:-1, -1] = M[-1, :-1] = 1.0
    b = np.concatenate([A.T @ V, [float(mol.charge)]])
    q = np.linalg.lstsq(M, b, rcond=None)[0][:-1]
    rms = float(np.sqrt(np.mean((A @ q - V) ** 2)))
    return q, {"points": int(len(P)), "rms_au": rms, "rrms": rms / float(np.sqrt(np.mean(V ** 2)))}


# ----------------------------------------------------------------------------------------------- QTAIM
def _beta_radii(st: State):
    """Beta-sphere radius of every atom: 0.7 x the distance to the density minimum on each internuclear line
    (a point inside the atom's basin for any bonded or non-bonded neighbour), at most 1.5 bohr."""
    mol = st.mol
    X = mol.atom_coords()
    rb = np.full(mol.natm, 1.5)
    t = np.linspace(0.02, 0.98, 97)
    for a in range(mol.natm):
        for b in range(mol.natm):
            if a == b:
                continue
            L = X[a] + t[:, None] * (X[b] - X[a])
            r = st.rho(L)
            dmin = t[int(np.argmin(r))] * np.linalg.norm(X[b] - X[a])
            rb[a] = min(rb[a], 0.7 * dmin)
    return rb


def qtaim_labels(st: State, P, rho_P, h=0.12, max_steps=600, log=None):
    """Basin of every point: gradient paths of rho (normalized-gradient midpoint steps of h bohr) until they
    enter a beta sphere; a path that stalls at a maximum away from the nuclei marks a non-nuclear attractor."""
    mol = st.mol
    X = mol.atom_coords()
    rb = _beta_radii(st)
    lab = np.full(len(P), -1, int)
    d = np.linalg.norm(P[:, None] - X[None], axis=2)
    inside = d < rb[None]
    hit = inside.any(1)
    lab[hit] = np.argmax(inside[hit], 1)
    # points with a negligible density take the nearest nucleus (their electrons are below 1e-6 per point)
    faint = (~hit) & (rho_P < 1e-7)
    lab[faint] = np.argmin(d[faint], 1)
    todo = np.flatnonzero(lab < 0)
    Y = P[todo].copy()
    act = np.arange(len(todo))
    nna = 0
    for _ in range(max_steps):
        if not len(act):
            break
        _, g = st.rho_grad(Y[act])
        u = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-300)
        mid = Y[act] + 0.5 * h * u
        _, g2 = st.rho_grad(mid)
        n2 = np.linalg.norm(g2, axis=1, keepdims=True)
        u2 = g2 / np.maximum(n2, 1e-300)
        Y[act] = Y[act] + h * u2
        dd = np.linalg.norm(Y[act][:, None] - X[None], axis=2)
        ins = dd < rb[None]
        got = ins.any(1)
        lab[todo[act[got]]] = np.argmax(ins[got], 1)
        stall = (~got) & (n2[:, 0] < 1e-8)
        if np.any(stall):                            # a maximum that is not a nucleus
            nna += int(stall.sum())
            lab[todo[act[stall]]] = np.argmin(dd[stall], 1)
        act = act[~(got | stall)]
    if len(act):
        dd = np.linalg.norm(Y[act][:, None] - X[None], axis=2)
        lab[todo[act]] = np.argmin(dd, 1)
    return lab, {"traced_points": int(len(todo)), "unfinished_paths": int(len(act)), "stalled_paths": nna,
                 "beta_radii_bohr": rb.tolist()}


# ----------------------------------------------------------------------------------------------- driver
def compute(mol, C4, occ, schemes=SCHEMES, grid_level=3, aim_exact=None, log=None):
    """dict scheme -> list of atomic charges, plus 'details'. aim_exact: charges of the exact QTAIM basins
    (homonuclear dimers) used instead of the traced basins."""
    log = log or (lambda s: None)
    st = State(mol, C4, occ)
    out, det = {}, {}
    schemes = [s for s in schemes if s in SCHEMES]
    if "mulliken" in schemes:
        out["mulliken"] = mulliken(st).tolist()
    if "lowdin" in schemes:
        out["lowdin"] = lowdin(st).tolist()
    if "npa" in schemes:
        try:
            out["npa"] = npa(st).tolist()
            det["npa"] = ("large-component spin-summed density (NAOs) + small-component Mulliken populations"
                          if st.small else "natural population analysis of the spin-summed density")
        except Exception as exc:
            det["npa"] = f"not available: {type(exc).__name__}: {exc}"
    need_grid = any(s in schemes for s in ("hirshfeld", "vdd")) or ("aim" in schemes and aim_exact is None)
    if need_grid:
        P, w = _grid(mol, grid_level)
        rho = st.rho(P)
        if "hirshfeld" in schemes or "vdd" in schemes:
            qh, qv, info = hirshfeld_vdd(st, P, w, rho)
            if "hirshfeld" in schemes:
                out["hirshfeld"] = qh.tolist()
            if "vdd" in schemes:
                out["vdd"] = qv.tolist()
            det["grid"] = info
        if "aim" in schemes and aim_exact is None:
            lab, info = qtaim_labels(st, P, rho)
            N = np.bincount(lab, weights=w * rho, minlength=mol.natm)
            out["aim"] = (mol.atom_charges() - N).tolist()
            det["aim"] = dict(info, method="gradient paths from the quadrature grid", electrons=float(N.sum()))
    if "aim" in schemes and aim_exact is not None:
        out["aim"] = [float(x) for x in aim_exact]
        det["aim"] = {"method": "exact mid-plane basins (homonuclear dimer)"}
    for s, fn in (("chelpg", _chelpg_points), ("msk", _msk_points)):
        if s in schemes:
            try:
                q, info = esp_fit(st, fn(mol))
                out[s] = q.tolist()
                det[s] = info
            except KeyError as exc:
                det[s] = f"not available: {exc}"
    out["details"] = det
    return out


def report_lines(mol, res):
    lab = [mol.atom_pure_symbol(a) + str(a + 1) for a in range(mol.natm)]
    cols = [s for s in SCHEMES if s in res]
    lines = ["ATOMIC CHARGES (eight population schemes)", "  atom  " + "".join("%11s" % c for c in cols)]
    for a, l in enumerate(lab):
        lines.append("  %-5s " % l + "".join("%11.5f" % res[c][a] for c in cols))
    lines.append("  sum   " + "".join("%11.5f" % float(np.sum(res[c])) for c in cols))
    return lines
