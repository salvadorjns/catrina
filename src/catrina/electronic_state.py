"""One electronic-state object for every CATRINA method, and the registry of what can be done with it.

``ElectronicState`` stores what any later stage needs: the method and Hamiltonian, the basis and nuclear
model provenance, energies, orbitals, the one-particle density (and RDMs when there are), and the density
in the common four-component scalar-basis layout of the engine

    D4 = [[D_LL, D_LS], [D_SL, D_SS]],   rows/columns [L_alpha, L_beta, S_alpha, S_beta],

the small-component basis being the restricted-kinetically-balanced functions (sigma.p) chi / (2c). Every
density, whatever its origin, is converted to this layout, so the property engine, QTAIM, the maps and cubes
use one code path:

* nonrelativistic states (RHF ... GKS with the 'nr' Hamiltonian): D4 = [[D_so, 0], [0, 0]] (no small component);
* X2C states (sfX2C-1e, X2C-1e): picture change of the density with the one-electron decoupling,
  C_L = R C2, C_S = X R C2, so D4 = W D2 W^dagger with W = [R; X R];
* ZORA states: the ZORA orbital is the (unnormalized) large component; its small component is
  psi_S = c/(2c^2 - V) sigma.p phi (same model potential as the Hamiltonian, X = T^-1 <sigma.p chi|K|sigma.p chi>)
  and every orbital is normalized in four components;
* DKH1/DKH2 states: the exact one-electron (spin-free X2C) decoupling of the same nuclear potential applied
  to the DKH orbitals (picture change of higher order than the DKH Hamiltonian);
  ``run_state(..., picture_change=False)`` keeps the uncorrected two-component density for comparison;
* four-component DHF/DKS: the spinor-basis density transformed to the scalar layout with the spherical-to-
  spinor coefficients;
* correlated states (engine): their own 4c densities.

The state is saved in HDF5 (``save``/``load``) with its provenance, so a calculation is one reproducible
scientific record.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg

SCHEMA = "catrina-electronic-state-v1"

# ------------------------------------------------------------------------------------------------ registry
METHODS = ("rhf", "uhf", "ghf", "rks", "uks", "gks", "dhf", "dks")
HAMILTONIANS = ("nr", "sfx2c1e", "x2c1e", "x2c1e-snso", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5", "zora", "zora-so", "dc")

#: what is implemented for each (method family, Hamiltonian); a missing key means "not implemented"
COMPATIBILITY = {
    # (kind, hamiltonian): set of analyses
    ("r", "nr"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("u", "nr"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("g", "nr"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("r", "sfx2c1e"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("u", "sfx2c1e"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("g", "sfx2c1e"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("g", "x2c1e"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("g", "x2c1e-snso"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("r", "zora"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("u", "zora"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("g", "zora"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("g", "zora-so"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("r", "dkh1"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("u", "dkh1"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("g", "dkh1"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("r", "dkh2"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("u", "dkh2"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    ("g", "dkh2"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
    **{(k, f"dkh{n}"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"} for k in "rug" for n in (3, 4, 5)},
    ("4c", "dc"): {"scf", "properties", "qtaim", "descriptors", "fukui", "esp"},
}
REASONS = {
    ("r", "x2c1e"): "spin-orbit X2C needs a two-component (generalized) state: use ghf or gks",
    ("u", "x2c1e"): "spin-orbit X2C needs a two-component (generalized) state: use ghf or gks",
    ("r", "x2c1e-snso"): "spin-orbit X2C needs a two-component (generalized) state: use ghf or gks",
    ("u", "x2c1e-snso"): "spin-orbit X2C needs a two-component (generalized) state: use ghf or gks",
    ("r", "zora-so"): "spin-orbit ZORA needs a two-component (generalized) state: use ghf or gks",
    ("u", "zora-so"): "spin-orbit ZORA needs a two-component (generalized) state: use ghf or gks",
}


def kind_of(method: str) -> str:
    m = method.lower()
    if m in ("dhf", "dks"):
        return "4c"
    return {"r": "r", "u": "u", "g": "g"}[m[0]]


def check(method: str, hamiltonian: str, analysis: str = "scf"):
    """Raise ValueError with the reason when (method, Hamiltonian, analysis) is not implemented."""
    m = method.lower()
    if m not in METHODS:
        raise ValueError(f"unknown method {method!r}; implemented: {', '.join(METHODS)}")
    k = kind_of(m)
    h = "dc" if k == "4c" else hamiltonian.lower()
    allowed = COMPATIBILITY.get((k, h))
    if allowed is None:
        raise ValueError(f"{method}/{hamiltonian} is not implemented: " + REASONS.get((k, h), "no such combination"))
    if analysis not in allowed:
        raise ValueError(f"{analysis} is not implemented for {method}/{hamiltonian}")
    return True


def parse_state_spec(spec: str):
    """'rks/b3lyp/x2c1e' -> dict(method, xc, hamiltonian); fields after the method may be in any order:
    a Hamiltonian name, an integral mode (exact/cd/df) or a functional."""
    parts = [p.strip() for p in spec.split("/") if p.strip()]
    if not parts:
        raise ValueError("empty state specification")
    out = {"method": parts[0].lower(), "xc": None, "hamiltonian": "nr", "eri": "exact", "interaction": "coulomb"}
    for p in parts[1:]:
        q = p.lower()
        if q in ("coulomb", "gaunt", "breit"):
            out["interaction"] = q
        elif q in HAMILTONIANS:
            out["hamiltonian"] = q
        elif q in ("exact", "cd", "df"):
            out["eri"] = q
        else:
            out["xc"] = p
    if out["method"].endswith("ks") and not out["xc"]:
        raise ValueError(f"{spec}: Kohn-Sham methods need a functional, e.g. {out['method']}/b3lyp")
    if out["method"] in ("dhf", "dks"):
        out["hamiltonian"] = "dc"
    elif out["interaction"] != "coulomb":
        raise ValueError(f"{spec}: the Gaunt/Breit interaction is implemented for the four-component dhf/dks")
    check(out["method"], out["hamiltonian"], "scf")
    return out


# ------------------------------------------------------------------------------------------------ state
@dataclass
class ElectronicState:
    method: str
    hamiltonian: str
    xc: str | None
    e_tot: float
    converged: bool
    nelectron: int
    nao: int
    dm4: np.ndarray                      # (4n, 4n) common layout
    dm_native: np.ndarray                # density in the representation of the solver
    mo_energy: np.ndarray | None = None
    mo_coeff: np.ndarray | None = None
    provenance: dict = field(default_factory=dict)
    energies: dict = field(default_factory=dict)
    rdm1: np.ndarray | None = None
    rdm2: np.ndarray | None = None

    @property
    def label(self):
        inter = (self.provenance.get("spec") or {}).get("interaction", "coulomb")
        parts = (self.method, self.xc, self.hamiltonian, None if inter == "coulomb" else inter)
        return "_".join(x for x in parts if x).replace(",", "-").lower()

    # ------------------------------------------------------------ certificates
    def certify(self, mol, tol_electrons=1e-6, tol_herm=1e-8, tol_occ=1e-6):
        """Basic density checks of the state (not a certificate of the whole calculation): finiteness, electron
        number of D4 in the 4c metric, Hermiticity, natural occupations inside [0, 1] (N-representability of a
        one-particle density) and the SCF convergence flag. Every check is listed with its value and verdict;
        what is not checked here (stationarity residuals, RDM sum rules, no-pair projection, integral and
        response accuracy) is listed under not_checked, so that no reader takes these checks for more.
        The dict goes to provenance['basic_density_checks'] (and, for old readers, provenance['certificate'])."""
        S4 = overlap4(mol)
        D = np.asarray(self.dm4)
        checks = {}
        fin = bool(np.all(np.isfinite(D)))
        checks["finite"] = {"value": fin, "passed": fin}
        ne = float(np.real(np.trace(D @ S4))) if fin else float("nan")
        checks["electron_count"] = {"value": ne, "expected": int(self.nelectron), "error": abs(ne - self.nelectron),
                                    "tolerance": tol_electrons, "passed": bool(abs(ne - self.nelectron) < tol_electrons)}
        herm = float(np.abs(D - D.conj().T).max()) if fin else float("nan")
        checks["hermiticity"] = {"value": herm, "tolerance": tol_herm, "passed": bool(herm < tol_herm)}
        if fin:
            w, U = np.linalg.eigh(0.5 * (S4 + S4.conj().T))
            keep = w > 1e-10 * w.max()
            Sh = (U[:, keep] * np.sqrt(w[keep])) @ U[:, keep].conj().T
            occ = np.linalg.eigvalsh(0.5 * (Sh @ D @ Sh + (Sh @ D @ Sh).conj().T))
            lo, hi = float(occ.min()), float(occ.max())
            checks["occupations_in_0_1"] = {"min": lo, "max": hi, "tolerance": tol_occ,
                                            "passed": bool(lo > -tol_occ and hi < 1 + tol_occ)}
        checks["scf_converged"] = {"value": bool(self.converged),
                                   "status": self.provenance.get("convergence_status",
                                                                 "converged" if self.converged else "not_converged"),
                                   "passed": bool(self.converged)}
        cert = {"kind": "basic_density_checks", "passed": all(c["passed"] for c in checks.values()),
                "checks": checks,
                "not_checked": ["SCF stationarity residual (see the SCF log)", "RDM sum rules and symmetries",
                                "positive-energy (no-pair) projection", "integral accuracy", "response equations"],
                # the old flat keys, kept for readers of earlier files
                "electrons_4c": ne, "electron_error_4c": abs(ne - self.nelectron), "hermiticity_error_4c": herm}
        self.provenance["basic_density_checks"] = cert
        self.provenance["certificate"] = cert
        return cert

    # ------------------------------------------------------------ persistence
    def save(self, path):
        """Write the state to HDF5 atomically: a temporary file next to it, then os.replace (an interrupted write
        never leaves a half file under the final name)."""
        import os
        import h5py
        tmp = f"{path}.part{os.getpid()}"
        self._save_to(tmp, h5py)
        os.replace(tmp, path)
        return path

    def _save_to(self, path, h5py):
        with h5py.File(path, "w") as h:
            h.attrs["schema"] = SCHEMA
            h.attrs["meta"] = json.dumps({k: getattr(self, k) for k in ("method", "hamiltonian", "xc", "e_tot",
                                                                          "converged", "nelectron", "nao")})
            h.attrs["provenance"] = json.dumps(self.provenance, default=str)
            h.attrs["energies"] = json.dumps(self.energies, default=float)
            for k in ("dm4", "dm_native", "mo_energy", "mo_coeff", "rdm1", "rdm2"):
                v = getattr(self, k)
                if v is not None:
                    h.create_dataset(k, data=np.asarray(v), compression="gzip")

    @classmethod
    def load(cls, path):
        import h5py
        with h5py.File(path, "r") as h:
            if h.attrs.get("schema") != SCHEMA:
                raise ValueError(f"{path}: not a {SCHEMA} file")
            meta = json.loads(h.attrs["meta"])
            arrays = {k: np.asarray(h[k]) for k in ("dm4", "dm_native", "mo_energy", "mo_coeff", "rdm1", "rdm2") if k in h}
            return cls(**meta, **arrays, provenance=json.loads(h.attrs["provenance"]),
                       energies=json.loads(h.attrs["energies"]))


# ------------------------------------------------------------------------------------------------ conversions
def _light():
    from pyscf import lib
    return lib.param.LIGHT_SPEED


def overlap4(mol):
    """4c metric in the common layout: [[S (x) 1, 0], [0, T/(2c^2) (x) 1]] with T the kinetic matrix."""
    s = mol.intor_symmetric("int1e_ovlp")
    t = mol.intor_symmetric("int1e_kin")
    c = _light()
    return scipy.linalg.block_diag(s, s, t / (2 * c * c), t / (2 * c * c)).astype(complex)


def spin_orbital_density(kind, dm, nao):
    """2n x 2n spin-orbital density from a restricted (total), unrestricted (a, b) or generalized density."""
    if kind == "r":
        return scipy.linalg.block_diag(0.5 * dm, 0.5 * dm).astype(complex)
    if kind == "u":
        return scipy.linalg.block_diag(dm[0], dm[1]).astype(complex)
    return np.asarray(dm, complex)


def dm4_from_two_component(D2, decoupling=None):
    """Common 4c layout of a two-component (spin-orbital) density, with the X2C picture change if given."""
    n2 = D2.shape[0]
    D4 = np.zeros((2 * n2, 2 * n2), complex)
    if decoupling is None:
        D4[:n2, :n2] = D2
        return D4
    X, R = decoupling
    W = np.vstack([R, X @ R])
    D4 = W @ D2 @ W.conj().T
    return 0.5 * (D4 + D4.conj().T)


def dm4_from_spinor(mol, D_spinor):
    """Common 4c layout from a density in PySCF's j-adapted spinor basis (n2c large + n2c small)."""
    from pyscf.symm import sph
    ca, cb = sph.sph2spinor_coeff(mol)
    U = np.vstack([ca, cb]).astype(complex)
    n2c = U.shape[1]
    T = scipy.linalg.block_diag(U, U)
    D4 = T @ np.asarray(D_spinor) @ T.conj().T
    assert D_spinor.shape == (2 * n2c, 2 * n2c)
    return 0.5 * (D4 + D4.conj().T)


def run_state(mol, spec, log=None, conv=1e-10, max_iter=200, grid_level=3, cd_tau=1e-8, auxbasis="auto",
              nuclear_model=None, picture_change=True, dm0=None):
    """Run CATRINA's own SCF for a specification (dict from parse_state_spec or a string) and return the
    ElectronicState with its density in the common layout."""
    if isinstance(spec, str):
        spec = parse_state_spec(spec)
    m, h, xc = spec["method"], spec["hamiltonian"], spec.get("xc")
    check(m, h, "scf")
    t0 = time.perf_counter()
    n = mol.nao_nr()
    if m in ("dhf", "dks"):
        from catrina.scf_dirac import DiracSCF
        d = DiracSCF(mol, xc=xc if m == "dks" else None, conv=conv, max_iter=max_iter, grid_level=grid_level, log=log,
                     interaction=spec.get("interaction", "coulomb"), nuclear_model=nuclear_model)
        e = d.kernel(dm0=dm0)
        st = ElectronicState(m, "dc", xc, float(e), bool(d.converged), int(mol.nelectron), n,
                             dm4_from_spinor(mol, d.dm), np.asarray(d.dm), d.mo_energy, d.mo_coeff,
                             energies=dict(d.energy_terms))
    else:
        from catrina.scf_native import NativeSCF, decoupling_spin_orbital
        s = NativeSCF(mol, m, h, xc, spec.get("eri", "exact"), cd_tau, auxbasis, grid_level, conv, max_iter, log=log,
                      nuclear_model=nuclear_model)
        r = s.kernel(dm0=dm0)
        D2 = spin_orbital_density(s.kind, np.asarray(r.dm), n)
        pc_info = None
        if picture_change and h in ("zora", "zora-so"):
            from catrina.scf_native import occupied_spin_orbitals, zora_dm4, zora_small_component_map
            Cso, occ = occupied_spin_orbitals(s.kind, r.mo_coeff, r.mo_occ, n)
            dm4, pc_info = zora_dm4(mol, Cso, occ, zora_small_component_map(mol, h == "zora-so"))
        else:
            dm4 = dm4_from_two_component(D2, decoupling_spin_orbital(mol, h, nuclear_model, picture_change))
        st = ElectronicState(m, h, xc, float(r.e_tot), bool(r.converged), int(mol.nelectron), n,
                             dm4, np.asarray(r.dm),
                             np.asarray(r.mo_energy), np.asarray(r.mo_coeff),
                             energies={"one_electron": r.e_one, "coulomb": r.e_coul, "exchange": r.e_exch,
                                       "xc": r.e_xc, "nuclear_repulsion": r.e_nuc, "s2": r.s2})
        st.provenance["two_electron"] = r.two_electron
        if pc_info:
            st.provenance["zora_small_component_weight"] = pc_info["small_component_weight"]
    st.provenance.update({"solver": "catrina.scf_dirac" if m in ("dhf", "dks") else "catrina.scf_native",
                          "spec": spec, "seconds": time.perf_counter() - t0,
                          "picture_change": _pc_label(st.hamiltonian, picture_change)})
    st.certify(mol)
    st.scf_dm = np.asarray(d.dm) if m in ("dhf", "dks") else np.asarray(r.dm)    # guess for a nearby geometry
    return st


def _pc_label(ham, picture_change=True):
    if not picture_change and ham in ("zora", "zora-so", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5"):
        return (f"none: {ham.upper()} density in the transformed (two-component) picture, no picture-change "
                "correction (errors largest at the nuclei)")
    return {"nr": "none (no small component)", "dc": "exact (4c)",
            "sfx2c1e": "one-electron X2C decoupling (spin-free X)",
            "x2c1e": "one-electron X2C decoupling",
            "x2c1e-snso": "one-electron X2C decoupling (SNSO-scaled spin-orbit)",
            "zora": "ZORA small component psi_S = c/(2c^2 - V) sigma.p phi (ZORA model potential), each orbital "
                    "normalized in four components (cf. scaled ZORA, van Lenthe, Baerends & Snijders 1994)",
            "zora-so": "ZORA small component psi_S = c/(2c^2 - V) sigma.p phi (spin-orbit, ZORA model potential), "
                       "each orbital normalized in four components (cf. scaled ZORA, van Lenthe, Baerends & Snijders 1994)",
            "dkh1": "exact one-electron (spin-free X2C) decoupling applied to the DKH1 orbitals: picture change of "
                    "higher order than the Hamiltonian",
            **{f"dkh{n}": f"exact one-electron (spin-free X2C) decoupling applied to the DKH{n} orbitals: picture "
                          "change of higher order than the Hamiltonian" for n in (2, 3, 4, 5)}}[ham]


def density_on_points(mol, dm4, P, block=4096):
    """rho(P) = rho_L + rho_S of a density in the common 4c layout (four-component spinor rows; the small
    basis functions are (sigma.p) chi / (2c) with p = -i grad)."""
    from pyscf.dft import numint
    P = np.asarray(P, float).reshape(-1, 3)
    n = mol.nao_nr()
    c = _light()
    D = np.asarray(dm4)
    DL, DS = D[:2 * n, :2 * n], D[2 * n:, 2 * n:]
    small = float(np.abs(DS).max()) > 0
    out = np.empty(len(P))
    for i0 in range(0, len(P), block):
        Q = P[i0:i0 + block]
        a = numint.eval_ao(mol, Q, deriv=1 if small else 0)
        a0 = a[0] if small else a
        Daa, Dbb, Dab = DL[:n, :n], DL[n:, n:], DL[:n, n:]
        # rho_L = sum_s F_s^T D_ss F_s* with F the scalar AOs (real) -> sum_ij D_ij phi_i phi_j
        rho = (np.einsum("pi,ij,pj->p", a0, Daa + Dbb, a0, optimize=True)).real
        if small:
            px, py, pz = (-1j * a[k] / (2 * c) for k in (1, 2, 3))
            # two-row small spinor functions: alpha column (pz, px+i py), beta column (px-i py, -pz)
            up = np.concatenate([pz, px - 1j * py], axis=1)        # upper row, columns [S_alpha, S_beta]
            dn = np.concatenate([px + 1j * py, -pz], axis=1)
            rho += (np.einsum("pi,ij,pj->p", up, DS, up.conj(), optimize=True) + np.einsum("pi,ij,pj->p", dn, DS, dn.conj(), optimize=True)).real
        out[i0:i0 + len(Q)] = rho
        del Dab
    return out


def _spinor_rows(mol, Q, c, deriv):
    """Values (and first derivatives) of the 4n basis functions of the common layout as four-component rows:
    F[d, p, row, col], d = 0 (value), 1..3 (d/dx, d/dy, d/dz)."""
    from pyscf.dft import numint
    n = mol.nao_nr()
    a = numint.eval_ao(mol, Q, deriv=1 + deriv)
    nd = 4 if deriv else 1
    F = np.zeros((nd, len(Q), 4, 4 * n), complex)
    second = {(0, 0): 4, (0, 1): 5, (0, 2): 6, (1, 1): 7, (1, 2): 8, (2, 2): 9}
    for d in range(nd):
        chi = a[d]
        F[d, :, 0, :n] = chi
        F[d, :, 1, n:2 * n] = chi

        def p(j):                                                      # (-i d_j chi)/(2c), differentiated by d
            if d == 0:
                return -1j * a[1 + j] / (2 * c)
            k = d - 1
            return -1j * a[second[tuple(sorted((j, k)))]] / (2 * c)
        px, py, pz = p(0), p(1), p(2)
        F[d, :, 2, 2 * n:3 * n] = pz
        F[d, :, 3, 2 * n:3 * n] = px + 1j * py
        F[d, :, 2, 3 * n:] = px - 1j * py
        F[d, :, 3, 3 * n:] = -pz
    return F


def density_fields(mol, dm4, P, block=2048):
    """rho, grad rho (p, 3) and the positive kinetic energy density G = 1/2 sum |grad psi|^2 of a density in the
    common 4c layout (large and small components)."""
    P = np.asarray(P, float).reshape(-1, 3)
    c = _light()
    D = np.asarray(dm4)
    rho = np.empty(len(P)); grad = np.empty((len(P), 3)); G = np.empty(len(P))
    n = mol.nao_nr()
    if D.shape[0] == 4 * n and float(np.abs(D[2 * n:, 2 * n:]).max()) == 0.0:
        # no small component (NR, scalar and 2c states without picture change): with real basis functions only
        # the real symmetric part of D_aa + D_bb contributes, so everything is real BLAS products
        # (rho = chi^T D chi, grad = 2 dchi^T D chi, G = 1/2 sum_k dchi_k^T D dchi_k)
        from pyscf.dft import numint
        Ds = np.real(D[:n, :n] + D[n:2 * n, n:2 * n])
        Ds = 0.5 * (Ds + Ds.T)
        for i0 in range(0, len(P), block):
            Q = P[i0:i0 + block]
            a = numint.eval_ao(mol, Q, deriv=1)
            t0 = a[0] @ Ds
            sl = slice(i0, i0 + len(Q))
            rho[sl] = np.sum(t0 * a[0], axis=1)
            Gq = np.zeros(len(Q))
            for k in range(3):
                grad[sl, k] = 2.0 * np.sum(t0 * a[1 + k], axis=1)
                Gq += np.sum((a[1 + k] @ Ds) * a[1 + k], axis=1)
            G[sl] = 0.5 * Gq
        return rho, grad, G
    for i0 in range(0, len(P), block):
        Q = P[i0:i0 + block]
        F = _spinor_rows(mol, Q, c, 1)
        m4 = F.shape[-1]

        def FD_(d):                                    # BLAS: (p*4, 4n) @ (4n, 4n)
            return (F[d].reshape(-1, m4) @ D).reshape(F[d].shape)

        def dot(A, B):                                 # Re sum_rk A conj(B)
            return np.sum(A.real * B.real + A.imag * B.imag, axis=(1, 2))
        FD0 = FD_(0)
        rho[i0:i0 + len(Q)] = dot(FD0, F[0])
        for k in range(3):
            FDk = FD_(1 + k)
            grad[i0:i0 + len(Q), k] = 2 * dot(FDk, F[0])
            G[i0:i0 + len(Q)] = (G[i0:i0 + len(Q)] if k else 0.0) + 0.5 * dot(FDk, F[1 + k])
    return rho, grad, G


def elf_values(mol, dm4, P):
    """Closed-shell Becke-Edgecombe ELF of the state (same definition as the engine's closed-shell ELF)."""
    rho, grad, G = density_fields(mol, dm4, P)
    r = np.maximum(rho, 1e-300)
    Dp = np.maximum(G - np.einsum("pk,pk->p", grad, grad) / (8 * r), 0.0)
    Dh = 0.3 * (3 * np.pi ** 2) ** (2 / 3) * r ** (5 / 3)
    return np.where(rho > 1e-10, 1.0 / (1.0 + (Dp / Dh) ** 2), 0.0), rho
